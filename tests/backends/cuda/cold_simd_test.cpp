// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The cold dots' instruction-set kernels (backends/cuda/runtime/offload/cold_simd.h) against their scalar forms, bit for
// bit: ggml's NVFP4 and Q8_0 dots and the GPU-ordered split-plane dots on every set this CPU has (scalar, AVX2, AVX-VNNI,
// AVX-512 BW, AVX-512 VNNI), every tile of 1 to 16 input rows and past it (17, 32: tiles of 8, then the rest), weight-row
// ranges of odd lengths, rows that end inside a kernel step, the L2 strips of a long range, and edge scales; ggml's Q8_0
// input groups; the bfloat16 rows' sums against the GPU's order written out; and the AVX2 float dots' byte tables
// (vpshufb) of the 4-bit types, weight by weight.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "backends/cuda/runtime/offload/expert_store.h"
#include "ops/dtype/ref.h"
#include "tests/backends/cuda/bf16_round_ref.h"
#include "tests/common/check.h"

namespace {
using namespace flyx;
using cuda::ColdQ8;
using cuda::CpuIsa;

struct Kind {
  const char* name;
  CpuIsa isa;
  bool vnni;
  bool present;  // the CPU has it (otherwise the call falls back to a narrower set, still checked)
};

std::vector<Kind> kinds() {
  const cuda::ColdCpu& cpu = cuda::cold_cpu();
  return {{"scalar", CpuIsa::scalar, false, true},
          {"avx2", CpuIsa::avx2, false, cpu.avx2},
          {"avx_vnni", CpuIsa::avx2, true, cpu.avx_vnni},
          {"avx512", CpuIsa::avx512, false, cpu.avx512},
          {"avx512_vnni", CpuIsa::avx512, true, cpu.vnni}};
}

bool same_bits(float a, float b) { return std::memcmp(&a, &b, sizeof(float)) == 0; }

// Finite binary16 scales: normal, subnormal, zero, negative.
uint16_t f16_scale(std::mt19937& rng) {
  switch (rng() % 8) {
    case 0: return uint16_t(rng() % 1024);           // subnormal or zero
    case 1: return uint16_t(0x8000 | (rng() % 1024));  // negative subnormal or -0
    case 2: return 0x3C00;                            // 1
    default: {
      const uint16_t e = uint16_t(1 + rng() % 30), m = uint16_t(rng() % 1024);
      return uint16_t((rng() % 4 == 0 ? 0x8000 : 0) | (e << 10) | m);
    }
  }
}

// Input rows as ggml's Q8_0 groups: ordinary values, an all-zero group, a group with a subnormal binary16 scale, a
// group at 127 (d = 1) and large values.
std::vector<ColdQ8> make_inputs(std::mt19937& rng, int rows, int cols) {
  std::vector<float> x(size_t(rows) * cols);
  for (size_t i = 0; i < x.size(); ++i) {
    const size_t group = i / 32;
    switch (group % 7) {
      case 3: x[i] = 0.f; break;
      case 4: x[i] = float(int(rng() % 255) - 127) * 1e-7f; break;
      case 5: x[i] = float(int(rng() % 255) - 127); break;
      case 6: x[i] = float(int(rng() % 4097) - 2048) * 37.f; break;
      default: x[i] = float(int(rng() % 4097) - 2048) / 2048.f; break;
    }
  }
  std::vector<ColdQ8> q(x.size() / 32);
  cuda::quantize_ggml_q8_0(x.data(), q.data(), int(x.size()), CpuIsa::scalar);
  return q;
}

// Split planes of n weight rows: codes then scales, as cold_row_payload_bytes / cold_row_scale_bytes lay them out.
struct Planes {
  std::vector<uint8_t> payload, scales;
  size_t p_row = 0, s_row = 0;
};
Planes make_planes(std::mt19937& rng, int dtype, int rows, int cols) {
  Planes p;
  p.p_row = cuda::cold_row_payload_bytes(dtype, cols);
  p.s_row = cuda::cold_row_scale_bytes(dtype, cols);
  p.payload.resize(size_t(rows) * p.p_row);
  p.scales.resize(size_t(rows) * p.s_row);
  for (auto& b : p.payload) b = uint8_t(rng());
  if (dtype == FLYX_DT_GGML_NVFP4) {
    // Every e4m3 byte: subnormal magnitudes 1..7, 0x00, 0x80, 0x7F and 0xFF (240) among ordinary ones.
    const uint8_t edges[] = {0x00, 0x80, 0x7F, 0xFF, 0x01, 0x07, 0x08, 0x87, 0x38, 0xB8};
    for (size_t i = 0; i < p.scales.size(); ++i)
      p.scales[i] = rng() % 3 == 0 ? edges[rng() % std::size(edges)] : uint8_t(rng() % 3 ? 40 + rng() % 40 : rng());
  } else {
    for (size_t i = 0; i < p.payload.size(); i += 32)
      if (rng() % 5 == 0) p.payload[i + rng() % 32] = 0x80;  // -128
    for (size_t i = 0; i < p.scales.size(); i += 2) {
      const uint16_t h = f16_scale(rng);
      std::memcpy(p.scales.data() + i, &h, 2);
    }
  }
  return p;
}

// ggml file blocks of n weight rows (NVFP4: 4 e4m3 scale bytes and 32 code bytes; Q8_0: a binary16 scale and 32 codes).
std::vector<uint8_t> make_ggml(std::mt19937& rng, int dtype, int rows, int cols) {
  const int per = flyx_block_values(dtype), bytes = flyx_block_bytes(dtype);
  std::vector<uint8_t> data(size_t(rows) * (cols / per) * bytes);
  for (auto& b : data) b = uint8_t(rng());
  for (size_t i = 0; i < data.size(); i += size_t(bytes)) {
    if (dtype == FLYX_DT_GGML_NVFP4) {
      const uint8_t edges[] = {0x00, 0x80, 0x7F, 0xFF, 0x01, 0x07, 0x38};
      for (int g = 0; g < 4; ++g)
        data[i + g] = rng() % 3 == 0 ? edges[rng() % std::size(edges)] : uint8_t(40 + rng() % 40);
    } else {
      const uint16_t h = f16_scale(rng);
      std::memcpy(data.data() + i, &h, 2);
      if (rng() % 4 == 0) data[i + 2 + rng() % 32] = 0x80;
    }
  }
  return data;
}

struct Range {
  int begin, end;
};
// Weight-row ranges of odd lengths and starts (19 weight rows).
constexpr Range kRanges[] = {{0, 1}, {3, 5}, {1, 4}, {2, 7}, {4, 9}, {1, 18}, {0, 19}};

void split_planes(std::mt19937& rng) {
  const std::vector<Kind> all = kinds();
  for (int dtype : {FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_Q8_0}) {
    const bool nv = dtype == FLYX_DT_GGML_NVFP4;
    const std::vector<int> cols_list = nv ? std::vector<int>{64, 128, 192, 256, 320, 448, 512, 1024, 2048, 2112, 4096}
                                          : std::vector<int>{32, 64, 96, 160, 224, 256, 288, 512, 992, 2048, 4096, 4128};
    for (int cols : cols_list) {
      constexpr int kWeights = 19, kInputs = 32;
      const Planes p = make_planes(rng, dtype, kWeights, cols);
      const std::vector<ColdQ8> q = make_inputs(rng, kInputs, cols);
      const int units = cols / 32;
      std::vector<const ColdQ8*> in(kInputs);
      for (int r = 0; r < kInputs; ++r) in[size_t(r)] = q.data() + size_t(r) * units;
      // The scalar form's bits for every (input row, weight row).
      std::vector<float> want(size_t(kInputs) * kWeights);
      for (int r = 0; r < kInputs; ++r)
        for (int w = 0; w < kWeights; ++w)
          want[size_t(r) * kWeights + w] = cuda::cold_split_q8_dot(
              dtype, p.payload.data() + size_t(w) * p.p_row, p.scales.data() + size_t(w) * p.s_row, in[size_t(r)],
              cols, CpuIsa::scalar);
      const std::string name = std::string(nv ? "NVFP4" : "Q8_0") + " K=" + std::to_string(cols);
      for (const Kind& kind : all) {
        bool dots = true;
        for (int r = 0; r < kInputs; ++r)
          for (int w = 0; w < kWeights; ++w)
            dots = dots && same_bits(cuda::cold_split_q8_dot(dtype, p.payload.data() + size_t(w) * p.p_row,
                                                             p.scales.data() + size_t(w) * p.s_row, in[size_t(r)],
                                                             cols, kind.isa, kind.vnni),
                                     want[size_t(r) * kWeights + w]);
        test::check(dots, std::string("split-plane dot = scalar bits (") + kind.name + ") " + name);
        // Every tile of 1..16 rows, then 17 and 32 (tiles of 8 and the rest), over weight-row ranges of odd lengths.
        bool tiles = true;
        const float gain = 0.625f;
        for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 32}) {
          for (const Range range : kRanges) {
            const int c0 = range.begin, c1 = range.end;
            // Rows picked out of order, written to the output's rows in reverse.
            std::vector<const ColdQ8*> picked(static_cast<size_t>(n));
            std::vector<int> out_rows(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) {
              picked[size_t(i)] = in[size_t((i * 7 + 3) % kInputs)];
              out_rows[size_t(i)] = n - 1 - i;
            }
            std::vector<float> out(size_t(n) * kWeights, -1.f);
            const bool ok = cuda::cold_split_q8_project(dtype, p.payload.data(), p.p_row, p.scales.data(), p.s_row, c0,
                                                        c1, cols, picked.data(), out_rows.data(), n, gain, out.data(),
                                                        kWeights, kind.isa, kind.vnni);
            tiles = tiles && ok;
            for (int i = 0; i < n; ++i)
              for (int c = 0; c < kWeights; ++c) {
                const float got = out[size_t(out_rows[size_t(i)]) * kWeights + c];
                const bool inside = c >= c0 && c < c1;
                tiles = tiles && (inside ? same_bits(got, gain * want[size_t((i * 7 + 3) % kInputs) * kWeights + c])
                                         : got == -1.f);
              }
          }
        }
        test::check(tiles, std::string("split-plane tiles of 1-32 rows, odd ranges = scalar bits (") + kind.name +
                               ") " + name);
      }
    }
    // A range long enough for several L2 strips (cold_simd.h l2_strip_rows: 512 KiB of weight rows) under 17 and 32
    // input rows.
    const int cols = 4096, weights = nv ? 1200 : 300;
    const Planes p = make_planes(rng, dtype, weights, cols);
    const std::vector<ColdQ8> q = make_inputs(rng, 32, cols);
    std::vector<const ColdQ8*> in(32);
    std::vector<int> out_rows(32);
    for (int r = 0; r < 32; ++r) in[size_t(r)] = q.data() + size_t(r) * (cols / 32), out_rows[size_t(r)] = r;
    std::vector<float> want(size_t(32) * weights);
    for (int r = 0; r < 32; ++r)
      for (int w = 0; w < weights; ++w)
        want[size_t(r) * weights + w] = cuda::cold_split_q8_dot(dtype, p.payload.data() + size_t(w) * p.p_row,
                                                                p.scales.data() + size_t(w) * p.s_row, in[size_t(r)],
                                                                cols, CpuIsa::scalar);
    for (const Kind& kind : all) {
      bool strips = true;
      for (int n : {17, 32}) {
        std::vector<float> out(size_t(n) * weights, -1.f);
        strips = strips && cuda::cold_split_q8_project(dtype, p.payload.data(), p.p_row, p.scales.data(), p.s_row, 1,
                                                       weights, cols, in.data(), out_rows.data(), n, 1.f, out.data(),
                                                       weights, kind.isa, kind.vnni);
        for (int r = 0; r < n; ++r)
          for (int w = 0; w < weights; ++w)
            strips = strips && (w == 0 ? out[size_t(r) * weights] == -1.f
                                       : same_bits(out[size_t(r) * weights + w], want[size_t(r) * weights + w]));
      }
      test::check(strips, std::string("split-plane L2 strips over ") + std::to_string(weights) +
                              " weight rows = scalar bits (" + kind.name + ") " + (nv ? "NVFP4" : "Q8_0"));
    }
  }
}

void ggml_blocks(std::mt19937& rng) {
  const std::vector<Kind> all = kinds();
  for (int dtype : {FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_Q8_0}) {
    const bool nv = dtype == FLYX_DT_GGML_NVFP4;
    const std::vector<int> cols_list =
        nv ? std::vector<int>{64, 128, 256, 512, 2048, 4096} : std::vector<int>{32, 64, 96, 128, 256, 512, 2048, 4096, 4128};
    for (int cols : cols_list) {
      constexpr int kWeights = 13, kInputs = 32;  // ranges past 13 rows end at 13
      const int per = flyx_block_values(dtype), bytes = flyx_block_bytes(dtype);
      const size_t stride = size_t(cols / per) * bytes;
      const std::vector<uint8_t> data = make_ggml(rng, dtype, kWeights, cols);
      const std::vector<ColdQ8> q = make_inputs(rng, kInputs, cols);
      std::vector<float> want(size_t(kInputs) * kWeights);
      for (int r = 0; r < kInputs; ++r)
        for (int w = 0; w < kWeights; ++w)
          want[size_t(r) * kWeights + w] =
              cuda::cold_ggml_dot_scalar(dtype, data.data() + size_t(w) * stride, q.data() + size_t(r) * (cols / 32), cols);
      const std::string name = std::string(nv ? "NVFP4" : "Q8_0") + " K=" + std::to_string(cols);
      for (const Kind& kind : all) {
        cuda::ExpertKernel shared = nullptr;
        const cuda::QuantDot dot = cuda::cold_ggml_kernel(dtype, cols, kind.isa, &shared, kind.vnni);
        if (!dot || !shared) {
          test::check(false, std::string("ggml kernel for ") + kind.name + " " + name);
          continue;
        }
        bool dots = true;
        for (int r = 0; r < kInputs; ++r)
          for (int w = 0; w < kWeights; ++w)
            dots = dots && same_bits(dot(data.data() + size_t(w) * stride, q.data() + size_t(r) * (cols / 32), cols),
                                     want[size_t(r) * kWeights + w]);
        test::check(dots, std::string("ggml dot = scalar bits (") + kind.name + ") " + name);
        // Tiles of 1..16, 17 and 32 rows picked through slots / divisor, over odd weight-row ranges.
        std::vector<int> slots(kInputs);
        for (int i = 0; i < kInputs; ++i) slots[size_t(i)] = 3 * ((i * 11 + 5) % kInputs) + 1;  // divisor 3
        bool tiles = true;
        for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 32})
          for (const Range range : kRanges) {
            const int b = range.begin, e = std::min(range.end, kWeights);
            cuda::ActRows rows{slots.data(), n, 3, cols, dtype, nullptr, q.data(), 0.375f, nullptr, dot};
            std::vector<float> out(size_t(n) * kWeights, -1.f);
            shared(data.data(), stride, b, e, rows, out.data(), kWeights);
            for (int r = 0; r < n; ++r)
              for (int w = b; w < e; ++w)
                tiles = tiles && same_bits(out[size_t(r) * kWeights + (w - b)],
                                           0.375f * want[size_t(slots[size_t(r)] / 3) * kWeights + w]);
          }
        test::check(tiles, std::string("ggml tiles of 1-32 rows, odd ranges = scalar bits (") + kind.name + ") " + name);
      }
    }
    // L2 strips: a long range under 17 and 32 input rows.
    const int cols = 4096, weights = nv ? 600 : 300;
    const int per = flyx_block_values(dtype), bytes = flyx_block_bytes(dtype);
    const size_t stride = size_t(cols / per) * bytes;
    const std::vector<uint8_t> data = make_ggml(rng, dtype, weights, cols);
    const std::vector<ColdQ8> q = make_inputs(rng, 32, cols);
    std::vector<int> slots(32);
    for (int i = 0; i < 32; ++i) slots[size_t(i)] = i;
    for (const Kind& kind : all) {
      cuda::ExpertKernel shared = nullptr;
      const cuda::QuantDot dot = cuda::cold_ggml_kernel(dtype, cols, kind.isa, &shared, kind.vnni);
      bool strips = dot && shared;
      for (int n : {17, 32}) {
        if (!strips) break;
        cuda::ActRows rows{slots.data(), n, 1, cols, dtype, nullptr, q.data(), 1.f, nullptr, dot};
        std::vector<float> out(size_t(n) * weights, -1.f);
        shared(data.data(), stride, 0, weights, rows, out.data(), weights);
        for (int r = 0; r < n; ++r)
          for (int w = 0; w < weights; ++w)
            strips = strips && same_bits(out[size_t(r) * weights + w],
                                         cuda::cold_ggml_dot_scalar(dtype, data.data() + size_t(w) * stride,
                                                                    q.data() + size_t(r) * (cols / 32), cols));
      }
      test::check(strips, std::string("ggml L2 strips = scalar bits (") + kind.name + ") " + (nv ? "NVFP4" : "Q8_0"));
    }
  }
}

// Rows held as bfloat16 (cold_bf16.cpp) against the GPU's round arithmetic written out.
void bf16_rows(std::mt19937& rng) {
  // Magnitudes over many binades, so an order of the sums other than the GPU's shows; zeros of both signs; and rows
  // whose products all round to zero, whose sums can be -0 (a kernel's step past a row's end must leave them so).
  const auto value = [&](int row) {
    const float m = 1.f + float(rng() % 1024) / 1024.f;
    const float sign = rng() % 2 ? -1.f : 1.f;
    if (row % 5 == 4) return sign * std::ldexp(m, -100);
    if (rng() % 16 == 0) return sign * 0.f;
    return sign * std::ldexp(m, int(rng() % 16) - 8);
  };
  for (int cols : {32, 64, 96, 128, 160, 224, 256, 288, 384, 480, 512, 992, 1024, 1536, 2048, 4096, 4128}) {
    constexpr int kWeights = 19, kInputs = 32;
    const float gain = 0.7f;  // not a power of two: the product rounds
    std::vector<uint16_t> w(size_t(kWeights) * cols);
    for (int r = 0; r < kWeights; ++r)
      for (int k = 0; k < cols; ++k) w[size_t(r) * cols + k] = test::float_to_bf16_bits(value(r));
    std::vector<float> x(size_t(kInputs) * cols), want(size_t(kInputs) * kWeights);
    for (int r = 0; r < kInputs; ++r)
      for (int k = 0; k < cols; ++k) x[size_t(r) * cols + k] = value(r);
    for (int r = 0; r < kInputs; ++r)
      for (int c = 0; c < kWeights; ++c)
        want[size_t(r) * kWeights + c] =
            test::bf16_round_dot(w.data() + size_t(c) * cols, x.data() + size_t(r) * cols, cols, gain);
    for (const CpuIsa isa : {CpuIsa::scalar, CpuIsa::avx2, CpuIsa::avx512}) {
      const size_t width = cuda::cold_bf16_packed_values(cols);
      std::vector<float> packed(size_t(kInputs) * width);
      for (int r = 0; r < kInputs; ++r)
        cuda::cold_bf16_pack(x.data() + size_t(r) * cols, cols, packed.data() + size_t(r) * width, isa);
      bool same = true;
      for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 32})
        for (const Range range : kRanges) {
          std::vector<const float*> in;
          std::vector<int> out_rows;
          for (int i = 0; i < n; ++i) {
            in.push_back(packed.data() + size_t((i * 7 + 3) % kInputs) * width);
            out_rows.push_back(n - 1 - i);
          }
          std::vector<float> out(size_t(n) * kWeights, -1.f);
          cuda::cold_bf16_project(reinterpret_cast<const uint8_t*>(w.data()), 2 * size_t(cols), range.begin, range.end,
                                  cols, in.data(), out_rows.data(), n, gain, out.data(), kWeights, isa);
          for (int i = 0; i < n; ++i)
            for (int c = 0; c < kWeights; ++c) {
              const float got = out[size_t(n - 1 - i) * kWeights + c];
              same = same && (c >= range.begin && c < range.end
                                  ? same_bits(got, want[size_t((i * 7 + 3) % kInputs) * kWeights + c])
                                  : got == -1.f);
            }
        }
      test::check(same, "bfloat16 rows, tiles of 1-32 inputs, odd ranges = the GPU's order (ISA " +
                            std::to_string(int(isa)) + ") K=" + std::to_string(cols));
    }
  }
  // More weight rows than an L2 strip holds, under more inputs than a tile takes: a strip's end is no row's end.
  constexpr int kLong = 700, kCols = 1024, kInputs = 11;
  std::vector<uint16_t> w(size_t(kLong) * kCols);
  std::vector<float> x(size_t(kInputs) * kCols);
  for (size_t i = 0; i < w.size(); ++i) w[i] = test::float_to_bf16_bits(value(int(i / kCols)));
  for (size_t i = 0; i < x.size(); ++i) x[i] = value(int(i / kCols));
  for (const CpuIsa isa : {CpuIsa::scalar, CpuIsa::avx2, CpuIsa::avx512}) {
    std::vector<float> packed(x.size()), out(size_t(kInputs) * kLong);
    const float* in[kInputs];
    int out_rows[kInputs];
    for (int r = 0; r < kInputs; ++r) {
      cuda::cold_bf16_pack(x.data() + size_t(r) * kCols, kCols, packed.data() + size_t(r) * kCols, isa);
      in[r] = packed.data() + size_t(r) * kCols;
      out_rows[r] = r;
    }
    cuda::cold_bf16_project(reinterpret_cast<const uint8_t*>(w.data()), 2 * size_t(kCols), 0, kLong, kCols, in, out_rows,
                            kInputs, 1.f, out.data(), kLong, isa);
    bool same = true;
    for (int r = 0; r < kInputs; ++r)
      for (int c = 0; c < kLong; ++c)
        same = same && same_bits(out[size_t(r) * kLong + c],
                                 test::bf16_round_dot(w.data() + size_t(c) * kCols, x.data() + size_t(r) * kCols, kCols,
                                                      1.f));
    test::check(same, "bfloat16 rows past an L2 strip = the GPU's order (ISA " + std::to_string(int(isa)) + ")");
  }
}

// ggml's Q8_0 input groups on every set: the scalar form's bits over scales across binary16's whole range (subnormal,
// ties at rounding, the largest), including groups that round d to zero.
void quantize(std::mt19937& rng) {
  std::vector<float> x(32 * 4096);
  for (size_t g = 0; g < x.size() / 32; ++g) {
    const int e = int(rng() % 60) - 40;  // peaks from 2^-40 to 2^19
    for (int i = 0; i < 32; ++i) {
      const float m = 1.f + float(rng() % 1024) / 1024.f;
      x[32 * g + i] = (rng() % 2 ? -1.f : 1.f) * std::ldexp(m, e - int(rng() % 4));
    }
  }
  std::vector<ColdQ8> want(x.size() / 32), got(x.size() / 32);
  cuda::quantize_ggml_q8_0(x.data(), want.data(), int(x.size()), CpuIsa::scalar);
  for (CpuIsa isa : {CpuIsa::avx2, CpuIsa::avx512}) {
    cuda::quantize_ggml_q8_0(x.data(), got.data(), int(x.size()), isa);
    bool same = true;
    for (size_t g = 0; g < want.size(); ++g)
      same = same && std::memcmp(&want[g].d, &got[g].d, 4) == 0 && std::memcmp(want[g].q, got[g].q, 32) == 0;
    test::check(same, "ggml Q8_0 groups over binary16's range = scalar bits (ISA " + std::to_string(int(isa)) + ")");
  }
}

// The AVX2 float dots of NVFP4, MXFP4, IQ4_NL and IQ4_XS read their codes through byte tables (vpshufb): every weight
// of a row, one at a time (an input of one 1 and zeros, so the dot is that weight whatever the order of the sums), is
// ops::load's value (scales of powers of two keep each weight exact in float32).
void float_tables(std::mt19937& rng) {
  if (!cuda::cold_cpu().avx2) return;
  for (int dtype : {FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_MXFP4, FLYX_DT_GGML_IQ4_NL, FLYX_DT_GGML_IQ4_XS}) {
    const int cols = 512, per = flyx_block_values(dtype), bytes = flyx_block_bytes(dtype);
    std::vector<uint8_t> data(size_t(cols / per) * bytes);
    for (auto& b : data) b = uint8_t(rng());
    for (size_t i = 0; i < data.size(); i += size_t(bytes)) {
      if (dtype == FLYX_DT_GGML_NVFP4) {
        for (int g = 0; g < 4; ++g) data[i + g] = uint8_t(rng() % 120);
      } else if (dtype == FLYX_DT_GGML_MXFP4) {
        data[i] = uint8_t(100 + rng() % 50);
      } else {
        const uint16_t h = uint16_t((rng() % 2 ? 0x8000 : 0) | (8 + rng() % 16) << 10);  // +-2^(e-15)
        std::memcpy(data.data() + i, &h, 2);
      }
    }
    const cuda::FloatDot dot = cuda::cold_float_kernel(dtype, cols, CpuIsa::avx2);
    flyx_tensor_view view{};
    view.dtype = dtype;
    view.data = data.data();
    std::vector<float> x(size_t(cols), 0.f);
    bool same = dot != nullptr;
    for (int k = 0; k < cols && same; ++k) {
      x[size_t(k)] = 1.f;
      const float want = float(ops::load(&view, size_t(k)));
      same = same_bits(dot(data.data(), x.data(), cols) + 0.f, want + 0.f);  // +0: a zero weight's sign is the sums'
      x[size_t(k)] = 0.f;
    }
    test::check(same, "AVX2 float dot's byte tables = every weight's value: dtype " + std::to_string(dtype));
  }
}
}  // namespace

int main() {
  std::mt19937 rng(0xC01D51);
  const cuda::ColdCpu& cpu = cuda::cold_cpu();
  std::printf("cold_simd: avx2 %d avx_vnni %d avx512 %d avx512_vnni %d\n", int(cpu.avx2), int(cpu.avx_vnni),
              int(cpu.avx512), int(cpu.vnni));
  quantize(rng);
  ggml_blocks(rng);
  split_planes(rng);
  bf16_rows(rng);
  float_tables(rng);
  return test::finish("cold_simd");
}
