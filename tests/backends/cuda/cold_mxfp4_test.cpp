// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The hybrid workers' MXFP4 experts (cold_q8.cpp, hybrid_pool.cpp) against the GPU's round kernels as this file writes
// them out again from ggml's file blocks: expert_blocks_pack's split planes, k_moe_blocks_q8_dp4a's 32 threads and xor
// tree, k_moe_stage_q8's groups; the squared ReLU is the sequence both sides share (situ_exact::relu2).  Bit for bit on
// every instruction set, for the projections and for whole gateless experts through a mailbox (several jobs and rows,
// rows of zeros, act_limit off and on), and against float64 (ops/).  A visit with an activation that is not finite is
// refused.
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "backends/cuda/kernels/common/situ_exact.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "ops/activation/ref.h"
#include "ops/dtype/ref.h"
#include "tests/common/check.h"

namespace {
using namespace flyx;
using cuda::ColdQ8;
using cuda::CpuIsa;
namespace situ_exact = cuda::situ_exact;

constexpr int kType = FLYX_DT_GGML_MXFP4;
constexpr int kBlock = 17;  // an E8M0 byte, then 16 bytes of codes

bool same_bits(float a, float b) { return std::memcmp(&a, &b, sizeof(float)) == 0; }
std::string isa_name(CpuIsa isa) {
  return isa == CpuIsa::scalar ? "scalar" : isa == CpuIsa::avx2 ? "avx2" : "avx512";
}

// A projection [rows, cols] as the file has it and as the GPU's pages do.
struct Matrix {
  int rows = 0, cols = 0;
  std::vector<uint8_t> file, payload, scales;
  size_t p_row() const { return cuda::cold_row_payload_bytes(kType, cols); }
  size_t s_row() const { return cuda::cold_row_scale_bytes(kType, cols); }
  uint8_t& exponent(int row, int unit) { return file[(size_t(row) * (cols / 32) + unit) * kBlock]; }
  double weight(int row, int col) const {
    flyx_tensor_view view{};
    view.dtype = kType;
    view.data = file.data() + size_t(row) * (cols / 32) * kBlock;
    return ops::load(&view, size_t(col));
  }
  // The expert's split planes keep the codes and E8M0 bytes as they are in the file.
  void pack() {
    const size_t n = size_t(rows) * (cols / 32);
    payload.resize(n * 16);
    scales.resize(n);
    for (size_t b = 0; b < n; ++b) {
      scales[b] = file[b * kBlock];
      std::memcpy(&payload[b * 16], &file[b * kBlock + 1], 16);
    }
  }
};
Matrix make_matrix(std::mt19937& rng, int rows, int cols, int e_low, int e_span) {
  Matrix m;
  m.rows = rows, m.cols = cols;
  m.file.resize(size_t(rows) * (cols / 32) * kBlock);
  for (auto& b : m.file) b = uint8_t(rng());
  for (size_t b = 0; b < m.file.size(); b += kBlock) m.file[b] = uint8_t(e_low + int(rng() % unsigned(e_span)));
  m.pack();
  return m;
}

// One output of k_moe_blocks_q8_dp4a (moe_blocks_impl.cuh moe_dp4a_tile): thread t sums units t, t + 32, .. with one
// fmaf each, words i of the codes' low nibbles against the first 16 inputs and of the high ones against the last;
// then every thread adds its partner's sum at distances 1, 2, 4, 8, 16, and the gain.  `order`: 0 the GPU's; 1 and 2
// two others, which must not pass for it.
float gpu_dot(const Matrix& m, int row, const ColdQ8* x, float gain, int order = 0) {
  static constexpr int kDoubled[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  const uint8_t* codes = m.payload.data() + size_t(row) * m.p_row();
  const uint8_t* scales = m.scales.data() + size_t(row) * m.s_row();
  const int units = m.cols / 32;
  float v[32] = {};
  auto add_unit = [&](int u, float& ac) {
    uint32_t q[4];
    std::memcpy(q, codes + size_t(u) * 16, 16);
    int sum = 0;
    for (int i = 0; i < 4; ++i)
      for (int byte = 0; byte < 4; ++byte) {
        sum += kDoubled[(q[i] >> (8 * byte)) & 15] * x[u].q[4 * i + byte];
        sum += kDoubled[(q[i] >> (8 * byte + 4)) & 15] * x[u].q[16 + 4 * i + byte];
      }
    ac = std::fma(float(sum), x[u].d * std::ldexp(1.f, int(scales[u]) - 128), ac);
  };
  for (int t = 0; t < 32; ++t) {
    if (order == 1) {  // each stream's units in descending order
      for (int u = (units - 1) / 32 * 32 + t; u >= 0; u -= 32)
        if (u < units) add_unit(u, v[t]);
    } else {
      for (int u = t; u < units; u += 32) add_unit(u, v[t]);
    }
  }
  const int up[5] = {1, 2, 4, 8, 16}, down[5] = {16, 8, 4, 2, 1};
  for (int step = 0; step < 5; ++step) {
    const int o = order == 2 ? down[step] : up[step];
    float next[32];
    for (int t = 0; t < 32; ++t) next[t] = v[t] + v[t ^ o];
    std::memcpy(v, next, sizeof(v));
  }
  return v[0] * gain;
}

// k_moe_stage_q8's groups (device.cuh q8_scale_of, q8_of).
std::vector<ColdQ8> gpu_stage(const std::vector<float>& x) {
  std::vector<ColdQ8> out(x.size() / 32);
  for (size_t g = 0; g < out.size(); ++g) {
    float m = 0.f;
    for (int i = 0; i < 32; ++i) m = std::fmax(m, std::fabs(x[32 * g + i]));
    out[g].d = m / 127.f;
    for (int i = 0; i < 32; ++i) {
      const float q = out[g].d > 0.f ? std::nearbyint(x[32 * g + i] / out[g].d) : 0.f;
      out[g].q[i] = int8_t(std::fmax(-127.f, std::fmin(127.f, q)));
    }
  }
  return out;
}

std::vector<ColdQ8> make_row(std::mt19937& rng, int cols, bool zero, float scale) {
  std::vector<ColdQ8> x(size_t(cols / 32));
  for (size_t u = 0; u < x.size(); ++u) {
    x[u] = {};
    if (zero || (x.size() > 2 && u % 7 == 3)) continue;  // a group of zeros has scale 0
    x[u].d = scale * float(1 + rng() % 1000) / 1000.f;
    for (auto& q : x[u].q) q = int8_t(int(rng() % 255) - 127);
  }
  return x;
}

// Isolate the scale product for every E8M0 byte. Move the single nonzero weight across the SIMD lanes.
void exponents() {
  constexpr int kRows = 256, kGroups = 16;
  Matrix m;
  m.rows = kRows, m.cols = kGroups * 32;
  m.file.resize(kRows * kGroups * kBlock);
  for (int w = 0; w < kRows; ++w) {
    const int g = w % kGroups;
    m.exponent(w, g) = uint8_t(w);
    m.file[(w * kGroups + g) * kBlock + 1] = 1;
  }
  m.pack();
  ColdQ8 x[2][kGroups]{};
  for (int i : {0, 1})
    for (auto& group : x[i]) group.d = 1.f, group.q[0] = i ? -1 : 1;
  const ColdQ8* in[] = {x[0], x[1]};
  const int rows[] = {0, 1};
  for (const CpuIsa isa : {CpuIsa::scalar, CpuIsa::avx2, CpuIsa::avx512})
    for (const bool vnni : {false, true}) {
      bool same = true;
      for (const int n : {1, 2}) {
        float out[2 * kRows]{};
        for (int i = 0; i < 2; i += n)
          same = cuda::cold_split_q8_project(kType, m.payload.data(), m.p_row(), m.scales.data(), m.s_row(), 0,
                                             kRows, m.cols, in + i, rows + i, n, 1.f, out, kRows, isa, vnni) && same;
        for (int w = 0; w < kRows; ++w) {
          const float scale = std::ldexp(1.f, w - 128);
          same = same && same_bits(out[w], scale) && same_bits(out[kRows + w], -scale);
        }
      }
      test::check(same, "MXFP4 all E8M0 exponents (" + isa_name(isa) + (vnni ? ", vnni" : "") + ")");
    }
}

void projections(std::mt19937& rng) {
  int descending = 0, wide_first = 0;
  for (int cols : {32, 64, 96, 512, 544, 768, 1056, 2048, 4096}) {
    constexpr int kRows = 24, kInputs = 5;
    Matrix m = make_matrix(rng, kRows, cols, 110, 16);
    for (int u = 0; u < cols / 32; ++u) {  // every edge of E8M0: the subnormal halves, the largest scale
      m.exponent(0, u) = uint8_t(rng() % 4);
      m.exponent(1, u) = uint8_t(252 + rng() % 4);
    }
    m.pack();
    std::vector<std::vector<ColdQ8>> x;
    std::vector<const ColdQ8*> in;
    std::vector<int> out_rows;
    for (int r = 0; r < kInputs; ++r) x.push_back(make_row(rng, cols, r == 2, r == 4 ? 1e-30f : 0.01f));
    for (int r = 0; r < kInputs; ++r) in.push_back(x[size_t(r)].data()), out_rows.push_back(kInputs - 1 - r);
    const float gain = 0.75f;
    std::vector<float> want(size_t(kInputs) * kRows);
    bool accurate = true;
    int checked = 0;
    for (int r = 0; r < kInputs; ++r)
      for (int w = 0; w < kRows; ++w) {
        const float v = want[size_t(r) * kRows + w] = gpu_dot(m, w, in[size_t(r)], gain);
        descending += !same_bits(v, gpu_dot(m, w, in[size_t(r)], gain, 1));
        wide_first += !same_bits(v, gpu_dot(m, w, in[size_t(r)], gain, 2));
        double exact = 0, magnitude = 0;
        for (int k = 0; k < cols; ++k) {
          const ColdQ8& group = x[size_t(r)][size_t(k / 32)];
          const double term = m.weight(w, k) * double(group.d) * group.q[k % 32];
          exact += term, magnitude += std::fabs(term);
        }
        if (magnitude > 1e38) continue;  // float32 sums overflow there, on the GPU as here
        // The roundings of the scales' product, a stream's FMAs, the tree's five sums and the gain; a subnormal product
        // is off by up to 2^-150, times a group's integer sum (at most 32 x 12 x 127).
        const double bound =
            (cols / 1024 + 9) * std::ldexp(magnitude * gain, -24) + (cols / 32) * 48768 * std::ldexp(1., -149);
        ++checked;
        accurate = accurate && std::fabs(double(v) - exact * gain) <= bound;
      }
    test::check(accurate && checked >= (kRows - 1) * kInputs,
                "MXFP4 dot in the GPU's order within its roundings of float64: K=" + std::to_string(cols));
    for (const CpuIsa isa : {CpuIsa::scalar, CpuIsa::avx2, CpuIsa::avx512})
      for (const bool vnni : {false, true}) {
        std::vector<float> out(want.size(), -1.f);
        bool same = cuda::cold_split_q8_project(kType, m.payload.data(), m.p_row(), m.scales.data(), m.s_row(), 0,
                                                kRows, cols, in.data(), out_rows.data(), kInputs, gain, out.data(),
                                                kRows, isa, vnni);
        for (int r = 0; r < kInputs; ++r)
          for (int w = 0; w < kRows; ++w)
            same = same && same_bits(out[size_t(out_rows[size_t(r)]) * kRows + w], want[size_t(r) * kRows + w]);
        test::check(same, "MXFP4 projection = the GPU's streams and tree, bit for bit (" + isa_name(isa) +
                              (vnni ? ", vnni" : "") + ") K=" + std::to_string(cols));
      }
  }
  test::check(descending > 0 && wide_first > 0,
              "MXFP4 dot: descending streams (" + std::to_string(descending) + " sums) and a widest-first tree (" +
                  std::to_string(wide_first) + ") give other bits");
}

// A down row's four pairs of groups per SIMD step. Every live mask, a signed byte in the last pair,
// both signed extremes, and a zero integer sum whose scale product overflows (the FMA must still run).
void sparse_rows(std::mt19937& rng) {
  constexpr int kRows = 11, kPitch = kRows + 3, kSlot = 1;
  constexpr float kGain = -0.75f;
  for (int cols : {256, 512, 768, 1024, 1056, 1280, 4096}) {
    Matrix m = make_matrix(rng, kRows, cols, 110, 16);
    m.exponent(1, 0) = 255;
    m.exponent(2, 0) = 0;
    m.pack();
    for (const CpuIsa isa : {CpuIsa::scalar, CpuIsa::avx2, CpuIsa::avx512})
      for (const bool vnni : {false, true}) {
        bool same = true, nan = false;
        for (int pattern = 0; pattern < 20; ++pattern) {
          std::vector<ColdQ8> x(size_t(cols / 32));
          for (size_t g = 0; g < x.size(); ++g) {
            const int bits = pattern >= 18 ? 15 : (pattern + int(g / 8)) & 15;
            x[g].d = pattern == 17 && g == 0 ? 4.f : 0.001f * float(1 + g % 7);
            if (pattern == 17 || !(bits & (1 << (g / 2 % 4)))) continue;
            for (auto& q : x[g].q) {
              if (pattern == 18) q = -128;
              else if (pattern == 19) q = int8_t(int(rng() % 256) - 128);
              else q = pattern == 15 ? int8_t(127) : int8_t(rng() % 128);
            }
          }
          if (pattern == 16) x.back().q[31] = -127;
          const ColdQ8* in = x.data();
          std::vector<float> out(2 * kPitch, 123.f);
          same = cuda::cold_split_q8_project(kType, m.payload.data(), m.p_row(), m.scales.data(), m.s_row(), 1,
                                             kRows - 1, cols, &in, &kSlot, 1, kGain, out.data(), kPitch, isa, vnni) &&
                 same;
          for (int i = 0; i < 2 * kPitch; ++i) {
            const int w = i - kPitch * kSlot;
            const float expected = w >= 1 && w < kRows - 1 ? gpu_dot(m, w, in, kGain) : 123.f;
            const float got = out[size_t(i)];
            same = same && (std::isnan(expected) ? std::isnan(got) : same_bits(expected, got));
            nan |= pattern == 17 && w == 1 && std::isnan(got);
          }
        }
        test::check(same && nan, "MXFP4 single row, live pairs, signed inputs and zero times infinity (" +
                                     isa_name(isa) + (vnni ? ", vnni" : "") + ") K=" + std::to_string(cols));
      }
  }
}

void activation(std::mt19937& rng) {
  std::vector<float> v = {0.f, -0.f, -1.f, 1e-30f, 1e-42f, -1e-42f, 9.59f, 145.f, 1e6f, -1e6f};
  // With a power-of-two limit these inputs divide back to each edge and its two neighbors exactly.
  for (float a : {situ_exact::kTanhLinear, 0.5f * situ_exact::kHalfLn2, situ_exact::kTanhOne}) {
    v.push_back(16.f * std::nextafter(a, 0.f));
    v.push_back(16.f * a);
    v.push_back(16.f * std::nextafter(a, 10.f));
  }
  while (v.size() % 32) v.push_back(1.f);
  for (int i = 0; i < 320000; ++i)
    v.push_back((rng() % 8 ? 1.f : -1.f) *
                std::ldexp(1.f + float(rng() % (1 << 23)) / float(1 << 23), int(rng() % 30) - 21));
  while (v.size() % 32) v.push_back(-1.f);
  for (const float limit : {0.f, 16.f, 0.7f}) {
    std::vector<float> want(v.size());
    double worst = 0;
    for (size_t i = 0; i < v.size(); ++i) {
      want[i] = situ_exact::relu2(v[i], limit);
      const double exact = ops::relu2(v[i], limit);
      if (exact > 1e-30) worst = std::max(worst, std::fabs(want[i] - exact) / exact);
    }
    const std::string name = "relu2, limit " + std::to_string(limit);
    test::check(worst <= std::ldexp(1., -20), name + ": within 2^-20 of float64 (worst " + std::to_string(worst) + ")");
    for (const CpuIsa isa : {CpuIsa::scalar, CpuIsa::avx2, CpuIsa::avx512}) {
      std::vector<float> out(v.size() + 1, -1.f);
      // Lengths past whole eights too: the scalar form ends the row.
      bool same = cuda::cold_relu2(v.data(), int(v.size()) - 3, limit, out.data(), isa);
      for (size_t i = 0; i < v.size() - 3; ++i) same = same && same_bits(out[i], want[i]);
      test::check(same && out[v.size() - 3] == -1.f,
                  name + " = the GPU's operations, bit for bit (" + isa_name(isa) + ")");
      // One value a call, in the whole eights and past them: refused where its result is not finite.
      const float inf = std::numeric_limits<float>::infinity();
      auto takes = [&](float value, int at) {
        std::vector<float> one(13, 0.5f), r(13);
        one[size_t(at)] = value;
        return cuda::cold_relu2(one.data(), 13, limit, r.data(), isa);
      };
      bool edges = true;
      for (int at : {3, 11})
        edges = edges && !takes(std::nanf(""), at) && takes(-inf, at) && takes(1e30f, at) == (limit > 0.f) &&
                takes(inf, at) == (limit > 0.f);
      test::check(edges, name + ": refuses results that are not finite, and nothing beside them (" + isa_name(isa) +
                             ")");
    }
  }
}

// Whole gateless experts through a mailbox.
struct Expert {
  Matrix up, down;
};
void whole_experts(std::mt19937& rng) {
  struct Shape {
    int K, I, down_N;
  };
  for (const Shape sh : {Shape{64, 96, 48}, Shape{768, 1056, 768}, Shape{768, 4096, 768}}) {
    constexpr int kRows = 4, kJobs = 3;
    // The rows each job takes; round row 1 is all zeros.
    const std::vector<int> takes[kJobs] = {{0, 1, 2, 3}, {1}, {3, 1}};
    std::vector<std::vector<ColdQ8>> x;
    for (int r = 0; r < kRows; ++r) x.push_back(make_row(rng, sh.K, r == 1, 0.01f));
    for (const float limit : {0.f, 16.f}) {
      std::vector<Expert> experts;
      std::vector<std::vector<std::vector<float>>> want(kJobs);
      int bent = 0, saturated = 0;
      double worst = 0;
      const float up_gain = 1.25f, down_gain = 0.5f;
      for (int j = 0; j < kJobs; ++j) {
        Expert e{make_matrix(rng, sh.I, sh.K, 118, 6), make_matrix(rng, sh.down_N, sh.I, 118, 6)};
        for (int w = 1; w < sh.I; w += 4)  // sums from far below the limit to far past it
          for (int u = 0; u < sh.K / 32; ++u) e.up.exponent(w, u) = uint8_t(e.up.exponent(w, u) + w % 15);
        e.up.pack();
        for (int r : takes[j]) {
          std::vector<float> act(static_cast<size_t>(sh.I)), out(static_cast<size_t>(sh.down_N));
          for (int w = 0; w < sh.I; ++w) {
            const float v = gpu_dot(e.up, w, x[size_t(r)].data(), up_gain);
            act[size_t(w)] = situ_exact::relu2(v, limit);
            bent += v > 0.5f * limit && v < 2.f * limit;
            saturated += v >= 9.1f * limit;
          }
          const std::vector<ColdQ8> staged = gpu_stage(act);
          for (int c = 0; c < sh.down_N; ++c) {
            out[size_t(c)] = gpu_dot(e.down, c, staged.data(), down_gain);
            if (c % 16) continue;
            // float64 from the same staged activations, as the ops' references round theirs.
            double exact = 0, magnitude = 0;
            for (int k = 0; k < sh.I; ++k) {
              const ColdQ8& group = staged[size_t(k / 32)];
              const double term = e.down.weight(c, k) * double(group.d) * group.q[k % 32];
              exact += term, magnitude += std::fabs(term);
            }
            if (magnitude > 0) worst = std::max(worst, std::fabs(out[size_t(c)] - exact * down_gain) / magnitude);
          }
          want[size_t(j)].push_back(out);
        }
        experts.push_back(std::move(e));
      }
      const std::string name = "gateless MXFP4 experts " + std::to_string(sh.K) + "x" + std::to_string(sh.I) +
                               ", act_limit " + std::to_string(int(limit));
      test::check(worst <= std::ldexp(double(sh.I / 1024 + 9), -24) && (limit == 0.f || (bent > 0 && saturated > 0)),
                  name + ": the reference within its roundings of float64, some values about the limit and past it");

      for (const CpuIsa isa : {CpuIsa::scalar, CpuIsa::avx2, CpuIsa::avx512})
        for (const int threads : {1, 4}) {
          cuda::HybridPool pool(threads, isa);
          for (const Expert& e : experts)
            for (const Matrix* m : {&e.up, &e.down}) {
              pool.register_readable_slab(m->payload.data(), m->payload.size());
              pool.register_readable_slab(m->scales.data(), m->scales.size());
            }
          cuda::HybridMailbox layout{};
          const size_t bytes = cuda::hybrid_mailbox_layout(sh.K, std::max(sh.I, sh.down_N), &layout);
          std::vector<uint8_t> raw(bytes + 64, 0);
          auto* box = reinterpret_cast<cuda::HybridMailbox*>((reinterpret_cast<uintptr_t>(raw.data()) + 63) &
                                                             ~uintptr_t(63));
          *box = layout;
          for (int r = 0; r < kRows; ++r)
            for (int u = 0; u < sh.K / 32; ++u) {
              box->dx()[r * (sh.K / 32) + u] = x[size_t(r)][size_t(u)].d;
              std::memcpy(box->x() + size_t(r) * sh.K + 32 * size_t(u), x[size_t(r)][size_t(u)].q, 32);
            }
          box->dtype = box->down_dtype = kType;
          box->K = sh.K, box->N = box->I = sh.I, box->down_N = sh.down_N;
          box->jobs = kJobs, box->active_rows = kRows;
          box->gateless = 1, box->act_limit = limit;
          int place = 0;
          for (int j = 0; j < kJobs; ++j) {
            cuda::HybridJob& job = box->job[j];
            job.gate_up.payload = reinterpret_cast<uintptr_t>(experts[size_t(j)].up.payload.data());
            job.gate_up.scales = reinterpret_cast<uintptr_t>(experts[size_t(j)].up.scales.data());
            job.down.payload = reinterpret_cast<uintptr_t>(experts[size_t(j)].down.payload.data());
            job.down.scales = reinterpret_cast<uintptr_t>(experts[size_t(j)].down.scales.data());
            job.gate_up.gain = up_gain, job.down.gain = down_gain;
            job.rows = int(takes[j].size());
            for (int r = 0; r < job.rows; ++r) job.x_rows[r] = takes[j][size_t(r)], job.out_rows[r] = place++;
          }
          pool.add(box);
          uint32_t gen = 0;
          auto answers = [&] {  // whether the workers computed the visit; a refusal is false
            gen = cuda::hybrid_next_gen(gen);
            std::atomic_thread_fence(std::memory_order_release);
            box->doorbell = gen;
            pool.wake();
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
            while ((box->ticket & ~cuda::kHybridRefused) != gen && std::chrono::steady_clock::now() < deadline)
              std::this_thread::yield();
            std::atomic_thread_fence(std::memory_order_acquire);
            if ((box->ticket & ~cuda::kHybridRefused) != gen) test::check(false, name + ": no answer in 60 s");
            return box->ticket == gen;
          };
          bool same = answers();
          for (int j = 0, at = 0; j < kJobs; ++j)
            for (const auto& row : want[size_t(j)]) {
              for (int c = 0; c < sh.down_N; ++c)
                same = same && same_bits(box->out()[size_t(at) * box->ld_out + c], row[size_t(c)]);
              ++at;
            }
          const std::string on = " (" + isa_name(isa) + ", " + std::to_string(threads) + " workers)";
          test::check(same, name + " = the GPU's operations, bit for bit" + on);
          // A gated visit's columns (2 I) and separate gate and up are not this expert's; then it answers again.
          box->N = 2 * sh.I;
          bool refused = !answers();
          box->N = sh.I, box->up_dtype = kType;
          refused = !answers() && refused;
          box->up_dtype = 0;
          test::check(refused && answers(), name + ": a gated shape is refused" + on);
          if (limit == 0.f) {
            // One up column scaled by a power of two until its square passes float32.
            Matrix& up = experts[0].up;
            const std::vector<uint8_t> kept = up.scales;
            bool overflows = false;
            for (int w = 0; w < sh.I && !overflows; ++w) {
              if (!(gpu_dot(up, w, x[0].data(), up_gain) > 0.5f)) continue;
              for (int u = 0; u < sh.K / 32; ++u) up.scales[size_t(w) * up.s_row() + u] += 70;
              overflows = std::isinf(situ_exact::relu2(gpu_dot(up, w, x[0].data(), up_gain), limit));
            }
            const bool passed_on = overflows && !answers();
            std::copy(kept.begin(), kept.end(), up.scales.begin());
            test::check(passed_on && answers(), name + ": an activation that is not finite refuses the visit" + on);
          }
          pool.remove(box);
        }
    }
  }
}
}  // namespace

int main() {
  std::mt19937 rng(0x3F4);
  exponents();
  projections(rng);
  activation(rng);
  whole_experts(rng);
  sparse_rows(rng);
  return test::finish("cold_mxfp4");
}
