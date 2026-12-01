// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The regions' fused producers under Launch::parts3 (every pass of a model with hyper-connections, parts3_model) and
// Launch::parts2 (a model's with routed experts, parts2_model): a GEMM on bf16 weights takes three or two bf16 parts of
// float32 rows there (parts3_rows), never a producer's bf16 rows, so a fused producer before one gives way to the
// generic one.  A GDN block's out projection after its gated norm (gdn_out_project), a block's norm and in-projection
// beside its adapters (norm_project_adapted) and an MLP (mlp_body: a hyper-connection's body, body_only, and one of its
// own norm), fused, give every byte the generic producers give (numerics.md: F) at 1, 5 and 16 rows and in a round of
// 40 (Launch::round_rows), on random bf16 weights and float32 inputs.  No model.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "backends/cuda/backend.h"
#include "backends/cuda/regions/layers.h"

namespace flyx::cuda {
namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
  failures += !ok;
}

std::mt19937 rng(20261201);

std::vector<float> random_floats(size_t n, float lo, float hi) {
  std::uniform_real_distribution<float> u(lo, hi);
  std::vector<float> v(n);
  for (float& x : v) x = u(rng);
  return v;
}

template <class T>
T* upload(const std::vector<T>& h) {
  void* d = nullptr;
  CK(cudaMalloc(&d, std::max<size_t>(1, h.size()) * sizeof(T)));
  CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  return static_cast<T*>(d);
}

template <class T>
T* zeros(size_t n) {
  void* d = nullptr;
  CK(cudaMalloc(&d, std::max<size_t>(1, n) * sizeof(T)));
  CK(cudaMemset(d, 0, std::max<size_t>(1, n) * sizeof(T)));
  return static_cast<T*>(d);
}

bf16* random_bf16(size_t n, float scale) {
  std::vector<bf16> h(n);
  const std::vector<float> f = random_floats(n, -scale, scale);
  for (size_t i = 0; i < n; ++i) h[i] = __float2bfloat16(f[i]);
  return upload(h);
}

std::vector<uint8_t> bytes_of(const float* d, size_t n) {
  std::vector<uint8_t> h(n * sizeof(float));
  CK(cudaMemcpy(h.data(), d, h.size(), cudaMemcpyDeviceToHost));
  return h;
}

std::vector<uint8_t> bytes_of_host(const std::vector<float>& v) {
  std::vector<uint8_t> h(v.size() * sizeof(float));
  std::memcpy(h.data(), v.data(), h.size());
  return h;
}

// The launch of a pass of a model with hyper-connections (parts 3: parts3) or routed experts (2: parts2), a round's
// rows past 16 (round_rows).
Launch parts_launch(const Scratch* sc, const KernelOptions* ko, int rows, int parts) {
  Launch L{nullptr, sc, ko};
  L.parts3 = parts == 3;
  L.parts2 = parts == 2;
  L.round_rows = rows > 16;
  return L;
}
// A check's words for the launch.
std::string under(int parts) { return parts == 3 ? " under Launch::parts3, " : " under Launch::parts2, "; }
// The launches each test takes: parts 3 and 2, each at 1, 5 and 16 rows and in a round of 40.
std::vector<std::pair<int, int>> parts_rows() {
  std::vector<std::pair<int, int>> v;
  for (int parts : {3, 2})
    for (int R : {1, 5, 16, 40}) v.emplace_back(parts, R);
  return v;
}

// gdn_out_project, fused and generic, on the same rows: the residual rows after each (or the error the fused one
// threw).
void gdn_out(const Scratch* sc, const KernelOptions* ko) {
  GdnBlock g;
  g.hidden = 128;
  g.gd = GdnDims{2, 2, 32, 32, 4};
  const int H = g.hidden, C = g.gd.C(), vd = g.v_width();
  g.gated.w = upload(random_floats(size_t(g.gd.dv), 0.5f, 1.5f));
  g.gated.eps = 1e-6f;
  g.w_out.w = random_bf16(size_t(H) * vd, 0.1f);
  for (const auto& [parts, R] : parts_rows()) {
    const std::vector<float> x0 = random_floats(size_t(R) * H, -1.f, 1.f);
    const std::vector<float> o = random_floats(size_t(R) * vd, -1.f, 1.f);
    const std::vector<float> proj = random_floats(size_t(R) * g.n_in(), -1.f, 1.f);
    std::vector<uint8_t> out[2];
    std::string why;
    for (int fused = 0; fused < 2; ++fused) {
      RowView v;
      v.ld_proj = g.n_in();
      v.b.gdn_o = upload(o);
      v.b.proj = upload(proj);
      v.b.act = zeros<float>(size_t(R) * vd);
      v.b.h = zeros<float>(size_t(R) * H);
      v.b.x = upload(x0);
      v.L = parts_launch(sc, ko, R, parts);
      try {
        gdn_out_project(v, g, R, fused == 1);
        CK(cudaDeviceSynchronize());
        out[fused] = bytes_of(v.b.x, size_t(R) * H);
      } catch (const std::exception& e) {
        why = e.what();
      }
      for (float* p : {v.b.gdn_o, v.b.proj, v.b.act, v.b.h, v.b.x}) CK(cudaFree(p));
    }
    check(why.empty() && !out[0].empty() && out[1] == out[0],
          "a GDN block's out projection" + under(parts) + std::to_string(R) + " rows" +
              (R > 16 ? " (a round's)" : "") + " (" + std::to_string(C) + " mixed columns before z): fused, the "
              "generic producers' every byte" + (why.empty() ? "" : " (fused: " + why + ")"));
  }
}

// norm_project_adapted, fused and generic: the in-projection's rows and the adapters' first product after each.
void norm_adapted(const Scratch* sc, const KernelOptions* ko) {
  constexpr int H = 128, N = 192, kRank = 16, kLinears = 3;
  Norm n;
  n.w = upload(random_floats(H, 0.5f, 1.5f));
  n.eps = 1e-6f;
  Lin w;
  w.w = random_bf16(size_t(N) * H, 0.1f);
  Adapters l;
  l.rank = kRank;
  l.a_in = random_bf16(size_t(kLinears) * kRank * H, 0.1f);
  const int ldu = kLinears * kRank;
  for (const auto& [parts, R] : parts_rows()) {
    const std::vector<float> x0 = random_floats(size_t(R) * H, -1.f, 1.f);
    std::vector<uint8_t> proj[2], u[2];
    std::string why;
    for (int fused = 0; fused < 2; ++fused) {
      RowView v;
      v.ld_proj = N;
      v.b.x = upload(x0);
      v.b.h = zeros<float>(size_t(R) * H);
      v.b.proj = zeros<float>(size_t(R) * N);
      v.b.lora = zeros<float>(size_t(R) * ldu);
      v.b.lora_part = zeros<float>(size_t(kLoraEarlyRows) * ldu * 64);
      v.L = parts_launch(sc, ko, R, parts);
      try {
        norm_project_adapted(v, R, n, w, N, H, fused == 1, l, kLinears, ldu);
        CK(cudaDeviceSynchronize());
        proj[fused] = bytes_of(v.b.proj, size_t(R) * N);
        u[fused] = bytes_of(v.b.lora, size_t(R) * ldu);
      } catch (const std::exception& e) {
        why = e.what();
      }
      for (float* p : {v.b.x, v.b.h, v.b.proj, v.b.lora, v.b.lora_part}) CK(cudaFree(p));
    }
    check(why.empty() && !proj[0].empty() && proj[1] == proj[0] && u[1] == u[0],
          "a norm and in-projection beside adapters of rank 16" + under(parts) + std::to_string(R) +
              " rows" + (R > 16 ? " (a round's)" : "") + ": fused, the generic producers' every byte of the "
              "projection and of the adapters' first product" + (why.empty() ? "" : " (fused: " + why + ")"));
  }
}

// mlp_body, fused and generic, on the same rows: the rows after each (or the error the fused one threw).  A
// hyper-connection's body (body_only, ABI 61: x mixed already, x = down(silu(gate(x)) * up(x)), no norm, no add), on
// the generic producers in a fused pass too, so its bf16 gate|up and down never reach gemm_presplit; and an MLP of its
// own norm, added to x, whose fused producers give way under Launch::parts3 and Launch::parts2.
void mlp(const Scratch* sc, const KernelOptions* ko) {
  constexpr int H = 128, I = 256;
  for (bool body : {true, false}) {
    MlpBlock f;
    f.hidden = H;
    f.inter = I;
    f.body_only = body;
    if (!body) {
      f.norm.w = upload(random_floats(H, 0.5f, 1.5f));
      f.norm.eps = 1e-6f;
    }
    f.w_gu.w = random_bf16(size_t(2 * I) * H, 0.1f);
    f.w_down.w = random_bf16(size_t(H) * I, 0.1f);
    for (const auto& [parts, R] : parts_rows()) {
      const std::vector<float> x0 = random_floats(size_t(R) * H, -1.f, 1.f);
      std::vector<uint8_t> out[2];
      std::string why;
      for (int fused = 0; fused < 2; ++fused) {
        float* x = upload(x0);
        float* h = zeros<float>(size_t(R) * H);
        float* proj = zeros<float>(size_t(R) * 2 * I);
        float* act = zeros<float>(size_t(R) * I);
        const Launch L = parts_launch(sc, ko, R, parts);
        try {
          mlp_body(x, f, R, h, proj, 2 * I, act, I, L, fused == 1, false);
          CK(cudaDeviceSynchronize());
          out[fused] = bytes_of(x, size_t(R) * H);
        } catch (const std::exception& e) {
          why = e.what();
        }
        for (float* p : {x, h, proj, act}) CK(cudaFree(p));
      }
      check(why.empty() && !out[0].empty() && out[1] == out[0] && out[0] != bytes_of_host(x0),
            std::string(body ? "a hyper-connection's MLP body (body_only)" : "an MLP of its own norm") +
                " on bf16 gate|up and down" + under(parts) + std::to_string(R) + " rows" +
                (R > 16 ? " (a round's)" : "") + ": fused, the generic producers' every byte" +
                (why.empty() ? "" : " (fused: " + why + ")"));
    }
  }
}

}  // namespace
}  // namespace flyx::cuda

int main() {
  using namespace flyx::cuda;
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::printf("no CUDA device\n");
    return 2;
  }
  constexpr int kRows = 64, kWidth = 1024;
  const size_t bytes = scratch_bytes(kRows, kWidth, true, false, true, true, kPlanesStaged, kWidth);
  void* mem = nullptr;
  CK(cudaMalloc(&mem, bytes));
  const Scratch sc = scratch_in(mem, bytes, kRows, kWidth, true, false, kPlanesStaged, kWidth);
  const KernelOptions ko{};
  gdn_out(&sc, &ko);
  norm_adapted(&sc, &ko);
  mlp(&sc, &ko);
  std::printf("%s\n", failures ? "layers_test: FAILED" : "layers_test: all passed");
  return failures ? 1 : 0;
}
