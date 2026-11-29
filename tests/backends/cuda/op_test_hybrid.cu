// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The hybrid cold experts' CPU gate|up (backends/cuda/runtime/offload/cpu_gate_up.cpp) against the rounds' GPU
// kernel: the same bits, for every block type it takes, every instruction set this CPU has, and shapes at the
// lanes' edges (fewer groups than the warp's 32 lanes, a last round of them partly filled, odd columns).
#include "tests/backends/cuda/op_test.cuh"

#include "backends/cuda/runtime/offload/cpu_gate_up.h"

namespace flyx::optest {
namespace {

template <class T>
std::vector<T> fetch(const T* p, size_t n) {
  std::vector<T> v(n);
  CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
  return v;
}

void check(bool ok, const std::string& what) {
  std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}

void hybrid_case(int dtype, int K, int I, int R, bool gains) {
  constexpr int E = 5, top_k = 2;
  const int N = 2 * I, ldx = K + 7, ld = N + 3, M = R * top_k, units = K / 32;
  const BlockType& bt = block_type(dtype);
  seed("hybrid_gate_up", dtype * 131 + K + 7 * I + R);
  std::vector<int> ids(static_cast<size_t>(M), 0);
  for (int p = 0; p < M; ++p) ids[size_t(p)] = int(rng() % E);
  int* eidx = dev<int>(ids.size());
  CK(cudaMemcpy(eidx, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
  Vec xs = randv(size_t(R) * ldx, 0.25);
  for (int i = 0; i < 32 && i < K; ++i) xs[size_t(i)] = 0.0;  // a group of zeros: its scale is 0
  float* x = up(xs);
  float* rs = gains ? up({0.75, 1.125, 0.5, 1.5, 0.625}) : nullptr;
  ExpertMat w{};
  w.n_experts = E;
  w.N = N;
  w.rs = rs;
  w.blk = up_blocks(dtype, random_blocks(bt, size_t(E) * N * (K / 256)), E * N);
  w.blk.q8 = true;
  MoeScratch sc{};
  sc.chunk_rows = R;
  sc.max_experts = E;
  sc.max_top_k = top_k;
  sc.pairs = dev<int>(ids.size());
  sc.tasks = dev<MoeTask>(ids.size());
  sc.n_tasks = dev<int>(1);
  sc.stage_elems = size_t(M) * K;
  sc.q8_a = dev<int8_t>(sc.stage_elems);
  sc.q8_d = dev<float>(sc.stage_elems / 32);
  sc.q8_s = dev<float>(sc.stage_elems / 16);
  float* out = dev<float>(size_t(M) * ld);
  CK(cudaMemset(out, 0xff, size_t(M) * ld * sizeof(float)));
  moe_gate_up(x, ldx, w, eidx, R, top_k, I, K, 6.f, 8.f, false, out, ld, &sc, TL);
  CK(cudaDeviceSynchronize());

  const auto gpu = fetch(out, size_t(M) * ld);
  const auto q8 = fetch(sc.q8_a, size_t(R) * K);
  const auto q8d = fetch(sc.q8_d, size_t(R) * units);
  const int stride = cpu_gate_up_stride(dtype), blocks = K / 256;
  const auto payload = fetch(w.blk.data, size_t(E) * N * blocks * stride);
  const auto scales = fetch(w.blk.scales, size_t(E) * N * blocks);
  const std::vector<float> gain = gains ? fetch(rs, E) : std::vector<float>(E, 1.f);

  for (CpuIsa isa : {CpuIsa::scalar, CpuIsa::avx2, CpuIsa::avx512}) {
    if (isa > cpu_gate_up_isa()) continue;
    std::vector<float> cpu(size_t(M) * ld, -1.f);
    for (int e = 0; e < E; ++e) {
      // An expert's pairs as one job (its rows' inputs and outputs by index), the way a round's are.
      std::vector<int> x_rows, out_rows;
      for (int p = 0; p < M; ++p)
        if (ids[size_t(p)] == e) x_rows.push_back(p / top_k), out_rows.push_back(p);
      if (x_rows.empty()) continue;
      CpuGateUpJob job;
      job.dtype = dtype;
      job.K = K;
      job.payload = payload.data() + size_t(e) * N * blocks * stride;
      job.scales = scales.data() + size_t(e) * N * blocks;
      job.gain = gain[size_t(e)];
      job.x = q8.data();
      job.dx = q8d.data();
      job.rows = int(x_rows.size());
      job.x_rows = x_rows.data();
      job.out_rows = out_rows.data();
      job.out = cpu.data();
      job.ld_out = size_t(ld);
      // Two column ranges, as two workers take them.
      cpu_gate_up(job, 0, N / 3, isa);
      cpu_gate_up(job, N / 3, N, isa);
    }
    size_t same = 0, total = 0;
    for (int p = 0; p < M; ++p)
      for (int n = 0; n < N; ++n, ++total)
        same += std::memcmp(&cpu[size_t(p) * ld + n], &gpu[size_t(p) * ld + n], sizeof(float)) == 0;
    const char* name = isa == CpuIsa::avx512 ? "AVX-512" : isa == CpuIsa::avx2 ? "AVX2" : "scalar";
    const std::string label = std::string("hybrid gate|up ") + bt.name + " K=" + std::to_string(K) +
                              " N=" + std::to_string(N) + " R=" + std::to_string(R) + (gains ? " gains " : " ") +
                              name + ": the GPU's bits";
    check(same == total, label + " (" + std::to_string(same) + " / " + std::to_string(total) + ")");
  }
  for (void* p : std::initializer_list<void*>{eidx, x, rs, sc.pairs, sc.tasks, sc.n_tasks, sc.q8_a, sc.q8_d, sc.q8_s,
                                              out, const_cast<uint8_t*>(w.blk.data),
                                              const_cast<uint16_t*>(w.blk.scales)})
    if (p) CK(cudaFree(p));
}

}  // namespace

void test_hybrid_gate_up() {
  for (int dtype : {FLYX_DT_GGML_IQ1_S, FLYX_DT_GGML_IQ2_XXS, FLYX_DT_GGML_IQ2_XS, FLYX_DT_GGML_IQ2_S,
                    FLYX_DT_GGML_IQ3_XXS}) {
    // K=256: 8 groups, 24 lanes idle; 2304: 72 groups (a last round of 8); 4352: 136 (two rounds and 8).
    hybrid_case(dtype, 256, 5, 1, true);
    hybrid_case(dtype, 512, 17, 2, false);
    hybrid_case(dtype, 2304, 35, 4, true);
    hybrid_case(dtype, 4352, 9, 16, true);
  }
}

}  // namespace flyx::optest
