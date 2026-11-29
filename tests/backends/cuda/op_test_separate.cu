// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Gate and up projections stored apart (Qwen4Exp's experts) against the same blocks stacked as gate|up: each unfused
// projection writes its I columns of the [rows, top_k, 2I] rows the stacked GEMM writes, with its bits, on every block
// type the tests list, in a round of 4 rows (the dp4a kernels) and in prompt passes of 37 rows (the 64-row kernel on
// its types, the 16-row one on the others), and writes nothing past the rows: a guard after them stays as it was.
#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {
namespace {

void separate_case(int dtype, int R, int I) {
  constexpr int E = 8, top_k = 2, K = 256;
  const BlockType& bt = block_type(dtype);
  const BlockLayout l = blocks_layout(dtype);
  const int M = R * top_k, N = 2 * I, row_blocks = K / l.values, guard = 4096;
  seed("separate_gate_up", dtype, R, I);
  std::vector<int> ids(static_cast<size_t>(M), 0);
  for (int r = 0; r < R; ++r) {
    const int a = int(rng() % E), b = (a + 1 + int(rng() % (E - 1))) % E;
    ids[size_t(r) * top_k] = a, ids[size_t(r) * top_k + 1] = b;
  }
  int* eidx = dev<int>(ids.size());
  CK(cudaMemcpy(eidx, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
  float* x = up(randv(size_t(R) * K, 0.25));
  // The gate and up rows of each expert, then the same rows stacked expert by expert.
  const size_t row_bytes = size_t(row_blocks) * l.bytes;
  const auto gate_file = random_blocks(bt, size_t(E) * I * row_blocks);
  const auto up_file = random_blocks(bt, size_t(E) * I * row_blocks);
  std::vector<uint8_t> stacked_file;
  for (int e = 0; e < E; ++e) {
    const size_t at = size_t(e) * I * row_bytes;
    stacked_file.insert(stacked_file.end(), gate_file.begin() + at, gate_file.begin() + at + I * row_bytes);
    stacked_file.insert(stacked_file.end(), up_file.begin() + at, up_file.begin() + at + I * row_bytes);
  }
  auto mat = [&](const std::vector<uint8_t>& file, int n) {
    ExpertMat w{};
    w.n_experts = E;
    w.N = n;
    w.blk = up_blocks(dtype, file, E * n);
    w.blk.q8 = true;
    return w;
  };
  const ExpertMat gate = mat(gate_file, I), upm = mat(up_file, I), stacked = mat(stacked_file, N);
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
  const size_t elems = size_t(M) * N;
  float* want_d = dev<float>(elems);
  float* got_d = dev<float>(elems + guard);
  CK(cudaMemset(got_d, 0x7f, (elems + guard) * sizeof(float)));
  moe_gate_up(x, K, stacked, eidx, R, top_k, I, K, 0.f, 0.f, false, want_d, N, &sc, TL);
  moe_gate_up(x, K, gate, eidx, R, top_k, I, K, 0.f, 0.f, false, got_d, N, &sc, TL);
  moe_gate_up(x, K, upm, eidx, R, top_k, I, K, 0.f, 0.f, false, got_d + I, N, &sc, TL);
  CK(cudaDeviceSynchronize());
  std::vector<float> want(elems), got(elems + guard);
  CK(cudaMemcpy(want.data(), want_d, elems * sizeof(float), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(got.data(), got_d, (elems + guard) * sizeof(float), cudaMemcpyDeviceToHost));
  const bool same = std::memcmp(want.data(), got.data(), elems * sizeof(float)) == 0;
  uint32_t sentinel;
  std::memset(&sentinel, 0x7f, sizeof(sentinel));
  bool untouched = true;
  for (int i = 0; i < guard; ++i) untouched &= std::memcmp(&got[elems + size_t(i)], &sentinel, sizeof(float)) == 0;
  const std::string label = std::string("separate gate and up ") + bt.name + " R=" + std::to_string(R) +
                            " I=" + std::to_string(I);
  std::printf("  %-4s %s == stacked gate|up, bit for bit\n", same ? "ok" : "FAIL", label.c_str());
  std::printf("  %-4s %s writes nothing past its rows\n", untouched ? "ok" : "FAIL", label.c_str());
  if (!same) ++g_fail;
  if (!untouched) ++g_fail;
  for (void* p : std::initializer_list<void*>{eidx, x, sc.pairs, sc.tasks, sc.n_tasks, sc.q8_a, sc.q8_d, sc.q8_s,
                                              want_d, got_d})
    CK(cudaFree(p));
  for (const ExpertMat* w : {&gate, &upm, &stacked}) {
    CK(cudaFree(const_cast<uint8_t*>(w->blk.data)));
    CK(cudaFree(const_cast<uint16_t*>(w->blk.scales)));
  }
}

}  // namespace

void test_moe_separate_gate_up() {
  for (const BlockType& bt : kBlockTypes)
    for (int R : {4, 37})
      for (int I : {64, 35}) separate_case(bt.dtype, R, I);
}

}  // namespace flyx::optest
