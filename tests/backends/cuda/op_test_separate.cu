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

void separate_nvfp4_case(int R, int I, int K, int mode, bool vec) {
  constexpr int E = 8, top_k = 2, guard = 4096;
  if (mode == 2 && (!moe_w4a4_supported() || K % 128 != 0)) return;
  const int M = R * top_k;
  seed("separate_gate_up_nvfp4", R, I, K, mode, vec ? 1 : 0);
  std::vector<int> ids(static_cast<size_t>(M), 0);
  for (int r = 0; r < R; ++r) {
    const int a = int(rng() % E), b = (a + 1 + int(rng() % (E - 1))) % E;
    ids[size_t(r) * top_k] = a, ids[size_t(r) * top_k + 1] = b;
  }
  int* eidx = dev<int>(ids.size());
  CK(cudaMemcpy(eidx, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
  Vec x = randv(size_t(R) * K, 0.25);
  float* d_x = up(x);

  auto make_nvfp4 = [&](const Vec& raw, float rs_bias, ExpertMat* out, Vec* f64_out) {
    std::vector<uint8_t> q(size_t(E) * I * (K / 2)), s(size_t(E) * I * (K / 16));
    std::vector<float> rs(static_cast<size_t>(E));
    f64_out->resize(size_t(E) * I * K);
    for (int e = 0; e < E; ++e) {
      const float rscale = rs_bias + 0.31f * float(e);
      Vec ef(size_t(I) * K);
      for (size_t i = 0; i < size_t(I) * K; ++i) ef[i] = raw[size_t(e) * I * K + i];
      bf16* d_bf = up_bf16(ef);
      uint8_t* dq = dev<uint8_t>(size_t(I) * (K / 2));
      uint8_t* ds = dev<uint8_t>(size_t(I) * (K / 16));
      float* drs = dev<float>(size_t(I));
      quantize_nvfp4(d_bf, I, K, dq, ds, drs, 0);
      CK(cudaDeviceSynchronize());
      std::vector<uint8_t> hq(size_t(I) * (K / 2)), hs(size_t(I) * (K / 16));
      float hrs = 1.f;
      CK(cudaMemcpy(hq.data(), dq, hq.size(), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(hs.data(), ds, hs.size(), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(&hrs, drs, 4, cudaMemcpyDeviceToHost));
      rs[size_t(e)] = hrs * rscale;
      std::copy(hq.begin(), hq.end(), q.begin() + ptrdiff_t(e) * I * (K / 2));
      std::copy(hs.begin(), hs.end(), s.begin() + ptrdiff_t(e) * I * (K / 16));
      flyx_tensor_view qv{}, sv{}, s2v{};
      qv.dtype = FLYX_DT_U8, qv.ndim = 2, qv.shape[0] = I, qv.shape[1] = K, qv.data = hq.data();
      sv.dtype = FLYX_DT_U8, sv.ndim = 2, sv.shape[0] = I, sv.shape[1] = K / 16, sv.data = hs.data();
      s2v.dtype = FLYX_DT_F32, s2v.ndim = 1, s2v.shape[0] = 1, s2v.data = &rs[size_t(e)];
      Vec eq = ops::dequant_nvfp4(&qv, &sv, &s2v);
      std::copy(eq.begin(), eq.end(), f64_out->begin() + ptrdiff_t(e) * I * K);
      for (void* p : {(void*)d_bf, (void*)dq, (void*)ds, (void*)drs}) CK(cudaFree(p));
    }
    uint8_t* dq = dev<uint8_t>(q.size());
    uint8_t* ds = dev<uint8_t>(s.size());
    float* drs = dev<float>(rs.size());
    CK(cudaMemcpy(dq, q.data(), q.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ds, s.data(), s.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(drs, rs.data(), rs.size() * 4, cudaMemcpyHostToDevice));
    out->n_experts = E, out->N = I, out->q = dq, out->s = ds, out->rs = drs;
  };

  ExpertMat gate{}, upm{};
  Vec gate_f64, up_f64;
  make_nvfp4(randv(size_t(E) * I * K, 0.25), 0.45f, &gate, &gate_f64);
  make_nvfp4(randv(size_t(E) * I * K, 0.25), 0.73f, &upm, &up_f64);

  MoeScratch sc{};
  sc.chunk_rows = R;
  sc.group_rows = R;
  sc.max_experts = E;
  sc.max_top_k = top_k;
  sc.pairs = dev<int>(ids.size());
  sc.tasks = dev<MoeTask>(ids.size() + E);
  sc.n_tasks = dev<int>(1);
  sc.stage_elems = size_t(M) * K;
  sc.bf16_a = dev<bf16>(sc.stage_elems);
  if (mode == 2) {
    sc.a4_bytes = moe_a4_bytes(R, K);
    sc.a4 = dev<uint8_t>(sc.a4_bytes);
  }

  KernelOptions ko = opts(TL);
  ko.moe_nvfp4 = mode;
  ko.moe_vec = vec;
  Launch L = TL;
  L.opt = &ko;

  const size_t elems = size_t(M) * I;
  float* raw = dev<float>(size_t(M) * 2 * I);
  float* unfused = dev<float>(elems);
  float* fused = dev<float>(elems + guard);
  CK(cudaMemset(fused, 0x7f, (elems + guard) * sizeof(float)));

  moe_gate_up(d_x, K, gate, eidx, R, top_k, I, K, 0.f, 0.f, false, raw, 2 * I, &sc, L);
  moe_gate_up(d_x, K, upm, eidx, R, top_k, I, K, 0.f, 0.f, false, raw + I, 2 * I, &sc, L);
  swiglu(raw, 2 * I, I, unfused, I, M, L.st);
  moe_gate_up(d_x, K, gate, eidx, R, top_k, I, K, 0.f, 0.f, true, fused, I, &sc, L, false, nullptr, &upm);
  CK(cudaDeviceSynchronize());

  const Vec got_fused = down(fused, elems);
  const Vec got_unfused = down(unfused, elems);
  const std::string tag = "separate NVFP4 mode=" + std::to_string(mode) + (vec ? " vec" : "") +
                          " R=" + std::to_string(R) + " I=" + std::to_string(I) + " K=" + std::to_string(K);
  expect(tag + " fused == unfused", got_fused, got_unfused, 0);

  std::vector<float> tail(guard);
  CK(cudaMemcpy(tail.data(), fused + elems, guard * sizeof(float), cudaMemcpyDeviceToHost));
  uint32_t sentinel;
  std::memset(&sentinel, 0x7f, sizeof(sentinel));
  bool untouched = true;
  for (int i = 0; i < guard; ++i) untouched &= std::memcmp(&tail[size_t(i)], &sentinel, sizeof(float)) == 0;
  std::printf("  %-4s %s writes nothing past its rows\n", untouched ? "ok" : "FAIL", tag.c_str());
  if (!untouched) ++g_fail;

  // Reference float64 with the exact input rounding of the mode under test.
  Vec want(elems);
  for (int r = 0; r < R; ++r) {
    Vec xr(x.begin() + ptrdiff_t(r) * K, x.begin() + ptrdiff_t(r + 1) * K);
    if (mode == 2 && R > FLYX_MAX_ROWS && !vec)
      ops::round_nvfp4_terms(xr.data(), K, kMoeA4Terms);
    else if (!vec)
      round_bf16(xr);
    for (int k = 0; k < top_k; ++k) {
      const int e = ids[size_t(r) * top_k + k];
      const size_t slot = size_t(r) * top_k + k;
      Vec gv(static_cast<size_t>(I)), uv(static_cast<size_t>(I));
      ops::linear_expert_f64(xr.data(), K, gate_f64.data(), e, I, gv.data());
      ops::linear_expert_f64(xr.data(), K, up_f64.data(), e, I, uv.data());
      for (int i = 0; i < I; ++i) want[slot * I + i] = ops::silu(gv[size_t(i)]) * uv[size_t(i)];
    }
  }
  expect(tag + " fused vs float64", got_fused, want, 1.5e-4);

  // Bank-range split (simulating mapped hot/cold placement) must reproduce full residency bit for bit.
  if (R > 1 && (!vec || R <= FLYX_MAX_ROWS)) {
    auto slice_bank = [&](const ExpertMat& w, int first, int count) {
      ExpertMat b = w;
      b.n_experts = count;
      b.q = w.q + size_t(first) * size_t(w.N) * size_t(K / 2);
      b.s = w.s + size_t(first) * size_t(w.N) * size_t(K / 16);
      b.rs = w.rs + first;
      return b;
    };
    const int half = E / 2;
    const ExpertMat g0 = slice_bank(gate, 0, half), g1 = slice_bank(gate, half, E - half);
    const ExpertMat u0 = slice_bank(upm, 0, half), u1 = slice_bank(upm, half, E - half);
    float* banked = dev<float>(elems);
    CK(cudaMemset(banked, 0, elems * sizeof(float)));
    moe_bank_gate_up(d_x, K, g0, eidx, R, top_k, I, K, 0.f, 0.f, true, banked, I, &sc, L, false, nullptr,
                     BankRange{0, half}, &u0);
    moe_bank_gate_up(d_x, K, g1, eidx, R, top_k, I, K, 0.f, 0.f, true, banked, I, &sc, L, false, nullptr,
                     BankRange{half, E - half}, &u1);
    CK(cudaDeviceSynchronize());
    expect(tag + " bank-split == full", down(banked, elems), got_fused, 0);
    CK(cudaFree(banked));
  }

  for (void* p : std::initializer_list<void*>{eidx, d_x, sc.pairs, sc.tasks, sc.n_tasks, sc.bf16_a, sc.a4, raw, unfused,
                                              fused})
    if (p) CK(cudaFree(p));
  for (const ExpertMat* w : {&gate, &upm}) {
    CK(cudaFree(const_cast<uint8_t*>(w->q)));
    CK(cudaFree(const_cast<uint8_t*>(w->s)));
    CK(cudaFree(const_cast<float*>(w->rs)));
  }
}

}  // namespace

void test_moe_separate_gate_up() {
  for (const BlockType& bt : kBlockTypes)
    for (int R : {4, 37})
      for (int I : {64, 35}) separate_case(bt.dtype, R, I);
  for (int I : {64, 160}) separate_nvfp4_case(37, I, 256, 2, false);
  for (int R : {1, 4, 37}) separate_nvfp4_case(R, 64, 256, 1, false);
  separate_nvfp4_case(37, 96, 192, 1, false);
  for (int R : {1, 4}) separate_nvfp4_case(R, 64, 256, 1, true);
}

}  // namespace flyx::optest
