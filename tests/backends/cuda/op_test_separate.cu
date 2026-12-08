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
  moe_gate_up(x, K, stacked, eidx, R, top_k, I, K, MoeAct{}, false, want_d, N, &sc, TL);
  moe_gate_up(x, K, gate, eidx, R, top_k, I, K, MoeAct{}, false, got_d, N, &sc, TL);
  moe_gate_up(x, K, upm, eidx, R, top_k, I, K, MoeAct{}, false, got_d + I, N, &sc, TL);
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

  // Fused single-launch separate gate+up with SwiGLU for round rows (R <= 16): bit-identical to stacked gate|up.
  if (R <= 16) {
    float* want_act = dev<float>(size_t(M) * I);
    float* got_act = dev<float>(size_t(M) * I);
    moe_gate_up(x, K, stacked, eidx, R, top_k, I, K, MoeAct{}, true, want_act, I, &sc, TL);
    moe_gate_up(x, K, gate, eidx, R, top_k, I, K, MoeAct{}, true, got_act, I, &sc, TL, false, nullptr, nullptr, &upm);
    CK(cudaDeviceSynchronize());
    std::vector<float> wa(size_t(M) * I), ga(size_t(M) * I);
    CK(cudaMemcpy(wa.data(), want_act, wa.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ga.data(), got_act, ga.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const bool same_fused = std::memcmp(wa.data(), ga.data(), wa.size() * sizeof(float)) == 0;
    std::printf("  %-4s %s fused SwiGLU == stacked, bit for bit\n", same_fused ? "ok" : "FAIL", label.c_str());
    if (!same_fused) ++g_fail;
    if (I % 32 == 0) {
      // swiglu_moe_q8 produces exact same Q8 buffer as swiglu + moe_stage_q8.
      const size_t act_elems = size_t(M) * I;
      MoeScratch sc_ref = sc;
      sc_ref.stage_elems = act_elems;
      sc_ref.q8_a = dev<int8_t>(act_elems);
      sc_ref.q8_d = dev<float>(act_elems / 32);
      sc_ref.q8_s = dev<float>(act_elems / 16);
      MoeScratch sc_got = sc_ref;
      sc_got.q8_a = dev<int8_t>(act_elems);
      sc_got.q8_d = dev<float>(act_elems / 32);
      sc_got.q8_s = dev<float>(act_elems / 16);
      float* sw_out = dev<float>(act_elems);
      auto poison = [](const MoeScratch& s, int byte, size_t n) {
        CK(cudaMemset(s.q8_a, byte, n));
        CK(cudaMemset(s.q8_d, byte, (n / 32) * sizeof(float)));
        CK(cudaMemset(s.q8_s, byte, (n / 16) * sizeof(float)));
      };
      // mins = false: poison q8_s with distinct bytes and verify q8_a/q8_d match and q8_s is untouched.
      poison(sc_ref, 0x5a, act_elems);
      poison(sc_got, 0xa5, act_elems);
      swiglu(want_d, N, I, sw_out, I, M, 0);
      moe_stage_q8(sw_out, I, I, M, sc_ref, false, 0);
      swiglu_moe_q8(want_d, N, I, M, sc_got, false, 0);
      CK(cudaDeviceSynchronize());
      std::vector<int8_t> qa_r(act_elems), qa_g(act_elems);
      std::vector<float> qd_r(act_elems / 32), qd_g(act_elems / 32);
      std::vector<uint8_t> qs_r((act_elems / 16) * 4), qs_g((act_elems / 16) * 4);
      CK(cudaMemcpy(qa_r.data(), sc_ref.q8_a, act_elems, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(qa_g.data(), sc_got.q8_a, act_elems, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(qd_r.data(), sc_ref.q8_d, qd_r.size() * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(qd_g.data(), sc_got.q8_d, qd_g.size() * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(qs_r.data(), sc_ref.q8_s, qs_r.size(), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(qs_g.data(), sc_got.q8_s, qs_g.size(), cudaMemcpyDeviceToHost));
      const bool qs_untouched = std::all_of(qs_r.begin(), qs_r.end(), [](uint8_t b) { return b == 0x5a; }) &&
                                std::all_of(qs_g.begin(), qs_g.end(), [](uint8_t b) { return b == 0xa5; });
      const bool same_q8 = qa_r == qa_g &&
                           std::memcmp(qd_r.data(), qd_g.data(), qd_r.size() * 4) == 0 && qs_untouched;
      std::printf("  %-4s %s swiglu_moe_q8(mins=0) == swiglu + moe_stage_q8\n", same_q8 ? "ok" : "FAIL", label.c_str());
      if (!same_q8) ++g_fail;

      // mins = true: exact q8_a/q8_d/q8_s match when I % 128 == 0; throws when I % 128 != 0.
      if (I % 128 == 0) {
        poison(sc_ref, 0x5a, act_elems);
        poison(sc_got, 0xa5, act_elems);
        moe_stage_q8(sw_out, I, I, M, sc_ref, true, 0);
        swiglu_moe_q8(want_d, N, I, M, sc_got, true, 0);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(qa_r.data(), sc_ref.q8_a, act_elems, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qa_g.data(), sc_got.q8_a, act_elems, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qd_r.data(), sc_ref.q8_d, qd_r.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qd_g.data(), sc_got.q8_d, qd_g.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qs_r.data(), sc_ref.q8_s, qs_r.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qs_g.data(), sc_got.q8_s, qs_g.size(), cudaMemcpyDeviceToHost));
        const bool same_mins = qa_r == qa_g &&
                               std::memcmp(qd_r.data(), qd_g.data(), qd_r.size() * 4) == 0 && qs_r == qs_g;
        std::printf("  %-4s %s swiglu_moe_q8(mins=1) == swiglu + moe_stage_q8\n", same_mins ? "ok" : "FAIL",
                    label.c_str());
        if (!same_mins) ++g_fail;
      } else {
        bool threw = false;
        try {
          swiglu_moe_q8(want_d, N, I, M, sc_got, true, 0);
        } catch (const std::runtime_error&) {
          threw = true;
        }
        std::printf("  %-4s %s swiglu_moe_q8(mins=1) rejects I%%128!=0\n", threw ? "ok" : "FAIL", label.c_str());
        if (!threw) ++g_fail;
      }

      // moe_round_q8_down checks down_buf, q8_s/I%128 for mins, and single-chunk precondition.
      MoeScratch sc_dn = sc_got;
      sc_dn.down_buf = nullptr;
      bool dn_ok = !moe_round_q8_down(gate, R, top_k, I, &sc_dn, TL);
      sc_dn.down_buf = sw_out;
      if (moe_q8_mins(gate)) {
        dn_ok &= moe_round_q8_down(gate, R, top_k, I, &sc_dn, TL) == (I % 128 == 0);
        sc_dn.q8_s = nullptr;
        dn_ok &= !moe_round_q8_down(gate, R, top_k, I, &sc_dn, TL);
        sc_dn.q8_s = sc_got.q8_s;
      } else {
        dn_ok &= moe_round_q8_down(gate, R, top_k, I, &sc_dn, TL);
      }
      if (R > 1) {
        sc_dn.chunk_rows = R - 1;
        dn_ok &= !moe_round_q8_down(gate, R, top_k, I, &sc_dn, TL);
      }
      std::printf("  %-4s %s moe_round_q8_down preconditions\n", dn_ok ? "ok" : "FAIL", label.c_str());
      if (!dn_ok) ++g_fail;

      for (void* p : std::initializer_list<void*>{sc_ref.q8_a, sc_ref.q8_d, sc_ref.q8_s, sc_got.q8_a, sc_got.q8_d,
                                                  sc_got.q8_s, sw_out})
        CK(cudaFree(p));
    }
    CK(cudaFree(want_act));
    CK(cudaFree(got_act));
  }

  for (void* p : std::initializer_list<void*>{eidx, x, sc.pairs, sc.tasks, sc.n_tasks, sc.q8_a, sc.q8_d, sc.q8_s,
                                              want_d, got_d})
    CK(cudaFree(p));
  for (const ExpertMat* w : {&gate, &upm, &stacked}) {
    CK(cudaFree(const_cast<uint8_t*>(w->blk.data)));
    CK(cudaFree(const_cast<uint16_t*>(w->blk.scales)));
  }
}

void separate_nvfp4_exact_case(int R, int I) {
  constexpr int E = 8, top_k = 2, K = 256;
  const int M = R * top_k, N = 2 * I;
  seed("separate_nvfp4_exact", R, I);
  std::vector<int> ids(size_t(M), 0);
  for (int r = 0; r < R; ++r) {
    const int a = int(rng() % E), b = (a + 1 + int(rng() % (E - 1))) % E;
    ids[size_t(r) * top_k] = a, ids[size_t(r) * top_k + 1] = b;
  }
  int* eidx = dev<int>(ids.size());
  CK(cudaMemcpy(eidx, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
  float* x = up(randv(size_t(R) * K, 0.25));
  auto quant_planes = [&](const Vec& w, std::vector<uint8_t>* hq, std::vector<uint8_t>* hs) {
    const size_t rows = size_t(E) * I;
    bf16* d_bf = up_bf16(w);
    uint8_t* dq = dev<uint8_t>(rows * (K / 2));
    uint8_t* ds = dev<uint8_t>(rows * (K / 16));
    float* drs = dev<float>(rows);
    quantize_nvfp4(d_bf, int(rows), K, dq, ds, drs, 0);
    CK(cudaDeviceSynchronize());
    hq->resize(rows * (K / 2));
    hs->resize(rows * (K / 16));
    CK(cudaMemcpy(hq->data(), dq, hq->size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hs->data(), ds, hs->size(), cudaMemcpyDeviceToHost));
    CK(cudaFree(d_bf));
    CK(cudaFree(dq));
    CK(cudaFree(ds));
    CK(cudaFree(drs));
  };
  const Vec wg = randv(size_t(E) * I * K, 0.4), wu = randv(size_t(E) * I * K, 0.4);
  std::vector<uint8_t> hqg, hsg, hqu, hsu, hqs, hss;
  quant_planes(wg, &hqg, &hsg);
  quant_planes(wu, &hqu, &hsu);
  const size_t q_exp = size_t(I) * (K / 2), s_exp = size_t(I) * (K / 16);
  for (int e = 0; e < E; ++e) {
    hqs.insert(hqs.end(), hqg.begin() + ptrdiff_t(e * q_exp), hqg.begin() + ptrdiff_t((e + 1) * q_exp));
    hqs.insert(hqs.end(), hqu.begin() + ptrdiff_t(e * q_exp), hqu.begin() + ptrdiff_t((e + 1) * q_exp));
    hss.insert(hss.end(), hsg.begin() + ptrdiff_t(e * s_exp), hsg.begin() + ptrdiff_t((e + 1) * s_exp));
    hss.insert(hss.end(), hsu.begin() + ptrdiff_t(e * s_exp), hsu.begin() + ptrdiff_t((e + 1) * s_exp));
  }
  auto make_nvfp4 = [&](const std::vector<uint8_t>& hq, const std::vector<uint8_t>& hs, int n) {
    ExpertMat m{};
    m.n_experts = E;
    m.N = n;
    auto* dq = dev<uint8_t>(hq.size());
    auto* ds = dev<uint8_t>(hs.size());
    CK(cudaMemcpy(dq, hq.data(), hq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ds, hs.data(), hs.size(), cudaMemcpyHostToDevice));
    m.q = dq;
    m.s = ds;
    return m;
  };
  const ExpertMat gate = make_nvfp4(hqg, hsg, I), upm = make_nvfp4(hqu, hsu, I), stacked = make_nvfp4(hqs, hss, N);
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

  KernelOptions ko;
  ko.moe_nvfp4_rounds = kNvfp4RoundsQ8;
  ko.moe_situ = kSituExact;
  Launch L = TL;
  L.opt = &ko;

  const bool q8_ok = moe_round_q8(gate, R, top_k, K, &sc, L) && moe_round_q8(upm, R, top_k, K, &sc, L) &&
                     moe_situ_exact(L, R, gate);
  std::printf("  %-4s separate NVFP4 R=%d I=%d moe_round_q8(L) && moe_situ_exact\n", q8_ok ? "ok" : "FAIL", R, I);
  if (!q8_ok) ++g_fail;

  float* raw_d = dev<float>(size_t(M) * N);
  float* want_act = dev<float>(size_t(M) * I);
  float* got_act = dev<float>(size_t(M) * I);
  float* unfused_act = dev<float>(size_t(M) * I);
  for (const auto& [beta, lbeta, what] : {std::tuple{0.f, 0.f, "SwiGLU"}, std::tuple{1.5f, 2.0f, "SiTU"}}) {
    moe_gate_up(x, K, stacked, eidx, R, top_k, I, K, MoeAct{FLYX_MOE_SITU, beta, lbeta}, true, want_act, I, &sc, L);
    moe_gate_up(x, K, gate, eidx, R, top_k, I, K, MoeAct{FLYX_MOE_SITU, beta, lbeta}, true, got_act, I, &sc, L, false,
                nullptr, nullptr, &upm);
    moe_gate_up(x, K, gate, eidx, R, top_k, I, K, MoeAct{}, false, raw_d, N, &sc, L);
    moe_gate_up(x, K, upm, eidx, R, top_k, I, K, MoeAct{}, false, raw_d + I, N, &sc, L);
    situ_rows(raw_d, N, I, beta, lbeta, unfused_act, I, M, L.st, true);
    CK(cudaDeviceSynchronize());
    std::vector<float> wa(size_t(M) * I), ga(size_t(M) * I), ua(size_t(M) * I);
    CK(cudaMemcpy(wa.data(), want_act, wa.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ga.data(), got_act, ga.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ua.data(), unfused_act, ua.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const bool same = std::memcmp(wa.data(), ga.data(), wa.size() * sizeof(float)) == 0 &&
                      std::memcmp(wa.data(), ua.data(), wa.size() * sizeof(float)) == 0;
    std::printf("  %-4s separate NVFP4 R=%d I=%d exact %s fused == unfused == stacked\n", same ? "ok" : "FAIL", R, I,
                what);
    if (!same) ++g_fail;
  }

  for (void* p : std::initializer_list<void*>{eidx, x, sc.pairs, sc.tasks, sc.n_tasks, sc.q8_a, sc.q8_d, sc.q8_s, raw_d,
                                              want_act, got_act, unfused_act})
    CK(cudaFree(p));
  for (const ExpertMat* w : {&gate, &upm, &stacked}) {
    CK(cudaFree(const_cast<uint8_t*>(w->q)));
    CK(cudaFree(const_cast<uint8_t*>(w->s)));
  }
}

}  // namespace

void test_moe_separate_gate_up() {
  // Every block type at three row counts and three widths.  (Long cases: the six pairs of them that are not 1 row
  // at 64, 4 at 128 or 37 at 35: each row count and each width stays, once a type.)
  constexpr int kRows[3] = {1, 4, 37}, kWidths[3] = {64, 128, 35};
  for (const BlockType& bt : kBlockTypes)
    for (int r = 0; r < 3; ++r)
      for (int i = 0; i < 3; ++i)
        if (g_long_cases || r == i) separate_case(bt.dtype, kRows[r], kWidths[i]);
  for (int R : {1, 4})
    for (int I : {64, 35}) separate_nvfp4_exact_case(R, I);
}

}  // namespace flyx::optest
