// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Gate and up projections stored apart (Qwen4Exp's experts) against the same blocks stacked as gate|up: each unfused
// projection writes its I columns of the [rows, top_k, 2I] rows the stacked GEMM writes, with its bits, on every block
// type the tests list, in a round of 4 rows (the dp4a kernels) and in prompt passes of 37 rows (the 64-row kernel on
// its types, the 16-row one on the others), and writes nothing past the rows: a guard after them stays as it was.
#include "tests/backends/cuda/op_test.cuh"

#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/regions/paged_gather.h"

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

  // Fused single-launch separate gate+up with SwiGLU for round rows (R <= 16) or 64-row MMQ passes: bit-identical to
  // stacked gate|up.
  if (R <= 16 || moe_separate_mmq_takes(gate, upm, R, top_k, K, &sc, TL)) {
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
    if (R <= 16 && I % 32 == 0) {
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
    if (I % 32 == 0) {
      // Gate 2 + Gate 4: moe_bank_gate_up_q8out matches moe_gate_up + moe_stage_q8 bit-for-bit (stacked & separate,
      // with and without minima) and row r at R > 1 matches R = 1 bit-for-bit.
      const int iu = I / 32;
      float* q8_buf = dev<float>(size_t(M) * I);
      MoeScratch ref_sc = sc;
      ref_sc.stage_elems = size_t(M) * I;
      ref_sc.q8_a = dev<int8_t>(size_t(M) * I);
      ref_sc.q8_d = dev<float>(size_t(M) * iu);
      ref_sc.q8_s = dev<float>(size_t(M) * iu * 2);
      for (const bool mins : {false, true}) {
        moe_stage_q8(want_act, I, I, M, ref_sc, mins, L.st);
        std::vector<int8_t> ra(size_t(M) * I), ga_s(size_t(M) * I), ga_p(size_t(M) * I);
        std::vector<float> rd(size_t(M) * iu), gd_s(size_t(M) * iu), gd_p(size_t(M) * iu);
        std::vector<float> rs(mins ? size_t(M) * iu * 2 : 0), gs_s(rs.size()), gs_p(rs.size());
        CK(cudaMemcpy(ra.data(), ref_sc.q8_a, ra.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rd.data(), ref_sc.q8_d, rd.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (mins) CK(cudaMemcpy(rs.data(), ref_sc.q8_s, rs.size() * sizeof(float), cudaMemcpyDeviceToHost));

        const MoeQ8Out qo = moe_q8_out_in(q8_buf, M, I, mins);
        const MoeAct act{FLYX_MOE_SITU, beta, lbeta};
        moe_bank_gate_up_q8out(x, K, stacked, eidx, R, top_k, I, K, act, qo, &sc, L, false);
        CK(cudaMemcpy(ga_s.data(), qo.q8_a, ga_s.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(gd_s.data(), qo.q8_d, gd_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (mins) CK(cudaMemcpy(gs_s.data(), qo.q8_s, gs_s.size() * sizeof(float), cudaMemcpyDeviceToHost));

        CK(cudaMemset(q8_buf, 0, size_t(M) * I * sizeof(float)));
        moe_bank_gate_up_q8out(x, K, gate, eidx, R, top_k, I, K, act, qo, &sc, L, false, BankRange{}, &upm);
        CK(cudaMemcpy(ga_p.data(), qo.q8_a, ga_p.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(gd_p.data(), qo.q8_d, gd_p.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (mins) CK(cudaMemcpy(gs_p.data(), qo.q8_s, gs_p.size() * sizeof(float), cudaMemcpyDeviceToHost));

        bool ok8 = ra == ga_s && ra == ga_p &&
                   std::memcmp(rd.data(), gd_s.data(), rd.size() * sizeof(float)) == 0 &&
                   std::memcmp(rd.data(), gd_p.data(), rd.size() * sizeof(float)) == 0 &&
                   (!mins || (std::memcmp(rs.data(), gs_s.data(), rs.size() * sizeof(float)) == 0 &&
                              std::memcmp(rs.data(), gs_p.data(), rs.size() * sizeof(float)) == 0));
        if (R > 1) {
          float* r1_buf = dev<float>(size_t(top_k) * I);
          const MoeQ8Out qo1 = moe_q8_out_in(r1_buf, top_k, I, mins);
          std::vector<int8_t> a1(size_t(top_k) * I);
          std::vector<float> d1(size_t(top_k) * iu), s1(mins ? size_t(top_k) * iu * 2 : 0);
          for (int r = 0; r < R; ++r) {
            moe_bank_gate_up_q8out(x + size_t(r) * K, K, gate, eidx + size_t(r) * top_k, 1, top_k, I, K, act, qo1, &sc,
                                   L, false, BankRange{}, &upm);
            CK(cudaMemcpy(a1.data(), qo1.q8_a, a1.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(d1.data(), qo1.q8_d, d1.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (mins) CK(cudaMemcpy(s1.data(), qo1.q8_s, s1.size() * sizeof(float), cudaMemcpyDeviceToHost));
            ok8 &= std::memcmp(a1.data(), ga_p.data() + size_t(r) * top_k * I, a1.size()) == 0;
            ok8 &= std::memcmp(d1.data(), gd_p.data() + size_t(r) * top_k * iu, d1.size() * sizeof(float)) == 0;
            if (mins)
              ok8 &= std::memcmp(s1.data(), gs_p.data() + size_t(r) * top_k * iu * 2, s1.size() * sizeof(float)) == 0;
          }
          CK(cudaFree(r1_buf));
        }
        std::printf("  %-4s moe_bank_gate_up_q8out NVFP4 R=%d I=%d %s mins=%d: bit-exact & row-independent\n",
                    ok8 ? "ok" : "FAIL", R, I, what, int(mins));
        if (!ok8) ++g_fail;
      }
      for (void* p : std::initializer_list<void*>{q8_buf, ref_sc.q8_a, ref_sc.q8_d, ref_sc.q8_s}) CK(cudaFree(p));
    }
  }

  for (void* p : std::initializer_list<void*>{eidx, x, sc.pairs, sc.tasks, sc.n_tasks, sc.q8_a, sc.q8_d, sc.q8_s, raw_d,
                                              want_act, got_act, unfused_act})
    CK(cudaFree(p));
  for (const ExpertMat* w : {&gate, &upm, &stacked}) {
    CK(cudaFree(const_cast<uint8_t*>(w->q)));
    CK(cudaFree(const_cast<uint8_t*>(w->s)));
  }
}

// A round's cold experts copied on a side stream, then the down GEMM over the copies, a dependent launch right after
// the wait for them, launched and from a captured graph as in a gathered round: every round gives the bits of the same
// GEMM over the experts in place.  Each round first overwrites the copies' buffer, so the GEMM must read the copies
// only after its wait for them: a read ahead of it gives stale bytes in a few rounds of many (expert_cache_cuda's
// rounds with the cache off show it more often than this case).
void copied_bank_after_its_copies_case(int dtype) {
  constexpr int E = 16, K = 256, N = 1024, top_k = 8, kRepeats = 100;
  const BlockLayout bl = blocks_layout(dtype);
  seed("copied_bank_after_its_copies", dtype);
  ExpertMat whole{};
  whole.n_experts = E;
  whole.N = N;
  whole.blk = up_blocks(dtype, random_blocks(block_type(dtype), size_t(E) * N * (K / bl.values)), E * N);
  whole.blk.q8 = true;
  const size_t data = size_t(N) * (K / bl.values) * bl.stride;
  const size_t scales = size_t(N) * (K / bl.values) * bl.scales * sizeof(uint16_t);
  // One group of all the experts, in mapped host memory.
  const size_t scales_at = checkpoint_align(E * data);
  uint8_t* host = nullptr;
  CK(cudaHostAlloc(&host, scales_at + E * scales, cudaHostAllocMapped));
  CK(cudaMemcpy(host, whole.blk.data, E * data, cudaMemcpyDeviceToHost));
  if (scales) CK(cudaMemcpy(host + scales_at, whole.blk.scales, E * scales, cudaMemcpyDeviceToHost));
  void* mapped = nullptr;
  CK(cudaHostGetDevicePointer(&mapped, host, 0));
  const uint8_t** base = dev<const uint8_t*>(1);
  CK(cudaMemcpy(base, &mapped, sizeof(mapped), cudaMemcpyHostToDevice));

  std::vector<int> ids(static_cast<size_t>(top_k)), copied_ids(ids), slots(ids);
  for (int p = 0; p < top_k; ++p) ids[size_t(p)] = (3 * p + 1) % E, copied_ids[size_t(p)] = E + p, slots[size_t(p)] = p;
  auto on_device = [](const std::vector<int>& v) {
    int* d = dev<int>(v.size());
    CK(cudaMemcpy(d, v.data(), v.size() * sizeof(int), cudaMemcpyHostToDevice));
    return d;
  };
  int *d_ids = on_device(ids), *d_copied = on_device(copied_ids), *d_slots = on_device(slots);
  const size_t copy_scales_at = checkpoint_align(top_k * data), copy_bytes = copy_scales_at + top_k * scales;
  uint8_t* copies = dev<uint8_t>(copy_bytes);
  ExpertMat bank = whole;
  bank.n_experts = top_k;
  bank.blk.rows = top_k * N;
  bank.blk.data = copies;
  if (scales) bank.blk.scales = reinterpret_cast<const uint16_t*>(copies + copy_scales_at);
  GroupedGatherPlanes planes;
  planes.group_experts = E;
  auto plane = [&](size_t from, size_t to, size_t stride) {
    const int blocks = int(std::min<size_t>(128, (stride + 2047) / 2048));
    planes.plane[planes.count++] = {base, from, copies + to, stride, blocks};
    planes.blocks += blocks;
  };
  plane(0, 0, data);
  if (scales) plane(scales_at, copy_scales_at, scales);

  MoeScratch sc{};
  sc.chunk_rows = 1;
  sc.max_experts = E;
  sc.max_top_k = top_k;
  sc.pairs = dev<int>(top_k);
  sc.tasks = dev<MoeTask>(64);
  sc.n_tasks = dev<int>(1);
  sc.stage_elems = size_t(top_k) * K;
  sc.q8_a = dev<int8_t>(sc.stage_elems);
  sc.q8_d = dev<float>(sc.stage_elems / 32);
  sc.q8_s = dev<float>(sc.stage_elems / 16);
  sc.down_buf = dev<float>(size_t(top_k) * N);
  float *act = up(randv(size_t(top_k) * K, 0.25)), *w = up(randv(size_t(top_k), 0.5)), *out = dev<float>(N);
  moe_stage_q8(act, K, K, top_k, sc, false, 0);
  CK(cudaDeviceSynchronize());

  KernelOptions dependent = opts(TL);
  dependent.pdl = true;
  Launch L = TL;
  L.round_rows = true;
  L.opt = &dependent;
  CK(cudaStreamCreateWithFlags(&L.st, cudaStreamNonBlocking));
  cudaStream_t side = nullptr;
  cudaEvent_t fork = nullptr, join = nullptr;
  CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
  CK(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
  CK(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));
  auto gemm = [&](const ExpertMat& mat, const int* eidx, BankRange range) {
    moe_bank_down(act, K, mat, eidx, w, 1, top_k, N, K, out, N, false, &sc, L, nullptr, 0, {range, true}, nullptr,
                  /*q8_ready=*/true);
  };
  gemm(whole, d_ids, BankRange{});
  CK(cudaStreamSynchronize(L.st));
  const Vec want = down(sc.down_buf, size_t(top_k) * N);
  auto round = [&] {
    CK(cudaMemsetAsync(copies, 0x5a, copy_bytes, L.st));
    CK(cudaEventRecord(fork, L.st));
    CK(cudaStreamWaitEvent(side, fork, 0));
    gather_copy_grouped(planes, d_ids, d_slots, top_k, side);
    CK(cudaEventRecord(join, side));
    gemm(whole, d_copied, BankRange{0, E});  // (the resident experts' GEMM beside the copies: no pair is its)
    CK(cudaStreamWaitEvent(L.st, join, 0));
    gemm(bank, d_copied, BankRange{E, top_k});
  };
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  CK(cudaStreamBeginCapture(L.st, cudaStreamCaptureModeThreadLocal));
  round();
  CK(cudaStreamEndCapture(L.st, &graph));
  CK(cudaGraphInstantiate(&exec, graph, 0));
  CK(cudaGraphDestroy(graph));
  int eager = 0, replayed = 0;
  for (int rep = 0; rep < kRepeats; ++rep)
    for (const bool captured : {false, true}) {
      CK(cudaMemsetAsync(sc.down_buf, 0x7f, size_t(top_k) * N * sizeof(float), L.st));
      if (captured) CK(cudaGraphLaunch(exec, L.st));
      else round();
      CK(cudaStreamSynchronize(L.st));
      (captured ? replayed : eager) += down(sc.down_buf, size_t(top_k) * N) != want;
    }
  std::printf("  %-4s %s: a GEMM right after its experts' copies, %d rounds: %d launched, %d replayed ones differ\n",
              eager || replayed ? "FAIL" : "ok", block_type(dtype).name, kRepeats, eager, replayed);
  g_fail += eager || replayed;
  CK(cudaGraphExecDestroy(exec));
  CK(cudaEventDestroy(join));
  CK(cudaEventDestroy(fork));
  CK(cudaStreamDestroy(side));
  CK(cudaStreamDestroy(L.st));
  CK(cudaFreeHost(host));
  for (void* p : std::initializer_list<void*>{const_cast<uint8_t*>(whole.blk.data), const_cast<uint16_t*>(whole.blk.scales),
                                              base, d_ids, d_copied, d_slots, copies, sc.pairs, sc.tasks, sc.n_tasks,
                                              sc.q8_a, sc.q8_d, sc.q8_s, sc.down_buf, act, w, out})
    if (p) CK(cudaFree(p));
}

// A paged layer of separately stored experts (paged_gather.h): groups of 3 experts (the last one of 2), each
// group's object holding its experts' gate, up and down planes; group 0 in VRAM, groups 1 and 2 in mapped pinned host
// memory, read in place through the group table by the direct round and copied into the gather scratch by the
// gathered one.  Every round's gate|up rows and output: the gathered round's == the direct round's == the stacked
// matrices' plain round (no tables, no banks), bit for bit, over all-resident, mixed, all-cold and repeated-cold
// routings of 1 and 4 rows, in one sequence of rounds on the same scratch (no copy of one round serves the next).  The
// three projections may be of different block types - gate and up of different minima classes, so the shared gate/up
// staging record must restage between their banks - and may carry per-expert gains.  Then an accumulating round from
// a finite non-zero out (moving at least one output past both that preset and the overwrite round's), a round after
// the group bases and residency flipped to group 0's host plane with the old group 0 VRAM poisoned (gather_slot
// shows the copies), that same flip crossed by one captured gather replayed without recapture, and the shapes it
// refuses (direct round kept): more pairs than experts, NVFP4 experts, a scratch without tasks, copies past the
// scratch, and a staging capacity that holds a single projection's rows but not the down round's pairs.
void separate_paged_gather_case(int gate_dtype, int up_dtype, int down_dtype, bool gains = false) {
  constexpr int E = 8, top_k = 2, H = 256, I = 256, ge = 3, groups = (E + ge - 1) / ge;
  const BlockType& gate_bt = block_type(gate_dtype);
  const BlockType& up_bt = block_type(up_dtype);
  const BlockType& down_bt = block_type(down_dtype);
  seed("separate_paged_gather", gate_dtype, up_dtype, down_dtype, gains ? 1 : 0);
  auto whole = [&](int N, int K, int dtype) {
    const BlockType& bt = block_type(dtype);
    const BlockLayout bl = blocks_layout(dtype);
    ExpertMat w{};
    w.n_experts = E;
    w.N = N;
    w.blk = up_blocks(dtype, random_blocks(bt, size_t(E) * N * (K / bl.values)), E * N);
    w.blk.q8 = true;
    if (gains) w.rs = up(randv(size_t(E), 0.5));
    return w;
  };
  const ExpertMat gate = whole(I, H, gate_dtype), upm = whole(I, H, up_dtype), down = whole(H, I, down_dtype);
  auto planes_of = [&](int N, int K, int dtype) {
    const BlockLayout bl = blocks_layout(dtype);
    PagedProjectionPlanes p;
    p.data_stride = size_t(N) * (K / bl.values) * bl.stride;
    p.scales_stride = size_t(N) * (K / bl.values) * bl.scales * sizeof(uint16_t);
    return p;
  };
  PagedProjectionPlanes gp = planes_of(I, H, gate_dtype), upp = planes_of(I, H, up_dtype),
                        dp = planes_of(H, I, down_dtype);
  size_t at = 0;
  for (PagedProjectionPlanes* p : {&gp, &upp, &dp}) {
    p->data_off = at;
    at = checkpoint_align(at + ge * p->data_stride);
    p->scales_off = at;
    at = checkpoint_align(at + ge * p->scales_stride);
    if (gains) {
      p->rs_off = at;
      at = checkpoint_align(at + ge * sizeof(float));
    }
  }
  const size_t group_bytes = at;
  // Each group's object on the host (mapped), its experts' planes copied out of the whole matrices; group 0 also in VRAM.
  // hosts[] holds the device pointers the tables and kernels read; host_allocs[] the cudaHostAllocMapped host pointers
  // cudaFreeHost takes - the two differ on mapped allocations and must never be exchanged.
  std::vector<uint8_t*> hosts(groups, nullptr), host_allocs(groups, nullptr);
  uint8_t* vram0 = dev<uint8_t>(group_bytes);
  for (int g = 0; g < groups; ++g) {
    uint8_t* h = nullptr;
    CK(cudaHostAlloc(&h, group_bytes, cudaHostAllocMapped));
    host_allocs[size_t(g)] = h;
    std::memset(h, 0xcd, group_bytes);
    for (int e = g * ge; e < std::min(E, (g + 1) * ge); ++e) {
      const int le = e - g * ge;
      for (const auto& [w, p] : {std::pair{&gate, &gp}, std::pair{&upm, &upp}, std::pair{&down, &dp}}) {
        CK(cudaMemcpy(h + p->data_off + le * p->data_stride, w->blk.data + e * p->data_stride, p->data_stride,
                      cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h + p->scales_off + le * p->scales_stride,
                      reinterpret_cast<const uint8_t*>(w->blk.scales) + e * p->scales_stride, p->scales_stride,
                      cudaMemcpyDeviceToHost));
        if (gains)
          CK(cudaMemcpy(h + p->rs_off + le * sizeof(float), w->rs + e, sizeof(float), cudaMemcpyDeviceToHost));
      }
    }
    void* hd = nullptr;
    CK(cudaHostGetDevicePointer(&hd, h, 0));
    hosts[size_t(g)] = static_cast<uint8_t*>(hd);
    if (g == 0) CK(cudaMemcpy(vram0, h, group_bytes, cudaMemcpyHostToDevice));
  }
  std::vector<const uint8_t*> bases_h(groups), hosts_h(groups);
  for (int g = 0; g < groups; ++g) {
    bases_h[size_t(g)] = g == 0 ? vram0 : hosts[size_t(g)];
    hosts_h[size_t(g)] = hosts[size_t(g)];
  }
  std::vector<uint8_t> resident_h(E, 0);
  for (int e = 0; e < ge; ++e) resident_h[size_t(e)] = 1;
  auto* bases_d = dev<const uint8_t*>(groups);
  auto* hosts_d = dev<const uint8_t*>(groups);
  auto* resident_d = dev<uint8_t>(E);
  CK(cudaMemcpy(bases_d, bases_h.data(), groups * sizeof(void*), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(hosts_d, hosts_h.data(), groups * sizeof(void*), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(resident_d, resident_h.data(), E, cudaMemcpyHostToDevice));

  PagedGatherLayer l;
  l.gate = gate;
  l.up = upm;
  l.down = down;
  l.gate_planes = gp;
  l.up_planes = upp;
  l.down_planes = dp;
  l.group_bases = bases_d;
  l.group_hosts = hosts_d;
  l.resident = resident_d;
  l.group_experts = ge;
  l.hidden = H;
  l.inter = I;
  l.n_experts = E;
  l.top_k = top_k;
  l.has_rs = gains;

  constexpr int Rmax = 4, Mmax = Rmax * top_k;
  MoeScratch sc{};
  sc.chunk_rows = Rmax;
  sc.max_experts = E;
  sc.max_top_k = top_k;
  sc.pairs = dev<int>(Mmax);
  sc.tasks = dev<MoeTask>(256);
  sc.n_tasks = dev<int>(1);
  sc.stage_elems = size_t(Mmax) * std::max(H, I);
  sc.q8_a = dev<int8_t>(sc.stage_elems);
  sc.q8_d = dev<float>(sc.stage_elems / 32);
  sc.q8_s = dev<float>(sc.stage_elems / 16);
  sc.down_buf = dev<float>(size_t(Mmax) * std::max(2 * I, H));
  float* x = up(randv(size_t(Rmax) * H, 0.25));
  float* w = up(randv(size_t(Mmax), 0.5));
  int* ids = dev<int>(Mmax);
  float* gu = dev<float>(size_t(Mmax) * 2 * I);
  float* act = dev<float>(size_t(Mmax) * I);
  float* out = dev<float>(size_t(Rmax) * H);
  const size_t scratch_bytes = paged_layer_gather_bytes(l, Mmax, /*fuse=*/true);
  // A round's launches (Launch::round_rows), as moe_layer's: the 1..16-row kernels and sums.
  Launch RL = TL;
  RL.round_rows = true;
  PagedGatherRound r;
  r.x = x;
  r.ids = ids;
  r.weights = w;
  r.gu = gu;
  r.act = act;
  r.out = out;
  r.sc = &sc;
  r.L = RL;
  r.gather_ids = dev<int>(Mmax);
  r.gather_slot = dev<int>(Mmax);
  r.gathered = dev<uint8_t>(scratch_bytes);
  r.gathered_bytes = scratch_bytes;
  CK(cudaStreamCreateWithFlags(&r.side.st, cudaStreamNonBlocking));
  CK(cudaEventCreateWithFlags(&r.side.fork, cudaEventDisableTiming));
  CK(cudaEventCreateWithFlags(&r.side.join, cudaEventDisableTiming));
  CK(cudaEventCreateWithFlags(&r.copied, cudaEventDisableTiming));

  auto snapshot = [&](int R) {
    CK(cudaDeviceSynchronize());
    std::vector<float> v(size_t(R) * top_k * 2 * I + size_t(R) * H);
    CK(cudaMemcpy(v.data(), gu, size_t(R) * top_k * 2 * I * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(v.data() + size_t(R) * top_k * 2 * I, out, size_t(R) * H * sizeof(float), cudaMemcpyDeviceToHost));
    return v;
  };
  auto poison = [&] {
    CK(cudaMemset(gu, 0x7f, size_t(Mmax) * 2 * I * sizeof(float)));
    CK(cudaMemset(out, 0x7f, size_t(Rmax) * H * sizeof(float)));
  };
  // One sequence of rounds on the same scratch: experts 0..2 resident, 3..5 and 6..7 (the partial group) cold.
  const std::vector<std::pair<const char*, std::vector<int>>> rounds = {
      {"R=1 all resident", {0, 2}},          {"R=1 mixed", {1, 7}},
      {"R=1 all cold", {4, 6}},              {"R=4 mixed, cold repeated", {0, 4, 4, 7, 1, 3, 7, 2}},
      {"R=1 cold after R=4", {5, 3}},        {"R=4 all cold", {3, 4, 5, 6, 7, 3, 6, 4}},
      {"R=4 all resident", {0, 1, 2, 0, 1, 2, 2, 1}}};
  const std::string label = std::string("paged separate gather ") + gate_bt.name + "/" + up_bt.name + "/" +
                            down_bt.name + (gains ? " gains" : "");
  for (const auto& [what, route] : rounds) {
    const int R = int(route.size()) / top_k;
    r.rows = R;
    CK(cudaMemcpy(ids, route.data(), route.size() * sizeof(int), cudaMemcpyHostToDevice));
    const char* why = paged_gather_refusal(l, R, &sc, r.L);
    std::printf("  %-4s %s %s admitted%s%s\n", why ? "FAIL" : "ok", label.c_str(), what, why ? ": " : "",
                why ? why : "");
    if (why) {
      ++g_fail;
      continue;
    }
    // The stacked matrices' plain round: no group table, no bank, the down pairs weighed by moe_bank_down.
    poison();
    moe_bank_gate_up(x, H, gate, ids, R, top_k, I, H, MoeAct{}, false, gu, 2 * I, &sc, RL, false, nullptr,
                     BankRange{});
    moe_bank_gate_up(x, H, upm, ids, R, top_k, I, H, MoeAct{}, false, gu + I, 2 * I, &sc, RL, false, nullptr,
                     BankRange{});
    moe_act_rows(gu, 2 * I, I, MoeAct{}, ids, act, I, R * top_k, RL.st, false);
    moe_bank_down(act, I, down, ids, w, R, top_k, H, I, out, H, false, &sc, RL, nullptr, 0, {BankRange{}, false});
    const auto plain = snapshot(R);
    poison();
    run_paged_direct(l, r);
    const auto direct = snapshot(R);
    poison();
    run_paged_direct(l, r, /*fuse=*/true);
    const auto direct_fused = snapshot(R);
    poison();
    CK(cudaMemset(r.gathered, 0xee, scratch_bytes));  // nothing of an earlier round's copies may be read
    run_paged_gather(l, r);
    const auto gathered = snapshot(R);
    poison();
    CK(cudaMemset(r.gathered, 0xee, scratch_bytes));
    run_paged_gather(l, r, paged_gather_detail::NoopDownWait{}, /*fuse=*/true);
    const auto gathered_fused = snapshot(R);
    const size_t out_at = size_t(R) * top_k * 2 * I;
    const bool same_direct = std::memcmp(plain.data(), direct.data(), plain.size() * sizeof(float)) == 0;
    const bool same_fused =
        std::memcmp(plain.data() + out_at, direct_fused.data() + out_at, size_t(R) * H * sizeof(float)) == 0;
    const bool same_gather = std::memcmp(direct.data(), gathered.data(), direct.size() * sizeof(float)) == 0;
    const bool same_gather_fused =
        std::memcmp(plain.data() + out_at, gathered_fused.data() + out_at, size_t(R) * H * sizeof(float)) == 0;
    std::printf("  %-4s %s %s: direct (tables) == plain, bit for bit\n", same_direct ? "ok" : "FAIL", label.c_str(),
                what);
    std::printf("  %-4s %s %s: direct fused (gt_up) == plain, bit for bit\n", same_fused ? "ok" : "FAIL",
                label.c_str(), what);
    std::printf("  %-4s %s %s: gathered == direct, bit for bit\n", same_gather ? "ok" : "FAIL", label.c_str(), what);
    std::printf("  %-4s %s %s: gathered fused == plain, bit for bit\n", same_gather_fused ? "ok" : "FAIL",
                label.c_str(), what);
    if (!same_direct) ++g_fail;
    if (!same_fused) ++g_fail;
    if (!same_gather) ++g_fail;
    if (!same_gather_fused) ++g_fail;
  }
  // The same sequence again without clearing the scratch between rounds: each round's copies are its own.
  bool repeat_same = true;
  std::vector<std::vector<float>> first;
  for (int pass = 0; pass < 2; ++pass) {
    for (size_t i = 0; i < rounds.size(); ++i) {
      const auto& route = rounds[i].second;
      r.rows = int(route.size()) / top_k;
      CK(cudaMemcpy(ids, route.data(), route.size() * sizeof(int), cudaMemcpyHostToDevice));
      poison();
      if (pass == 0) run_paged_direct(l, r);
      else run_paged_gather(l, r);
      const auto v = snapshot(r.rows);
      if (pass == 0) first.push_back(v);
      else repeat_same &= std::memcmp(first[i].data(), v.data(), v.size() * sizeof(float)) == 0;
    }
  }
  std::printf("  %-4s %s rounds in sequence on one scratch == direct, bit for bit\n", repeat_same ? "ok" : "FAIL",
              label.c_str());
  if (!repeat_same) ++g_fail;

  // An accumulating round: the direct round's grouped down adds into out, the gathered one's deferred sum adds the
  // same - both == the plain round's, bit for bit, on the finite non-zero out each starts from.  (A huge preset such
  // as poison()'s 0x7f7f7f7f would round a small update away and pass even unwritten, so each accumulating round
  // starts from out_init and must move at least one out past both it and the plain overwrite round's out.)
  {
    const auto& route = rounds[3].second;  // R=4 mixed, cold repeated
    r.rows = Rmax;
    r.accumulate = true;
    CK(cudaMemcpy(ids, route.data(), route.size() * sizeof(int), cudaMemcpyHostToDevice));
    std::vector<float> out_init(size_t(Rmax) * H);
    for (size_t i = 0; i < out_init.size(); ++i) out_init[i] = 0.125f * float(1 + int(i % 4));  // finite, non-zero
    const bool init_ok = std::all_of(out_init.begin(), out_init.end(),
                                     [](float v) { return std::isfinite(v) && v != 0.f; });
    auto reset_acc = [&] {
      CK(cudaMemset(gu, 0x7f, size_t(Mmax) * 2 * I * sizeof(float)));
      CK(cudaMemcpy(out, out_init.data(), out_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    };
    reset_acc();
    moe_bank_gate_up(x, H, gate, ids, Rmax, top_k, I, H, MoeAct{}, false, gu, 2 * I, &sc, RL, false, nullptr,
                     BankRange{});
    moe_bank_gate_up(x, H, upm, ids, Rmax, top_k, I, H, MoeAct{}, false, gu + I, 2 * I, &sc, RL, false, nullptr,
                     BankRange{});
    moe_act_rows(gu, 2 * I, I, MoeAct{}, ids, act, I, Rmax * top_k, RL.st, false);
    moe_bank_down(act, I, down, ids, w, Rmax, top_k, H, I, out, H, true, &sc, RL, nullptr, 0, {BankRange{}, false});
    const auto plain_acc = snapshot(Rmax);
    reset_acc();
    run_paged_direct(l, r);
    const auto direct_acc = snapshot(Rmax);
    reset_acc();
    CK(cudaMemset(r.gathered, 0xee, scratch_bytes));
    run_paged_gather(l, r);
    const auto gathered_acc = snapshot(Rmax);
    // The plain round overwriting instead of accumulating: an accumulating out must differ from this somewhere.
    reset_acc();
    moe_bank_gate_up(x, H, gate, ids, Rmax, top_k, I, H, MoeAct{}, false, gu, 2 * I, &sc, RL, false, nullptr,
                     BankRange{});
    moe_bank_gate_up(x, H, upm, ids, Rmax, top_k, I, H, MoeAct{}, false, gu + I, 2 * I, &sc, RL, false, nullptr,
                     BankRange{});
    moe_act_rows(gu, 2 * I, I, MoeAct{}, ids, act, I, Rmax * top_k, RL.st, false);
    moe_bank_down(act, I, down, ids, w, Rmax, top_k, H, I, out, H, false, &sc, RL, nullptr, 0, {BankRange{}, false});
    const auto plain_overwrite = snapshot(Rmax);
    const bool same_acc = std::memcmp(plain_acc.data(), direct_acc.data(), plain_acc.size() * sizeof(float)) == 0 &&
                          std::memcmp(direct_acc.data(), gathered_acc.data(), direct_acc.size() * sizeof(float)) == 0;
    const size_t out_at = size_t(Rmax) * top_k * 2 * I;
    auto moved_past = [&](const std::vector<float>& v) {
      bool moved = false;
      for (size_t i = 0; i < out_init.size(); ++i)
        moved |= std::memcmp(&v[out_at + i], &out_init[i], sizeof(float)) != 0 &&
                 std::memcmp(&v[out_at + i], &plain_overwrite[out_at + i], sizeof(float)) != 0;
      return moved;
    };
    const bool acc_ok = init_ok && same_acc && moved_past(plain_acc) && moved_past(direct_acc) &&
                        moved_past(gathered_acc);
    std::printf("  %-4s %s R=4 accumulating == plain, bit for bit, and moves out past init and overwrite\n",
                acc_ok ? "ok" : "FAIL", label.c_str());
    if (!acc_ok) ++g_fail;
    r.accumulate = false;
  }

  // The group tables flip: group 0's base becomes its pinned host plane and its experts go cold, so the round that
  // routed all-resident before now gathers every pair - direct (through the new bases) and gathered == plain.  The
  // old group 0 VRAM is poisoned once the flip lands (its mapping stays valid), so a round still reading it - a
  // table ignored, a captured pointer to it - cannot match plain; gather_slot says which pairs the gather copied.
  // A mixed round's gathered round, captured once on its own stream (the side stream forked and joined inside the
  // launch), is replayed before and after the flip without recapture: same graph, live tables, poisoned old base.
  {
    const auto& route = rounds[6].second;   // R=4 all resident, until this flip
    const auto& groute = rounds[3].second;  // R=4 mixed, cold repeated, for the captured round
    const std::vector<uint8_t> all_cold(E, 0);
    auto expected_slots = [&](const std::vector<int>& rt, const std::vector<uint8_t>& is_resident) {
      std::vector<int> want(rt.size(), -1);
      int rank = 0;
      for (size_t p = 0; p < rt.size(); ++p) {
        bool first = true;
        for (size_t q = 0; q < p; ++q) first &= rt[q] != rt[p];
        if (first && !is_resident[size_t(rt[p])]) want[p] = rank++;
      }
      return want;
    };
    auto slots_of = [&] {
      CK(cudaDeviceSynchronize());
      std::vector<int> v(static_cast<size_t>(Mmax));
      CK(cudaMemcpy(v.data(), r.gather_slot, v.size() * sizeof(int), cudaMemcpyDeviceToHost));
      return v;
    };
    auto slots_match = [&](const std::vector<int>& rt, const std::vector<uint8_t>& is_resident) {
      const std::vector<int> want = expected_slots(rt, is_resident), got = slots_of();
      return std::equal(want.begin(), want.end(), got.begin());
    };
    CK(cudaMemcpy(ids, groute.data(), groute.size() * sizeof(int), cudaMemcpyHostToDevice));
    poison();
    moe_bank_gate_up(x, H, gate, ids, Rmax, top_k, I, H, MoeAct{}, false, gu, 2 * I, &sc, RL, false, nullptr,
                     BankRange{});
    moe_bank_gate_up(x, H, upm, ids, Rmax, top_k, I, H, MoeAct{}, false, gu + I, 2 * I, &sc, RL, false, nullptr,
                     BankRange{});
    moe_act_rows(gu, 2 * I, I, MoeAct{}, ids, act, I, Rmax * top_k, RL.st, false);
    moe_bank_down(act, I, down, ids, w, Rmax, top_k, H, I, out, H, false, &sc, RL, nullptr, 0, {BankRange{}, false});
    const auto plain_graph = snapshot(Rmax);
    cudaStream_t graph_st = nullptr;
    CK(cudaStreamCreateWithFlags(&graph_st, cudaStreamNonBlocking));
    PagedGatherRound gr = r;
    gr.L = RL;
    gr.L.st = graph_st;
    gr.rows = Rmax;
    gr.accumulate = false;
    poison();
    CK(cudaDeviceSynchronize());  // the default-stream poison lands before the round on graph_st reads gu/out
    run_paged_gather(l, gr);  // warm-up, outside the capture
    CK(cudaStreamSynchronize(graph_st));
    CK(cudaDeviceSynchronize());
    cudaGraph_t captured = nullptr;
    cudaGraphExec_t captured_exec = nullptr;
    CK(cudaStreamBeginCapture(graph_st, cudaStreamCaptureModeThreadLocal));
    run_paged_gather(l, gr);  // the launch only: its side fork/join is captured with it
    CK(cudaStreamEndCapture(graph_st, &captured));
    CK(cudaGraphInstantiate(&captured_exec, captured, 0));
    CK(cudaGraphDestroy(captured));
    poison();
    CK(cudaDeviceSynchronize());
    CK(cudaGraphLaunch(captured_exec, graph_st));
    CK(cudaStreamSynchronize(graph_st));
    const auto graph_before = snapshot(Rmax);
    const bool graph_before_ok = std::memcmp(plain_graph.data(), graph_before.data(),
                                             plain_graph.size() * sizeof(float)) == 0 &&
                                 slots_match(groute, resident_h);
    bases_h[0] = hosts[0];
    CK(cudaMemcpy(bases_d, bases_h.data(), groups * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(resident_d, all_cold.data(), E, cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
    CK(cudaMemset(vram0, 0xa5, group_bytes));  // the old base stays mapped but its contents are garbage now
    CK(cudaDeviceSynchronize());
    poison();
    CK(cudaDeviceSynchronize());
    CK(cudaGraphLaunch(captured_exec, graph_st));
    CK(cudaStreamSynchronize(graph_st));
    const auto graph_after = snapshot(Rmax);
    const bool graph_after_ok = std::memcmp(plain_graph.data(), graph_after.data(),
                                            plain_graph.size() * sizeof(float)) == 0 &&
                                slots_match(groute, all_cold);
    const bool graph_ok = graph_before_ok && graph_after_ok;
    std::printf("  %-4s %s R=4 captured gather replayed across the flip == plain, gather_slot follows residency\n",
                graph_ok ? "ok" : "FAIL", label.c_str());
    if (!graph_ok) ++g_fail;
    CK(cudaGraphExecDestroy(captured_exec));
    CK(cudaStreamDestroy(graph_st));
    r.rows = Rmax;
    CK(cudaMemcpy(ids, route.data(), route.size() * sizeof(int), cudaMemcpyHostToDevice));
    poison();
    moe_bank_gate_up(x, H, gate, ids, Rmax, top_k, I, H, MoeAct{}, false, gu, 2 * I, &sc, RL, false, nullptr,
                     BankRange{});
    moe_bank_gate_up(x, H, upm, ids, Rmax, top_k, I, H, MoeAct{}, false, gu + I, 2 * I, &sc, RL, false, nullptr,
                     BankRange{});
    moe_act_rows(gu, 2 * I, I, MoeAct{}, ids, act, I, Rmax * top_k, RL.st, false);
    moe_bank_down(act, I, down, ids, w, Rmax, top_k, H, I, out, H, false, &sc, RL, nullptr, 0, {BankRange{}, false});
    const auto plain_flip = snapshot(Rmax);
    poison();
    run_paged_direct(l, r);
    const auto direct_flip = snapshot(Rmax);
    poison();
    CK(cudaMemset(r.gathered, 0xee, scratch_bytes));
    run_paged_gather(l, r);
    const auto gathered_flip = snapshot(Rmax);
    const bool same_flip =
        std::memcmp(plain_flip.data(), direct_flip.data(), plain_flip.size() * sizeof(float)) == 0 &&
        std::memcmp(direct_flip.data(), gathered_flip.data(), direct_flip.size() * sizeof(float)) == 0 &&
        slots_match(route, all_cold);
    std::printf("  %-4s %s R=4 after the bases/residency flip == plain, bit for bit, gather_slot copies every pair\n",
                same_flip ? "ok" : "FAIL", label.c_str());
    if (!same_flip) ++g_fail;
  }

  // The refusals: each keeps the direct round (the layer's sep_gather false), never a gather of the wrong shape.
  bool refusals = paged_gather_refusal(l, 5, &sc, RL) != nullptr;  // 10 pairs, 8 experts
  PagedGatherLayer nv = l;
  nv.gate = ExpertMat{};
  nv.gate.n_experts = E;
  nv.gate.N = I;
  nv.gate.q = reinterpret_cast<const uint8_t*>(gate.blk.data);
  nv.gate.s = reinterpret_cast<const uint8_t*>(gate.blk.scales);
  refusals &= paged_gather_shape_refusal(nv) != nullptr;
  MoeScratch no_tasks = sc;
  no_tasks.tasks = nullptr;
  refusals &= paged_gather_refusal(l, 1, &no_tasks, RL) != nullptr;
  bool threw = false;
  try {
    PagedGatherRound small = r;
    small.rows = 1;
    small.gathered_bytes = paged_layer_gather_bytes(l, top_k) - 1;
    run_paged_gather(l, small);
  } catch (const std::logic_error&) {
    threw = true;
  }
  refusals &= threw;
  std::printf("  %-4s %s refuses more pairs than experts, NVFP4 experts, no tasks, a short scratch\n",
              refusals ? "ok" : "FAIL", label.c_str());
  if (!refusals) ++g_fail;

  // The staging capacity, exact and short by one (R=4: rows*H = 1024, rows*I = 1024, pairs*I = 2048): a scratch
  // holding a single projection's rows*width refuses, although the grouped takes-checks alone would admit it, and
  // q8_capacity() - prompt_q8_elems where it is set, stage_elems else - is the capacity that governs.  The refused
  // gathered round throws before its first launch: gu, out and the gather scratch keep their poison.
  {
    const size_t need_gu = size_t(Rmax) * H, need_dn = size_t(Rmax) * top_k * I;
    auto refuses_cap = [&](size_t stage_elems, size_t prompt_elems) {
      MoeScratch c = sc;
      c.stage_elems = stage_elems;
      c.prompt_q8_elems = prompt_elems;
      return paged_gather_refusal(l, Rmax, &c, RL) != nullptr;
    };
    bool cap_ok = !refuses_cap(need_dn, 0);        // pairs*I exactly admits
    cap_ok &= refuses_cap(need_dn - 1, 0);         // down short by one refuses (a projection's 1024 passes)
    cap_ok &= !refuses_cap(need_dn - 1, need_dn);  // prompt_q8_elems covers pairs*I admits
    cap_ok &= refuses_cap(need_dn, need_dn - 1);   // prompt capacity short by one refuses
    cap_ok &= refuses_cap(need_dn, need_gu);       // rows*H exact, pairs*I short refuses
    cap_ok &= refuses_cap(need_dn, need_gu - 1);   // rows*H short by one refuses
    std::printf("  %-4s %s staging capacity exact/short-by-one (stage and prompt)\n", cap_ok ? "ok" : "FAIL",
                label.c_str());
    if (!cap_ok) ++g_fail;

    MoeScratch short_dn = sc;
    short_dn.stage_elems = need_dn - 1;
    short_dn.prompt_q8_elems = 0;
    PagedGatherRound small = r;
    small.rows = Rmax;
    small.sc = &short_dn;
    poison();
    CK(cudaMemset(r.gathered, 0xee, scratch_bytes));
    bool threw = false;
    try {
      run_paged_gather(l, small);
    } catch (const std::logic_error&) {
      threw = true;
    }
    CK(cudaDeviceSynchronize());
    std::vector<float> after_gu(size_t(Mmax) * 2 * I), after_out(size_t(Rmax) * H);
    CK(cudaMemcpy(after_gu.data(), gu, after_gu.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(after_out.data(), out, after_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<uint8_t> after_gathered(scratch_bytes);
    CK(cudaMemcpy(after_gathered.data(), r.gathered, scratch_bytes, cudaMemcpyDeviceToHost));
    uint32_t sentinel;
    std::memset(&sentinel, 0x7f, sizeof(sentinel));
    bool untouched = true;
    for (const float& v : after_gu) untouched &= std::memcmp(&v, &sentinel, sizeof(float)) == 0;
    for (const float& v : after_out) untouched &= std::memcmp(&v, &sentinel, sizeof(float)) == 0;
    for (const uint8_t b : after_gathered) untouched &= b == 0xee;
    const bool no_job = threw && untouched;
    std::printf("  %-4s %s a down-short scratch refuses before any launch\n", no_job ? "ok" : "FAIL", label.c_str());
    if (!no_job) ++g_fail;
  }

  CK(cudaDeviceSynchronize());
  CK(cudaEventDestroy(r.copied));
  CK(cudaEventDestroy(r.side.fork));
  CK(cudaEventDestroy(r.side.join));
  CK(cudaStreamDestroy(r.side.st));
  for (uint8_t* h : host_allocs) CK(cudaFreeHost(h));
  for (void* p : std::initializer_list<void*>{vram0, bases_d, hosts_d, resident_d, sc.pairs, sc.tasks, sc.n_tasks,
                                              sc.q8_a, sc.q8_d, sc.q8_s, sc.down_buf, x, w, ids, gu, act, out,
                                              r.gather_ids, r.gather_slot, r.gathered})
    CK(cudaFree(p));
  for (const ExpertMat* m : {&gate, &upm, &down}) {
    CK(cudaFree(const_cast<uint8_t*>(m->blk.data)));
    CK(cudaFree(const_cast<uint16_t*>(m->blk.scales)));
    if (gains) CK(cudaFree(const_cast<float*>(m->rs)));
  }
}

// Grouped paged separate NVFP4 gate+up (Qwen4 NVFP4 layout): mixed VRAM and pinned host group bases with partial tail
// group and optional per-expert gains. Verifies 0-ULP bit-identity against stacked gate|up for:
//   1. Fused Q8 dp4a rounds via gt_up (R <= 16, exact SwiGLU & SiTU),
//   2. Fused BF16-MMA via moe_bank_gate_up_grouped_nvfp4(..., gt_up) (R = 1, 4, 37; SwiGLU & SiTU),
//   3. Unfused separate moe_bank_gate_up_grouped_nvfp4 (W.N == I) sharing MoeStaged and grouped_in.
void separate_nvfp4_grouped_case(int R, int I, bool gains) {
  constexpr int E = 8, G = 3, top_k = 2, K = 256;
  const int M = R * top_k, N = 2 * I, groups = (E + G - 1) / G;
  seed("separate_nvfp4_grouped", R, I, int(gains));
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
  std::vector<uint8_t> hqg, hsg, hqu, hsu, hqs, hss;
  quant_planes(randv(size_t(E) * I * K, 0.4), &hqg, &hsg);
  quant_planes(randv(size_t(E) * I * K, 0.4), &hqu, &hsu);
  std::vector<float> rsg(E, 1.f), rsu(E, 1.f);
  if (gains) {
    for (int e = 0; e < E; ++e) {
      rsg[e] = 0.7f + 0.11f * float(e);
      rsu[e] = 1.25f - 0.08f * float(e);
    }
  }
  const size_t q_exp = size_t(I) * (K / 2), s_exp = size_t(I) * (K / 16);
  for (int e = 0; e < E; ++e) {
    hqs.insert(hqs.end(), hqg.begin() + ptrdiff_t(e * q_exp), hqg.begin() + ptrdiff_t((e + 1) * q_exp));
    hqs.insert(hqs.end(), hqu.begin() + ptrdiff_t(e * q_exp), hqu.begin() + ptrdiff_t((e + 1) * q_exp));
    hss.insert(hss.end(), hsg.begin() + ptrdiff_t(e * s_exp), hsg.begin() + ptrdiff_t((e + 1) * s_exp));
    hss.insert(hss.end(), hsu.begin() + ptrdiff_t(e * s_exp), hsu.begin() + ptrdiff_t((e + 1) * s_exp));
  }
  auto make_nvfp4 = [&](const std::vector<uint8_t>& hq, const std::vector<uint8_t>& hs, const std::vector<float>& hrs,
                        int n) {
    ExpertMat m{};
    m.n_experts = E;
    m.N = n;
    auto* dq = dev<uint8_t>(hq.size());
    auto* ds = dev<uint8_t>(hs.size());
    CK(cudaMemcpy(dq, hq.data(), hq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ds, hs.data(), hs.size(), cudaMemcpyHostToDevice));
    m.q = dq;
    m.s = ds;
    if (gains) {
      auto* drs = dev<float>(E);
      CK(cudaMemcpy(drs, hrs.data(), size_t(E) * sizeof(float), cudaMemcpyHostToDevice));
      m.rs = drs;
    }
    return m;
  };
  const ExpertMat gate = make_nvfp4(hqg, hsg, rsg, I), upm = make_nvfp4(hqu, hsu, rsu, I),
                  stacked = make_nvfp4(hqs, hss, rsg, N);

  // Pack separate gate + up planes into uniform group blobs: group 0 in VRAM, groups 1..2 in pinned host memory.
  const size_t q_grp = checkpoint_align(size_t(G) * q_exp);
  const size_t s_grp = checkpoint_align(size_t(G) * s_exp);
  const size_t rs_grp = gains ? checkpoint_align(size_t(G) * sizeof(float)) : 0;
  const size_t gu_q_off = 0, gu_s_off = q_grp, gu_rs_off = gu_s_off + s_grp;
  const size_t up_q_off = gu_rs_off + rs_grp, up_s_off = up_q_off + q_grp, up_rs_off = up_s_off + s_grp;
  const size_t group_bytes = up_rs_off + rs_grp;
  std::vector<uint8_t*> host_groups;
  uint8_t* vram0 = dev<uint8_t>(group_bytes);
  std::vector<const uint8_t*> bases_h(groups, nullptr);
  for (int g = 0; g < groups; ++g) {
    uint8_t* h = nullptr;
    CK(cudaHostAlloc(&h, group_bytes, cudaHostAllocMapped));
    std::memset(h, 0, group_bytes);
    host_groups.push_back(h);
    const int e0 = g * G, cnt = std::min(G, E - e0);
    std::memcpy(h + gu_q_off, hqg.data() + size_t(e0) * q_exp, size_t(cnt) * q_exp);
    std::memcpy(h + gu_s_off, hsg.data() + size_t(e0) * s_exp, size_t(cnt) * s_exp);
    std::memcpy(h + up_q_off, hqu.data() + size_t(e0) * q_exp, size_t(cnt) * q_exp);
    std::memcpy(h + up_s_off, hsu.data() + size_t(e0) * s_exp, size_t(cnt) * s_exp);
    if (gains) {
      std::memcpy(h + gu_rs_off, rsg.data() + e0, size_t(cnt) * sizeof(float));
      std::memcpy(h + up_rs_off, rsu.data() + e0, size_t(cnt) * sizeof(float));
    }
    if (g == 0) {
      CK(cudaMemcpy(vram0, h, group_bytes, cudaMemcpyHostToDevice));
      bases_h[g] = vram0;
    } else {
      void* dp = nullptr;
      CK(cudaHostGetDevicePointer(&dp, h, 0));
      bases_h[g] = static_cast<const uint8_t*>(dp);
    }
  }
  const uint8_t** bases_d = dev<const uint8_t*>(groups);
  CK(cudaMemcpy(bases_d, bases_h.data(), size_t(groups) * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
  const ExpertGroupTable gt_g{bases_d, gu_q_off, gu_s_off, gu_rs_off, G, int(gains)};
  const ExpertGroupTable gt_u{bases_d, up_q_off, up_s_off, up_rs_off, G, int(gains)};

  MoeScratch sc{};
  sc.chunk_rows = R;
  sc.group_rows = R;
  sc.max_experts = E;
  sc.max_top_k = top_k;
  sc.pairs = dev<int>(ids.size());
  sc.tasks = dev<MoeTask>(ids.size());
  sc.n_tasks = dev<int>(1);
  sc.stage_elems = size_t(M) * K;
  sc.q8_a = dev<int8_t>(sc.stage_elems);
  sc.q8_d = dev<float>(sc.stage_elems / 32);
  sc.q8_s = dev<float>(sc.stage_elems / 16);
  sc.bf16_a = dev<bf16>(sc.stage_elems);
  sc.down_buf = dev<float>(size_t(M) * K);

  float* raw_ref = dev<float>(size_t(M) * N);
  float* raw_got = dev<float>(size_t(M) * N);
  float* want_act = dev<float>(size_t(M) * I);
  float* got_act = dev<float>(size_t(M) * I);
  const std::string tag = "paged separate NVFP4 R=" + std::to_string(R) + " I=" + std::to_string(I) +
                          (gains ? " gains" : "");

  // 1. Q8 dp4a rounds with gt_up (R <= 16, exact SwiGLU & SiTU).
  if (R <= 16) {
    KernelOptions ko;
    ko.moe_nvfp4_rounds = kNvfp4RoundsQ8;
    ko.moe_situ = kSituExact;
    Launch L = TL;
    L.opt = &ko;
    for (const auto& [beta, lbeta, what] : {std::tuple{0.f, 0.f, "SwiGLU"}, std::tuple{1.5f, 2.0f, "SiTU"}}) {
      const MoeAct act_spec{FLYX_MOE_SITU, beta, lbeta};
      moe_gate_up(x, K, gate, eidx, R, top_k, I, K, MoeAct{}, false, raw_ref, N, &sc, L);
      moe_gate_up(x, K, upm, eidx, R, top_k, I, K, MoeAct{}, false, raw_ref + I, N, &sc, L);
      moe_act_rows(raw_ref, N, I, act_spec, eidx, want_act, I, M, L.st, true);
      moe_bank_gate_up(x, K, gate, eidx, R, top_k, I, K, act_spec, true, got_act, I, &sc, L, false, nullptr,
                       BankRange{}, nullptr, &upm, &gt_g, &gt_u);
      CK(cudaDeviceSynchronize());
      std::vector<float> wa(size_t(M) * I), ga(size_t(M) * I);
      CK(cudaMemcpy(wa.data(), want_act, wa.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(ga.data(), got_act, ga.size() * sizeof(float), cudaMemcpyDeviceToHost));
      const bool same = std::memcmp(wa.data(), ga.data(), wa.size() * sizeof(float)) == 0;
      std::printf("  %-4s %s dp4a gt_up fused %s == unfused, bit for bit\n", same ? "ok" : "FAIL", tag.c_str(), what);
      if (!same) ++g_fail;
    }
  }

  // 2. BF16-MMA grouped NVFP4 (R = 1, 4, 37): unfused separate (W.N == I, sharing MoeStaged + grouped_in) and
  //    fused gt_up (1 launch) vs unified unfused gate + up + moe_act_rows.
  {
    KernelOptions ko;
    ko.moe_nvfp4_rounds = kNvfp4RoundsMma;
    ko.moe_nvfp4 = 1;  // BF16-MMA
    Launch L = TL;
    L.opt = &ko;
    moe_gate_up(x, K, gate, eidx, R, top_k, I, K, MoeAct{}, false, raw_ref, N, &sc, L);
    moe_gate_up(x, K, upm, eidx, R, top_k, I, K, MoeAct{}, false, raw_ref + I, N, &sc, L);
    MoeStaged nv_staged = MoeStaged::none;
    const int g0 = moe_bank_gate_up_grouped_nvfp4(x, K, gate, gt_g, eidx, R, top_k, I, K, MoeAct{}, false, raw_got, N,
                                                  &sc, L, nullptr, &nv_staged, 0);
    (void)moe_bank_gate_up_grouped_nvfp4(x, K, upm, gt_u, eidx, R, top_k, I, K, MoeAct{}, false, raw_got + I, N, &sc, L,
                                         nullptr, &nv_staged, g0);
    CK(cudaDeviceSynchronize());
    std::vector<float> wr(size_t(M) * N), gr(size_t(M) * N);
    CK(cudaMemcpy(wr.data(), raw_ref, wr.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(gr.data(), raw_got, gr.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const bool same_raw = std::memcmp(wr.data(), gr.data(), wr.size() * sizeof(float)) == 0;
    std::printf("  %-4s %s BF16-MMA grouped separate unfused == unified, bit for bit\n", same_raw ? "ok" : "FAIL",
                tag.c_str());
    if (!same_raw) ++g_fail;

    for (const auto& [beta, lbeta, what] : {std::tuple{0.f, 0.f, "SwiGLU"}, std::tuple{1.5f, 2.0f, "SiTU"}}) {
      const MoeAct act_spec{FLYX_MOE_SITU, beta, lbeta};
      moe_act_rows(raw_ref, N, I, act_spec, eidx, want_act, I, M, L.st, false);
      (void)moe_bank_gate_up_grouped_nvfp4(x, K, gate, gt_g, eidx, R, top_k, I, K, act_spec, true, got_act, I, &sc, L,
                                           &gt_u);
      CK(cudaDeviceSynchronize());
      std::vector<float> wa(size_t(M) * I), ga(size_t(M) * I);
      CK(cudaMemcpy(wa.data(), want_act, wa.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(ga.data(), got_act, ga.size() * sizeof(float), cudaMemcpyDeviceToHost));
      const bool same = std::memcmp(wa.data(), ga.data(), wa.size() * sizeof(float)) == 0;
      std::printf("  %-4s %s BF16-MMA gt_up fused %s == unfused, bit for bit\n", same ? "ok" : "FAIL", tag.c_str(),
                  what);
      if (!same) ++g_fail;
    }
  }

  for (uint8_t* h : host_groups) CK(cudaFreeHost(h));
  for (void* p : std::initializer_list<void*>{vram0, bases_d, eidx, x, sc.pairs, sc.tasks, sc.n_tasks, sc.q8_a, sc.q8_d,
                                              sc.q8_s, sc.bf16_a, sc.down_buf, raw_ref, raw_got, want_act, got_act})
    CK(cudaFree(p));
  for (const ExpertMat* m : {&gate, &upm, &stacked}) {
    CK(cudaFree(const_cast<uint8_t*>(m->q)));
    CK(cudaFree(const_cast<uint8_t*>(m->s)));
    if (gains) CK(cudaFree(const_cast<float*>(m->rs)));
  }
}

// Paged grouped separate GGML MMQ prefill via gt_up (Q8_0 fast MMQ, Q4_K, IQ4_XS): mixed VRAM + pinned host group
// bases with partial tail group and optional per-expert gains. Verifies 0-ULP bit-identity vs stacked gate|up.
void separate_mmq_grouped_case(int dtype, int R, int I, bool gains) {
  constexpr int E = 8, G = 3, top_k = 2, K = 256;
  const BlockType& bt = block_type(dtype);
  const BlockLayout l = blocks_layout(dtype);
  const int M = R * top_k, N = 2 * I, groups = (E + G - 1) / G, row_blocks = K / l.values;
  seed("separate_mmq_grouped", dtype, R, I, int(gains));
  std::vector<int> ids(size_t(M), 0);
  for (int r = 0; r < R; ++r) {
    const int a = int(rng() % E), b = (a + 1 + int(rng() % (E - 1))) % E;
    ids[size_t(r) * top_k] = a, ids[size_t(r) * top_k + 1] = b;
  }
  int* eidx = dev<int>(ids.size());
  CK(cudaMemcpy(eidx, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
  float* x = up(randv(size_t(R) * K, 0.25));

  const auto gate_file = random_blocks(bt, size_t(E) * I * row_blocks);
  const auto up_file = random_blocks(bt, size_t(E) * I * row_blocks);
  std::vector<float> rsg(E, 1.f), rsu(E, 1.f);
  if (gains) {
    for (int e = 0; e < E; ++e) {
      rsg[e] = 0.75f + 0.09f * float(e);
      rsu[e] = 1.3f - 0.07f * float(e);
    }
  }
  auto make_mat = [&](const std::vector<uint8_t>& file, const std::vector<float>& hrs, int n) {
    ExpertMat w{};
    w.n_experts = E;
    w.N = n;
    w.blk = up_blocks(dtype, file, E * n);
    w.blk.q8 = true;
    if (gains) {
      auto* drs = dev<float>(E);
      CK(cudaMemcpy(drs, hrs.data(), size_t(E) * sizeof(float), cudaMemcpyHostToDevice));
      w.rs = drs;
    }
    return w;
  };
  const ExpertMat gate = make_mat(gate_file, rsg, I), upm = make_mat(up_file, rsu, I);
  const size_t d_exp = size_t(I) * row_blocks * l.stride;
  const size_t s_exp = size_t(I) * row_blocks * l.scales * sizeof(uint16_t);
  std::vector<uint8_t> hgd(size_t(E) * d_exp), hud(size_t(E) * d_exp);
  std::vector<uint8_t> hgs(size_t(E) * s_exp), hus(size_t(E) * s_exp);
  CK(cudaMemcpy(hgd.data(), gate.blk.data, hgd.size(), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hud.data(), upm.blk.data, hud.size(), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hgs.data(), gate.blk.scales, hgs.size(), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hus.data(), upm.blk.scales, hus.size(), cudaMemcpyDeviceToHost));

  const size_t d_grp = checkpoint_align(size_t(G) * d_exp);
  const size_t s_grp = checkpoint_align(size_t(G) * s_exp);
  const size_t rs_grp = gains ? checkpoint_align(size_t(G) * sizeof(float)) : 0;
  const size_t gu_d_off = 0, gu_s_off = d_grp, gu_rs_off = gu_s_off + s_grp;
  const size_t up_d_off = gu_rs_off + rs_grp, up_s_off = up_d_off + d_grp, up_rs_off = up_s_off + s_grp;
  const size_t group_bytes = up_rs_off + rs_grp;
  std::vector<uint8_t*> host_groups;
  uint8_t* vram0 = dev<uint8_t>(group_bytes);
  std::vector<const uint8_t*> bases_h(groups, nullptr);
  for (int g = 0; g < groups; ++g) {
    uint8_t* h = nullptr;
    CK(cudaHostAlloc(&h, group_bytes, cudaHostAllocMapped));
    std::memset(h, 0, group_bytes);
    host_groups.push_back(h);
    const int e0 = g * G, cnt = std::min(G, E - e0);
    std::memcpy(h + gu_d_off, hgd.data() + size_t(e0) * d_exp, size_t(cnt) * d_exp);
    std::memcpy(h + gu_s_off, hgs.data() + size_t(e0) * s_exp, size_t(cnt) * s_exp);
    std::memcpy(h + up_d_off, hud.data() + size_t(e0) * d_exp, size_t(cnt) * d_exp);
    std::memcpy(h + up_s_off, hus.data() + size_t(e0) * s_exp, size_t(cnt) * s_exp);
    if (gains) {
      std::memcpy(h + gu_rs_off, rsg.data() + e0, size_t(cnt) * sizeof(float));
      std::memcpy(h + up_rs_off, rsu.data() + e0, size_t(cnt) * sizeof(float));
    }
    if (g == 0) {
      CK(cudaMemcpy(vram0, h, group_bytes, cudaMemcpyHostToDevice));
      bases_h[g] = vram0;
    } else {
      void* dp = nullptr;
      CK(cudaHostGetDevicePointer(&dp, h, 0));
      bases_h[g] = static_cast<const uint8_t*>(dp);
    }
  }
  const uint8_t** bases_d = dev<const uint8_t*>(groups);
  CK(cudaMemcpy(bases_d, bases_h.data(), size_t(groups) * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
  const ExpertGroupTable gt_g{bases_d, gu_d_off, gu_s_off, gu_rs_off, G, int(gains)};
  const ExpertGroupTable gt_u{bases_d, up_d_off, up_s_off, up_rs_off, G, int(gains)};

  MoeScratch sc{};
  sc.chunk_rows = R;
  sc.group_rows = R;
  sc.max_experts = E;
  sc.max_top_k = top_k;
  sc.pairs = dev<int>(ids.size());
  sc.tasks = dev<MoeTask>(ids.size());
  sc.n_tasks = dev<int>(1);
  sc.stage_elems = size_t(M) * K;
  sc.q8_a = dev<int8_t>(sc.stage_elems);
  sc.q8_d = dev<float>(sc.stage_elems / 32);
  sc.q8_s = dev<float>(sc.stage_elems / 16);

  float* raw_ref = dev<float>(size_t(M) * N);
  float* want_act = dev<float>(size_t(M) * I);
  float* got_act = dev<float>(size_t(M) * I);
  const std::string tag = std::string("paged separate MMQ ") + bt.name + " R=" + std::to_string(R) +
                          " I=" + std::to_string(I) + (gains ? " gains" : "");
  for (const auto& [beta, lbeta, what] : {std::tuple{0.f, 0.f, "SwiGLU"}, std::tuple{1.5f, 2.0f, "SiTU"}}) {
    const MoeAct act_spec{FLYX_MOE_SITU, beta, lbeta};
    moe_gate_up(x, K, gate, eidx, R, top_k, I, K, MoeAct{}, false, raw_ref, N, &sc, TL);
    moe_gate_up(x, K, upm, eidx, R, top_k, I, K, MoeAct{}, false, raw_ref + I, N, &sc, TL);
    moe_act_rows(raw_ref, N, I, act_spec, eidx, want_act, I, M, TL.st, false);
    moe_bank_gate_up(x, K, gate, eidx, R, top_k, I, K, act_spec, true, got_act, I, &sc, TL, false, nullptr,
                     BankRange{}, nullptr, &upm, &gt_g, &gt_u);
    CK(cudaDeviceSynchronize());
    std::vector<float> wa(size_t(M) * I), ga(size_t(M) * I);
    CK(cudaMemcpy(wa.data(), want_act, wa.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ga.data(), got_act, ga.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const bool same = std::memcmp(wa.data(), ga.data(), wa.size() * sizeof(float)) == 0;
    std::printf("  %-4s %s gt_up fused %s == unfused, bit for bit\n", same ? "ok" : "FAIL", tag.c_str(), what);
    if (!same) ++g_fail;
  }

  for (uint8_t* h : host_groups) CK(cudaFreeHost(h));
  for (void* p : std::initializer_list<void*>{vram0, bases_d, eidx, x, sc.pairs, sc.tasks, sc.n_tasks, sc.q8_a, sc.q8_d,
                                              sc.q8_s, raw_ref, want_act, got_act})
    CK(cudaFree(p));
  for (const ExpertMat* m : {&gate, &upm}) {
    CK(cudaFree(const_cast<uint8_t*>(m->blk.data)));
    CK(cudaFree(const_cast<uint16_t*>(m->blk.scales)));
    if (gains) CK(cudaFree(const_cast<float*>(m->rs)));
  }
}

void grouped_prefetch_case() {
  constexpr int E = 10, G = 3, top_k = 4, H = 256, I = 128;
  constexpr int groups = (E + G - 1) / G;
  auto align256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
  const size_t gu_q_exp = size_t(2 * I) * size_t(H) / 2;
  const size_t gu_s_exp = size_t(2 * I) * size_t(H) / 16;
  const size_t dn_q_exp = size_t(H) * size_t(I) / 2;
  const size_t dn_s_exp = size_t(H) * size_t(I) / 16;
  const size_t gu_q_off = 0;
  const size_t gu_s_off = align256(size_t(G) * gu_q_exp);
  const size_t dn_q_off = gu_s_off + align256(size_t(G) * gu_s_exp);
  const size_t dn_s_off = dn_q_off + align256(size_t(G) * dn_q_exp);
  const size_t grp_bytes = dn_s_off + align256(size_t(G) * dn_s_exp);

  uint8_t* vram0 = dev<uint8_t>(grp_bytes);
  CK(cudaMemset(vram0, 0x11, grp_bytes));
  std::vector<uint8_t*> host_groups;
  std::vector<const uint8_t*> bases_h(groups, nullptr);
  bases_h[0] = vram0;
  for (int g = 1; g < groups; ++g) {
    uint8_t* h = nullptr;
    CK(cudaHostAlloc(&h, grp_bytes, cudaHostAllocMapped));
    std::memset(h, 0x22, grp_bytes);
    host_groups.push_back(h);
    void* dp = nullptr;
    CK(cudaHostGetDevicePointer(&dp, h, 0));
    bases_h[g] = static_cast<const uint8_t*>(dp);
  }
  const uint8_t** bases_d = dev<const uint8_t*>(groups);
  CK(cudaMemcpy(bases_d, bases_h.data(), size_t(groups) * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
  std::vector<uint8_t> res_h(E, 0);
  for (int e = 0; e < G; ++e) res_h[e] = 1;
  uint8_t* res_d = dev<uint8_t>(E);
  CK(cudaMemcpy(res_d, res_h.data(), E, cudaMemcpyHostToDevice));
  std::vector<float> scores_h(E);
  for (int e = 0; e < E; ++e) scores_h[e] = float(e) * 0.25f;
  float* scores_d = dev<float>(E);
  CK(cudaMemcpy(scores_d, scores_h.data(), size_t(E) * sizeof(float), cudaMemcpyHostToDevice));

  ExpertMat gu{}, dn{};
  gu.n_experts = E, gu.N = 2 * I, gu.q = vram0 + gu_q_off, gu.s = vram0 + gu_s_off;
  dn.n_experts = E, dn.N = H, dn.q = vram0 + dn_q_off, dn.s = vram0 + dn_s_off;
  const ExpertGroupTable gt_gu{bases_d, gu_q_off, gu_s_off, 0, G, 0};
  const ExpertGroupTable gt_dn{bases_d, dn_q_off, dn_s_off, 0, G, 0};
  moe_prefetch_grouped(scores_d, E, top_k, H, I, gu, dn, gt_gu, gt_dn, res_d, 5, 4, 0);
  moe_prefetch_grouped(scores_d, E, top_k, H, I, gu, dn, gt_gu, gt_dn, nullptr, 15, 0, 0);
  const bool ok = cudaDeviceSynchronize() == cudaSuccess;
  std::printf("  %-4s moe_prefetch_grouped mixed VRAM/host + resident mask\n", ok ? "ok" : "FAIL");
  if (!ok) ++g_fail;

  for (uint8_t* h : host_groups) CK(cudaFreeHost(h));
  for (void* p : std::initializer_list<void*>{vram0, bases_d, res_d, scores_d}) CK(cudaFree(p));
}

}  // namespace

void test_moe_separate_gate_up() {
  grouped_prefetch_case();
  for (const BlockType& bt : kBlockTypes)
    for (int R : {1, 4, 37})
      for (int I : {64, 128, 35}) separate_case(bt.dtype, R, I);
  for (int R : {1, 4, 8})
    for (int I : {64, 35, 512}) separate_nvfp4_exact_case(R, I);
  for (int R : {1, 4, 37})
    for (int I : {64, 35})
      for (bool gains : {false, true}) separate_nvfp4_grouped_case(R, I, gains);
  for (int dtype : {FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_IQ4_XS})
    for (int I : {64, 35})
      for (bool gains : {false, true}) separate_mmq_grouped_case(dtype, 37, I, gains);
  // Without and with minima, and IQ4_XS (Qwen4's paged separate gate/up): Q8_0, Q4_K and IQ4_XS throughout.  Then
  // gate and up of different minima classes in both orders (the shared gate/up staging record restages between their
  // banks), the first of them carrying per-expert gains, and IQ4_XS gate and up over a Q4_K down.
  for (int dtype : {FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_IQ4_XS})
    separate_paged_gather_case(dtype, dtype, dtype);
  separate_paged_gather_case(FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_Q8_0, true);
  separate_paged_gather_case(FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_Q8_0);
  separate_paged_gather_case(FLYX_DT_GGML_IQ4_XS, FLYX_DT_GGML_IQ4_XS, FLYX_DT_GGML_Q4_K);
  copied_bank_after_its_copies_case(FLYX_DT_GGML_Q8_0);
}

}  // namespace flyx::optest
