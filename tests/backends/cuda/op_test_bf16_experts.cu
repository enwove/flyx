// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// BF16 experts in paged groups (GroupedMoe::bf16): moe_gate_up and moe_down finding each expert through its group's
// table, against the same calls on the layer's one matrix, bit for bit (which
// op_test_inkling2.cu, op_test_gemma4.cu, op_test_gpt_oss.cu and op_test_nemochonk_moe.cu hold to float64).  The
// groups stand in device memory and in mapped host memory in turn, each with its experts' scales ahead of their rows,
// a short last group's object no longer than its experts; the matrix the table's calls are given in the layer's place
// holds NaNs, so that a value read there shows.
#include "tests/backends/cuda/op_test.cuh"
#include "tests/backends/cuda/moe_calls.h"

#include <numeric>

#include "backends/cuda/kernels/expert_groups.h"

namespace flyx::optest {
namespace {

struct Bf16Shape {
  int E, G, top_k, H, I;  // G: a group's experts
};
struct Bf16Kind {
  const char* name;
  int act;        // FLYX_MOE_*
  bool biases;    // each expert's own (gpt-oss's)
  bool scales;    // a scale an expert
  bool separate;  // gate and up each a matrix of its own
};

// One projection's experts as a resident layer holds them and as paged groups do.
struct Bf16Projection {
  ExpertMat whole{}, meta{};  // meta: whole's shape on NaNs
  ExpertGroupTable table{};
  std::vector<void*> device, host;

  Bf16Projection(int E, int G, int N, int K, bool scales) {
    const size_t values = size_t(N) * K;
    std::vector<uint16_t> rows(size_t(E) * values);
    std::normal_distribution<double> d(0.0, 1.0 / std::sqrt(double(K)));
    for (uint16_t& v : rows) v = to_bf16(d(rng));
    std::vector<float> rs;
    if (scales)
      for (int e = 0; e < E; ++e) rs.push_back(0.5f + float(rng() % 1024) / 512.f);
    whole.n_experts = meta.n_experts = E;
    whole.N = meta.N = N;
    whole.w = reinterpret_cast<const bf16*>(keep(up_plane(rows)));
    whole.rs = static_cast<const float*>(keep(up_plane(rs)));
    meta.w = reinterpret_cast<const bf16*>(keep(up_plane(std::vector<uint16_t>(rows.size(), 0x7fc0))));
    if (scales) meta.rs = static_cast<const float*>(keep(up_plane(std::vector<float>(rs.size(), std::nanf("")))));

    table.group_experts = G;
    table.has_rs = scales;
    table.rs_off = 256;
    table.data_off = (table.rs_off + size_t(G) * sizeof(float) + 255) / 256 * 256;
    std::vector<const uint8_t*> bases;
    for (int e0 = 0; e0 < E; e0 += G) {
      const int n = std::min(G, E - e0);
      std::vector<uint8_t> object(table.data_off + size_t(n) * values * sizeof(uint16_t), 0xff);
      if (scales) std::memcpy(object.data() + table.rs_off, rs.data() + e0, size_t(n) * sizeof(float));
      std::memcpy(object.data() + table.data_off, rows.data() + size_t(e0) * values,
                  size_t(n) * values * sizeof(uint16_t));
      if (bases.size() % 2) {
        void *h = nullptr, *seen = nullptr;
        CK(cudaHostAlloc(&h, object.size(), cudaHostAllocMapped));
        host.push_back(h);
        std::memcpy(h, object.data(), object.size());
        CK(cudaHostGetDevicePointer(&seen, h, 0));
        bases.push_back(static_cast<const uint8_t*>(seen));
      } else {
        bases.push_back(static_cast<const uint8_t*>(keep(up_plane(object))));
      }
    }
    table.group_base = static_cast<const uint8_t* const*>(keep(up_plane(bases)));
  }
  void free() {
    for (void* p : device) CK(cudaFree(p));
    for (void* p : host) CK(cudaFreeHost(p));
  }

 private:
  void* keep(void* p) {
    if (p) device.push_back(p);
    return p;
  }
};

// The bits of n floats of a run.
std::vector<uint32_t> bits(const float* p, size_t n) {
  CK(cudaDeviceSynchronize());
  std::vector<uint32_t> v(n);
  CK(cuda_copy(v.data(), p, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  return v;
}

// A round's rows (up to FLYX_MAX_ROWS) and a pass's; tiled: with the scratch that groups the pairs by expert, else a
// block a pair (a sequence without one).
void bf16_groups_case(const Bf16Shape& s, const Bf16Kind& kind, int R, bool tiled) {
  const auto [E, G, top_k, H, I] = s;
  seed("bf16_experts_paged", E, G, top_k, H, I, kind.act, kind.biases, kind.scales, kind.separate, R, tiled);
  const bool gateless = kind.act == FLYX_MOE_RELU2;
  const int gu_rows = gateless ? I : 2 * I;
  std::vector<Bf16Projection> gu;  // gate|up, or gate then up
  if (kind.separate) {
    gu.emplace_back(E, G, I, H, kind.scales);
    gu.emplace_back(E, G, I, H, kind.scales);
  } else {
    gu.emplace_back(E, G, gu_rows, H, kind.scales);
  }
  Bf16Projection dn(E, G, H, I, kind.scales);

  std::vector<int> ids;
  for (int r = 0; r < R; ++r) {
    std::vector<int> all(static_cast<size_t>(E));
    std::iota(all.begin(), all.end(), 0);
    std::shuffle(all.begin(), all.end(), rng);
    ids.insert(ids.end(), all.begin(), all.begin() + top_k);
  }
  const size_t pairs = ids.size();
  Vec weights = randv(pairs, 0.5);
  int* d_ids = up_plane(ids);
  float *d_w = up(weights), *x = up(randv(size_t(R) * H, 1.0)), *y0 = up(randv(size_t(R) * H, 1.0));
  float* gu_bias = kind.biases ? up(randv(size_t(E) * gu_rows, 0.2)) : nullptr;
  float* dn_bias = kind.biases ? up(randv(size_t(E) * H, 0.2)) : nullptr;
  MoeAct act{};
  act.kind = kind.act;
  if (kind.act == FLYX_MOE_SITU) act.a = 1.5f, act.b = 0.5f;
  if (kind.act == FLYX_MOE_SWIGLU_OAI) act.a = 1.702f, act.b = 7.f;
  if (gateless) act.b = 1.f;
  act.bias = gu_bias;

  const MoeScratch msc = moe_scratch(R, top_k, E, H, I);
  const MoeScratch* sc = tiled ? &msc : nullptr;
  struct Run {
    std::vector<uint32_t> raw, act, out, added;
  };
  float* raw = dev<float>(pairs * gu_rows);
  float* av = dev<float>(pairs * I);
  float* y = dev<float>(size_t(R) * H);
  const auto run = [&](bool paged) {
    CK(cudaMemset(raw, 0xff, pairs * gu_rows * sizeof(float)));
    CK(cudaMemset(av, 0xff, pairs * I * sizeof(float)));
    Run got;
    int grouped = 0;
    const auto gate_up = [&](const Bf16Projection& p, bool fuse, float* out, int ld) {
      grouped = paged ? moe_gate_up(x, H, with_table(p.meta, p.table), d_ids, R, top_k, I, H, act, fuse, out, ld, sc,
                                    TL)
                      : moe_gate_up(x, H, p.whole, d_ids, R, top_k, I, H, act, fuse, out, ld, sc, TL);
    };
    if (kind.separate) {
      gate_up(gu[0], false, raw, 2 * I);
      gate_up(gu[1], false, raw + I, 2 * I);
    } else {
      gate_up(gu[0], false, raw, gu_rows);
    }
    got.raw = bits(raw, pairs * gu_rows);
    if (kind.separate || gateless) moe_act_rows(raw, gu_rows, I, act, d_ids, av, I, int(pairs), 0);
    else gate_up(gu[0], true, av, I);
    got.act = bits(av, pairs * I);
    for (const bool adds : {false, true}) {
      CK(cuda_copy(y, y0, size_t(R) * H * sizeof(float), cudaMemcpyDeviceToDevice));
      if (paged)
        moe_down(av, I, with_table(dn.meta, dn.table), d_ids, d_w, R, top_k, H, I, y, H, adds, sc, TL,
                 [&](MoeDown& p) { p.grouped = grouped; p.bias = dn_bias; });
      else
        moe_down(av, I, dn.whole, d_ids, d_w, R, top_k, H, I, y, H, adds, sc, TL,
                 [&](MoeDown& p) { p.grouped = grouped; p.bias = dn_bias; });
      (adds ? got.added : got.out) = bits(y, size_t(R) * H);
    }
    return got;
  };
  const Run want = run(false), got = run(true);
  const auto finite = [](const std::vector<uint32_t>& v) {
    return std::all_of(v.begin(), v.end(), [](uint32_t u) { return (u & 0x7f800000u) != 0x7f800000u; });
  };
  const bool same = want.raw == got.raw && want.act == got.act && want.out == got.out && want.added == got.added;
  const bool real = finite(want.raw) && finite(want.act) && finite(want.out) && finite(want.added);
  std::printf("  %-4s bf16 experts in groups, %s: %d by %d, top %d, H %d, I %d, %d rows%s: the matrix's bits%s\n",
              same && real ? "ok" : "FAIL", kind.name, E, G, top_k, H, I, R, tiled ? "" : ", a block a pair",
              real ? "" : " (a value not finite)");
  g_fail += !(same && real);

  for (Bf16Projection& p : gu) p.free();
  dn.free();
  for (void* p : std::initializer_list<void*>{d_ids, d_w, x, y0, gu_bias, dn_bias, raw, av, y})
    if (p) CK(cudaFree(p));
  free_scratch(msc);
}

}  // namespace

void test_bf16_experts_paged() {
  std::printf("bf16_experts_paged\n");
  constexpr Bf16Kind kinds[] = {
      {"SwiGLU", FLYX_MOE_SWIGLU, false, false, false},
      {"SiTU under an expert's scale", FLYX_MOE_SITU, false, true, false},
      {"clamped SwiGLU, biased", FLYX_MOE_SWIGLU_OAI, true, false, false},
      {"GELU under an expert's scale", FLYX_MOE_GELU_TANH, false, true, false},
      {"squared ReLU without a gate", FLYX_MOE_RELU2, false, false, false},
      {"SwiGLU, gate and up apart under scales", FLYX_MOE_SWIGLU, false, true, true},
  };
  // Widths the tensor cores' pass takes (K a multiple of 32) and one it does not; groups that divide the layer's
  // experts, one expert each, and a short last one.
  constexpr Bf16Shape shapes[] = {{8, 1, 2, 256, 192}, {10, 4, 3, 256, 128}, {12, 6, 4, 136, 72}};
  for (const Bf16Kind& kind : kinds)
    for (const Bf16Shape& s : shapes)
      for (const int R : {1, 4, FLYX_MAX_ROWS, 37, 140}) bf16_groups_case(s, kind, R, true);
  for (const int R : {1, 4}) bf16_groups_case(shapes[1], kinds[2], R, false);
}

}  // namespace flyx::optest
