// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A round's experts held as bf16 rows with the CPU's workers beside the GPU (hybrid.cu, moe.cu k_hybrid_finish_bf16,
// hybrid_pool.h, cold_bf16.cpp), as moe_layer runs it (regions/layers.cpp hybrid_experts): hybrid_publish hands the
// workers part of the experts whose groups stand in host memory, the round's kernels take the other pairs through the
// groups' tables, and hybrid_wait and hybrid_finish land the workers'.  The activations, the down pairs and the round's
// sum are bit for bit those of the round run on the GPU alone, whether the workers answer in time, refuse, or never
// come (the GPU then computes the pairs itself): where an expert is computed changes no token.  That round itself is
// held to float64 by op_test_inkling2.cu and op_test_nemochonk_moe.cu, whose fused activation this file holds to it
// with moe_situ=exact as well.
#include "tests/backends/cuda/op_test.cuh"

#include <chrono>
#include <numeric>
#include <thread>

#include "backends/cuda/kernels/common/situ_exact.h"
#include "backends/cuda/runtime/offload/cold_simd.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "ops/activation/ref.h"

namespace flyx::optest {
namespace {

// n values of the device's memory as T, whose size a float's is.
template <class T>
std::vector<T> fetch(const float* p, size_t n) {
  std::vector<T> v(n);
  CK(cuda_copy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
  return v;
}

struct Shape {
  int E, G, top_k, K, I;  // G: a group's experts; a down of K rows
};
struct Kind {
  const char* name;
  float beta, linear_beta;  // SiTU's (0: SwiGLU's)
  bool scales, apart;       // a scale an expert; gate and up each a matrix of its own
};
enum class Part { gate_up, whole };          // what the workers compute of an expert
enum class End { in_time, refused, late };   // how their part ends
const char* name(End e) { return e == End::in_time ? "in time" : e == End::refused ? "refused" : "late"; }

// One projection's rows [E][N][K] and its place in a group's object.
struct Plane {
  int N = 0, K = 0;
  std::vector<uint16_t> rows;
  std::vector<float> rs;
  size_t rs_off = 0, data_off = 0;
  size_t stride() const { return size_t(N) * K * sizeof(uint16_t); }
  Plane(int E, int N_, int K_, bool scales) : N(N_), K(K_), rows(size_t(E) * N_ * K_) {
    std::normal_distribution<double> d(0.0, 1.0 / std::sqrt(double(K)));
    for (uint16_t& v : rows) v = to_bf16(d(rng));
    if (scales)
      for (int e = 0; e < E; ++e) rs.push_back(0.5f + float(rng() % 1024) / 512.f);
  }
};

// A layer's experts in groups' objects (every projection's scales, then its rows), odd groups in mapped host memory.
struct Groups {
  int E, G;
  std::vector<Plane> planes;  // gate|up, or gate then up; then down
  size_t bytes = 0;
  std::vector<uint8_t*> host;    // a group's host object, or null
  std::vector<uint8_t*> device;  // or its device object
  const uint8_t* const* bases = nullptr;
  const uint8_t* const* hosts = nullptr;
  uint8_t* cpu_ok = nullptr;

  Groups(const Shape& s, const Kind& kind) : E(s.E), G(s.G) {
    if (kind.apart) {
      planes.emplace_back(E, s.I, s.K, kind.scales);
      planes.emplace_back(E, s.I, s.K, kind.scales);
    } else {
      planes.emplace_back(E, 2 * s.I, s.K, kind.scales);
    }
    planes.emplace_back(E, s.K, s.I, kind.scales);
    const auto place = [&](size_t n) {
      const size_t at = bytes;
      bytes = (bytes + n + 255) / 256 * 256;
      return at;
    };
    for (Plane& p : planes) {
      p.rs_off = place(size_t(G) * sizeof(float));
      p.data_off = place(size_t(G) * p.stride());
    }
    std::vector<const uint8_t*> base, cpu;
    std::vector<uint8_t> ok;
    for (int e0 = 0, g = 0; e0 < E; e0 += G, ++g) {
      const int n = std::min(G, E - e0);
      std::vector<uint8_t> object(bytes, 0xff);
      for (const Plane& p : planes) {
        if (!p.rs.empty()) std::memcpy(object.data() + p.rs_off, p.rs.data() + e0, size_t(n) * sizeof(float));
        std::memcpy(object.data() + p.data_off, p.rows.data() + size_t(e0) * p.N * p.K, size_t(n) * p.stride());
      }
      ok.insert(ok.end(), size_t(n), uint8_t(g % 2));
      if (g % 2) {
        void* h = nullptr;
        CK(cudaHostAlloc(&h, bytes, cudaHostAllocMapped));
        std::memcpy(h, object.data(), bytes);
        host.push_back(static_cast<uint8_t*>(h)), device.push_back(nullptr);
        base.push_back(host.back());
      } else {
        host.push_back(nullptr), device.push_back(up_plane(object));
        base.push_back(device.back());
      }
      cpu.push_back(host.back());
    }
    bases = up_plane(base), hosts = up_plane(cpu), cpu_ok = up_plane(ok);
  }
  const Plane& down() const { return planes.back(); }
  ExpertGroupTable table(const Plane& p) const {
    ExpertGroupTable t{};
    t.group_base = bases;
    t.data_off = p.data_off, t.rs_off = p.rs_off;
    t.group_experts = G;
    t.has_rs = !p.rs.empty();
    return t;
  }
  // The matrix a table's calls are given: its shape, on no expert's rows.
  ExpertMat mat(const Plane& p) const {
    ExpertMat m{};
    m.n_experts = E;
    m.N = p.N;
    m.w = reinterpret_cast<const bf16*>(uintptr_t(64));
    if (!p.rs.empty()) m.rs = reinterpret_cast<const float*>(uintptr_t(64));
    return m;
  }
  void free() {
    for (uint8_t* p : host)
      if (p) CK(cudaFreeHost(p));
    for (uint8_t* p : device)
      if (p) CK(cudaFree(p));
    for (const void* p : std::initializer_list<const void*>{bases, hosts, cpu_ok}) CK(cudaFree(const_cast<void*>(p)));
  }
};

struct Round {
  std::vector<uint32_t> act, pairs, out;  // the pairs' activations, their down rows, the rows' sums
};

void hybrid_bf16_case(const Shape& s, const Kind& kind, int R, bool fused, Part part, End end) {
  const auto [E, G, top_k, K, I] = s;
  const int M = R * top_k;
  seed("hybrid_bf16", E, G, top_k, K, I, kind.apart, kind.scales, R, fused, int(part), int(end));
  Groups groups(s, kind);
  std::vector<int> ids;
  for (int r = 0; r < R; ++r) {
    std::vector<int> all(static_cast<size_t>(E));
    std::iota(all.begin(), all.end(), 0);
    std::shuffle(all.begin(), all.end(), rng);
    ids.insert(ids.end(), all.begin(), all.begin() + top_k);
  }
  const int* eidx = up_plane(ids);
  const float *ew = up(randv(size_t(M), 0.5)), *x = up(randv(size_t(R) * K, 1.0)), *y0 = up(randv(size_t(R) * K, 1.0));
  const MoeAct mact{kind.beta > 0 ? FLYX_MOE_SITU : FLYX_MOE_SWIGLU, kind.beta, kind.linear_beta};
  const MoeScratch sc = moe_scratch(R, top_k, E, K, I);
  float *gu = dev<float>(size_t(M) * 2 * I), *act = dev<float>(size_t(M) * I), *y = dev<float>(size_t(R) * K);

  KernelOptions options = opts(TL);
  options.moe_situ = kSituExact;
  Launch L = TL;
  L.opt = &options;
  L.round_rows = L.pass_rows = R;

  HybridPool pool(3, cold_fast_isa());
  if (end != End::refused)
    for (const uint8_t* h : groups.host)
      if (h) pool.register_readable_slab(h, groups.bytes);
  HybridMailbox layout{};
  const size_t box_bytes = hybrid_mailbox_layout(K, std::max(2 * I, K), &layout);
  void* raw = nullptr;
  CK(cudaHostAlloc(&raw, box_bytes, cudaHostAllocMapped));
  std::memset(raw, 0, box_bytes);
  auto* box = static_cast<HybridMailbox*>(raw);
  *box = layout;
  HybridVisit* visit = dev<HybridVisit>(1);
  CK(cudaMemset(visit, 0, sizeof(HybridVisit)));
  int* gpu_ids = dev<int>(size_t(M));
  if (end != End::late) pool.add(box);

  const Plane &gate = groups.planes[0], &up_plane_ = groups.planes[kind.apart ? 1 : 0], &down = groups.down();
  const ExpertGroupTable gt_gate = groups.table(gate), gt_up = groups.table(up_plane_), gt_down = groups.table(down);
  const ExpertMat m_gate = groups.mat(gate), m_up = groups.mat(up_plane_), m_down = groups.mat(down);
  const bool fuse = fused && !kind.apart;

  // The round's launches in hybrid_experts' order; hybrid: with the workers.
  const auto round = [&](bool hybrid) {
    CK(cudaMemset(gu, 0xff, size_t(M) * 2 * I * sizeof(float)));
    CK(cudaMemset(act, 0xff, size_t(M) * I * sizeof(float)));
    CK(cudaMemset(sc.down_buf, 0xff, size_t(M) * K * sizeof(float)));
    CK(cuda_copy(y, y0, size_t(R) * K * sizeof(float), cudaMemcpyDeviceToDevice));
    CK(cudaDeviceSynchronize());
    const int* take = eidx;
    const bool whole = part == Part::whole;
    if (hybrid) {
      pool.wake();
      HybridPublish a;
      a.slots = a.ids = eidx;
      a.rows = R, a.top_k = top_k, a.experts = E;
      a.cpu_ok = groups.cpu_ok;
      a.take = hybrid_share_take(700);
      a.xf = x;
      a.K = K, a.N = 2 * I, a.dtype = kColdBf16Rows;
      a.paged_group_hosts = groups.hosts, a.paged_group_experts = G;
      a.paged_gu_has_rs = !gate.rs.empty();
      a.paged_gu_data_off = gate.data_off, a.paged_gu_rs_off = gate.rs_off, a.expert_payload = gate.stride();
      if (kind.apart) {
        a.up_dtype = kColdBf16Rows;
        a.paged_up_has_rs = !up_plane_.rs.empty();
        a.paged_up_data_off = up_plane_.data_off, a.paged_up_rs_off = up_plane_.rs_off;
        a.up_expert_payload = up_plane_.stride();
      }
      if (whole) {
        a.down_dtype = kColdBf16Rows, a.down_N = K, a.I = I;
        a.situ_beta = kind.beta, a.situ_linear_beta = kind.linear_beta;
        a.paged_dn_has_rs = !down.rs.empty();
        a.paged_dn_data_off = down.data_off, a.paged_dn_rs_off = down.rs_off, a.down_expert_payload = down.stride();
      }
      a.box = box, a.box_K = box->K_max, a.box_N = box->N_max;
      a.visit = visit;
      a.ids_out = gpu_ids;
      hybrid_publish(a, L.st);
      take = gpu_ids;
    }
    const BankRange every = R > 1 ? BankRange{0, E} : BankRange{};
    int grouped = 0;
    if (kind.apart) {
      const int first = moe_bank_gate_up(x, K, m_gate, take, R, top_k, I, K, mact, false, gu, 2 * I, &sc, L, false,
                                         nullptr, every, nullptr, nullptr, &gt_gate);
      grouped = moe_bank_gate_up(x, K, m_up, take, R, top_k, I, K, mact, false, gu + I, 2 * I, &sc, L, false, nullptr,
                                 every, nullptr, nullptr, &gt_up, nullptr, first);
    } else {
      grouped = moe_bank_gate_up(x, K, m_gate, take, R, top_k, I, K, mact, fuse, fuse ? act : gu, fuse ? I : 2 * I,
                                 &sc, L, false, nullptr, every, nullptr, nullptr, &gt_gate);
    }
    const auto activate = [&] {
      if (!fuse) moe_act_rows(gu, 2 * I, I, mact, eidx, act, I, M, L.st, true);
    };
    const auto finish = [&](const Plane& p, const ExpertGroupTable& gt) {
      HybridFinish f;
      f.box = box, f.visit = visit;
      f.xf = x;
      f.N = p.N, f.I = I, f.K = p.K, f.top_k = top_k;
      f.situ_beta = kind.beta, f.situ_linear_beta = kind.linear_beta;
      f.exact_situ = true;
      f.gt = gt;
      return f;
    };
    const int wait_us = end == End::late ? 300 : 2000 * 1000;
    if (hybrid && !whole) {
      hybrid_wait(box, visit, wait_us, L.st);
      HybridFinish f = finish(gate, gt_gate);
      f.out = fuse ? act : gu, f.ld_out = fuse ? I : 2 * I;
      hybrid_finish(f, kColdBf16Rows, fuse, M, L.st);
      if (kind.apart) {
        HybridFinish u = finish(up_plane_, gt_up);
        u.out = gu + I, u.ld_out = 2 * I, u.col_off = I;
        hybrid_finish(u, kColdBf16Rows, false, M, L.st);
      }
    }
    activate();
    // (every pair's row left, as the workers' whole pairs need: the sum after them)
    const BankDispatch deferred{BankRange{0, E}, true};
    moe_bank_down(act, I, m_down, whole ? take : eidx, ew, R, top_k, K, I, y, K, true, &sc, L, nullptr,
                  whole && R > 1 ? grouped : 0, deferred, nullptr, false, &gt_down);
    if (hybrid && whole) {
      hybrid_wait(box, visit, wait_us, L.st);
      HybridFinish f = finish(gate, gt_gate);
      if (kind.apart) f.gt_up = gt_up;
      f.only_if_late = true;
      f.out = act, f.ld_out = I;
      hybrid_finish(f, kColdBf16Rows, true, M, L.st);
      HybridFinish d = finish(down, gt_down);
      d.xf = act, d.pair_rows = true;
      d.out = sc.down_buf, d.ld_out = K;
      hybrid_finish_down(d, kColdBf16Rows, M, L.st);
    }
    moe_sum_slots(sc.down_buf, ew, R, top_k, K, y, true, L.st);
    CK(cudaDeviceSynchronize());
    return Round{fetch<uint32_t>(act, size_t(M) * I), fetch<uint32_t>(sc.down_buf, size_t(M) * K),
                 fetch<uint32_t>(y, size_t(R) * K)};
  };
  const Round want = round(false), got = round(true);

  HybridVisit v{};
  CK(cuda_copy(&v, visit, sizeof(v), cudaMemcpyDeviceToHost));
  // A round may route to no expert the CPU can read: its visit is then empty, the round the GPU's alone.
  const bool any_host = std::any_of(ids.begin(), ids.end(), [&](int e) { return e / G % 2; });
  const bool state = any_host ? v.count > 0 && (v.late != 0) == (end != End::in_time) : v.count == 0;
  // (the activations of the pairs whose down the workers computed never come to the GPU)
  bool same = want.pairs == got.pairs && want.out == got.out;
  std::vector<bool> theirs(static_cast<size_t>(M), false);
  if (part == Part::whole && end == End::in_time)
    for (int q = 0; q < v.count; ++q) theirs[size_t(v.pair[q])] = true;
  for (int p = 0; p < M; ++p)
    if (!theirs[size_t(p)])
      same = same && std::equal(want.act.begin() + size_t(p) * I, want.act.begin() + size_t(p + 1) * I,
                                got.act.begin() + size_t(p) * I);
  const bool real = std::all_of(want.pairs.begin(), want.pairs.end(),
                                [](uint32_t u) { return (u & 0x7f800000u) != 0x7f800000u; });
  const bool ok = same && state && real;
  std::printf("  %-4s bf16 experts and the CPU, %s, K %d, I %d, %d row%s, %s%s, %s: %d of %d pairs the CPU's%s%s\n",
              ok ? "ok" : "FAIL", kind.name, K, I, R, R > 1 ? "s" : "", part == Part::whole ? "whole pairs" : "gate|up",
              fuse ? ", fused" : "", name(end), end == End::in_time ? v.count : 0, M, same ? "" : " (other bits)",
              state ? "" : " (another end)");
  g_fail += !ok;

  if (end != End::late) pool.remove(box);
  groups.free();
  CK(cudaFreeHost(raw));
  for (const void* p : std::initializer_list<const void*>{eidx, ew, x, y0, gu, act, y, visit, gpu_ids})
    CK(cudaFree(const_cast<void*>(p)));
  free_scratch(sc);
}

// The fused activation of the round's bf16 kernels under moe_situ=exact: the unfused rows' (situ_exact.h's), a value at
// a time, on a round of one row and a grouped one.
void exact_activation_case(const Kind& kind, int R) {
  const Shape s{8, 4, 2, 256, 192};
  const auto [E, G, top_k, K, I] = s;
  const int M = R * top_k;
  seed("hybrid_bf16_exact", kind.beta > 0, R);
  Groups groups(s, kind);
  std::vector<int> ids;
  for (int p = 0; p < M; ++p) ids.push_back((p * 3 + p / top_k) % E);
  const int* eidx = up_plane(ids);
  const float* x = up(randv(size_t(R) * K, 2.0));
  const MoeAct mact{kind.beta > 0 ? FLYX_MOE_SITU : FLYX_MOE_SWIGLU, kind.beta, kind.linear_beta};
  const MoeScratch sc = moe_scratch(R, top_k, E, K, I);
  float *gu = dev<float>(size_t(M) * 2 * I), *act = dev<float>(size_t(M) * I);
  KernelOptions options = opts(TL);
  options.moe_situ = kSituExact;
  Launch L = TL;
  L.opt = &options;
  L.round_rows = L.pass_rows = R;
  const ExpertGroupTable gt = groups.table(groups.planes[0]);
  const ExpertMat m = groups.mat(groups.planes[0]);
  for (const bool fuse : {false, true})
    moe_bank_gate_up(x, K, m, eidx, R, top_k, I, K, mact, fuse, fuse ? act : gu, fuse ? I : 2 * I, &sc, L, false,
                     nullptr, BankRange{}, nullptr, nullptr, &gt);
  CK(cudaDeviceSynchronize());
  const auto raw = fetch<float>(gu, size_t(M) * 2 * I), got = fetch<float>(act, size_t(M) * I);
  bool same = true;
  double worst = 0.0;
  for (int p = 0; p < M; ++p)
    for (int c = 0; c < I; ++c) {
      const float g = raw[size_t(p) * 2 * I + c], u = raw[size_t(p) * 2 * I + I + c], a = got[size_t(p) * I + c];
      const float want = situ_exact::situ(g, u, kind.beta, kind.linear_beta);
      same = same && std::memcmp(&a, &want, 4) == 0;
      const double exact = kind.beta > 0 ? ops::situ(double(g), double(u), double(kind.beta), double(kind.linear_beta))
                                         : ops::silu(double(g)) * double(u);
      if (exact != 0.0) worst = std::max(worst, std::fabs(double(a) - exact) / std::fabs(exact));
    }
  const bool ok = same && worst < 1e-6;
  std::printf("  %-4s bf16 round's fused %s, exact, %d row%s: situ_exact.h's bits, %.1e of float64\n",
              ok ? "ok" : "FAIL", kind.name, R, R > 1 ? "s" : "", worst);
  g_fail += !ok;
  groups.free();
  for (const void* p : std::initializer_list<const void*>{eidx, x, gu, act}) CK(cudaFree(const_cast<void*>(p)));
  free_scratch(sc);
}

}  // namespace

void test_hybrid_bf16() {
  std::printf("hybrid_bf16\n");
  constexpr Kind kinds[] = {
      {"SwiGLU", 0.f, 0.f, false, false},
      {"SiTU under an expert's scale", 6.f, 8.f, true, false},
      {"SwiGLU, gate and up apart under scales", 0.f, 0.f, true, true},
  };
  // Widths of whole blocks of 256 and of a part of one; groups that divide the layer's experts and a short last one.
  constexpr Shape shapes[] = {{12, 2, 3, 512, 256}, {10, 4, 4, 416, 288}};
  for (const Kind& kind : kinds)
    for (const Shape& s : shapes)
      for (const int R : {1, 3, FLYX_MAX_ROWS})
        for (const Part part : {Part::gate_up, Part::whole})
          for (const End end : {End::in_time, End::refused, End::late}) hybrid_bf16_case(s, kind, R, true, part, end);
  for (const Part part : {Part::gate_up, Part::whole})
    hybrid_bf16_case(shapes[1], kinds[1], 4, false, part, End::in_time);
  for (const Kind& kind : {kinds[0], kinds[1]})
    for (const int R : {1, 4}) exact_activation_case(kind, R);
}

}  // namespace flyx::optest
