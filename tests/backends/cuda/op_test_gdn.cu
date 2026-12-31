// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Kernel tests: gated delta nets: the round kernel, the chunked prefill recurrence, the grouped conv.
#include <atomic>
#include <chrono>
#include <thread>

#include "tests/backends/cuda/op_test.cuh"
#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/gdn_prefill_fast.cuh"
#include "backends/cuda/kernels/gemm_i8_row_tma.cuh"
#include "backends/cuda/kernels/hc_prefill_fast.cuh"
#include "ops/attention/kv_nvfp4.h"
#include "ops/attention/ref.h"
#include "ops/dtype/ref.h"
#include "ops/ple/ref.h"
#include "ops/qsa/ref.h"
#include "ops/qsa/store.h"

namespace flyx::optest {

template <class T>
static T* upload_values(const T* values, size_t n) {
  T* result = dev<T>(n);
  CK(cuda_copy(result, values, n * sizeof(T), cudaMemcpyHostToDevice));
  return result;
}

// The precision of a test's index keys: float32, or in a release build, whose QSA has no other, FP8.
constexpr int kTestKeys = kEveryKernel ? kIndexFp32 : kIndexFp8;

// Whether this build scores an indexer's keys of this shape and precision (tc: on the tensor cores too).
static bool scores_index(int heads, int dim, int prec, bool tc = false) {
  const char* names[3] = {"fp32", "fp16", "fp8"};
  return kernels_fit(index_fits(heads, dim) && index_prec_fits(prec, false) &&
                         (!tc || kEveryKernel || (heads == 4 && dim == 128)),
                     "QSA index, " + std::to_string(heads) + " x " + std::to_string(dim) + ", " + names[prec] +
                         " keys" + (tc ? " on tensor cores" : ""));
}

static IndexCache make_index_cache(int max_groups, int raw_ring, int dim, int prec = kTestKeys) {
  IndexCache c{};
  c.max_groups = max_groups;
  c.raw_ring = raw_ring;
  c.prec = prec;
  const size_t n = size_t(max_groups) * dim;
  if (prec == kIndexFp32) c.groups = dev<float>(n);
  else if (prec == kIndexFp16) c.groups = dev<uint16_t>(n);
  else {
    c.groups = dev<uint8_t>(n);
    c.group_scales = dev<float>(max_groups);
  }
  c.raw = dev<float>(size_t(raw_ring) * (dim + 3));
  return c;
}

static void upload_index_prefix(const SparseIndex& ix, const IndexCache& cache, const std::vector<float>& raw_keys,
                                int base, const int* coords = nullptr) {
  const int chunk = std::max(ix.group, std::min(2048, cache.raw_ring / 2));
  std::vector<float> packed(size_t(chunk) * (ix.heads + 1) * ix.dim, 0.f);
  float* d_packed = dev<float>(packed.size());
  for (int off = 0; off < base; off += chunk) {
    const int take = std::min(chunk, base - off);
    for (int r = 0; r < take; ++r) {
      std::copy_n(&raw_keys[size_t(off + r) * ix.dim], ix.dim,
                  &packed[(size_t(r) * (ix.heads + 1) + ix.heads) * ix.dim]);
    }
    CK(cuda_copy(d_packed, packed.data(), size_t(take) * (ix.heads + 1) * ix.dim * sizeof(float),
                 cudaMemcpyHostToDevice));
    SparseIndex part = ix;
    part.rope.pos_3d = coords ? coords + size_t(off) * 3 : nullptr;
    index_keys(part, d_packed, cache, take, params(off), 0);
  }
  CK(cudaDeviceSynchronize());
}

static const char* kv_fmt_tag(kv_storage::KvFormat fmt) {
  return fmt == kv_storage::KvFormat::nvfp4 ? "NVFP4" : fmt == kv_storage::KvFormat::fp8 ? "FP8" : "FP16";
}

struct TestKv {
  KvRef ref{};
  Vec kvals, vvals;
  std::vector<uint8_t> kc, vc;
  std::vector<float> ks, vs;
  std::vector<uint16_t> kh, vh;
  kv_storage::KvFormat fmt = kv_storage::KvFormat::binary16;
  bool fp8 = false;
};

static TestKv make_test_kv(int positions, int nkv, int hd, kv_storage::KvFormat fmt, int zero_scale_rows = 0) {
  using kv_storage::KvFormat;
  TestKv out;
  out.fmt = fmt;
  out.fp8 = fmt == KvFormat::fp8;
  out.ref.fmt = fmt;
  const size_t n = size_t(positions) * nkv * hd;
  out.kvals = randv(n);
  out.vvals = randv(n);
  if (fmt == KvFormat::nvfp4) {
    const size_t row = size_t(kv_storage::row_bytes(nkv, hd, KvFormat::nvfp4));
    out.kc.resize(size_t(positions) * row);
    out.vc.resize(size_t(positions) * row);
    out.ks.resize(size_t(positions) * nkv);
    out.vs.resize(size_t(positions) * nkv);
    std::vector<float> kf(size_t(nkv) * hd), vf(size_t(nkv) * hd);
    for (int p = 0; p < positions; ++p) {
      for (size_t i = 0; i < kf.size(); ++i) {
        kf[i] = float(out.kvals[size_t(p) * kf.size() + i]);
        vf[i] = p < zero_scale_rows ? 0.f : float(out.vvals[size_t(p) * vf.size() + i]);
      }
      ops::kv_nvfp4_pack(kf.data(), nkv, hd, out.kc.data() + size_t(p) * row, out.ks.data() + size_t(p) * nkv);
      ops::kv_nvfp4_pack(vf.data(), nkv, hd, out.vc.data() + size_t(p) * row, out.vs.data() + size_t(p) * nkv);
      if (p < zero_scale_rows) std::fill_n(out.vs.data() + size_t(p) * nkv, nkv, 0.f);
      ops::kv_nvfp4_unpack(out.kc.data() + size_t(p) * row, out.ks.data() + size_t(p) * nkv, nkv, hd,
                           out.kvals.data() + size_t(p) * kf.size());
      ops::kv_nvfp4_unpack(out.vc.data() + size_t(p) * row, out.vs.data() + size_t(p) * nkv, nkv, hd,
                           out.vvals.data() + size_t(p) * vf.size());
    }
    out.ref.k = upload_values(out.kc.data(), out.kc.size());
    out.ref.v = upload_values(out.vc.data(), out.vc.size());
    out.ref.ks = upload_values(out.ks.data(), out.ks.size());
    out.ref.vs = upload_values(out.vs.data(), out.vs.size());
  } else if (fmt == KvFormat::fp8) {
    out.kc.resize(n);
    out.vc.resize(n);
    out.ks.resize(size_t(positions) * nkv);
    out.vs.resize(size_t(positions) * nkv);
    std::uniform_int_distribution<int> code(0, 0x7e);
    std::uniform_real_distribution<double> scale(0.01, 0.02);
    for (size_t i = 0; i < out.ks.size(); ++i) out.ks[i] = float(scale(rng)), out.vs[i] = float(scale(rng));
    std::fill_n(out.vs.begin(), size_t(zero_scale_rows) * nkv, 0.f);
    for (size_t i = 0; i < n; ++i) {
      out.kc[i] = uint8_t(code(rng) | (rng() & 1 ? 0x80 : 0));
      out.vc[i] = uint8_t(code(rng) | (rng() & 1 ? 0x80 : 0));
      out.kvals[i] = ops::e4m3_to_double(out.kc[i]) * out.ks[i / hd];
      out.vvals[i] = ops::e4m3_to_double(out.vc[i]) * out.vs[i / hd];
    }
    out.ref.k = upload_values(out.kc.data(), n);
    out.ref.v = upload_values(out.vc.data(), n);
    out.ref.ks = upload_values(out.ks.data(), out.ks.size());
    out.ref.vs = upload_values(out.vs.data(), out.vs.size());
  } else {
    round_f16(out.kvals);
    round_f16(out.vvals);
    out.kh.resize(n);
    out.vh.resize(n);
    for (size_t i = 0; i < n; ++i) out.kh[i] = to_f16(out.kvals[i]), out.vh[i] = to_f16(out.vvals[i]);
    out.ref.k = upload_values(out.kh.data(), n);
    out.ref.v = upload_values(out.vh.data(), n);
  }
  return out;
}

static TestKv make_test_kv(int positions, int nkv, int hd, bool fp8, int zero_scale_rows = 0) {
  return make_test_kv(positions, nkv, hd, fp8 ? kv_storage::KvFormat::fp8 : kv_storage::KvFormat::binary16,
                      zero_scale_rows);
}

// A QSA cache's device cells as qsa_cache.cu lays them out (QsaCache, KvRef::slot_of), holding the positions of `tkv`
// that rows [base, base + rows) read with the groups `selected` names: the positions below `sink` in place
// (group_to_slot g * group); the selected groups past sink and before the ring's window in turn in shuffled slots
// (group_to_slot >= 0) and in shuffled spill cells (`far`, group_to_slot <= -2); the `window` positions before base
// and the rows' own in the ring (group_to_slot -1, KvRef::slot_of); every other cell NaN (FP8 scales too), so that a
// read of a wrong cell shows.
struct QsaCells {
  KvRef kv, far;
  int* map = nullptr;
  int slotted = 0, spilled = 0, ringed = 0;  // the selected groups past sink: in slots, in spill, in the ring
};

static QsaCells qsa_cells(const TestKv& tkv, int nkv, int hd, int group, int sink, int window, int base, int rows,
                          const std::vector<int>& selected) {
  const int positions = base + rows, ring_lo = std::max(sink, base - window);
  std::vector<int> map(size_t(positions / group + 1), -1), slotted, spilled;
  std::vector<char> seen(map.size(), 0);
  for (int g = 0; (g + 1) * group <= sink; ++g) map[size_t(g)] = g * group;
  QsaCells out;
  for (int g : selected) {
    if ((g + 1) * group <= sink || seen[size_t(g)]) continue;
    seen[size_t(g)] = 1;
    if (g * group >= ring_lo) ++out.ringed;
    else (slotted.size() <= spilled.size() ? slotted : spilled).push_back(g);
  }
  out.slotted = int(slotted.size());
  out.spilled = int(spilled.size());
  // Two slots no group holds; the ring as the cache sizes its tail: the window, the rows and two groups.
  const int slots = out.slotted + 2, tail = window + rows + 2 * group;
  const int cells = sink + slots * group + tail, far_cells = std::max(out.spilled, 1) * group;
  std::vector<int> slot_order(static_cast<size_t>(slots)), spill_order(static_cast<size_t>(std::max(out.spilled, 1)));
  for (size_t i = 0; i < slot_order.size(); ++i) slot_order[i] = int(i);
  for (size_t i = 0; i < spill_order.size(); ++i) spill_order[i] = int(i);
  std::shuffle(slot_order.begin(), slot_order.end(), rng);
  std::shuffle(spill_order.begin(), spill_order.end(), rng);
  for (size_t i = 0; i < slotted.size(); ++i) map[size_t(slotted[i])] = sink + slot_order[i] * group;
  for (size_t i = 0; i < spilled.size(); ++i) map[size_t(spilled[i])] = -2 - spill_order[i] * group;
  out.kv.ring = cells;
  out.kv.sink = sink;
  out.kv.ring_pad = slots * group;
  out.kv.fmt = tkv.fmt;
  out.far.fmt = tkv.fmt;
  const bool scaled = tkv.fmt != kv_storage::KvFormat::binary16;
  const size_t bytes = size_t(kv_storage::row_bytes(nkv, hd, tkv.fmt));
  auto nan_cells = [&](int n) {  // e4m3 / NVFP4 block-scale 0x7f, binary16 0x7e00
    std::vector<uint8_t> b(size_t(n) * bytes);
    for (size_t i = 0; i < b.size(); ++i) b[i] = scaled ? 0x7f : (i % 2 ? 0x7e : 0x00);
    return b;
  };
  std::vector<uint8_t> k = nan_cells(cells), v = k, fk = nan_cells(far_cells), fv = fk;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> ks(size_t(cells) * nkv, nan), vs = ks, fks(size_t(far_cells) * nkv, nan), fvs = fks;
  const uint8_t* kp = scaled ? tkv.kc.data() : reinterpret_cast<const uint8_t*>(tkv.kh.data());
  const uint8_t* vp = scaled ? tkv.vc.data() : reinterpret_cast<const uint8_t*>(tkv.vh.data());
  auto put = [&](int p, int cell, bool in_far) {
    std::memcpy((in_far ? fk : k).data() + size_t(cell) * bytes, kp + size_t(p) * bytes, bytes);
    std::memcpy((in_far ? fv : v).data() + size_t(cell) * bytes, vp + size_t(p) * bytes, bytes);
    if (scaled) {
      std::copy_n(&tkv.ks[size_t(p) * nkv], nkv, &(in_far ? fks : ks)[size_t(cell) * nkv]);
      std::copy_n(&tkv.vs[size_t(p) * nkv], nkv, &(in_far ? fvs : vs)[size_t(cell) * nkv]);
    }
  };
  for (int p = 0; p < sink; ++p) put(p, p, false);
  for (int g : slotted)
    for (int j = 0; j < group; ++j) put(g * group + j, map[size_t(g)] + j, false);
  for (int g : spilled)
    for (int j = 0; j < group; ++j) put(g * group + j, -2 - map[size_t(g)] + j, true);
  for (int p = ring_lo; p < positions; ++p) put(p, out.kv.slot_of(p), false);
  out.kv.k = upload_values(k.data(), k.size());
  out.kv.v = upload_values(v.data(), v.size());
  out.far.k = upload_values(fk.data(), fk.size());
  out.far.v = upload_values(fv.data(), fv.size());
  if (scaled) {
    out.kv.ks = upload_values(ks.data(), ks.size());
    out.kv.vs = upload_values(vs.data(), vs.size());
    out.far.ks = upload_values(fks.data(), fks.size());
    out.far.vs = upload_values(fvs.data(), fvs.size());
  }
  out.map = upload_values(map.data(), map.size());
  return out;
}

static void narrow_sparse_index() {
  constexpr int R = 13, D = 32, G = 4, Q = 2;
  if (!scores_index(Q, D, kIndexFp32)) return;
  seed("sparse index", R, D);
  Vec packed = randv(R * (Q + 1) * D), q(R * D, 0), values = randv(R * D), expected(R * D);
  round_f16(values);
  auto* ones = up(Vec(D, 1));
  SparseIndex ix{D, Q, G, 2, 0, 10000.0, {}, ones, ones, 1e-6f, 0.f};
  KvRef kv{};
  kv.k = up_f16(q);
  kv.v = up_f16(values);
  float* out = dev<float>(R * D);
  IndexCache cache = make_index_cache(8, 16, D, kIndexFp32);
  auto* p = params(0);
  indexed_attention(ix, up(packed), cache, dev<float>(kIndexTile * 5), 5, dev<int>(kIndexTile * 2), up(q), kv, 1, 1, D,
                    nullptr, 0, out, R, p, nullptr, 0);
  for (int r = 0; r < R; ++r) {
    const int groups = (r + 1) / G;
    Vec nq(Q * D), pooled(D), scores(groups), weights(D, 1);
    for (int h = 0; h < Q; ++h)
      ops::rmsnorm(&packed[(r * (Q + 1) + h) * D], weights.data(), D, 1e-6, 0, nq.data() + h * D);
    for (int g = 0; g < groups; ++g) {
      std::fill(pooled.begin(), pooled.end(), 0);
      for (int j = 0; j < G; ++j)
        for (int d = 0; d < D; ++d) pooled[d] += packed[((g * G + j) * (Q + 1) + Q) * D + d] / G;
      ops::rmsnorm(pooled.data(), weights.data(), D, 1e-6, 0, pooled.data());
      scores[g] = ops::qsa_score(nq.data(), pooled.data(), Q, D);
    }
    const auto pos = ops::qsa_positions(scores, r + 1, G, 2 * G);
    for (int t : pos)
      for (int d = 0; d < D; ++d) expected[r * D + d] += values[t * D + d] / pos.size();
  }
  expect("sparse selected values", down(out, R * D), expected, 2e-6);

  // compact_index across a group boundary: base = 2 (positions 0, 1 already in raw), tree writes rows 2..5 and accepts
  // taken = {0, 2, 3} -> committed positions become 2, 3, 4, completing group 0 (0, 1, 2, 3) and materializing it.
  IndexCache c2 = make_index_cache(8, 16, D, kIndexFp32);
  Vec pre = randv(2 * (Q + 1) * D), trows = randv(4 * (Q + 1) * D);
  index_keys(ix, up(pre), c2, 2, params(0), 0);
  TreeRows tree{};
  tree.n = 4;
  tree.n_taken = 2;
  tree.depth[0] = 0;
  tree.depth[1] = 1;
  tree.depth[2] = 1;
  tree.depth[3] = 2;
  tree.taken[0] = 0;
  tree.taken[1] = 2;
  tree.taken[2] = 3;
  TreeRows* dtree = upload_values(&tree, 1);
  DevParams hp2{};
  hp2.position = 2;
  hp2.start = 2;
  DevParams* p2 = upload_values(&hp2, 1);
  qsa_write_index(ix, up(trows), c2, 4, p2, dtree, 0);
  const auto before = down(c2.raw, size_t(c2.raw_ring) * (D + 3));
  compact_index(ix, c2, p2, dtree, 0);
  const auto after = down(c2.raw, size_t(c2.raw_ring) * (D + 3));
  bool compact_ok = true;
  for (int r = 0; r < 3; ++r)
    for (int d = 0; d < D; ++d)
      if (before[size_t((2 + tree.taken[r]) % c2.raw_ring) * (D + 3) + d] !=
          after[size_t((2 + r) % c2.raw_ring) * (D + 3) + d])
        compact_ok = false;
  std::printf("  %-4s compact_index raw ring rows\n", compact_ok ? "ok" : "FAIL");
  if (!compact_ok) ++g_fail;
  Vec want_g0(D, 0.0), w1(D, 1.0);
  for (int d = 0; d < D; ++d) {
    want_g0[d] = (pre[(0 * (Q + 1) + Q) * D + d] + pre[(1 * (Q + 1) + Q) * D + d] +
                  trows[(tree.taken[0] * (Q + 1) + Q) * D + d] + trows[(tree.taken[1] * (Q + 1) + Q) * D + d]) /
                 G;
  }
  ops::rmsnorm(want_g0.data(), w1.data(), D, 1e-6, 0, want_g0.data());
  expect("compact_index materialized group 0", down(static_cast<const float*>(c2.groups), D), want_g0, 2e-6);
}

void test_sparse_index() {
  std::printf("sparse index\n");
  narrow_sparse_index();

  // Multi-row qsa_write_index (k_write_index_pass parallelized across dim3(heads+1, gy)) + PDL chaining across
  // qsa_write_index / qsa_score_groups / qsa_select_groups: 0-ULP bit-exact vs R = 1 across R = 1, 8, 16, 64, 256.
  {
    constexpr int wD = 128, wQ = 4, wG = 4, wKeep = 8, wRot = 64, wBase = 41, wRing = 32, wMaxG = 128, wMaxR = 256;
    seed("qsa_write_index_pass_gate4", wD, wQ, wMaxR);
    Vec w_qn = randv(wD, 0.5), w_kn = randv(wD, 0.5);
    float* d_wqn = up(w_qn);
    float* d_wkn = up(w_kn);
    MRoPE w_mr{};
    w_mr.interleaved = 1;
    w_mr.sec[0] = 11;
    w_mr.sec[1] = 11;
    w_mr.sec[2] = 10;
    SparseIndex wix{wD, wQ, wG, wKeep, wRot, 1e7, w_mr, d_wqn, d_wkn, 1e-6f, 1.f};
    const size_t row_elems = size_t(wQ + 1) * wD;
    Vec pre_rows = randv(size_t(wBase) * row_elems), test_rows = randv(size_t(wMaxR) * row_elems);
    float* d_pre_in = up(pre_rows);
    float* d_test_in = up(test_rows);

    IndexCache c_pre = make_index_cache(wMaxG, wRing, wD, kIndexFp8);
    for (int r = 0; r < wBase; ++r) {
      DevParams* pr = params(r);
      qsa_write_index(wix, d_pre_in + size_t(r) * row_elems, c_pre, 1, pr, nullptr, 0);
      CK(cudaFree(pr));
    }

    // Build R = 1 single-row reference across all 256 rows and capture raw-ring snapshots at each tested width.
    IndexCache c_ref = make_index_cache(wMaxG, wRing, wD, kIndexFp8);
    const size_t grp_bytes = size_t(wMaxG) * wD;
    const size_t raw_floats = size_t(wRing) * (wD + 3);
    CK(cuda_copy(c_ref.groups, c_pre.groups, grp_bytes, cudaMemcpyDeviceToDevice));
    CK(cuda_copy(c_ref.group_scales, c_pre.group_scales, size_t(wMaxG) * sizeof(float), cudaMemcpyDeviceToDevice));
    CK(cuda_copy(c_ref.raw, c_pre.raw, raw_floats * sizeof(float), cudaMemcpyDeviceToDevice));
    float* d_proj_ref = dev<float>(size_t(wMaxR) * row_elems);
    CK(cuda_copy(d_proj_ref, d_test_in, size_t(wMaxR) * row_elems * sizeof(float), cudaMemcpyDeviceToDevice));
    const int widths[5] = {1, 8, 16, 64, 256};
    std::vector<std::vector<uint32_t>> raw_snaps(5);
    for (int r = 0; r < wMaxR; ++r) {
      DevParams* pr = params(wBase + r);
      qsa_write_index(wix, d_proj_ref + size_t(r) * row_elems, c_ref, 1, pr, nullptr, 0);
      CK(cudaFree(pr));
      for (int wi = 0; wi < 5; ++wi) {
        if (r + 1 == widths[wi]) {
          CK(cudaDeviceSynchronize());
          raw_snaps[wi].resize(raw_floats);
          CK(cuda_copy(raw_snaps[wi].data(), c_ref.raw, raw_floats * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        }
      }
    }
    CK(cudaDeviceSynchronize());
    std::vector<uint32_t> h_proj_ref(size_t(wMaxR) * row_elems), h_sc_ref(wMaxG);
    std::vector<uint8_t> h_grp_ref(grp_bytes);
    CK(cuda_copy(h_proj_ref.data(), d_proj_ref, h_proj_ref.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cuda_copy(h_grp_ref.data(), c_ref.groups, grp_bytes, cudaMemcpyDeviceToHost));
    CK(cuda_copy(h_sc_ref.data(), c_ref.group_scales, size_t(wMaxG) * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    IndexCache c_got = make_index_cache(wMaxG, wRing, wD, kIndexFp8);
    float* d_proj_got = dev<float>(size_t(wMaxR) * row_elems);
    const int sc_stride = wMaxG;
    float* d_scores_a = dev<float>(size_t(16) * sc_stride);
    float* d_scores_b = dev<float>(size_t(16) * sc_stride);
    int* d_sel_a = dev<int>(size_t(16) * wKeep);
    int* d_sel_b = dev<int>(size_t(16) * wKeep);
    DevParams* p_base = params(wBase);
    KernelOptions ko_pdl = opts(TL);
    ko_pdl.pdl = true;
    Launch L_pdl = TL;
    L_pdl.opt = &ko_pdl;

    for (int wi = 0; wi < 5; ++wi) {
      const int nr = widths[wi];
      for (bool use_pdl : {false, true}) {
        CK(cuda_copy(c_got.groups, c_pre.groups, grp_bytes, cudaMemcpyDeviceToDevice));
        CK(cuda_copy(c_got.group_scales, c_pre.group_scales, size_t(wMaxG) * sizeof(float), cudaMemcpyDeviceToDevice));
        CK(cuda_copy(c_got.raw, c_pre.raw, raw_floats * sizeof(float), cudaMemcpyDeviceToDevice));
        CK(cuda_copy(d_proj_got, d_test_in, size_t(nr) * row_elems * sizeof(float), cudaMemcpyDeviceToDevice));
        qsa_write_index(wix, d_proj_got, c_got, nr, p_base, nullptr, 0, use_pdl ? &L_pdl : nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<uint32_t> h_proj_got(size_t(nr) * row_elems), h_raw_got(raw_floats), h_sc_got(wMaxG);
        std::vector<uint8_t> h_grp_got(grp_bytes);
        CK(cuda_copy(h_proj_got.data(), d_proj_got, h_proj_got.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CK(cuda_copy(h_raw_got.data(), c_got.raw, raw_floats * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CK(cuda_copy(h_grp_got.data(), c_got.groups, grp_bytes, cudaMemcpyDeviceToHost));
        CK(cuda_copy(h_sc_got.data(), c_got.group_scales, size_t(wMaxG) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        const int g_end = (wBase + nr) / wG;
        const bool proj_ok = std::equal(h_proj_got.begin(), h_proj_got.end(), h_proj_ref.begin());
        const bool grp_ok = std::equal(h_grp_got.begin(), h_grp_got.begin() + size_t(g_end) * wD, h_grp_ref.begin()) &&
                            std::equal(h_sc_got.begin(), h_sc_got.begin() + g_end, h_sc_ref.begin());
        const bool raw_ok = (h_raw_got == raw_snaps[wi]);
        const bool ok = proj_ok && grp_ok && raw_ok;
        char msg[128];
        std::snprintf(msg, sizeof(msg), "qsa_write_index pass R=%d pdl=%d == R=1 bit-exact", nr, int(use_pdl));
        std::printf("  %-4s %-48s\n", ok ? "ok" : "FAIL", msg);
        if (!ok) ++g_fail;
      }
      if (nr <= 16) {
        qsa_score_and_select(wix, d_proj_got, c_got, 0, nr, d_scores_a, sc_stride, d_sel_a, p_base, nullptr, 0, false,
                             nullptr, nullptr);
        qsa_score_and_select(wix, d_proj_got, c_got, 0, nr, d_scores_b, sc_stride, d_sel_b, p_base, nullptr, 0, false,
                             nullptr, &L_pdl);
        CK(cudaDeviceSynchronize());
        std::vector<uint32_t> sa(size_t(nr) * sc_stride), sb(size_t(nr) * sc_stride);
        CK(cuda_copy(sa.data(), d_scores_a, sa.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CK(cuda_copy(sb.data(), d_scores_b, sb.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        const auto ia = down_i(d_sel_a, size_t(nr) * wKeep), ib = down_i(d_sel_b, size_t(nr) * wKeep);
        bool ss_ok = true;
        for (int r = 0; r < nr; ++r) {
          const int ng = (wBase + r + 1) / wG;
          if (ng > wKeep) {
            for (int g = 0; g < ng; ++g)
              if (sa[size_t(r) * sc_stride + g] != sb[size_t(r) * sc_stride + g]) ss_ok = false;
          }
          const int cnt = std::min(wKeep, ng);
          for (int k = 0; k < cnt; ++k)
            if (ia[size_t(r) * wKeep + k] != ib[size_t(r) * wKeep + k]) ss_ok = false;
        }
        char msg[128];
        std::snprintf(msg, sizeof(msg), "qsa_score_and_select R=%d pdl==non-pdl bit-exact", nr);
        std::printf("  %-4s %-48s\n", ss_ok ? "ok" : "FAIL", msg);
        if (!ss_ok) ++g_fail;
      }
    }

    for (void* ptr : std::initializer_list<void*>{d_wqn, d_wkn, d_pre_in, d_test_in, d_proj_ref, d_proj_got,
                                                c_pre.groups, c_pre.group_scales, c_pre.raw, c_ref.groups,
                                                c_ref.group_scales, c_ref.raw, c_got.groups, c_got.group_scales,
                                                c_got.raw, d_scores_a, d_scores_b, d_sel_a, d_sel_b, p_base})
      if (ptr) CK(cudaFree(ptr));
  }
}

// Full Qwen4 shape (indexer heads 4 x 128, attention 16 x 256 over 2 K/V heads, groups of 4), 16 groups kept, at
// 20000 positions (5000 groups, 1-stage select) or, rotary, with Qwen4's rotary (64 of the 128 dims, interleaved
// sections [11, 11, 10]) at 66000 positions (16500 groups > 8192 and > kQsaSelectSplitMin = 16384, exercising both
// multi-pass scoring and 2-stage chunked select). Ten groups' keys point along the queries and three nearly so (scores
// above zero), the rest against them (ReLU: exactly zero), so the kept set is the thirteen and the three earliest of
// the zeros, tied: the groups each row keeps (in order), its scores, its outputs against float64 ops/qsa/ref.h, and
// bit-exact group_to_slot indirection. Binary16, FP8, or NVFP4 KV.
void test_sparse_index_wide(kv_storage::KvFormat fmt, bool rotary, bool yarn) {
  constexpr int R = 3, D = 128, G = 4, Q = 4, keep = 16, nh = 16, nkv = 2, hd = 256;
  const int base = rotary ? 66000 : 20000, positions = base + R, groups = positions / G;
  const int rot = rotary ? 64 : 0, sec[3] = {11, 11, 10};
  const double theta = yarn ? 10000.0 : 10000000.0;
  seed("sparse index wide", int(fmt), rotary, yarn);
  Vec query = randv(Q * D);
  for (double& x : query) x = double(float(x));  // as the kernel reads it
  Vec nq(Q * D), toward(D, 0.0), weights(D, 1.0);
  for (int h = 0; h < Q; ++h) ops::rmsnorm(&query[h * D], weights.data(), D, 1e-6, 0, nq.data() + h * D);
  for (int h = 0; h < Q; ++h)
    for (int d = rot; d < D; ++d) toward[d] += nq[h * D + d];
  const std::vector<int> high =
      rotary ? std::vector<int>{3, 777, 2500, 4999, 8192, 9001, 12345, 16383, 16384, 16499}
             : std::vector<int>{3, 777, 1234, 2500, 2501, 3999, 4000, 4500, 4998, 4999};
  const std::vector<int> near = rotary ? std::vector<int>{10, 8500, 16400} : std::vector<int>{10, 2222, 4444};
  std::vector<Vec> raw(groups);
  for (int g = 0; g < groups; ++g) {
    raw[g] = toward;
    if (std::find(near.begin(), near.end(), g) != near.end()) {
      const Vec noise = randv(D, 0.05);
      for (int d = 0; d < D; ++d) raw[g][d] += noise[d];
    } else if (std::find(high.begin(), high.end(), g) == high.end()) {
      for (double& x : raw[g]) x = -x;
    }
  }
  std::vector<float> raw_keys(size_t(base) * D, 0.f);
  Vec packed(size_t(R) * (Q + 1) * D);
  const Vec small = randv(size_t(base) * rot, 0.05);
  for (int t = 0; t < base; ++t)
    for (int d = 0; d < D; ++d)
      raw_keys[size_t(t) * D + d] = float(d < rot ? small[size_t(t) * rot + d] : raw[t / G][d]);
  for (int r = 0; r < R; ++r) {
    for (int i = 0; i < Q * D; ++i) packed[size_t(r) * (Q + 1) * D + i] = query[i];
    for (int d = 0; d < D; ++d) packed[(size_t(r) * (Q + 1) + Q) * D + d] = toward[d];
  }
  const Vec q = randv(R * nh * hd, 1.0), gate = randv(R * nh * hd);
  const TestKv tkv = make_test_kv(positions, nkv, hd, fmt);
  // Give each uneven [11, 11, 10] MRoPE section a distinct coordinate in the prefix and new rows.
  auto coord = [](int t, int a) {
    return a == 0 ? t : (a == 1 ? (t % 37) * 3 + 5 : (t % 29) * 7 + 11);
  };
  const int* coords = nullptr;
  auto* ones = up(Vec(D, 1));
  flyx_rope_yarn yarn_abi{};
  if (yarn) {
    yarn_abi.factor = 4.0f;
    yarn_abi.orig_ctx = 256;
    yarn_abi.truncate = 1;
    yarn_abi.beta_fast = 32.0f;
    yarn_abi.beta_slow = 1.0f;
    yarn_abi.ext_factor = 1.0f;
  }
  MRoPE mrope{};
  if (rotary) {
    std::vector<int> pos3d(size_t(positions) * 3);
    for (int t = 0; t < positions; ++t)
      for (int a = 0; a < 3; ++a) pos3d[size_t(t) * 3 + a] = coord(t, a);
    coords = upload_values(pos3d.data(), pos3d.size());
    mrope = MRoPE{{sec[0], sec[1], sec[2]}, 1, coords + size_t(base) * 3, RopeYaRN::from(yarn_abi)};
  }
  SparseIndex ix{D, Q, G, keep, rot, theta, mrope, ones, ones, 1e-6f, 0.f};
  IndexCache cache = make_index_cache(groups + 2, 4096, D);
  upload_index_prefix(ix, cache, raw_keys, base, coords);
  float* out = dev<float>(R * nh * hd);
  int* selected = dev<int>(kIndexTile * keep);
  float* scores = dev<float>(size_t(kIndexTile) * (groups + 1));
  float* part = dev<float>(size_t(kIndexTile) * nh * kQsaDecodeSplits * (hd + 2));
  void* sel_scratch = dev<uint8_t>(qsa_select_scratch_bytes(kIndexTile, keep));
  float *dq = up(q), *dg = up(gate);
  indexed_attention(ix, up(packed), cache, scores, groups + 1, selected, dq, tkv.ref, nh, nkv, hd, dg, nh * hd, out, R,
                    params(base), nullptr, 0, kIndexTile, part, kQsaDecodeSplits, false, sel_scratch);
  const auto got_groups = down_i(selected, R * keep);
  const auto got_scores = down(scores, size_t(R) * (groups + 1));
  const auto got_out = down(out, R * nh * hd);
  // FP8 keys (a release build's): the reference scores the codes the cache holds, not the exact pooled keys.
  std::vector<uint8_t> codes;
  std::vector<float> scales;
  if (cache.prec == kIndexFp8) {
    codes.resize(size_t(groups) * D);
    scales.resize(size_t(groups));
    CK(cuda_copy(codes.data(), cache.groups, codes.size(), cudaMemcpyDeviceToHost));
    CK(cuda_copy(scales.data(), cache.group_scales, scales.size() * sizeof(float), cudaMemcpyDeviceToHost));
  }
  Vec expected(R * nh * hd, 0.0), want_scores, kernel_scores;
  bool same_groups = true;
  for (int r = 0; r < R; ++r) {
    const int visible = base + r + 1, seen = visible / G, pos_r = base + r;
    Vec rq(Q * D), pooled(D), scores_r(seen);
    for (int h = 0; h < Q; ++h)
      ops::prep_head_3d(&query[h * D], weights.data(), D, 1e-6, 0, coord(pos_r, 0), coord(pos_r, 1), coord(pos_r, 2),
                        theta, rot, sec, true, rq.data() + h * D, yarn_abi);
    for (int g = 0; g < seen; ++g) {
      std::fill(pooled.begin(), pooled.end(), 0.0);
      for (int j = 0; j < G; ++j)
        for (int d = 0; d < D; ++d) pooled[d] += double(raw_keys[size_t(g * G + j) * D + d]) / G;
      ops::prep_head_3d(pooled.data(), weights.data(), D, 1e-6, 0, coord(g * G, 0), coord(g * G, 1), coord(g * G, 2),
                        theta, rot, sec, true, pooled.data(), yarn_abi);
      if (!codes.empty())
        for (int d = 0; d < D; ++d) pooled[d] = ops::e4m3_to_double(codes[size_t(g) * D + d]) * scales[size_t(g)];
      scores_r[g] = ops::qsa_score(rq.data(), pooled.data(), Q, D);
      want_scores.push_back(scores_r[g]);
      kernel_scores.push_back(got_scores[size_t(r) * (groups + 1) + g]);
    }
    const auto pos = ops::qsa_positions(scores_r, visible, G, keep * G);
    for (int i = 0; i < keep; ++i) same_groups = same_groups && got_groups[r * keep + i] == pos[size_t(i) * G] / G;
    for (int h = 0; h < nh; ++h) {
      const int c = h / (nh / nkv);
      Vec z(pos.size());
      double top = -1e300, total = 0;
      for (size_t i = 0; i < pos.size(); ++i) {
        double dot = 0;
        for (int d = 0; d < hd; ++d)
          dot += double(float(q[(r * nh + h) * hd + d])) * tkv.kvals[(size_t(pos[i]) * nkv + c) * hd + d];
        z[i] = dot / std::sqrt(double(hd));
        top = std::max(top, z[i]);
      }
      for (size_t i = 0; i < pos.size(); ++i) total += std::exp(z[i] - top);
      for (int d = 0; d < hd; ++d) {
        double o = 0;
        for (size_t i = 0; i < pos.size(); ++i)
          o += std::exp(z[i] - top) * tkv.vvals[(size_t(pos[i]) * nkv + c) * hd + d];
        const double g = double(float(gate[(r * nh + h) * hd + d]));
        expected[(r * nh + h) * hd + d] = o / total / (1 + std::exp(-g));
      }
    }
  }
  const std::string what =
      std::string("Qwen4 16/2x256, ") + (rotary ? (yarn ? "YaRN, " : "rotary, ") : "") +
      std::to_string(groups) + " groups, " + kv_fmt_tag(fmt);
  std::printf("  %-4s sparse index, %s: the groups kept, ties to the earliest\n", same_groups ? "ok" : "FAIL",
              what.c_str());
  if (!same_groups) ++g_fail;
  expect("sparse index scores, " + what, kernel_scores, want_scores, 1e-5);
  expect("sparse selected attention, " + what, got_out, expected, 2e-6);

  // The same selection read through a QSA cache's cells (qsa_cells: group_to_slot's slots and spill cells, the ring)
  // at 16500 groups: bit for bit, the decode kernel's and the wide pass's tensor cores'.
  if (rotary) {
    const QsaCells cells = qsa_cells(tkv, nkv, hd, G, (keep + 1) * G, 2 * G, base, R, got_groups);
    const size_t n = size_t(R) * nh * hd;
    float *out_cells = dev<float>(n), *out_tc = dev<float>(n), *out_tc_cells = dev<float>(n);
    DevParams* p = params(base);
    qsa_selected_attention(ix, selected, dq, cells.kv, nh, nkv, hd, dg, nh * hd, out_cells, 0, R, p, nullptr, 0, part,
                           kQsaDecodeSplits, false, cells.map, cells.far);
    qsa_selected_attention(ix, selected, dq, tkv.ref, nh, nkv, hd, dg, nh * hd, out_tc, 0, R, p, nullptr, 0, nullptr, 0,
                           true);
    qsa_selected_attention(ix, selected, dq, cells.kv, nh, nkv, hd, dg, nh * hd, out_tc_cells, 0, R, p, nullptr, 0,
                           nullptr, 0, true, cells.map, cells.far);
    const std::string f = std::string(kv_fmt_tag(fmt)) + ", " + std::to_string(cells.slotted) + " slots " +
                          std::to_string(cells.spilled) + " spill " + std::to_string(cells.ringed) + " ring";
    expect("QSA cache cells, 16500 groups, split-K (" + f + ")", down(out_cells, n), got_out, 0);
    expect("QSA cache cells, 16500 groups, tensor cores (" + f + ")", down(out_tc_cells, n), down(out_tc, n), 0);
  }
}

// A QSA layer's K/V in host memory as its attention reads it (qsa_cells: group_to_slot >= 0 in the cache's slots,
// <= -2 in the session's spill cells `far`, -1 and the rows' own positions in the ring, below sink in place): bit for
// bit as every position in place (no group_to_slot), cached and spilled groups in the same rows, binary16 and FP8 K/V,
// the split-K kernel (R = 1, 3; 20 in two launches) and the wide pass's tensor cores (R = 3, 20), G = 8 (16 / 2 x 256)
// and G = 12 (12 / 1 x 256); the tensor cores' column split at G = 4 (8 / 2 x 256) and G = 2 (4 / 2 x 128) too.
void test_sparse_index_indirection() {
  std::printf("sparse index indirection (group_to_slot: slots, spill cells, ring)\n");
  constexpr int D = 128, Q = 4, G = 4, keep = 8, sink = (keep + 1) * G, window = 2 * G;
  auto* ones = up(Vec(D, 1));
  SparseIndex ix{D, Q, G, keep, 64, 10000000.0, MRoPE{{11, 11, 10}, 1, nullptr}, ones, ones, 1e-6f, 0.f};
  struct Case {
    int nh, nkv, hd, base, R;
    bool prefill_tc;
  };
  const Case cases[] = {
      {16, 2, 256, 130, 1, false}, {16, 2, 256, 128, 3, false}, {16, 2, 256, 128, 20, false},
      {16, 2, 256, 130, 3, true},  {16, 2, 256, 128, 20, true}, {12, 1, 256, 130, 1, false},
      {12, 1, 256, 128, 3, false}, {12, 1, 256, 130, 3, true},  {12, 1, 256, 128, 20, true},
      {8, 2, 256, 128, 20, true},  {4, 2, 128, 130, 3, true},
  };
  for (const Case& c : cases)
    for (kv_storage::KvFormat fmt :
         {kv_storage::KvFormat::binary16, kv_storage::KvFormat::fp8, kv_storage::KvFormat::nvfp4}) {
      if (!kernels_fit(qsa_attention_fits(c.hd), "QSA cache cells, head dim " + std::to_string(c.hd))) continue;
      seed("sparse index indirection", c.nh, c.nkv, c.hd, c.base, c.R, c.prefill_tc, int(fmt));
      const int positions = c.base + c.R, max_groups = positions / G + 2;
      const std::vector<float> raw_keys = as_f32(randv(size_t(c.base) * D));
      const Vec packed = randv(size_t(c.R) * (Q + 1) * D);
      IndexCache cache = make_index_cache(max_groups, 256, D);
      upload_index_prefix(ix, cache, raw_keys, c.base);
      float* d_proj = up(packed);
      DevParams* p = params(c.base);
      qsa_write_index(ix, d_proj, cache, c.R, p, nullptr, 0);
      float* scores = dev<float>(size_t(c.R) * max_groups);
      int* selected = dev<int>(size_t(c.R) * keep);
      qsa_score_and_select(ix, d_proj, cache, 0, c.R, scores, max_groups, selected, p, nullptr, 0, c.prefill_tc);
      const TestKv tkv = make_test_kv(positions, c.nkv, c.hd, fmt);
      const QsaCells cells =
          qsa_cells(tkv, c.nkv, c.hd, G, sink, window, c.base, c.R, down_i(selected, size_t(c.R) * keep));
      const size_t n = size_t(c.R) * c.nh * c.hd;
      float *dq = up(randv(n)), *dgate = up(randv(n)), *out_id = dev<float>(n), *out_cells = dev<float>(n);
      float* part = dev<float>(size_t(FLYX_MAX_ROWS) * c.nh * kQsaDecodeSplits * (c.hd + 2));
      const int splits = c.prefill_tc ? 1 : kQsaDecodeSplits;
      qsa_selected_attention(ix, selected, dq, tkv.ref, c.nh, c.nkv, c.hd, dgate, c.nh * c.hd, out_id, 0, c.R, p,
                             nullptr, 0, part, splits, c.prefill_tc);
      qsa_selected_attention(ix, selected, dq, cells.kv, c.nh, c.nkv, c.hd, dgate, c.nh * c.hd, out_cells, 0, c.R, p,
                             nullptr, 0, part, splits, c.prefill_tc, cells.map, cells.far);
      const std::string tag = std::to_string(c.nh) + "/" + std::to_string(c.nkv) + " R=" + std::to_string(c.R) + " " +
                              kv_fmt_tag(fmt) + (c.prefill_tc ? " TC" : " split-K") + ": " +
                              std::to_string(cells.slotted) + " slots " + std::to_string(cells.spilled) + " spill " +
                              std::to_string(cells.ringed) + " ring";
      expect("QSA cache cells (" + tag + ")", down(out_cells, n), down(out_id, n), 0);
      // Cached and spilled groups together (two or more selected between sink and the ring's window: both).
      if (cells.slotted + cells.spilled >= 2 && (!cells.slotted || !cells.spilled)) {
        std::printf("  FAIL QSA cache cells (%s): no group in slots or in spill\n", tag.c_str());
        ++g_fail;
      }
    }
}

static void test_qsa_prefill_tc_cols_bits();

// A launch whose prompt passes take the per-row kernels at every shape (option qsa_union=off).
static Launch per_row_launch() {
  static const KernelOptions off = [] {
    KernelOptions o = opts(TL);
    o.qsa_union = kQsaUnionOff;
    return o;
  }();
  Launch L = TL;
  L.opt = &off;
  return L;
}

// Wide prefill TC (k_score_groups_tc + k_qsa_attend_prefill_tc / _cols) against float64 ref, Contract K chunk
// invariance, and Gate 4 decode row-count invariance (R=8 vs R=1 bit-identical).  Shapes: G = 1, 2, 4, 6, 8 (the column
// split at HD 128 and 256, the split-tile kernel at HD 64), 12 and 40 (one and five blocks a KV head), with and without
// a gate, the gate's rows wider than nh * hd.
void test_sparse_index_prefill_tc() {
  std::printf("sparse index prefill TC & Gate 4\n");
  constexpr int D = 128, Q = 4, G = 4, keep = 16, rot = 64, base = 512 + 2, R = 48;
  const int sec[3] = {11, 11, 10};
  const double theta = 10000000.0;
  auto* ones = up(Vec(D, 1));
  SparseIndex ix{D, Q, G, keep, rot, theta, MRoPE{{sec[0], sec[1], sec[2]}, 1, nullptr}, ones, ones, 1e-6f, 0.f};
  const Launch per_row = per_row_launch();
  using kv_storage::KvFormat;
  struct Shape {
    int nh, nkv, hd;
    KvFormat fmt;
    bool gated = true;
    int ld_pad = 0;  // the gate's row stride past nh * hd
  };
  const Shape shapes[] = {
      {16, 2, 256, KvFormat::binary16},
      {16, 2, 256, KvFormat::fp8},
      {16, 2, 256, KvFormat::nvfp4},
      {16, 2, 128, KvFormat::binary16},
      {16, 2, 128, KvFormat::nvfp4},
      {12, 1, 256, KvFormat::fp8},
      {12, 1, 256, KvFormat::nvfp4},
      {8, 2, 256, KvFormat::binary16, false},
      {8, 2, 256, KvFormat::fp8, true, 2 * 256},
      {8, 2, 256, KvFormat::nvfp4, true, 2 * 256},
      {12, 2, 256, KvFormat::fp8},
      {12, 2, 256, KvFormat::nvfp4, false},
      {2, 2, 128, KvFormat::binary16, true, 128},
      {2, 2, 128, KvFormat::nvfp4, true, 128},
      {4, 2, 128, KvFormat::fp8, false},
      {4, 2, 128, KvFormat::nvfp4, false},
      {16, 2, 64, KvFormat::binary16},
      {16, 2, 64, KvFormat::nvfp4},
      {40, 1, 64, KvFormat::fp8},
      {40, 1, 64, KvFormat::nvfp4},
      {6, 3, 32, KvFormat::nvfp4},  // HD=32 with odd kvh (1) & odd nkv (3): 2-B block-scale aligned load
      {12, 3, 32, KvFormat::nvfp4, false},
  };
  for (const Shape& s : shapes) {
    if (!kernels_fit(qsa_attention_fits(s.hd), "prefill TC, head dim " + std::to_string(s.hd))) continue;
    seed("sparse index prefill tc", s.nh, s.nkv, s.hd, int(s.fmt), s.gated, s.ld_pad);
    const int positions = base + R, max_groups = positions / G + 2, ld = s.nh * s.hd + s.ld_pad;
    std::vector<float> raw_keys = as_f32(randv(size_t(base) * D));
    Vec packed = randv(size_t(R) * (Q + 1) * D);
    for (double& x : packed) x = double(float(x));
    const Vec q = randv(size_t(R) * s.nh * s.hd), gate = randv(size_t(R) * ld);
    const TestKv tkv = make_test_kv(positions, s.nkv, s.hd, s.fmt);
    IndexCache cache = make_index_cache(max_groups, 512, D);
    upload_index_prefix(ix, cache, raw_keys, base);
    auto gate_rows = [&](float* g, int row) { return g ? g + size_t(row) * ld : nullptr; };
    auto up_gate = [&]() { return s.gated ? up(gate) : nullptr; };

    float* out_tc = dev<float>(size_t(R) * s.nh * s.hd);
    float* scores = dev<float>(size_t(kIndexTile) * max_groups);
    int* selected = dev<int>(size_t(kIndexTile) * keep);
    float* part = dev<float>(size_t(kIndexTile) * s.nh * kQsaDecodeSplits * (s.hd + 2));
    indexed_attention(ix, up(packed), cache, scores, max_groups, selected, up(q), tkv.ref, s.nh, s.nkv, s.hd, up_gate(),
                      ld, out_tc, R, params(base), nullptr, 0, kIndexTile, part, kQsaDecodeSplits, true, nullptr,
                      nullptr, 0, 0, &per_row);
    const Vec got_tc = down(out_tc, size_t(R) * s.nh * s.hd);

    // Contract K: split R=48 into 16 + 32 on a fresh cache -> bit-identical output.
    IndexCache cache_split = make_index_cache(max_groups, 512, D);
    upload_index_prefix(ix, cache_split, raw_keys, base);
    float* out_split = dev<float>(size_t(R) * s.nh * s.hd);
    float* d_packed2 = up(packed);
    float *dq2 = up(q), *dg2 = up_gate();
    indexed_attention(ix, d_packed2, cache_split, scores, max_groups, selected, dq2, tkv.ref, s.nh, s.nkv, s.hd, dg2,
                      ld, out_split, 16, params(base), nullptr, 0, kIndexTile, part, kQsaDecodeSplits, true, nullptr,
                      nullptr, 0, 0, &per_row);
    indexed_attention(ix, d_packed2 + size_t(16) * (Q + 1) * D, cache_split, scores, max_groups, selected,
                      dq2 + size_t(16) * s.nh * s.hd, tkv.ref, s.nh, s.nkv, s.hd, gate_rows(dg2, 16), ld,
                      out_split + size_t(16) * s.nh * s.hd, R - 16, params(base + 16), nullptr, 0, kIndexTile, part,
                      kQsaDecodeSplits, true, nullptr, nullptr, 0, 0, &per_row);
    const std::string tag = std::to_string(s.nh) + "/" + std::to_string(s.nkv) + " hd=" + std::to_string(s.hd) + " " +
                            kv_fmt_tag(s.fmt) + (s.gated ? "" : " no gate") +
                            (s.ld_pad ? " ld=" + std::to_string(ld) : "");
    expect("prefill TC chunk split 16+32 (" + tag + ")", down(out_split, size_t(R) * s.nh * s.hd), got_tc, 0);

    // Float64 reference on exact FP32 path for first 4 and last 4 rows (full R=48 checked against FP32 decode path too).
    // Not over FP8 keys, whose queries the tensor cores score in binary16: a row may keep another group.
    if (kTestKeys == kIndexFp32) {
      IndexCache cache_f32 = make_index_cache(max_groups, 512, D);
      upload_index_prefix(ix, cache_f32, raw_keys, base);
      float* out_f32 = dev<float>(size_t(R) * s.nh * s.hd);
      indexed_attention(ix, up(packed), cache_f32, scores, max_groups, selected, up(q), tkv.ref, s.nh, s.nkv, s.hd,
                        up_gate(), ld, out_f32, R, params(base), nullptr, 0, kIndexTile, part, kQsaDecodeSplits, false);
      expect("prefill TC vs exact FP32 (" + tag + ")", got_tc, down(out_f32, size_t(R) * s.nh * s.hd), 3e-3);
    }

    // Gate 4: decode path (prefill_tc=false) R=8 at once vs R=1 one by one -> bit-identical.
    constexpr int RD = 8;
    IndexCache c_batch = make_index_cache(max_groups, 512, D);
    IndexCache c_one = make_index_cache(max_groups, 512, D);
    upload_index_prefix(ix, c_batch, raw_keys, base);
    upload_index_prefix(ix, c_one, raw_keys, base);
    float *out_b = dev<float>(size_t(RD) * s.nh * s.hd), *out_1 = dev<float>(size_t(RD) * s.nh * s.hd);
    indexed_attention(ix, up(packed), c_batch, scores, max_groups, selected, dq2, tkv.ref, s.nh, s.nkv, s.hd, dg2, ld,
                      out_b, RD, params(base), nullptr, 0, kIndexTile, part, kQsaDecodeSplits, false);
    float* dp1 = up(packed);
    for (int r = 0; r < RD; ++r) {
      indexed_attention(ix, dp1 + size_t(r) * (Q + 1) * D, c_one, scores, max_groups, selected,
                        dq2 + size_t(r) * s.nh * s.hd, tkv.ref, s.nh, s.nkv, s.hd, gate_rows(dg2, r), ld,
                        out_1 + size_t(r) * s.nh * s.hd, 1, params(base + r), nullptr, 0, kIndexTile, part,
                        kQsaDecodeSplits, false);
    }
    expect("Gate 4 decode R=8 vs R=1 (" + tag + ")", down(out_b, size_t(RD) * s.nh * s.hd),
           down(out_1, size_t(RD) * s.nh * s.hd), 0);
  }
  test_qsa_prefill_tc_cols_bits();

  // 8-query BlockUnion + native FP8 m16n8k32 MMA prefill attention (n >= 128, HD=256, FP8, G<=8,
  // group=4), exercising full 8-row CTAs and a partial 4-row tail CTA (R = 140), gated and ungated, vs exact FP32.
  for (const bool gated : {true, false}) {
    constexpr int nh = 16, nkv = 2, hd = 256, RU = 140, keep_u = 64;
    seed("qsa prefill union", nh, nkv, hd, RU, int(gated));
    const int positions = base + RU, max_groups = positions / G + 2, ld = nh * hd;
    const SparseIndex ixu{D, Q, G, keep_u, rot, theta, MRoPE{{sec[0], sec[1], sec[2]}, 1, nullptr}, ones, ones, 1e-6f,
                          0.f};
    std::vector<float> raw_keys = as_f32(randv(size_t(base) * D));
    Vec packed = randv(size_t(RU) * (Q + 1) * D);
    for (double& x : packed) x = double(float(x));
    const Vec q = randv(size_t(RU) * nh * hd), gate = randv(size_t(RU) * ld);
    const TestKv tkv = make_test_kv(positions, nkv, hd, true);
    IndexCache c_union = make_index_cache(max_groups, 512, D);
    IndexCache c_f32 = make_index_cache(max_groups, 512, D);
    upload_index_prefix(ixu, c_union, raw_keys, base);
    upload_index_prefix(ixu, c_f32, raw_keys, base);
    float* out_u = dev<float>(size_t(RU) * nh * hd);
    float* out_f = dev<float>(size_t(RU) * nh * hd);
    float* scores = dev<float>(size_t(kIndexTile) * max_groups);
    int* selected = dev<int>(size_t(RU) * keep_u);
    float* part = dev<float>(size_t(kIndexTile) * nh * kQsaDecodeSplits * (hd + 2));
    float *dp_u = up(packed), *dp_f = up(packed), *dq = up(q), *dg = gated ? up(gate) : nullptr;
    indexed_attention(ixu, dp_u, c_union, scores, max_groups, selected, dq, tkv.ref, nh, nkv, hd, dg, ld, out_u, RU,
                      params(base), nullptr, 0, kIndexTile, part, kQsaDecodeSplits, true, nullptr, nullptr, -1, RU);
    if (kTestKeys == kIndexFp32)
      indexed_attention(ixu, dp_f, c_f32, scores, max_groups, selected, dq, tkv.ref, nh, nkv, hd, dg, ld, out_f, RU,
                        params(base), nullptr, 0, kIndexTile, part, kQsaDecodeSplits, false, nullptr, nullptr, -1, RU);
    else  // over the groups the pass kept (above)
      qsa_selected_attention(ixu, selected, dq, tkv.ref, nh, nkv, hd, dg, ld, out_f, 0, RU, params(base), nullptr, 0,
                             part, kQsaDecodeSplits, false);
    const Vec got_u = down(out_u, size_t(RU) * nh * hd), want_u = down(out_f, size_t(RU) * nh * hd);
    expect(std::string("qsa prefill BlockUnion FP8 MMA R=140 vs FP32 (") + (gated ? "gated" : "no gate") + ")",
           got_u, want_u, 1e-1);
    double sum_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < got_u.size(); ++i) {
      const double d_i = got_u[i] - want_u[i];
      sum_sq += d_i * d_i;
      ref_sq += want_u[i] * want_u[i];
    }
    const double rms_rel = std::sqrt(sum_sq / std::max(ref_sq, 1e-30));
    const bool rms_ok = rms_rel <= 6e-2;
    std::printf("  %-4s qsa prefill BlockUnion RMS rel err (%s) %.2e (tol 6e-02)\n", rms_ok ? "ok" : "FAIL",
                gated ? "gated" : "no gate", rms_rel);
    if (!rms_ok) ++g_fail;
    // Every form of the pass (option qsa_union): the BlockUnion kernel on e4m3 tensor cores (sm_90's code) and on
    // binary16 ones (option f16, any GPU), and the per-row kernel (off) — each against float32 and float64, and
    // in 8 bits for an out projection that takes them (stage_q8): the bits blocks_stage leaves from its float32 rows.
    // Against the exact float32 path (want_u: float32 K/V of the same selection, checked against float64 above).
    const std::string gtag = gated ? "gated" : "no gate";
    for (const int form : {kQsaUnionE4m3, kQsaUnionF16, kQsaUnionOff}) {
      if (form == kQsaUnionE4m3 && !sm90_or_newer()) continue;  // below sm_90 e4m3 is the per-row kernels (off)
      if (form == kQsaUnionF16 && !kEveryKernel) continue;
      KernelOptions ko = opts(TL);
      ko.qsa_union = form;
      Launch RL = TL;
      RL.opt = &ko;
      const std::string ftag = form == kQsaUnionE4m3 ? "e4m3" : form == kQsaUnionF16 ? "f16" : "off";
      IndexCache c_form = make_index_cache(max_groups, 512, D);
      upload_index_prefix(ixu, c_form, raw_keys, base);
      float* out_x = dev<float>(size_t(RU) * nh * hd);
      float* dp_x = up(packed);
      indexed_attention(ixu, dp_x, c_form, scores, max_groups, selected, dq, tkv.ref, nh, nkv, hd, dg, ld, out_x, RU,
                        params(base), nullptr, 0, kIndexTile, part, kQsaDecodeSplits, true, nullptr, nullptr, -1, RU,
                        &RL);
      const Vec got_x = down(out_x, size_t(RU) * nh * hd);
      if (form == kQsaUnionE4m3) expect("qsa union=e4m3 is the default pass (" + gtag + ")", got_x, got_u, 0);
      expect("qsa prefill union=" + ftag + " R=140 vs FP32 (" + gtag + ")", got_x, want_u,
             form == kQsaUnionE4m3 ? 1e-1 : 3e-3);
      // In 8 bits: the union kernel's epilogue (f16, e4m3) or the pass's float32 rows staged (off), against
      // blocks_stage of this form's float32 rows.
      blocks_stage(out_x, nh * hd, nh * hd, RU, TL, true);
      const Q8Rows staged = q8_rows(RU, nh * hd);
      CK(cudaMemset(TL.scratch->q8, 0x55, size_t(RU) * nh * hd));
      CK(cudaMemset(TL.scratch->q8_scale, 0x55, size_t(RU) * nh * hd / 32 * 4));
      IndexCache c_q8 = make_index_cache(max_groups, 512, D);
      upload_index_prefix(ixu, c_q8, raw_keys, base);
      float* out_q = dev<float>(size_t(RU) * nh * hd);
      float* dp_q = up(packed);
      indexed_attention(ixu, dp_q, c_q8, scores, max_groups, selected, dq, tkv.ref, nh, nkv, hd, dg, ld, out_q, RU,
                        params(base), nullptr, 0, kIndexTile, part, kQsaDecodeSplits, true, nullptr, nullptr, -1, RU,
                        &RL, true);
      const bool same8 = q8_rows(RU, nh * hd) == staged;
      std::printf("  %-4s %-48s\n", same8 ? "ok" : "FAIL",
                  ("qsa prefill union=" + ftag + " in 8 bits: blocks_stage's rows (" + gtag + ")").c_str());
      g_fail += !same8;
      for (void* p : {(void*)out_x, (void*)dp_x, (void*)out_q, (void*)dp_q}) cudaFree(p);
    }
    for (void* p : {(void*)out_u, (void*)out_f, (void*)scores, (void*)selected, (void*)part, (void*)dp_u, (void*)dp_f,
                    (void*)dq, (void*)dg})
      if (p) cudaFree(p);
  }

  // A pass's rows in one launch against launches of 512 rows and of 264 (whole blocks of the union kernel: 8 rows from
  // a multiple of 8 positions), against the pass as a hosted QSA layer attends it (its K/V in a QSA cache's cells,
  // qsa_cells: kQsaCacheTile rows a launch, the pass's rows in total_rows), and against passes that start and end
  // elsewhere (Contract K): bit for bit, in each form of the union kernel (e4m3 from sm_90, binary16 on every GPU).
  for (const int RW : {100, 1100})
    for (const int form : {kQsaUnionE4m3, kQsaUnionF16}) {
      if (form == kQsaUnionE4m3 ? !sm90_or_newer() : !kEveryKernel) continue;
      constexpr int nh = 16, nkv = 2, hd = 256, keep_u = 64;
      constexpr int base = 512;
      seed("qsa prefill union launches", nh, nkv, hd, RW, form);
      const int positions = base + RW, max_groups = positions / G + 2, ld = nh * hd;
      const SparseIndex ixu{D, Q, G, keep_u, rot, theta, MRoPE{{sec[0], sec[1], sec[2]}, 1, nullptr}, ones, ones,
                            1e-6f, 0.f};
      std::vector<float> raw_keys = as_f32(randv(size_t(base) * D));
      Vec packed = randv(size_t(RW) * (Q + 1) * D);
      for (double& x : packed) x = double(float(x));
      const Vec q = randv(size_t(RW) * nh * hd), gate = randv(size_t(RW) * ld);
      const TestKv tkv = make_test_kv(positions, nkv, hd, true);
      KernelOptions ko = opts(TL);
      ko.qsa_union = form;
      Launch RL = TL;
      RL.opt = &ko;
      const std::string tag =
          "qsa prefill R=" + std::to_string(RW) + " union=" + (form == kQsaUnionE4m3 ? "e4m3" : "f16");
      float* scores = dev<float>(size_t(kIndexTile) * max_groups);
      int* selected = dev<int>(size_t(RW) * keep_u);
      float* part = dev<float>(size_t(kIndexTile) * nh * kQsaDecodeSplits * (hd + 2));
      float *dq = up(q), *dg = up(gate);
      DevParams* pb = params(base);
      const int launches[] = {RW, 512, 264};
      Vec got[3];
      std::vector<int> sel;  // every row's selections: the one launch's
      for (int l = 0; l < 3; ++l) {
        IndexCache c = make_index_cache(max_groups, 2048, D);
        upload_index_prefix(ixu, c, raw_keys, base);
        float* out = dev<float>(size_t(RW) * nh * hd);
        float* dp = up(packed);
        indexed_attention(ixu, dp, c, scores, max_groups, selected, dq, tkv.ref, nh, nkv, hd, dg, ld, out, RW, pb,
                          nullptr, 0, kIndexTile, part, kQsaDecodeSplits, true, nullptr, nullptr, -1, launches[l],
                          &RL);
        got[l] = down(out, size_t(RW) * nh * hd);
        if (l == 0) sel = down_i(selected, size_t(RW) * keep_u);
        for (void* p : {(void*)out, (void*)dp}) cudaFree(p);
      }
      for (int l = 1; l < 3; ++l)
        expect(tag + ": one launch against launches of " + std::to_string(launches[l]) + " rows", got[0], got[l], 0);
      // Hosted (the exact store: the union kernel and the per-row kernels read the cells through group_to_slot).
      const QsaCells cells = qsa_cells(tkv, nkv, hd, G, (keep_u + 1) * G, 2 * G, base, RW, sel);
      int* dsel = up_plane(sel);
      float* out_h = dev<float>(size_t(RW) * nh * hd);
      for (int at = 0; at < RW; at += kQsaCacheTile)
        qsa_selected_attention(ixu, dsel + size_t(at) * keep_u, dq, cells.kv, nh, nkv, hd, dg, ld, out_h, at,
                               std::min(kQsaCacheTile, RW - at), pb, nullptr, 0, part, kQsaDecodeSplits, true,
                               cells.map, cells.far, {}, 0, &RL, false, RW);
      expect(tag + ": one launch against hosted ones of " + std::to_string(kQsaCacheTile) + " rows (" +
                 std::to_string(cells.slotted) + " slots " + std::to_string(cells.spilled) + " spill " +
                 std::to_string(cells.ringed) + " ring)",
             down(out_h, size_t(RW) * nh * hd), got[0], 0);
      if (!cells.slotted || !cells.spilled) {
        std::printf("  FAIL %s hosted: no group in slots or in spill\n", tag.c_str());
        ++g_fail;
      }
      // Rows [from, to) as a pass of their own: the long pass's bits in every block of 8 positions they fill.
      const int passes[][2] = {{0, 64}, {8, 75}, {35, 91}, {40, RW}, {RW - 20, RW}};
      for (const auto& [from, to] : passes) {
        const size_t row = size_t(nh) * hd, whole_from = size_t(from + 7) / 8 * 8;
        const size_t whole_to = to == RW ? size_t(RW) : size_t(to) / 8 * 8;
        DevParams* pp = params(base + from);
        CK(cudaMemset(out_h, 0xff, size_t(RW) * row * sizeof(float)));
        qsa_selected_attention(ixu, dsel + size_t(from) * keep_u, dq + size_t(from) * row, tkv.ref, nh, nkv, hd,
                               dg + size_t(from) * ld, ld, out_h + size_t(from) * row, 0, to - from, pp, nullptr, 0,
                               part, kQsaDecodeSplits, true, nullptr, {}, {}, 0, &RL);
        const Vec own = down(out_h, size_t(RW) * row);
        expect(tag + ": rows " + std::to_string(from) + ".." + std::to_string(to) + " as their own pass",
               Vec(own.begin() + ptrdiff_t(whole_from * row), own.begin() + ptrdiff_t(whole_to * row)),
               Vec(got[0].begin() + ptrdiff_t(whole_from * row), got[0].begin() + ptrdiff_t(whole_to * row)), 0);
        CK(cudaFree(pp));
      }
      for (void* p : {(void*)scores, (void*)selected, (void*)part, (void*)dq, (void*)dg, (void*)pb, (void*)dsel,
                      (void*)out_h})
        cudaFree(p);
    }
}

void test_qsa_dynamic_tiling() {
  std::printf("QSA dynamic pass stride, score tile, and batched attention (0 ULP)\n");
  auto check = [](const char* what, bool ok) {
    std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++g_fail;
  };
  // Formula invariants across small, 815K, and 1M contexts.
  {
    const int cap815 = 814663, stride815 = cap815 / 4 + 1;  // 203666
    const int st815 = qsa_static_score_tile(stride815);
    const size_t sb815 = size_t(st815) * size_t(stride815) * sizeof(float);
    check("qsa_static_score_tile 815K fits 32 MiB", st815 == 41 && sb815 <= kQsaScoreBudget);

    const QsaPassTiling r_round = qsa_pass_tiling(stride815, st815, sb815, kIndexTileMax, 4, 32252, false);
    check("qsa_pass_tiling round keeps full stride/tile",
          r_round.stride == stride815 && r_round.score_tile == st815 && r_round.attend_tile == kIndexTileMax);

    const QsaPassTiling p32k = qsa_pass_tiling(stride815, st815, sb815, kIndexTileMax, 4, 32252, true);
    check("qsa_pass_tiling 32K under 815K cap restores tile=512",
          p32k.stride == 8064 && (p32k.stride & 1) == 0 && p32k.score_tile == kIndexTileMax &&
              p32k.attend_tile == kIndexTileMax && size_t(p32k.score_tile) * size_t(p32k.stride) * sizeof(float) <= sb815);
    // A prompt pass's selections hold all its rows (its workspace's): its attention one launch.
    const QsaPassTiling p32k_wide = qsa_pass_tiling(stride815, st815, sb815, 16384, 4, 32252, true);
    check("qsa_pass_tiling 16384 rows to 32K under 815K cap: tile=512 scored, the pass's rows attended at once",
          p32k_wide.stride == 8064 && p32k_wide.score_tile == kIndexTileMax && p32k_wide.attend_tile == 16384 &&
              size_t(p32k_wide.score_tile) * size_t(p32k_wide.stride) * sizeof(float) <= sb815);

    const QsaPassTiling p512k = qsa_pass_tiling(stride815, st815, sb815, kIndexTileMax, 4, 524288, true);
    check("qsa_pass_tiling 512K under 815K cap splits score_tile with full attend_tile",
          p512k.stride == 131074 && p512k.score_tile == 63 && p512k.attend_tile == kIndexTileMax &&
              size_t(p512k.score_tile) * size_t(p512k.stride) * sizeof(float) <= sb815);

    const int cap1m = 1048608, stride1m = cap1m / 4 + 1;  // 262153 (odd)
    const int st1m = qsa_static_score_tile(stride1m);
    const size_t sb1m = size_t(st1m) * size_t(stride1m) * sizeof(float);
    check("qsa_static_score_tile 1M fits 32 MiB", st1m == 31 && sb1m <= kQsaScoreBudget);
    const QsaPassTiling p1m_32k = qsa_pass_tiling(stride1m, st1m, sb1m, kIndexTileMax, 4, 32768, true);
    check("qsa_pass_tiling 32K under 1M cap restores tile=512",
          p1m_32k.stride == 8194 && p1m_32k.score_tile == kIndexTileMax && p1m_32k.attend_tile == kIndexTileMax &&
              size_t(p1m_32k.score_tile) * size_t(p1m_32k.stride) * sizeof(float) <= sb1m);
    const QsaPassTiling p1m_full = qsa_pass_tiling(stride1m, st1m, sb1m, kIndexTileMax, 4, cap1m, true);
    check("qsa_pass_tiling odd cap_stride boundary clamps safely",
          p1m_full.stride == stride1m && p1m_full.score_tile == st1m && p1m_full.attend_tile == kIndexTileMax &&
              size_t(p1m_full.score_tile) * size_t(p1m_full.stride) * sizeof(float) <= sb1m);
  }

  // GPU 0-ULP bit-identity: old static large-cap tiling vs dynamic pass stride and split-score/batched-attend tiling.
  constexpr int D = 128, Q = 4, G = 4, keep = 16, nh = 16, nkv = 2, hd = 256, base = 128, R = 96;
  constexpr int cap_stride = 2049;  // odd large-cap stride simulating --ctx max far above base + R
  constexpr int static_tile = 16;
  const size_t scores_bytes = size_t(static_tile) * size_t(cap_stride) * sizeof(float);
  const int positions = base + R, max_groups = positions / G + 2, ld = nh * hd;
  auto* ones = up(Vec(D, 1));
  const SparseIndex ix{D, Q, G, keep, D, 1e6f, {}, ones, ones, 1e-6f, 0.f};

  for (bool fp8 : {false, true}) {
    for (bool prefill_tc : {true, false}) {
      seed("qsa dynamic tiling", fp8, prefill_tc);
      std::vector<float> raw_keys = as_f32(randv(size_t(base) * D));
      Vec packed = randv(size_t(R) * (Q + 1) * D);
      for (double& x : packed) x = double(float(x));
      const Vec q = randv(size_t(R) * nh * hd), gate = randv(size_t(R) * ld);
      const TestKv tkv = make_test_kv(positions, nkv, hd, fp8);

      float* scores = dev<float>(size_t(static_tile) * size_t(cap_stride));
      int* selected = dev<int>(size_t(kIndexTileMax) * keep);
      float* part = dev<float>(size_t(FLYX_MAX_ROWS) * nh * kQsaDecodeSplits * (hd + 2));

      // Reference: static large-cap stride + narrow score_tile == attend_tile == 16.
      IndexCache c_ref = make_index_cache(max_groups, 512, D, kIndexFp8);
      upload_index_prefix(ix, c_ref, raw_keys, base);
      float* out_ref = dev<float>(size_t(R) * nh * hd);
      indexed_attention(ix, up(packed), c_ref, scores, cap_stride, selected, up(q), tkv.ref, nh, nkv, hd, up(gate), ld,
                        out_ref, R, params(base), nullptr, 0, static_tile, part, prefill_tc ? 1 : kQsaDecodeSplits,
                        prefill_tc, nullptr, nullptr, 0, static_tile);
      const Vec got_ref = down(out_ref, size_t(R) * nh * hd);

      // Dynamic stride + wide score_tile == attend_tile == 512.
      const QsaPassTiling dyn = qsa_pass_tiling(cap_stride, static_tile, scores_bytes, kIndexTileMax, G, base + R, true);
      check("dynamic test stride shrunk and tile widened",
            dyn.stride < cap_stride && (dyn.stride & 1) == 0 && dyn.score_tile == kIndexTileMax &&
                dyn.attend_tile == kIndexTileMax);
      IndexCache c_dyn = make_index_cache(max_groups, 512, D, kIndexFp8);
      upload_index_prefix(ix, c_dyn, raw_keys, base);
      float* out_dyn = dev<float>(size_t(R) * nh * hd);
      indexed_attention(ix, up(packed), c_dyn, scores, dyn.stride, selected, up(q), tkv.ref, nh, nkv, hd, up(gate), ld,
                        out_dyn, R, params(base), nullptr, 0, dyn.score_tile, part, prefill_tc ? 1 : kQsaDecodeSplits,
                        prefill_tc, nullptr, nullptr, 0, dyn.attend_tile);
      const std::string tag = std::string(fp8 ? "FP8 " : "FP16 ") + (prefill_tc ? "prefill_tc" : "decode");
      expect("dynamic stride + wide tile (" + tag + ")", down(out_dyn, size_t(R) * nh * hd), got_ref, 0);

      // Split odd score_tile (19) into batched attend_tile (64), spanning both full (64) and partial (32) batches.
      IndexCache c_bat = make_index_cache(max_groups, 512, D, kIndexFp8);
      upload_index_prefix(ix, c_bat, raw_keys, base);
      float* out_bat = dev<float>(size_t(R) * nh * hd);
      indexed_attention(ix, up(packed), c_bat, scores, dyn.stride, selected, up(q), tkv.ref, nh, nkv, hd, up(gate), ld,
                        out_bat, R, params(base), nullptr, 0, 19, part, prefill_tc ? 1 : kQsaDecodeSplits, prefill_tc,
                        nullptr, nullptr, 0, 64);
      expect("odd score_tile=19 batched attend_tile=64 (" + tag + ")", down(out_bat, size_t(R) * nh * hd), got_ref, 0);
    }
  }
}

// The positions a QSA row at q_pos reads, in the kernels' key order (resolve_qsa_cell): its `keep` selected groups'
// in turn, then the trailing partial group's; every position up to its own where it sees no more groups than kept.
static std::vector<int> qsa_row_keys(int q_pos, int group, int keep, const int* sel) {
  const int visible = q_pos + 1, groups = visible / group;
  std::vector<int> keys;
  if (groups > keep) {
    for (int i = 0; i < keep; ++i)
      for (int j = 0; j < group; ++j) keys.push_back(sel[i] * group + j);
    for (int p = groups * group; p < visible; ++p) keys.push_back(p);
  } else {
    for (int p = 0; p < visible; ++p) keys.push_back(p);
  }
  return keys;
}

// `keep` distinct groups of [0, groups) in ascending order, `must` among them; zeros where a row keeps every group.
static std::vector<int> random_groups(int groups, int keep, int must) {
  if (groups <= keep) return std::vector<int>(static_cast<size_t>(keep), 0);
  std::vector<int> all(static_cast<size_t>(groups));
  for (int g = 0; g < groups; ++g) all[size_t(g)] = g;
  std::shuffle(all.begin(), all.end(), rng);
  all.resize(static_cast<size_t>(keep));
  if (std::find(all.begin(), all.end(), must) == all.end()) all[0] = must;
  std::sort(all.begin(), all.end());
  return all;
}

// Float64 attention of each row over its keys (tkv's values: binary16, or e4m3 times its scale), times sigmoid(gate)
// where given: [row][head][dim].
static Vec qsa_attend_ref(const TestKv& tkv, int nh, int nkv, int hd, const Vec& q, const Vec* gate,
                          const std::vector<std::vector<int>>& keys) {
  const int R = int(keys.size()), G = nh / nkv;
  Vec out(size_t(R) * nh * hd);
  for (int r = 0; r < R; ++r)
    for (int h = 0; h < nh; ++h) {
      const int c = h / G;
      const std::vector<int>& pos = keys[size_t(r)];
      Vec z(pos.size());
      double top = -1e300, total = 0;
      for (size_t i = 0; i < pos.size(); ++i) {
        double dot = 0;
        for (int d = 0; d < hd; ++d)
          dot += double(float(q[(size_t(r) * nh + h) * hd + d])) * tkv.kvals[(size_t(pos[i]) * nkv + c) * hd + d];
        z[i] = dot / std::sqrt(double(hd));
        top = std::max(top, z[i]);
      }
      for (size_t i = 0; i < pos.size(); ++i) total += std::exp(z[i] - top);
      for (int d = 0; d < hd; ++d) {
        double o = 0;
        for (size_t i = 0; i < pos.size(); ++i)
          o += std::exp(z[i] - top) * tkv.vvals[(size_t(pos[i]) * nkv + c) * hd + d];
        const size_t at = (size_t(r) * nh + h) * hd + d;
        out[at] = o / total / (gate ? 1 + std::exp(-double(float((*gate)[at]))) : 1.0);
      }
    }
  return out;
}

static void free_kv(KvRef& kv) {
  CK(cudaFree(kv.k));
  CK(cudaFree(kv.v));
  CK(cudaFree(kv.ks));
  CK(cudaFree(kv.vs));
  kv = KvRef{};
}

// `n` device floats against `want`'s, bit for bit (including signed zero and NaN patterns): how many differ.
static size_t differing_bits(const float* got, const float* want, size_t n) {
  std::vector<uint32_t> a(n), b(n);
  CK(cuda_copy(a.data(), got, n * sizeof(float), cudaMemcpyDeviceToHost));
  CK(cuda_copy(b.data(), want, n * sizeof(float), cudaMemcpyDeviceToHost));
  size_t bad = 0;
  for (size_t i = 0; i < n; ++i) bad += a[i] != b[i];
  return bad;
}

static void expect_bits(const std::string& what, const float* got, const float* want, size_t n) {
  const size_t bad = differing_bits(got, want, n);
  std::printf("  %-4s %-64s %zu of %zu differ\n", bad ? "FAIL" : "ok", what.c_str(), bad, n);
  if (bad) ++g_fail;
}

// Focused seeded bitwise verification of k_qsa_attend_prefill_tc_cols (direct FP8 ldmatrix register unpack, 4-slot
// cell/scale ring, and early probs.rescale/pack): bit-identical to the untouched 1-part single-split decode TC
// reference (k_qsa_attend_decode_tc_cols<1>) across irregular key boundaries (1..67 and 2048..2051 keys), zero-scale
// FP8 value tiles followed by partial tails, HD 128/256, G in {1, 3, 4, 6, 8}, gated/ungated and padded gate stride,
// Contract K slices/splits, QSA cache cells (slots, spill, ring), and float64 reference (3e-3).
static void test_qsa_prefill_tc_cols_bits() {
  std::printf("QSA prefill TC cols direct FP8 & scale-ring bitwise checks\n");
  const Launch per_row = per_row_launch();
  constexpr int D = 128, Q = 4, nkv = 2;
  float* ones = up(Vec(D, 1));
  auto make_ix = [&](int group, int keep) {
    return SparseIndex{D, Q, group, keep, 64, 10000000.0, MRoPE{{11, 11, 10}, 1, nullptr}, ones, ones, 1e-6f, 0.f};
  };

  using kv_storage::KvFormat;
  struct Shape {
    int hd, G;
    KvFormat fmt;
    bool gated;
    int ld_pad;
  };
  const Shape shapes[] = {
      {256, 8, KvFormat::fp8, true, 0},       {256, 8, KvFormat::fp8, false, 0},
      {256, 8, KvFormat::binary16, true, 0},  {256, 8, KvFormat::nvfp4, true, 0},
      {256, 8, KvFormat::nvfp4, false, 0},    {256, 6, KvFormat::fp8, true, 2 * 256},
      {256, 6, KvFormat::nvfp4, true, 2 * 256}, {256, 3, KvFormat::fp8, false, 0},
      {256, 3, KvFormat::nvfp4, false, 0},    {256, 1, KvFormat::fp8, true, 0},
      {256, 1, KvFormat::nvfp4, true, 0},     {128, 8, KvFormat::fp8, true, 0},
      {128, 8, KvFormat::binary16, false, 0}, {128, 8, KvFormat::nvfp4, true, 0},
      {128, 8, KvFormat::nvfp4, false, 0},    {128, 4, KvFormat::fp8, true, 128},
      {128, 4, KvFormat::nvfp4, true, 128},   {128, 1, KvFormat::nvfp4, true, 0},
  };
  struct BoundaryCase {
    int base, R, keep, group, zero_scale_rows;
  };
  // Covers 1-tile tails (count 1..16), 2-tile transition (16..20) with all-zero tile-0 FP8/NVFP4 V scales, 4-slot ring
  // wrap (61..67), and multi-wrap sparse rows (208..211, irregular R = 21).
  const BoundaryCase cases[] = {
      {0, 20, 4, 4, 0},
      {15, 5, 4, 4, 16},
      {60, 12, 16, 4, 0},
      {240, 21, 52, 4, 0},
  };

  for (const Shape& s : shapes) {
    if (!kernels_fit(qsa_attention_fits(s.hd), "prefill TC cols, head dim " + std::to_string(s.hd))) continue;
    const int nh = s.G * nkv, hd = s.hd, ld = nh * hd + s.ld_pad;
    const size_t row = size_t(nh) * hd;
    for (const BoundaryCase& c : cases) {
      seed("qsa prefill tc cols bits", hd, s.G, int(s.fmt), s.gated, s.ld_pad, c.base, c.R, c.zero_scale_rows);
      const SparseIndex ix = make_ix(c.group, c.keep);
      TestKv tkv = make_test_kv(c.base + c.R, nkv, hd, s.fmt, c.zero_scale_rows);
      std::vector<int> sel(size_t(c.R) * c.keep);
      std::vector<std::vector<int>> keys(size_t(c.R));
      for (int r = 0; r < c.R; ++r) {
        const int q_pos = c.base + r, groups = (q_pos + 1) / c.group;
        const std::vector<int> g = random_groups(groups, c.keep, std::max(0, groups - 1));
        std::copy(g.begin(), g.end(), sel.begin() + ptrdiff_t(r) * c.keep);
        keys[size_t(r)] = qsa_row_keys(q_pos, c.group, c.keep, &sel[size_t(r) * c.keep]);
      }
      const size_t n = size_t(c.R) * row;
      const Vec q = randv(n), gate = randv(size_t(c.R) * ld);
      float* dq = up(q);
      float* dg = s.gated ? up(gate) : nullptr;
      int* dsel = upload_values(sel.data(), sel.size());
      float* out_tc = dev<float>(n);
      float* out_ref = dev<float>(n);
      DevParams* p = params(c.base);

      CK(cudaMemset(out_tc, 0xff, n * sizeof(float)));
      CK(cudaMemset(out_ref, 0xff, n * sizeof(float)));
      qsa_selected_attention(ix, dsel, dq, tkv.ref, nh, nkv, hd, dg, ld, out_tc, 0, c.R, p, nullptr, 0, nullptr, 1,
                             true, nullptr, {}, {}, 0, &per_row);
      // Untouched 1-part single-split decode TC kernel shares the exact 16-key tile arithmetic.
      qsa_selected_attention(ix, dsel, dq, tkv.ref, nh, nkv, hd, dg, ld, out_ref, 0, c.R, p, nullptr, 0, nullptr, 1,
                             false, nullptr, {}, {}, 1);
      const std::string tag = std::to_string(nh) + "/" + std::to_string(nkv) + "x" + std::to_string(hd) + " " +
                              kv_fmt_tag(s.fmt) + (s.gated ? "" : " nogate") +
                              (s.ld_pad ? " pad" : "") + " base=" + std::to_string(c.base) +
                              " R=" + std::to_string(c.R) + (c.zero_scale_rows ? " zsc" : "");
      if (kEveryKernel) expect_bits("prefill TC cols == 1-part ref (" + tag + ")", out_tc, out_ref, n);

      // Float64 reference on boundary rows (first, last, tile edges, dense/sparse cut).
      std::vector<int> sample;
      for (int r = 0; r < c.R; ++r) {
        const int cnt = int(keys[size_t(r)].size()), grps = (c.base + r + 1) / c.group;
        if (r == 0 || r == c.R - 1 || cnt % 16 <= 1 || cnt % 16 == 15 || grps == c.keep || grps == c.keep + 1)
          sample.push_back(r);
      }
      std::vector<std::vector<int>> skeys;
      Vec sq, sg, got_s;
      const Vec got_all = down(out_tc, n);
      for (int r : sample) {
        skeys.push_back(keys[size_t(r)]);
        sq.insert(sq.end(), q.begin() + ptrdiff_t(size_t(r) * row), q.begin() + ptrdiff_t(size_t(r + 1) * row));
        if (s.gated)
          sg.insert(sg.end(), gate.begin() + ptrdiff_t(size_t(r) * ld),
                    gate.begin() + ptrdiff_t(size_t(r) * ld + row));
        got_s.insert(got_s.end(), got_all.begin() + ptrdiff_t(size_t(r) * row),
                     got_all.begin() + ptrdiff_t(size_t(r + 1) * row));
      }
      const Vec want_f64 = qsa_attend_ref(tkv, nh, nkv, hd, sq, s.gated ? &sg : nullptr, skeys);
      expect("prefill TC cols vs float64 (" + tag + ")", got_s, want_f64, 3e-3);

      free_kv(tkv.ref);
      for (float* b : {dq, dg, out_tc, out_ref})
        if (b) CK(cudaFree(b));
      CK(cudaFree(dsel));
      CK(cudaFree(p));
    }
  }

  // Long sparse rows (keep = 512, count = 2048..2051, n_tiles = 128..129): exact bitwise match against 1-part ref,
  // Contract K across single rows and irregular slices/splits, and exact parity through QSA cache cells (slots, spill,
  // ring).
  struct LongShape {
    int hd, G;
    KvFormat fmt;
  };
  constexpr int keep = 512, group = 4, base = 2200, R = 67;
  for (const LongShape& s :
       {LongShape{256, 8, KvFormat::fp8}, LongShape{256, 8, KvFormat::binary16}, LongShape{256, 8, KvFormat::nvfp4},
        LongShape{128, 6, KvFormat::fp8}, LongShape{128, 6, KvFormat::nvfp4}, LongShape{256, 4, KvFormat::fp8},
        LongShape{256, 4, KvFormat::nvfp4}}) {
    if (!kernels_fit(qsa_attention_fits(s.hd), "prefill TC cols, head dim " + std::to_string(s.hd))) continue;
    seed("qsa prefill tc cols slices", s.hd, s.G, int(s.fmt));
    const int nh = s.G * nkv, hd = s.hd, ld = nh * hd;
    const size_t row = size_t(nh) * hd, n = size_t(R) * row;
    const SparseIndex ix = make_ix(group, keep);
    TestKv tkv = make_test_kv(base + R, nkv, hd, s.fmt);
    std::vector<int> sel(size_t(R) * keep);
    for (int r = 0; r < R; ++r) {
      const int groups = (base + r + 1) / group;
      const std::vector<int> g = random_groups(groups, keep, groups - 1);
      std::copy(g.begin(), g.end(), sel.begin() + ptrdiff_t(r) * keep);
    }
    float* dq = up(randv(n));
    float* dg = up(randv(n));
    int* dsel = upload_values(sel.data(), sel.size());
    float* out_full = dev<float>(n);
    float* out_ref = dev<float>(n);
    float* out_other = dev<float>(n);
    DevParams* p = params(base);
    const std::string tag =
        std::to_string(nh) + "/" + std::to_string(nkv) + "x" + std::to_string(hd) + " " + kv_fmt_tag(s.fmt);

    CK(cudaMemset(out_full, 0xff, n * sizeof(float)));
    CK(cudaMemset(out_ref, 0xff, n * sizeof(float)));
    qsa_selected_attention(ix, dsel, dq, tkv.ref, nh, nkv, hd, dg, ld, out_full, 0, R, p, nullptr, 0, nullptr, 1, true,
                           nullptr, {}, {}, 0, &per_row);
    qsa_selected_attention(ix, dsel, dq, tkv.ref, nh, nkv, hd, dg, ld, out_ref, 0, R, p, nullptr, 0, nullptr, 1, false,
                           nullptr, {}, {}, 1);
    if (kEveryKernel) expect_bits("prefill TC cols keep=512 == 1-part ref (" + tag + ")", out_full, out_ref, n);

    size_t slice_bad = 0;
    for (int r : {0, 1, 2, 3, 15, 16, 33, R - 1}) {
      CK(cudaMemset(out_other, 0xff, n * sizeof(float)));
      qsa_selected_attention(ix, dsel + size_t(r) * keep, dq, tkv.ref, nh, nkv, hd, dg, ld, out_other, r, 1, p, nullptr,
                             0, nullptr, 1, true, nullptr, {}, {}, 0, &per_row);
      slice_bad += differing_bits(out_other + size_t(r) * row, out_full + size_t(r) * row, row);
    }
    const int slices[][2] = {{0, 17}, {3, 19}, {17, 29}, {46, 21}};
    for (const auto& sl : slices) {
      CK(cudaMemset(out_other, 0xff, n * sizeof(float)));
      qsa_selected_attention(ix, dsel + size_t(sl[0]) * keep, dq, tkv.ref, nh, nkv, hd, dg, ld, out_other, sl[0], sl[1],
                             p, nullptr, 0, nullptr, 1, true, nullptr, {}, {}, 0, &per_row);
      slice_bad += differing_bits(out_other + size_t(sl[0]) * row, out_full + size_t(sl[0]) * row, size_t(sl[1]) * row);
    }
    CK(cudaMemset(out_other, 0xff, n * sizeof(float)));
    qsa_selected_attention(ix, dsel, dq, tkv.ref, nh, nkv, hd, dg, ld, out_other, 0, 32, p, nullptr, 0, nullptr, 1,
                           true, nullptr, {}, {}, 0, &per_row);
    qsa_selected_attention(ix, dsel + size_t(32) * keep, dq, tkv.ref, nh, nkv, hd, dg, ld, out_other, 32, R - 32, p,
                           nullptr, 0, nullptr, 1, true, nullptr, {}, {}, 0, &per_row);
    slice_bad += differing_bits(out_other, out_full, n);
    std::printf("  %-4s %-64s %zu differ\n", slice_bad ? "FAIL" : "ok",
                ("prefill TC cols slices/splits 1..67 (" + tag + ")").c_str(), slice_bad);
    if (slice_bad) ++g_fail;

    QsaCells cells = qsa_cells(tkv, nkv, hd, group, (keep + 1) * group, 2 * group, base, R, sel);
    CK(cudaMemset(out_other, 0xff, n * sizeof(float)));
    qsa_selected_attention(ix, dsel, dq, cells.kv, nh, nkv, hd, dg, ld, out_other, 0, R, p, nullptr, 0, nullptr, 1,
                           true, cells.map, cells.far, {}, 0, &per_row);
    expect_bits("prefill TC cols cache cells (" + tag + ": " + std::to_string(cells.slotted) + " slots " +
                    std::to_string(cells.spilled) + " spill " + std::to_string(cells.ringed) + " ring)",
                out_other, out_full, n);
    if (!cells.slotted || !cells.spilled) {
      std::printf("  FAIL prefill TC cols cache cells (%s): expected both slots and spill\n", tag.c_str());
      ++g_fail;
    }

    free_kv(cells.kv);
    free_kv(cells.far);
    CK(cudaFree(cells.map));
    free_kv(tkv.ref);
    for (float* b : {dq, dg, out_full, out_ref, out_other}) CK(cudaFree(b));
    CK(cudaFree(dsel));
    CK(cudaFree(p));
  }
  CK(cudaFree(ones));
}

// The decode / narrow selected attention on the tensor cores (k_qsa_attend_decode_tc_cols: qsa_selected_attention's
// decode_tc_parts, as rows_attention=mma has it): against float64 with q and p in one binary16 part (3e-3, the wide
// pass's), two (2e-5) and three (2e-6, the float32 kernel's) at G = 1, 2, 4, 6 and 8 over 2 KV heads, head dim 128 and
// 256, binary16 and FP8 K/V, with and without a gate, one split and kQsaDecodeSplits, rows of up to 33 keys (most of
// the 32 splits empty) and of 2048 to 2050; bit for bit through a QSA cache's cells (slots, spill cells, ring); a
// row's bits at 16 rows, 8 and alone (Gate 4); a draft tree's rows as their paths decoded alone.
void test_qsa_decode_tc() {
  std::printf("QSA decode / narrow attention on tensor cores (split-K, binary16 parts)\n");
  constexpr int D = 128, Q = 4, GR = 4;
  auto* ones = up(Vec(D, 1));
  auto make_ix = [&](int keep) {
    return SparseIndex{D, Q, GR, keep, 64, 10000000.0, MRoPE{{11, 11, 10}, 1, nullptr}, ones, ones, 1e-6f, 0.f};
  };
  {
    const bool ok = qsa_decode_tc_parts(-1, 16, 2, 256) == 3 && qsa_decode_tc_parts(-1, 8, 2, 256) == 3 &&
                    qsa_decode_tc_parts(-1, 16, 2, 128) == 3 && qsa_decode_tc_parts(-1, 2, 2, 128) == 3 &&
                    qsa_decode_tc_parts(-1, 24, 2, 256) == 0 && qsa_decode_tc_parts(-1, 16, 2, 64) == 0 &&
                    qsa_decode_tc_parts(0, 16, 2, 256) == 0 && qsa_decode_tc_parts(1, 16, 2, 256) == 1 &&
                    qsa_decode_tc_parts(2, 16, 2, 256) == 2 && qsa_decode_tc_parts(3, 16, 2, 256) == 3;
    std::printf("  %-4s parts: three by default at G <= 8 and head dim 128/256, 1-3 on request, none past G 8 or at head dim 64\n",
                ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
  }

  // Against float64, and through a cache's cells.
  using kv_storage::KvFormat;
  {
    constexpr int keep = 512, R = 3, nkv = 2;
    for (int hd : {128, 256})
      for (int G : {1, 2, 4, 6, 8}) {
        if (!kernels_fit(qsa_attention_fits(hd), "decode TC, head dim " + std::to_string(hd))) continue;
        for (KvFormat fmt : {KvFormat::binary16, KvFormat::fp8, KvFormat::nvfp4})
          // At 16 keys the first FP8/NVFP4 value tile has only zero scales. Then one and two live lanes follow.
          for (const auto [base, zero_scale_rows] : {std::pair{15, 16}, std::pair{30, 0}, std::pair{8191, 0}}) {
            seed("qsa decode tc", hd, G, int(fmt), base);
            const int nh = G * nkv;
            const SparseIndex ix = make_ix(keep);
            TestKv tkv = make_test_kv(base + R, nkv, hd, fmt, zero_scale_rows);
            std::vector<int> sel(size_t(R) * keep);
            std::vector<std::vector<int>> keys(R);
            for (int r = 0; r < R; ++r) {
              const int q_pos = base + r, groups = (q_pos + 1) / GR;
              const std::vector<int> g = random_groups(groups, keep, groups - 1);
              std::copy(g.begin(), g.end(), sel.begin() + ptrdiff_t(r) * keep);
              keys[size_t(r)] = qsa_row_keys(q_pos, GR, keep, &sel[size_t(r) * keep]);
            }
            const size_t n = size_t(R) * nh * hd;
            const Vec q = randv(n), gate = randv(n);
            const Vec want = qsa_attend_ref(tkv, nh, nkv, hd, q, nullptr, keys);
            const Vec want_g = qsa_attend_ref(tkv, nh, nkv, hd, q, &gate, keys);
            float *dq = up(q), *dg = up(gate), *out = dev<float>(n);
            int* dsel = upload_values(sel.data(), sel.size());
            float* part = dev<float>(size_t(FLYX_MAX_ROWS) * nh * kQsaDecodeSplits * (hd + 2));
            DevParams* p = params(base);
            const std::string tag = std::to_string(nh) + "/" + std::to_string(nkv) + " x " + std::to_string(hd) + " " +
                                    kv_fmt_tag(fmt) + ", " + std::to_string(keys[0].size()) + "+ keys";
            auto run = [&](const KvRef& kv, const int* map, const KvRef& far, bool split, bool gated, int np) {
              qsa_selected_attention(ix, dsel, dq, kv, nh, nkv, hd, gated ? dg : nullptr, nh * hd, out, 0, R, p,
                                     nullptr, 0, split ? part : nullptr, kQsaDecodeSplits, false, map, far, {}, np);
              return down(out, n);
            };
            for (int np : {1, 2, 3}) {
              if (np != 3 && !kEveryKernel) continue;
              Vec got, ref;
              for (bool split : {false, true})
                for (bool gated : {false, true}) {
                  const Vec o = run(tkv.ref, nullptr, {}, split, gated, np);
                  got.insert(got.end(), o.begin(), o.end());
                  ref.insert(ref.end(), (gated ? want_g : want).begin(), (gated ? want_g : want).end());
                }
              const double tol = np == 1 ? 3e-3 : np == 2 ? (base > 1000 ? 1e-4 : 2e-5) : (base > 1000 ? 2e-5 : 2e-6);
              expect("decode TC " + std::to_string(np) + " part" + (np > 1 ? "s" : "") + " vs float64 (" + tag + ")",
                     got, ref, tol);
            }
            if (base > (keep + 1) * GR) {
              QsaCells cells = qsa_cells(tkv, nkv, hd, GR, (keep + 1) * GR, 2 * GR, base, R, sel);
              for (int np : {1, 3}) {
                if (np != 3 && !kEveryKernel) continue;
                Vec in_place, via_cells;
                for (bool split : {false, true}) {
                  const Vec a = run(tkv.ref, nullptr, {}, split, split, np);
                  const Vec b = run(cells.kv, cells.map, cells.far, split, split, np);
                  in_place.insert(in_place.end(), a.begin(), a.end());
                  via_cells.insert(via_cells.end(), b.begin(), b.end());
                }
                expect("decode TC " + std::to_string(np) + " part" + (np > 1 ? "s" : "") + " QSA cache cells (" + tag +
                           ": " + std::to_string(cells.slotted) + " slots " + std::to_string(cells.spilled) +
                           " spill " + std::to_string(cells.ringed) + " ring)",
                       via_cells, in_place, 0);
              }
              free_kv(cells.kv);
              free_kv(cells.far);
              CK(cudaFree(cells.map));
            }
            free_kv(tkv.ref);
            CK(cudaFree(dq));
            CK(cudaFree(dg));
            CK(cudaFree(out));
            CK(cudaFree(dsel));
            CK(cudaFree(part));
          }
      }
  }

  // Gate 4: 16 rows in one launch, their first 8, and each alone (at its own position) the same bits.
  {
    constexpr int keep = 512, RR = 16, nkv = 2, base = 8190;
    struct Shape {
      int G, hd;
      KvFormat fmt;
    };
    for (const Shape& s : {Shape{8, 256, KvFormat::binary16}, Shape{8, 256, KvFormat::fp8},
                           Shape{8, 256, KvFormat::nvfp4}, Shape{4, 256, KvFormat::fp8},
                           Shape{4, 256, KvFormat::nvfp4}, Shape{2, 128, KvFormat::binary16},
                           Shape{6, 128, KvFormat::fp8}, Shape{6, 128, KvFormat::nvfp4}})
      for (int np : {1, 3}) {
        if (!kEveryKernel && (np != 3 || !qsa_attention_fits(s.hd))) continue;
        seed("qsa decode tc gate 4", s.G, s.hd, int(s.fmt), np);
        const int nh = s.G * nkv, hd = s.hd;
        const SparseIndex ix = make_ix(keep);
        TestKv tkv = make_test_kv(base + RR, nkv, hd, s.fmt);
        std::vector<int> sel(size_t(RR) * keep);
        for (int r = 0; r < RR; ++r) {
          const int groups = (base + r + 1) / GR;
          const std::vector<int> g = random_groups(groups, keep, groups - 1);
          std::copy(g.begin(), g.end(), sel.begin() + ptrdiff_t(r) * keep);
        }
        const size_t row = size_t(nh) * hd, n = RR * row;
        float *dq = up(randv(n)), *dg = up(randv(n));
        float *out16 = dev<float>(n), *out8 = dev<float>(n), *out1 = dev<float>(n);
        int* dsel = upload_values(sel.data(), sel.size());
        float* part = dev<float>(size_t(FLYX_MAX_ROWS) * nh * kQsaDecodeSplits * (hd + 2));
        qsa_selected_attention(ix, dsel, dq, tkv.ref, nh, nkv, hd, dg, nh * hd, out16, 0, RR, params(base), nullptr, 0,
                               part, kQsaDecodeSplits, false, nullptr, {}, {}, np);
        qsa_selected_attention(ix, dsel, dq, tkv.ref, nh, nkv, hd, dg, nh * hd, out8, 0, 8, params(base), nullptr, 0,
                               part, kQsaDecodeSplits, false, nullptr, {}, {}, np);
        for (int r = 0; r < RR; ++r)
          qsa_selected_attention(ix, dsel + size_t(r) * keep, dq + r * row, tkv.ref, nh, nkv, hd, dg + r * row,
                                 nh * hd, out1 + r * row, 0, 1, params(base + r), nullptr, 0, part, kQsaDecodeSplits,
                                 false, nullptr, {}, {}, np);
        const std::string tag = std::to_string(nh) + "/" + std::to_string(nkv) + " x " + std::to_string(hd) + " " +
                                kv_fmt_tag(s.fmt) + ", " + std::to_string(np) + " part" + (np > 1 ? "s" : "");
        const Vec all = down(out16, n);
        expect("decode TC Gate 4 R=16 vs R=1 (" + tag + ")", all, down(out1, n), 0);
        expect("decode TC Gate 4 R=8 vs R=16 (" + tag + ")", down(out8, 8 * row),
               Vec(all.begin(), all.begin() + ptrdiff_t(8 * row)), 0);
        free_kv(tkv.ref);
        for (float* b : {dq, dg, out16, out8, out1, part}) CK(cudaFree(b));
        CK(cudaFree(dsel));
      }
  }

  // A draft tree of 16 rows (each a child of a random row before it) in one launch: each row the bits of its path
  // decoded alone as a chain (its ancestors' K/V at the positions after the anchor).
  {
    constexpr int keep = 128, N = 16, nkv = 2, base = 1001;
    seed("qsa decode tc tree");
    TreeRows tr{};
    tr.n = N;
    tr.depth[0] = 0;
    tr.path[0][0] = 0;
    for (int i = 1; i < N; ++i) {
      const int parent = int(rng() % unsigned(i));
      tr.depth[i] = tr.depth[parent] + 1;
      for (int d = 0; d <= tr.depth[parent]; ++d) tr.path[i][d] = tr.path[parent][d];
      tr.path[i][tr.depth[i]] = static_cast<unsigned char>(i);
    }
    TreeRows* dtree = upload_values(&tr, 1);
    struct Shape {
      int G, hd;
    };
    for (const Shape& s : {Shape{4, 256}, Shape{8, 256}, Shape{2, 128}})
      for (KvFormat fmt : {KvFormat::binary16, KvFormat::fp8, KvFormat::nvfp4}) {
        if (!kEveryKernel && !qsa_attention_fits(s.hd)) continue;
        seed("qsa decode tc tree", s.G, s.hd, int(fmt));
        const int nh = s.G * nkv, hd = s.hd;
        const bool scaled = fmt != KvFormat::binary16;
        const SparseIndex ix = make_ix(keep);
        TestKv tkv = make_test_kv(base + N, nkv, hd, fmt);
        // The chain's cache: the tree's, its positions after the anchor rewritten a row at a time.
        const size_t kv_row = size_t(kv_storage::row_bytes(nkv, hd, fmt)), cells = size_t(base + N);
        KvRef chain{};
        chain.fmt = fmt;
        chain.k = dev<uint8_t>(cells * kv_row);
        chain.v = dev<uint8_t>(cells * kv_row);
        CK(cuda_copy(chain.k, tkv.ref.k, cells * kv_row, cudaMemcpyDeviceToDevice));
        CK(cuda_copy(chain.v, tkv.ref.v, cells * kv_row, cudaMemcpyDeviceToDevice));
        if (scaled) {
          chain.ks = dev<float>(cells * nkv);
          chain.vs = dev<float>(cells * nkv);
          CK(cuda_copy(chain.ks, tkv.ref.ks, cells * nkv * 4, cudaMemcpyDeviceToDevice));
          CK(cuda_copy(chain.vs, tkv.ref.vs, cells * nkv * 4, cudaMemcpyDeviceToDevice));
        }
        std::vector<int> sel(size_t(N) * keep);
        for (int r = 0; r < N; ++r) {
          const int groups = (base + tr.depth[r] + 1) / GR;  // the last group past the anchor: tree slots
          const std::vector<int> g = random_groups(groups, keep, groups - 1);
          std::copy(g.begin(), g.end(), sel.begin() + ptrdiff_t(r) * keep);
        }
        const size_t row = size_t(nh) * hd, n = N * row;
        float *dq = up(randv(n)), *dg = up(randv(n)), *out_tree = dev<float>(n), *out_chain = dev<float>(n);
        int* dsel = upload_values(sel.data(), sel.size());
        float* part = dev<float>(size_t(FLYX_MAX_ROWS) * nh * kQsaDecodeSplits * (hd + 2));
        for (int np : {1, 3})
          for (bool split : {false, true}) {
            if (np != 3 && !kEveryKernel) continue;
            float* pt = split ? part : nullptr;
            qsa_selected_attention(ix, dsel, dq, tkv.ref, nh, nkv, hd, dg, nh * hd, out_tree, 0, N, params(base),
                                   dtree, 0, pt, kQsaDecodeSplits, false, nullptr, {}, {}, np);
            for (int r = 0; r < N; ++r) {
              for (int d = 0; d <= tr.depth[r]; ++d) {
                const size_t to = size_t(base + d), from = size_t(base + tr.path[r][d]);
                const auto* sk = static_cast<const uint8_t*>(tkv.ref.k);
                const auto* sv = static_cast<const uint8_t*>(tkv.ref.v);
                CK(cuda_copy(static_cast<uint8_t*>(chain.k) + to * kv_row, sk + from * kv_row, kv_row,
                             cudaMemcpyDeviceToDevice));
                CK(cuda_copy(static_cast<uint8_t*>(chain.v) + to * kv_row, sv + from * kv_row, kv_row,
                             cudaMemcpyDeviceToDevice));
                if (scaled) {
                  CK(cuda_copy(chain.ks + to * nkv, tkv.ref.ks + from * nkv, nkv * 4, cudaMemcpyDeviceToDevice));
                  CK(cuda_copy(chain.vs + to * nkv, tkv.ref.vs + from * nkv, nkv * 4, cudaMemcpyDeviceToDevice));
                }
              }
              qsa_selected_attention(ix, dsel + size_t(r) * keep, dq + r * row, chain, nh, nkv, hd, dg + r * row,
                                     nh * hd, out_chain + r * row, 0, 1, params(base + tr.depth[r]), nullptr, 0, pt,
                                     kQsaDecodeSplits, false, nullptr, {}, {}, np);
            }
            const std::string tag = std::to_string(nh) + "/" + std::to_string(nkv) + " x " + std::to_string(hd) + " " +
                                    kv_fmt_tag(fmt) + ", " + std::to_string(np) + " part" +
                                    (np > 1 ? "s" : "") + (split ? ", split-K" : ", one split");
            expect("decode TC tree vs paths alone (" + tag + ")", down(out_tree, n), down(out_chain, n), 0);
          }
        free_kv(tkv.ref);
        free_kv(chain);
        for (float* b : {dq, dg, out_tree, out_chain, part}) CK(cudaFree(b));
        CK(cudaFree(dsel));
      }
    CK(cudaFree(dtree));
  }

  // Fused Q8 staging in k_qsa_attend_combine: bit-identical to float32 combine + blocks_stage across TC/GQA,
  // FP16/FP8/NVFP4, gated/ungated, and Gate 4 row counts (R=1 vs R=8 vs R=16).
  {
    constexpr int keep = 512, RR = 16, nkv = 2, base = 8190;
    struct Q8Case {
      int G, hd, tc;
      KvFormat fmt;
      bool gated;
    };
    for (const Q8Case& c : {Q8Case{8, 256, 3, KvFormat::fp8, true}, Q8Case{8, 256, 0, KvFormat::fp8, true},
                            Q8Case{8, 256, 3, KvFormat::nvfp4, true}, Q8Case{8, 256, 0, KvFormat::nvfp4, true},
                            Q8Case{4, 128, 3, KvFormat::binary16, false}, Q8Case{4, 128, 3, KvFormat::nvfp4, false}}) {
      if (!kEveryKernel && !qsa_attention_fits(c.hd)) continue;
      seed("qsa combine q8 stage", c.G, c.hd, c.tc, int(c.fmt), c.gated);
      const int nh = c.G * nkv, hd = c.hd, K = nh * hd;
      const SparseIndex ix = make_ix(keep);
      TestKv tkv = make_test_kv(base + RR, nkv, hd, c.fmt);
      std::vector<int> sel(size_t(RR) * keep);
      for (int r = 0; r < RR; ++r) {
        const int groups = (base + r + 1) / GR;
        const std::vector<int> g = random_groups(groups, keep, groups - 1);
        std::copy(g.begin(), g.end(), sel.begin() + ptrdiff_t(r) * keep);
      }
      const size_t n = size_t(RR) * K;
      float *dq = up(randv(n)), *dg = c.gated ? up(randv(n)) : nullptr, *out_f32 = dev<float>(n);
      int* dsel = upload_values(sel.data(), sel.size());
      float* part = dev<float>(size_t(FLYX_MAX_ROWS) * nh * kQsaDecodeSplits * (hd + 2));

      KernelOptions ko{};
      const size_t sb = scratch_bytes(RR, K, false);
      auto* mem_fused = dev<unsigned char>(sb);
      auto* mem_ref = dev<unsigned char>(sb);
      const Scratch sc_fused = scratch_in(mem_fused, sb, RR, K, false);
      const Scratch sc_ref = scratch_in(mem_ref, sb, RR, K, false);
      Launch L_fused{0, &sc_fused, &ko};
      L_fused.round_rows = true;
      Launch L_ref{0, &sc_ref, &ko};
      L_ref.round_rows = true;

      qsa_selected_attention(ix, dsel, dq, tkv.ref, nh, nkv, hd, dg, K, out_f32, 0, RR, params(base), nullptr, 0, part,
                             kQsaDecodeSplits, false, nullptr, {}, {}, c.tc, &L_ref, false);
      blocks_stage(out_f32, K, K, RR, L_ref, true);
      qsa_selected_attention(ix, dsel, dq, tkv.ref, nh, nkv, hd, dg, K, nullptr, 0, RR, params(base), nullptr, 0, part,
                             kQsaDecodeSplits, false, nullptr, {}, {}, c.tc, &L_fused, true);
      CK(cudaDeviceSynchronize());

      std::vector<int8_t> q_f(n), q_r(n);
      std::vector<float> d_f(n / 32), d_r(n / 32), s_f(n / 16), s_r(n / 16);
      CK(cuda_copy(q_f.data(), sc_fused.q8, n, cudaMemcpyDeviceToHost));
      CK(cuda_copy(q_r.data(), sc_ref.q8, n, cudaMemcpyDeviceToHost));
      CK(cuda_copy(d_f.data(), sc_fused.q8_scale, d_f.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(d_r.data(), sc_ref.q8_scale, d_r.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(s_f.data(), sc_fused.q8_sums, s_f.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(s_r.data(), sc_ref.q8_sums, s_r.size() * 4, cudaMemcpyDeviceToHost));
      const bool ok = q_f == q_r && std::memcmp(d_f.data(), d_r.data(), d_f.size() * 4) == 0 &&
                      std::memcmp(s_f.data(), s_r.data(), s_f.size() * 4) == 0;
      std::printf("  %-4s qsa_selected_attention Q8 stage == blocks_stage (%d/%dx%d %s %s %s)\n", ok ? "ok" : "FAIL",
                  nh, nkv, hd, kv_fmt_tag(c.fmt), c.tc ? "TC" : "GQA", c.gated ? "gated" : "nogate");
      if (!ok) ++g_fail;

      // Gate 4: R=1 alone matches row 0 of R=16 bit-exact.
      qsa_selected_attention(ix, dsel, dq, tkv.ref, nh, nkv, hd, dg, K, nullptr, 0, 1, params(base), nullptr, 0, part,
                             kQsaDecodeSplits, false, nullptr, {}, {}, c.tc, &L_ref, true);
      CK(cudaDeviceSynchronize());
      std::vector<int8_t> q1(K);
      std::vector<float> d1(K / 32), s1(K / 16);
      CK(cuda_copy(q1.data(), sc_ref.q8, K, cudaMemcpyDeviceToHost));
      CK(cuda_copy(d1.data(), sc_ref.q8_scale, d1.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(s1.data(), sc_ref.q8_sums, s1.size() * 4, cudaMemcpyDeviceToHost));
      const bool ok1 = std::memcmp(q1.data(), q_f.data(), K) == 0 &&
                       std::memcmp(d1.data(), d_f.data(), d1.size() * 4) == 0 &&
                       std::memcmp(s1.data(), s_f.data(), s1.size() * 4) == 0;
      std::printf("  %-4s qsa_selected_attention Q8 stage Gate 4 R=1 == R=16 (%d/%dx%d)\n", ok1 ? "ok" : "FAIL", nh,
                  nkv, hd);
      if (!ok1) ++g_fail;

      free_kv(tkv.ref);
      for (float* b : {dq, dg, out_f32, part})
        if (b) CK(cudaFree(b));
      CK(cudaFree(dsel));
      CK(cudaFree(mem_fused));
      CK(cudaFree(mem_ref));
    }
  }
  // Tiled prompt-pass Q8 output layout:
  // Hosted-QSA prefill tiles in chunks of kQsaCacheTile=8 in passes of more than 16 rows.  Passing total_rows=R must
  // select pass layout (o.q8_sums == nullptr) and match blocks_stage(..., q8=true) bit-for-bit across all tiles;
  // omitting total_rows on a <=16-row tile must still refuse with std::invalid_argument.
  {
    constexpr int GR = 4, keep = 8, base = 96, nkv = 2;
    for (int R : {17, 24}) {
      for (const KvFormat fmt : {KvFormat::fp8, KvFormat::binary16}) {
        seed("qsa pass tiled q8 stage", R, int(fmt));
        const int nh = 8 * nkv, hd = qsa_attention_fits(128) ? 128 : 256, K = nh * hd;
        const SparseIndex ix = make_ix(keep);
        TestKv tkv = make_test_kv(base + R, nkv, hd, fmt);
        std::vector<int> sel(size_t(R) * keep);
        for (int r = 0; r < R; ++r) {
          const int groups = (base + r + 1) / GR;
          const std::vector<int> g = random_groups(groups, keep, groups - 1);
          std::copy(g.begin(), g.end(), sel.begin() + ptrdiff_t(r) * keep);
        }
        const size_t n = size_t(R) * K;
        float* dq = up(randv(n));
        float* dg = up(randv(n));
        float* out_f32 = dev<float>(n);
        float* out_scratch = dev<float>(n);
        int* dsel = upload_values(sel.data(), sel.size());
        DevParams* p = params(base);

        KernelOptions ko{};
        const size_t sb = scratch_bytes(R, K, /*q8_parts=*/true);
        auto* mem_fused = dev<unsigned char>(sb);
        auto* mem_ref = dev<unsigned char>(sb);
        const Scratch sc_fused = scratch_in(mem_fused, sb, R, K, /*q8_parts=*/true);
        const Scratch sc_ref = scratch_in(mem_ref, sb, R, K, /*q8_parts=*/true);
        Launch L_fused{0, &sc_fused, &ko};
        Launch L_ref{0, &sc_ref, &ko};

        bool threw_missing_total = false;
        try {
          qsa_selected_attention(ix, dsel, dq, tkv.ref, nh, nkv, hd, dg, K, out_scratch, 0, kQsaCacheTile, p, nullptr,
                                 0, nullptr, 1, /*prefill_tc=*/true, nullptr, {}, {}, 0, &L_fused, /*stage_q8=*/true);
        } catch (const std::invalid_argument&) {
          threw_missing_total = true;
        }
        std::printf("  %-4s qsa_selected_attention pass Q8 tile refuses total_rows=0 (R=%d %s)\n",
                    threw_missing_total ? "ok" : "FAIL", R, kv_fmt_tag(fmt));
        if (!threw_missing_total) ++g_fail;

        qsa_selected_attention(ix, dsel, dq, tkv.ref, nh, nkv, hd, dg, K, out_f32, 0, R, p, nullptr, 0, nullptr, 1,
                               /*prefill_tc=*/true, nullptr, {}, {}, 0, &L_ref, /*stage_q8=*/false);
        blocks_stage(out_f32, K, K, R, L_ref, /*q8=*/true);

        CK(cudaMemset(sc_fused.q8, 0xa5, n));
        CK(cudaMemset(sc_fused.q8_scale, 0xa5, (n / 32) * sizeof(float)));
        for (int at = 0; at < R; at += kQsaCacheTile) {
          const int m = std::min(kQsaCacheTile, R - at);
          qsa_selected_attention(ix, dsel + size_t(at) * keep, dq, tkv.ref, nh, nkv, hd, dg, K, out_scratch, at, m, p,
                                 nullptr, 0, nullptr, 1, /*prefill_tc=*/true, nullptr, {}, {}, 0, &L_fused,
                                 /*stage_q8=*/true, /*total_rows=*/R);
        }
        CK(cudaDeviceSynchronize());

        std::vector<int8_t> q_f(n), q_r(n);
        std::vector<float> d_f(n / 32), d_r(n / 32);
        CK(cuda_copy(q_f.data(), sc_fused.q8, n, cudaMemcpyDeviceToHost));
        CK(cuda_copy(q_r.data(), sc_ref.q8, n, cudaMemcpyDeviceToHost));
        CK(cuda_copy(d_f.data(), sc_fused.q8_scale, d_f.size() * 4, cudaMemcpyDeviceToHost));
        CK(cuda_copy(d_r.data(), sc_ref.q8_scale, d_r.size() * 4, cudaMemcpyDeviceToHost));
        const bool ok = q_f == q_r && std::memcmp(d_f.data(), d_r.data(), d_f.size() * 4) == 0;
        std::printf("  %-4s qsa_selected_attention tiled pass Q8 == blocks_stage (R=%d %s)\n", ok ? "ok" : "FAIL", R,
                    kv_fmt_tag(fmt));
        if (!ok) ++g_fail;

        free_kv(tkv.ref);
        for (float* b : {dq, dg, out_f32, out_scratch}) CK(cudaFree(b));
        CK(cudaFree(dsel));
        CK(cudaFree(p));
        CK(cudaFree(mem_fused));
        CK(cudaFree(mem_ref));
      }
    }
  }
  CK(cudaFree(ones));
}

// Partial-group rollback/re-materialization across FP32, FP16, and FP8 group_keys + 2-stage chunked select (n > 16384
// with cutoff ties) bit-identical to k_select_long.
void test_sparse_index_rollback_and_prec() {
  std::printf("sparse index rollback, precision & 2-stage select\n");
  constexpr int D = 128, Q = 4, G = 4, keep = 6, rot = 64, total = 51, ckp = 34, nh = 8, nkv = 2,
                hd = kEveryKernel ? 128 : 256;
  seed("sparse index rollback", total, ckp);
  auto* ones = up(Vec(D, 1));
  SparseIndex ix{D, Q, G, keep, rot, 10000000.0, MRoPE{{11, 11, 10}, 1, nullptr}, ones, ones, 1e-6f, 0.f};
  Vec packed = randv(size_t(total) * (Q + 1) * D);
  Vec junk = randv(size_t(total - ckp) * (Q + 1) * D, 5.0);
  Vec q = randv(size_t(total) * nh * hd), gate = randv(size_t(total) * nh * hd);
  const TestKv tkv = make_test_kv(total, nkv, hd, false);
  const char* pnames[3] = {"fp32", "fp16", "fp8"};
  for (int prec = 0; prec < 3; ++prec) {
    if (!scores_index(Q, D, prec)) continue;
    const int max_groups = total / G + 2, raw_ring = 32;
    IndexCache c_clean = make_index_cache(max_groups, raw_ring, D, prec);
    IndexCache c_rb = make_index_cache(max_groups, raw_ring, D, prec);
    float* scores = dev<float>(size_t(kIndexTile) * max_groups);
    int* sel_clean = dev<int>(size_t(kIndexTile) * keep);
    int* sel_rb = dev<int>(size_t(kIndexTile) * keep);
    float* part = dev<float>(size_t(kIndexTile) * nh * kQsaDecodeSplits * (hd + 2));
    float *out_clean = dev<float>(size_t(total) * nh * hd), *out_rb = dev<float>(size_t(total) * nh * hd);
    float *dq = up(q), *dg = up(gate);

    // Clean run: 0..total
    indexed_attention(ix, up(packed), c_clean, scores, max_groups, sel_clean, dq, tkv.ref, nh, nkv, hd, dg, nh * hd,
                      out_clean, total, params(0), nullptr, 0, kIndexTile, part, kQsaDecodeSplits, false);

    // Rollback run: 0..ckp (34 = 8 full groups + 2 tail tokens), save tail raw rows [32, 33], overwrite 34..51 with
    // junk (corrupting materialized groups 8..12), restore tail raw rows [32, 33], replay 34..51.
    indexed_attention(ix, up(packed), c_rb, scores, max_groups, sel_rb, dq, tkv.ref, nh, nkv, hd, dg, nh * hd, out_rb,
                      ckp, params(0), nullptr, 0, kIndexTile, part, kQsaDecodeSplits, false);
    const int rem = ckp % G, gstart = ckp - rem;
    std::vector<float> saved_tail(size_t(rem) * (D + 3));
    CK(cudaDeviceSynchronize());
    for (int t = 0; t < rem; ++t) {
      const int slot = (gstart + t) % raw_ring;
      CK(cuda_copy(&saved_tail[size_t(t) * (D + 3)], c_rb.raw + size_t(slot) * (D + 3), (D + 3) * sizeof(float),
                   cudaMemcpyDeviceToHost));
    }
    index_keys(ix, up(junk), c_rb, total - ckp, params(ckp), 0);
    CK(cudaDeviceSynchronize());
    for (int t = 0; t < rem; ++t) {
      const int slot = (gstart + t) % raw_ring;
      CK(cuda_copy(c_rb.raw + size_t(slot) * (D + 3), &saved_tail[size_t(t) * (D + 3)], (D + 3) * sizeof(float),
                   cudaMemcpyHostToDevice));
    }
    float* d_replay = up(Vec(packed.begin() + size_t(ckp) * (Q + 1) * D, packed.end()));
    indexed_attention(ix, d_replay, c_rb, scores, max_groups, sel_rb, dq + size_t(ckp) * nh * hd, tkv.ref, nh, nkv, hd,
                      dg + size_t(ckp) * nh * hd, nh * hd, out_rb + size_t(ckp) * nh * hd, total - ckp, params(ckp),
                      nullptr, 0, kIndexTile, part, kQsaDecodeSplits, false);
    expect(std::string("rollback exact (") + pnames[prec] + ")", down(out_rb, size_t(total) * nh * hd),
           down(out_clean, size_t(total) * nh * hd), 0);
  }

  // 2-stage chunked select (20000 groups > kQsaSelectSplitMin = 16384) vs k_select_long with intentional cutoff ties.
  {
    constexpr int ng = 20000, k2 = 64, R2 = 3;
    SparseIndex ix2{D, Q, G, k2, 0, 10000.0, {}, ones, ones, 1e-6f, 0.f};
    IndexCache c2 = make_index_cache(ng + 2, 64, D);
    // Materialize group keys directly: 40 high groups (>0), 100 tied groups (== 1.0), rest negative (ReLU -> 0.0).
    std::vector<float> gkeys(size_t(ng) * D, -1.f);
    for (int i = 0; i < 40; ++i) {
      const int g = (i * 499 + 17) % ng;
      std::fill_n(&gkeys[size_t(g) * D], D, 2.f + 0.01f * i);
    }
    for (int i = 0; i < 100; ++i) {
      const int g = (i * 197 + 5) % ng;
      if (gkeys[size_t(g) * D] < 0.f) std::fill_n(&gkeys[size_t(g) * D], D, 1.f);
    }
    if (c2.prec == kIndexFp32) {
      CK(cuda_copy(c2.groups, gkeys.data(), gkeys.size() * sizeof(float), cudaMemcpyHostToDevice));
    } else {  // FP8: a group's keys are one value, its sign in the codes (1 or -1) and its size the scale
      std::vector<uint8_t> codes(gkeys.size());
      std::vector<float> scales(size_t(ng) + 2);
      for (size_t i = 0; i < gkeys.size(); ++i) codes[i] = gkeys[i] < 0.f ? 0xb8 : 0x38;
      for (int g = 0; g < ng; ++g) scales[size_t(g)] = std::abs(gkeys[size_t(g) * D]);
      CK(cuda_copy(c2.groups, codes.data(), codes.size(), cudaMemcpyHostToDevice));
      CK(cuda_copy(c2.group_scales, scales.data(), scales.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    Vec p2(size_t(R2) * (Q + 1) * D, 1.f);
    float* dp2 = up(p2);
    qsa_write_index(ix2, dp2, c2, R2, params(ng * G), nullptr, 0);
    float* scores = dev<float>(size_t(R2) * (ng + 1));
    int *sel1 = dev<int>(size_t(R2) * k2), *sel2 = dev<int>(size_t(R2) * k2);
    void* scratch = dev<uint8_t>(qsa_select_scratch_bytes(R2, k2));
    qsa_score_and_select(ix2, dp2, c2, 0, R2, scores, ng + 1, sel1, params(ng * G), nullptr, 0, false, nullptr);
    qsa_score_and_select(ix2, dp2, c2, 0, R2, scores, ng + 1, sel2, params(ng * G), nullptr, 0, false, scratch);
    const bool exact = down_i(sel1, size_t(R2) * k2) == down_i(sel2, size_t(R2) * k2);
    std::printf("  %-4s 2-stage chunked select == k_select_long (20000 groups, cutoff ties)\n", exact ? "ok" : "FAIL");
    if (!exact) ++g_fail;
  }
}

// qsa_select_groups against the canonical top groups (the larger score first, ties to the earlier group, kept in
// ascending group order; a score at or below zero, or NaN, counts as zero as the select's keys do) on scores built to
// reach each way the select ends: distinct scores (the kth key's bin whole at some pass), ties at the cut (all three
// radix passes), all zeros and zeros at the cut (bin 0 of equal keys), denormals beside the zeros at the cut (bin 0 of
// unequal keys), a bin taken whole at the first pass and at the second.  Rows of 8192 groups keeping 2048 and 512
// (Qwen4's 32K), short rows and rows that keep every group (n <= keep), 16384 (the most registers), 20000 without
// scratch (k_select_long: its bracket, or where that overflows the radix select reading its scores again a sweep) and
// with it (2-stage), 65539 keeping 512 (k_select_long's sweeps of 16 steps at a time, the last partial), and 2-stage
// rows whose merge holds its keys in registers, 40000, 20000 and 33000 keeping 1024 (every chunk full; every chunk
// short of keep; the last chunk alone short), or sweeps past them, 66000 and 70000 keeping 2048 (the last chunk short;
// every chunk full, read in place).  Every row's groups, bit for bit.
void test_qsa_select() {
  std::printf("qsa select\n");
  struct Config {
    int n_max, keep, rows;
    bool scratch;
    int stride = 0;  // 0: n_max + 1
  };
  // Past a stride of 16385 a launch without scratch runs k_select_long whatever its rows' lengths: rows far shorter
  // than the stride (600 keeping 300 with warps of no keys, 2100 and 3000 keeping 2048 sampled whole, 2100 with no
  // lower bracket, 5000 and 16384 sampled in part), a bracket with no upper end (70000 keeping 16), and at 20000 and
  // 262150 groups the keep largest off or on the sample (its bracket missing them either way).  The 2-stage rows
  // again without scratch (k_select_long), and every launch again programmatic: the same groups.
  const Config configs[] = {
      {8192, 2048, 4, false},        {8192, 512, 4, false},         {3000, 64, 3, false},
      {66, 64, 4, false},            {16384, 512, 2, false},        {20000, 300, 2, false},
      {20000, 300, 3, true},         {40000, 1024, 2, true},        {65539, 512, 2, false},
      {20000, 1024, 2, true},        {33000, 1024, 2, true},        {66000, 2048, 2, true},
      {70000, 2048, 2, true},        {20000, 2048, 2, false},       {262150, 2048, 2, false},
      {70000, 16, 2, false},         {600, 300, 2, false, 20001},   {2100, 2048, 2, false, 20001},
      {3000, 2048, 2, false, 20001}, {5000, 2048, 2, false, 20001}, {16384, 2048, 2, false, 20001},
  };
  enum Pattern {
    kDistinct, kTies, kZeros, kZerosAtCut, kDenormalsAtCut, kBinWhole0, kBinWhole1, kOffSample, kOnSample, kPatterns
  };
  const char* names[kPatterns] = {"distinct",
                                  "ties at the cut",
                                  "all zeros",
                                  "zeros at the cut",
                                  "denormals at the cut",
                                  "bin whole at pass 0",
                                  "bin whole at pass 1",
                                  "the keep largest off the sample",
                                  "the keep largest on the sample"};
  auto key_of = [](float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return v > 0.f ? u : 0u;
  };
  KernelOptions ko_pdl = opts(TL);
  ko_pdl.pdl = true;
  Launch L_pdl = TL;
  L_pdl.opt = &ko_pdl;
  for (const Config& c : configs) {
    // groups of 1: row r sees position + r + 1
    const int stride = c.stride ? c.stride : c.n_max + 1, position = c.n_max - c.rows;
    float* d_scores = dev<float>(size_t(c.rows) * stride);
    int* d_selected = dev<int>(size_t(c.rows) * c.keep);
    void* scratch = c.scratch ? dev<uint8_t>(qsa_select_scratch_bytes(c.rows, c.keep)) : nullptr;
    SparseIndex ix{};
    ix.group = 1;
    ix.keep = c.keep;
    const DevParams* p = params(position);
    auto run_select = [&](void* with_scratch, const Launch* L) {
      CK(cudaMemset(d_selected, 0xff, size_t(c.rows) * c.keep * sizeof(int)));
      qsa_select_groups(ix, d_scores, stride, d_selected, 0, c.rows, p, nullptr, 0, with_scratch, L);
      return down_i(d_selected, size_t(c.rows) * c.keep);
    };
    for (int pattern = 0; pattern < kPatterns; ++pattern) {
      seed("qsa select", c.n_max, c.keep, pattern);
      std::uniform_real_distribution<float> u01(0.f, 1.f);
      std::uniform_int_distribution<int> pick(0, c.n_max - 1);
      std::vector<float> scores(size_t(c.rows) * stride, 0.f);
      for (int r = 0; r < c.rows; ++r) {
        float* s = &scores[size_t(r) * stride];
        const int n = position + r + 1;
        // Set `count` distinct groups of the row's first n to value(k), k = 0 .. count - 1.
        auto scatter = [&](int count, auto value) {
          std::vector<int> ids(n);
          std::iota(ids.begin(), ids.end(), 0);
          std::shuffle(ids.begin(), ids.end(), rng);
          for (int k = 0; k < std::min(count, n); ++k) s[ids[k]] = value(k);
        };
        switch (pattern) {
          case kDistinct:  // half below zero; the rest over 20 octaves
            for (int i = 0; i < n; ++i) s[i] = u01(rng) < 0.5f ? -u01(rng) : std::exp2(20.f * u01(rng) - 10.f);
            break;
          case kTies:  // five values (zero among them) and a NaN or minus zero here and there
            for (int i = 0; i < n; ++i) s[i] = 0.5f * float(pick(rng) % 5);
            for (int k = 0; k < 8; ++k) s[pick(rng) % n] = k & 1 ? std::nanf("") : -0.f;
            break;
          case kZeros:
            for (int i = 0; i < n; ++i) s[i] = i % 3 ? -1.f : 0.f;
            break;
          case kZerosAtCut:  // fewer positives than kept
            for (int i = 0; i < n; ++i) s[i] = -u01(rng);
            scatter(c.keep / 2, [&](int) { return 0.25f + u01(rng); });
            break;
          case kDenormalsAtCut:  // fewer positives than kept, then denormals (bin 0 of the first pass), then zeros
            scatter(c.keep / 2 + c.keep / 4, [&](int k) {
              return k < c.keep / 2 ? 1.f + u01(rng) : std::ldexp(float(1 + k % 7), -140);
            });
            break;
          case kBinWhole0:  // keep - 3 large, then three in one first-pass bin (1, 1 + 2^-5, 1 + 2^-6), the rest small
            for (int i = 0; i < n; ++i) s[i] = 0.01f * u01(rng);
            scatter(c.keep, [&](int k) {
              return k < c.keep - 3 ? 1000.f + float(k) : 1.f + std::ldexp(1.f, -(4 + c.keep - k));
            });
            break;
          case kBinWhole1:  // keep - 3 large, then five in one first-pass bin differing in the second pass's bits
            for (int i = 0; i < n; ++i) s[i] = 0.01f * u01(rng);
            scatter(c.keep + 2, [&](int k) {
              return k < c.keep - 3 ? 1000.f + float(k) : 1.f + std::ldexp(float(k - c.keep + 4), -8);
            });
            break;
          case kOffSample:  // the keep largest off the sample: the bracket below them, more than keep above it
          case kOnSample: {  // the keep largest on it: the bracket among them, fewer than keep at or above it
            const std::vector<char> sampled = select_long_sampled(n);
            std::vector<int> ids;
            for (int i = 0; i < n; ++i)
              if ((sampled[i] != 0) == (pattern == kOnSample)) ids.push_back(i);
            std::shuffle(ids.begin(), ids.end(), rng);
            for (int i = 0; i < n; ++i) s[i] = u01(rng);
            for (int k = 0; k < std::min(c.keep, int(ids.size())); ++k) s[ids[k]] = 10.f + float(k);
            break;
          }
        }
      }
      CK(cuda_copy(d_scores, scores.data(), scores.size() * sizeof(float), cudaMemcpyHostToDevice));
      std::vector<int> want(size_t(c.rows) * c.keep, -1);
      for (int r = 0; r < c.rows; ++r) {
        const int n = position + r + 1;
        const float* s = &scores[size_t(r) * stride];
        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        if (n > c.keep) {
          std::partial_sort(order.begin(), order.begin() + c.keep, order.end(), [&](int a, int b) {
            const uint32_t ka = key_of(s[a]), kb = key_of(s[b]);
            return ka != kb ? ka > kb : a < b;
          });
          order.resize(c.keep);
          std::sort(order.begin(), order.end());
        }
        std::copy(order.begin(), order.end(), want.begin() + size_t(r) * c.keep);
      }
      bool ok = run_select(scratch, nullptr) == want && run_select(scratch, &L_pdl) == want;
      if (c.scratch) ok = ok && run_select(nullptr, nullptr) == want && run_select(nullptr, &L_pdl) == want;
      const std::string how = (c.stride ? " at stride " + std::to_string(stride) : std::string()) +
                              (c.scratch ? " (2-stage, k_select_long)" : stride > 16385 ? " (k_select_long)" : "");
      std::printf("  %-4s select %6d groups keep %4d%s: %s\n", ok ? "ok" : "FAIL", c.n_max, c.keep, how.c_str(),
                  names[pattern]);
      if (!ok) ++g_fail;
    }
  }
}

// The wide pass's tensor-core scores of FP8 group keys (k_score_groups_tc: a CTA's next tile read into registers
// during its MMAs) against float64 (binary16 queries, e4m3 keys, the float32 scale a group, ReLU a head, the heads'
// sum over sqrt(dim)), and bit for bit across tiles: the keys repeat every 256 tiles, so tiles a CTA reads at other
// points of its run (the first before any MMAs, the rest during the MMAs before them) score the same.  Indexer widths
// 4 x 128 (Qwen4), 2 x 256 and 8 x 64, 20000 groups.
void test_qsa_score_tc_fp8() {
  std::printf("qsa score TC FP8\n");
  struct Shape {
    int dim, heads;
  };
  for (const Shape sh : {Shape{128, 4}, Shape{256, 2}, Shape{64, 8}}) {
    const int D = sh.dim, Q = sh.heads, G = 4, R = 16, ng = 20000, keep = 16;
    const int bn = D == 256 ? 32 : 64, period = 256 * bn;  // 256 of k_score_groups_tc's FP8 tiles
    if (!scores_index(Q, D, kIndexFp8, true)) continue;
    seed("qsa score tc fp8", D, Q);
    std::uniform_int_distribution<int> byte(0, 253);
    std::uniform_real_distribution<float> scale(0.5f, 2.f);
    std::vector<uint8_t> keys(size_t(ng) * D);
    std::vector<float> scales(ng);
    for (int g = 0; g < ng; ++g) {
      if (g >= period) {
        std::copy_n(&keys[size_t(g - period) * D], D, &keys[size_t(g) * D]);
        scales[g] = scales[g - period];
        continue;
      }
      for (int d = 0; d < D; ++d) {
        const int b = byte(rng);
        keys[size_t(g) * D + d] = uint8_t(b == 0x7f ? 0xfe : b);  // no NaN code
      }
      scales[g] = scale(rng);
    }
    IndexCache cache = make_index_cache(ng + 2, 64, D, kIndexFp8);
    CK(cuda_copy(cache.groups, keys.data(), keys.size(), cudaMemcpyHostToDevice));
    CK(cuda_copy(cache.group_scales, scales.data(), scales.size() * sizeof(float), cudaMemcpyHostToDevice));
    const Vec proj = randv(size_t(R) * (Q + 1) * D);
    SparseIndex ix{};
    ix.dim = D;
    ix.heads = Q;
    ix.group = G;
    ix.keep = keep;
    const int position = ng * G - R, stride = ng + 1;
    float* scores = dev<float>(size_t(R) * stride);
    qsa_score_groups(ix, up(proj), cache, 0, R, scores, stride, params(position), nullptr, 0, true);
    const Vec got = down(scores, size_t(R) * stride);
    Vec want(got.size(), 0.0), got_seen(got.size(), 0.0);
    bool periodic = true;
    for (int r = 0; r < R; ++r) {
      const int n = (position + r + 1) / G;
      for (int g = 0; g < n; ++g) {
        double total = 0;
        for (int h = 0; h < Q; ++h) {
          double dot = 0;
          for (int d = 0; d < D; ++d) {
            const double q = from_f16(to_f16(float(proj[(size_t(r) * (Q + 1) + h) * D + d])));
            dot += q * ops::e4m3_to_double(keys[size_t(g) * D + d]);
          }
          total += std::max(0.0, dot * scales[g]);
        }
        want[size_t(r) * stride + g] = total / std::sqrt(double(D));
        got_seen[size_t(r) * stride + g] = got[size_t(r) * stride + g];
        if (g >= period && got[size_t(r) * stride + g] != got[size_t(r) * stride + g - period]) periodic = false;
      }
    }
    const std::string tag = std::to_string(Q) + " x " + std::to_string(D);
    expect("score TC FP8 vs float64 (" + tag + ")", got_seen, want, 2e-6);
    std::printf("  %-4s score TC FP8 pipelined tiles == first tiles (%s)\n", periodic ? "ok" : "FAIL", tag.c_str());
    if (!periodic) ++g_fail;
  }
}

// The vector path's scoring as it stood before kScoreUnroll (a warp a group and a row at a time, warp_sum a head),
// kept here as the bits k_score_groups_vec must give: a group's materialized key as each lane reads it (contiguous
// dims d = lane * E + e, else d = lane + 32 * e), its products in the same expressions, ReLU a head, the heads in
// order, over sqrt(dim).
template <int E, int PREC>
__device__ void ref_load_group_key(const IndexCache& cache, int g, int dim, float (&k)[E]) {
  const int lane = threadIdx.x & 31;
  if (dim == 32 * E) {
    if constexpr (PREC == kIndexFp32) {
      const float* kp = static_cast<const float*>(cache.groups) + size_t(g) * dim + lane * E;
#pragma unroll
      for (int e = 0; e < E; ++e) k[e] = kp[e];
    } else if constexpr (PREC == kIndexFp16) {
      const kv16* kp = static_cast<const kv16*>(cache.groups) + size_t(g) * dim + lane * E;
#pragma unroll
      for (int e = 0; e < E; ++e) k[e] = __half2float(kp[e]);
    } else {
      const uint8_t* kp = static_cast<const uint8_t*>(cache.groups) + size_t(g) * dim + lane * E;
      const float sc = cache.group_scales[g];
#pragma unroll
      for (int e = 0; e < E; ++e) k[e] = e4m3_to_float(kp[e]) * sc;
    }
  } else {
#pragma unroll
    for (int e = 0; e < E; ++e) {
      const int d = lane + 32 * e;
      if (d >= dim) {
        k[e] = 0.f;
      } else if constexpr (PREC == kIndexFp32) {
        k[e] = static_cast<const float*>(cache.groups)[size_t(g) * dim + d];
      } else if constexpr (PREC == kIndexFp16) {
        k[e] = __half2float(static_cast<const kv16*>(cache.groups)[size_t(g) * dim + d]);
      } else {
        k[e] = e4m3_to_float(static_cast<const uint8_t*>(cache.groups)[size_t(g) * dim + d]) * cache.group_scales[g];
      }
    }
  }
}

template <int E>
__device__ float ref_score_dot(const SparseIndex& ix, const float* q, const float (&k)[E]) {
  const int lane = threadIdx.x & 31;
  const bool contiguous = (ix.dim == 32 * E);
  float score = 0.f;
  for (int h = 0; h < ix.heads; ++h) {
    float dot = 0.f;
    const float* qh = q + h * ix.dim;
    if (contiguous) {
      if constexpr (E == 4) {
        const float4 qv = *reinterpret_cast<const float4*>(qh + lane * 4);
        dot = k[0] * qv.x + k[1] * qv.y + k[2] * qv.z + k[3] * qv.w;
      } else if constexpr (E == 8) {
        const float4 q0 = *reinterpret_cast<const float4*>(qh + lane * 8);
        const float4 q1 = *reinterpret_cast<const float4*>(qh + lane * 8 + 4);
        dot = k[0] * q0.x + k[1] * q0.y + k[2] * q0.z + k[3] * q0.w + k[4] * q1.x + k[5] * q1.y + k[6] * q1.z +
              k[7] * q1.w;
      } else {
#pragma unroll
        for (int e = 0; e < E; ++e) dot += k[e] * qh[lane * E + e];
      }
    } else {
#pragma unroll
      for (int e = 0; e < E; ++e)
        if (lane + 32 * e < ix.dim) dot += k[e] * qh[lane + 32 * e];
    }
    score += fmaxf(0.f, warp_sum(dot));
  }
  return score * rsqrtf(float(ix.dim));
}

// A warp a (row, group): rows [first, first + rows) at anchor `base`, a chain, every group materialized.
template <int E, int PREC>
__global__ void k_ref_score_vec(SparseIndex ix, const float* proj, IndexCache cache, int first, int rows,
                                float* scores, int stride, int base, int max_n) {
  const int lane = threadIdx.x & 31;
  const int item = int(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (item >= rows * max_n) return;
  const int rr = item / max_n, g = item % max_n, n = (base + first + rr + 1) / ix.group;
  if (n <= ix.keep || g >= n) return;
  float k[E];
  ref_load_group_key<E, PREC>(cache, g, ix.dim, k);
  const float score = ref_score_dot<E>(ix, proj + size_t(first + rr) * (ix.heads + 1) * ix.dim, k);
  if (!lane) scores[size_t(rr) * stride + g] = score;
}

template <int E>
static void ref_score_vec(int prec, SparseIndex ix, const float* proj, IndexCache cache, int rows, float* scores,
                          int stride, int base, int max_n) {
  const int blocks = (rows * max_n + 7) / 8;
  if (prec == kIndexFp32)
    k_ref_score_vec<E, kIndexFp32><<<blocks, 256>>>(ix, proj, cache, 0, rows, scores, stride, base, max_n);
  else if (prec == kIndexFp16)
    k_ref_score_vec<E, kIndexFp16><<<blocks, 256>>>(ix, proj, cache, 0, rows, scores, stride, base, max_n);
  else
    k_ref_score_vec<E, kIndexFp8><<<blocks, 256>>>(ix, proj, cache, 0, rows, scores, stride, base, max_n);
  CK(cudaGetLastError());
}

static std::vector<uint32_t> down_bits(const float* p, size_t n) {
  std::vector<uint32_t> b(n);
  CK(cuda_copy(b.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost));
  return b;
}

static void fill_sentinel(float* p, size_t n) {
  const std::vector<uint32_t> nan(n, 0x7fc0abcdu);  // a NaN no score is: a cell no row scores stays it
  CK(cuda_copy(p, nan.data(), n * sizeof(float), cudaMemcpyHostToDevice));
}

// Cells of `got` whose bits differ from `want`'s; the first noted in `first` (where none was yet).
static size_t count_bit_diffs(const std::vector<uint32_t>& got, const std::vector<uint32_t>& want, std::string* first,
                              const std::string& where) {
  size_t bad = 0;
  for (size_t i = 0; i < got.size(); ++i)
    if (got[i] != want[i] && !bad++ && first->empty()) {
      char cell[64];
      std::snprintf(cell, sizeof(cell), " cell %zu: %08x vs %08x", i, got[i], want[i]);
      *first = where + cell;
    }
  return bad;
}

// Random materialized keys of ng groups of D dims as cache.prec holds them (FP8: no NaN code, scales 0.5 to 2).
static void upload_score_keys(int prec, const IndexCache& cache, int ng, int D) {
  const size_t nk = size_t(ng) * D;
  if (prec == kIndexFp32) {
    const std::vector<float> keys = as_f32(randv(nk));
    CK(cuda_copy(cache.groups, keys.data(), nk * sizeof(float), cudaMemcpyHostToDevice));
  } else if (prec == kIndexFp16) {
    const Vec v = randv(nk);
    std::vector<uint16_t> keys(nk);
    for (size_t i = 0; i < nk; ++i) keys[i] = to_f16(v[i]);
    CK(cuda_copy(cache.groups, keys.data(), nk * sizeof(uint16_t), cudaMemcpyHostToDevice));
  } else {
    std::uniform_int_distribution<int> byte(0, 253);
    std::uniform_real_distribution<float> scale(0.5f, 2.f);
    std::vector<uint8_t> keys(nk);
    std::vector<float> scales(ng);
    for (size_t i = 0; i < nk; ++i) {
      const int b = byte(rng);
      keys[i] = uint8_t(b == 0x7f ? 0xfe : b);  // no NaN code
    }
    for (float& s : scales) s = scale(rng);
    CK(cuda_copy(cache.groups, keys.data(), nk, cudaMemcpyHostToDevice));
    CK(cuda_copy(cache.group_scales, scales.data(), ng * sizeof(float), cudaMemcpyHostToDevice));
  }
}

// qsa_score_groups on its vector path (rounds and narrow passes) bit for bit (0 ULP) against the scoring it replaced
// (k_ref_score_vec above), and so a row's scores the same at any row count (Gate 4): FP32, binary16 and FP8 keys;
// indexer widths of every E (dims 16, 32, 48, 64, 96, 128, 200 and 256: contiguous and not), 1 to 8 heads; 513, 1025,
// 8192 and 8195 groups (runs of the block's 32 groups not whole), 1 to 20 rows (20 rows of 8 x 128 or 4 x 256: in
// two launches), rows that see no more groups than kept (none scored), a score stride far past the groups, and a
// chain's TreeRows (n = 0) as no tree (a chain at 128 dims runs k_score_groups_oct, with TreeRows k_score_groups_vec).
// Then a chain at 128 dims and 1, 2, 4 and 8 heads over 70003 groups at every row count from 1 to 16 and at 20:
// k_score_groups_oct's resident grid in several sweeps (FP8 keys: its warps loading the next run's as they score
// theirs), the last run part whole.  Then a draft tree's rows (16 rows of a random tree, the groups their paths
// complete not materialized: each row's key from its own path) bit for bit as each path's rows run as a chain.
void test_qsa_score_vec() {
  std::printf("qsa score vec\n");
  struct Shape {
    int dim, heads;
  };
  const Shape shapes[] = {{16, 4}, {32, 1}, {32, 8}, {48, 2}, {64, 2}, {64, 8}, {96, 4},
                          {128, 1}, {128, 4}, {128, 8}, {200, 2}, {256, 2}, {256, 4}};
  const int group_counts[] = {513, 1025, 8192, 8195};
  const int row_counts[] = {1, 2, 4, 8, 16, 20};
  const char* pnames[3] = {"fp32", "fp16", "fp8"};
  TreeRows chain{};
  TreeRows* d_chain = upload_values(&chain, 1);
  int which = 0;
  for (int prec = 0; prec < 3; ++prec)
    for (const Shape sh : shapes) {
      const int D = sh.dim, Q = sh.heads, G = 4, ng = group_counts[which % 4];
      const bool wide_stride = which % 5 == 0, skip_rows = which % 3 == 1;
      ++which;
      if (!scores_index(Q, D, prec)) continue;
      seed("qsa score vec", prec, D, Q, ng);
      IndexCache cache = make_index_cache(ng + 2, 64, D, prec);
      upload_score_keys(prec, cache, ng, D);
      size_t bad = 0, checked = 0;
      std::string first_bad;
      for (const int R : row_counts) {
        const int position = ng * G - R, stride = wide_stride ? 4 * ng + 7 : ng + 1;
        SparseIndex ix{};
        ix.dim = D;
        ix.heads = Q;
        ix.group = G;
        ix.keep = skip_rows && R > 2 ? (position + R / 2) / G : 16;
        float* proj = up(randv(size_t(R) * (Q + 1) * D));
        const size_t cells = size_t(R) * stride;
        float *got = dev<float>(cells), *want = dev<float>(cells);
        fill_sentinel(got, cells);
        fill_sentinel(want, cells);
        DevParams* p = params(position);
        qsa_score_groups(ix, proj, cache, 0, R, got, stride, p, nullptr, 0, false);
        if (D <= 32) ref_score_vec<1>(prec, ix, proj, cache, R, want, stride, position, ng);
        else if (D <= 64) ref_score_vec<2>(prec, ix, proj, cache, R, want, stride, position, ng);
        else if (D <= 128) ref_score_vec<4>(prec, ix, proj, cache, R, want, stride, position, ng);
        else ref_score_vec<8>(prec, ix, proj, cache, R, want, stride, position, ng);
        const auto want_bits = down_bits(want, cells);
        bad += count_bit_diffs(down_bits(got, cells), want_bits, &first_bad, std::to_string(R) + " rows");
        checked += cells;
        if (R > 1 && R <= 8) {
          fill_sentinel(got, cells);
          qsa_score_groups(ix, proj, cache, 0, R, got, stride, p, d_chain, 0, false);
          bad += count_bit_diffs(down_bits(got, cells), want_bits, &first_bad, std::to_string(R) + " rows, chain");
          checked += cells;
        }
        CK(cudaFree(proj));
        CK(cudaFree(got));
        CK(cudaFree(want));
        CK(cudaFree(p));
      }
      std::printf("  %-4s score vec == before (%s %d x %d, %d groups, 1 to 20 rows%s%s, chain TreeRows)",
                  bad ? "FAIL" : "ok", pnames[prec], Q, D, ng, wide_stride ? ", stride 4x" : "",
                  skip_rows ? ", rows within keep" : "");
      if (bad) std::printf(": %zu of %zu differ, first at %s", bad, checked, first_bad.c_str());
      std::printf("\n");
      if (bad) ++g_fail;
      CK(cudaFree(cache.groups));
      if (cache.group_scales) CK(cudaFree(cache.group_scales));
      CK(cudaFree(cache.raw));
    }

  for (int prec = 0; prec < 3; ++prec)
    for (const int Q : {1, 2, 4, 8}) {
      const int D = 128, G = 4, ng = 70003;
      if (!scores_index(Q, D, prec)) continue;
      seed("qsa score vec sweeps", prec, D, Q, ng);
      IndexCache cache = make_index_cache(ng + 2, 64, D, prec);
      upload_score_keys(prec, cache, ng, D);
      size_t bad = 0, checked = 0;
      std::string first_bad;
      for (const int R : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20}) {
        const int position = ng * G - R, stride = R & 1 ? ng + 65 : ng + 1;
        SparseIndex ix{};
        ix.dim = D;
        ix.heads = Q;
        ix.group = G;
        ix.keep = R == 13 ? (position + R / 2) / G : 512;
        float* proj = up(randv(size_t(R) * (Q + 1) * D));
        const size_t cells = size_t(R) * stride;
        float *got = dev<float>(cells), *want = dev<float>(cells);
        fill_sentinel(got, cells);
        fill_sentinel(want, cells);
        DevParams* p = params(position);
        qsa_score_groups(ix, proj, cache, 0, R, got, stride, p, nullptr, 0, false);
        ref_score_vec<4>(prec, ix, proj, cache, R, want, stride, position, ng);
        const auto want_bits = down_bits(want, cells);
        bad += count_bit_diffs(down_bits(got, cells), want_bits, &first_bad, std::to_string(R) + " rows");
        checked += cells;
        if (R == 3 || R == 8) {
          fill_sentinel(got, cells);
          qsa_score_groups(ix, proj, cache, 0, R, got, stride, p, d_chain, 0, false);
          bad += count_bit_diffs(down_bits(got, cells), want_bits, &first_bad, std::to_string(R) + " rows, chain");
          checked += cells;
        }
        CK(cudaFree(proj));
        CK(cudaFree(got));
        CK(cudaFree(want));
        CK(cudaFree(p));
      }
      std::printf("  %-4s score vec == before (%s %d x %d, %d groups: the grid in several sweeps, 1 to 16 and 20 rows, "
                  "chain TreeRows)",
                  bad ? "FAIL" : "ok", pnames[prec], Q, D, ng);
      if (bad) std::printf(": %zu of %zu differ, first at %s", bad, checked, first_bad.c_str());
      std::printf("\n");
      if (bad) ++g_fail;
      CK(cudaFree(cache.groups));
      if (cache.group_scales) CK(cudaFree(cache.group_scales));
      CK(cudaFree(cache.raw));
    }

  // A draft tree: 16 rows from anchor 202 (groups 0 .. 49 materialized, group 50 holding two positions before the
  // round), each row's parent one of the three rows before it, so that paths complete groups 50 .. 53 of their own.
  for (int prec = 0; prec < 3; ++prec)
    for (const Shape sh : {Shape{128, 4}, Shape{96, 2}, Shape{256, 2}, Shape{64, 8}, Shape{32, 1}}) {
      const int D = sh.dim, Q = sh.heads, G = 4, base = 202, R = 16, keep = 8, raw_ring = 512;
      if (!scores_index(Q, D, prec)) continue;
      seed("qsa score vec tree", prec, D, Q);
      auto* ones = up(Vec(D, 1));
      SparseIndex ix{D, Q, G, keep, std::min(D, 32), 10000.0, {}, ones, ones, 1e-6f, 0.f};
      TreeRows tree{};
      tree.n = R;
      tree.depth[0] = 0;
      tree.path[0][0] = 0;
      for (int r = 1; r < R; ++r) {
        std::uniform_int_distribution<int> parent_of(std::max(0, r - 3), r - 1);
        const int parent = parent_of(rng);
        tree.depth[r] = tree.depth[parent] + 1;
        for (int d = 0; d < tree.depth[parent] + 1; ++d) tree.path[r][d] = tree.path[parent][d];
        tree.path[r][tree.depth[r]] = (unsigned char)r;
      }
      TreeRows* d_tree = upload_values(&tree, 1);
      const std::vector<float> raw_keys = as_f32(randv(size_t(base) * D));
      const Vec rows = randv(size_t(R) * (Q + 1) * D);
      const int max_groups = (base + R) / G + 2, stride = max_groups + 1;
      IndexCache tcache = make_index_cache(max_groups, raw_ring, D, prec);
      upload_index_prefix(ix, tcache, raw_keys, base);
      float* tproj = up(rows);
      DevParams* p = params(base);
      qsa_write_index(ix, tproj, tcache, R, p, d_tree, 0);
      float* tscores = dev<float>(size_t(R) * stride);
      fill_sentinel(tscores, size_t(R) * stride);
      qsa_score_groups(ix, tproj, tcache, 0, R, tscores, stride, p, d_tree, 0, false);
      const auto tree_bits = down_bits(tscores, size_t(R) * stride);
      size_t bad = 0, checked = 0;
      int deepest = 0;
      for (int r = 0; r < R; ++r) {
        const int depth = tree.depth[r];
        deepest = std::max(deepest, depth);
        IndexCache lcache = make_index_cache(max_groups, raw_ring, D, prec);
        upload_index_prefix(ix, lcache, raw_keys, base);
        Vec path_rows(size_t(depth + 1) * (Q + 1) * D);
        for (int d = 0; d <= depth; ++d)
          std::copy_n(&rows[size_t(tree.path[r][d]) * (Q + 1) * D], (Q + 1) * D, &path_rows[size_t(d) * (Q + 1) * D]);
        float* lproj = up(path_rows);
        qsa_write_index(ix, lproj, lcache, depth + 1, p, nullptr, 0);
        float* lscores = dev<float>(stride);
        fill_sentinel(lscores, stride);
        qsa_score_groups(ix, lproj, lcache, depth, 1, lscores, stride, p, nullptr, 0, false);
        const auto chain_bits = down_bits(lscores, stride);
        for (int g = 0; g < stride; ++g, ++checked)
          if (tree_bits[size_t(r) * stride + g] != chain_bits[size_t(g)]) ++bad;
        CK(cudaFree(lproj));
        CK(cudaFree(lscores));
        CK(cudaFree(lcache.groups));
        if (lcache.group_scales) CK(cudaFree(lcache.group_scales));
        CK(cudaFree(lcache.raw));
      }
      const std::string tag = std::string(pnames[prec]) + " " + std::to_string(Q) + " x " + std::to_string(D) +
                              ", 16 rows to depth " + std::to_string(deepest);
      std::printf("  %-4s score vec, tree rows == their paths as chains (%s)", bad ? "FAIL" : "ok", tag.c_str());
      if (bad) std::printf(": %zu of %zu differ", bad, checked);
      std::printf("\n");
      if (bad) ++g_fail;
    }
}

// The indexer's rotary factors read from rope_table (rope_register's: the engine registers every attention block's
// configuration at load) against the kernels' own rope_inv pows, bit for bit, plain and YaRN over [11, 11, 10]
// sections, 4 heads x 128 with 64 dims rotated: what qsa_write_index leaves (rotated queries, raw ring, FP32 group
// keys) at 1 to 16 rows (one row: k_write_index's fused group; more: the pass kernels) at anchors across a group, and
// a 16-row draft tree's (k_write_index), the scores of the groups its paths complete (k_score_groups_vec's tree keys)
// and the groups compact_index materializes.
void test_qsa_rope_table() {
  std::printf("qsa rope table\n");
  constexpr int D = 128, Q = 4, G = 4, rot = 64, keep = 8, ring = 512, prefix = 1001, wide = 16;
  auto* ones = up(Vec(D, 1));
  for (const bool yarn : {false, true}) {
    // A theta no other test registers: the first runs take the pows.
    const double theta = yarn ? 10007.0 : 10000019.0;
    flyx_rope_yarn y{};
    if (yarn) {
      y.factor = 4.0f;
      y.orig_ctx = 256;
      y.truncate = 1;
      y.beta_fast = 32.0f;
      y.beta_slow = 1.0f;
      y.ext_factor = 1.0f;
    }
    const SparseIndex ix{D, Q, G, keep, rot, theta, MRoPE{{11, 11, 10}, 1, nullptr, RopeYaRN::from(y)},
                         ones, ones, 1e-6f, 0.f};
    seed("qsa rope table", yarn);
    const std::vector<float> raw_keys = as_f32(randv(size_t(prefix + wide) * D));
    const Vec rows = randv(size_t(wide) * (Q + 1) * D);
    TreeRows tree{};
    tree.n = wide;
    for (int r = 1; r < wide; ++r) {
      std::uniform_int_distribution<int> parent_of(std::max(0, r - 3), r - 1);
      const int parent = parent_of(rng);
      tree.depth[r] = tree.depth[parent] + 1;
      for (int d = 0; d <= tree.depth[parent]; ++d) tree.path[r][d] = tree.path[parent][d];
      tree.path[r][tree.depth[r]] = (unsigned char)r;
    }
    tree.n_taken = tree.depth[wide - 1];
    for (int d = 0; d <= tree.n_taken; ++d) tree.taken[d] = int(tree.path[wide - 1][d]);
    TreeRows* dtree = upload_values(&tree, 1);
    auto run = [&]() {
      std::vector<uint32_t> bits;
      auto keep_bits = [&](const float* p, size_t n) {
        const auto b = down_bits(p, n);
        bits.insert(bits.end(), b.begin(), b.end());
      };
      auto drop = [](IndexCache& c, float* proj) {
        CK(cudaFree(proj));
        CK(cudaFree(c.groups));
        if (c.group_scales) CK(cudaFree(c.group_scales));
        CK(cudaFree(c.raw));
      };
      auto keep_groups = [&](const IndexCache& c) {  // the keys' bytes as words, and FP8 keys' scales
        const int a_word = c.prec == kIndexFp8 ? 4 : 1;
        keep_bits(static_cast<const float*>(c.groups), size_t(c.max_groups) * D / a_word);
        if (c.group_scales) keep_bits(c.group_scales, size_t(c.max_groups));
      };
      for (int R = 1; R <= wide; ++R) {
        const int base = prefix + R;
        IndexCache c = make_index_cache(base / G + wide, ring, D);
        upload_index_prefix(ix, c, raw_keys, base);
        float* proj = up(Vec(rows.begin(), rows.begin() + ptrdiff_t(R) * (Q + 1) * D));
        DevParams* p = params(base);
        qsa_write_index(ix, proj, c, R, p, nullptr, 0);
        keep_bits(proj, size_t(R) * (Q + 1) * D);
        keep_bits(c.raw, size_t(ring) * (D + 3));
        keep_groups(c);
        drop(c, proj);
        CK(cudaFree(p));
      }
      const int base = prefix + 2, stride = base / G + wide + 1;
      IndexCache c = make_index_cache(base / G + wide, ring, D);
      upload_index_prefix(ix, c, raw_keys, base);
      float* proj = up(rows);
      DevParams hp{};
      hp.position = base;
      hp.start = base;
      DevParams* p = upload_values(&hp, 1);
      float* scores = dev<float>(size_t(wide) * stride);
      fill_sentinel(scores, size_t(wide) * stride);
      qsa_write_index(ix, proj, c, wide, p, dtree, 0);
      qsa_score_groups(ix, proj, c, 0, wide, scores, stride, p, dtree, 0, false);
      compact_index(ix, c, p, dtree, 0);
      keep_bits(proj, size_t(wide) * (Q + 1) * D);
      keep_bits(scores, size_t(wide) * stride);
      keep_bits(c.raw, size_t(ring) * (D + 3));
      keep_groups(c);
      drop(c, proj);
      CK(cudaFree(p));
      CK(cudaFree(scores));
      return bits;
    };
    const bool fresh = rope_table(theta, rot, ix.rope.yarn) == nullptr;
    const auto pow_bits = run();
    rope_register(theta, rot, ix.rope.yarn);
    const bool registered = rope_table(theta, rot, ix.rope.yarn) != nullptr;
    const auto table_bits = run();
    std::string first_bad;
    const size_t bad = count_bit_diffs(table_bits, pow_bits, &first_bad, "");
    const bool ok = fresh && registered && bad == 0;
    std::printf("  %-4s qsa rope table == rope_inv's pows (%s: 1 to 16 rows, a 16-row tree; %zu values)", ok ? "ok" : "FAIL",
                yarn ? "YaRN" : "plain", pow_bits.size());
    if (!fresh) std::printf(": the table was registered before the pows ran");
    if (!registered) std::printf(": rope_register kept no table");
    if (bad) std::printf(": %zu differ, first at%s", bad, first_bad.c_str());
    std::printf("\n");
    if (!ok) ++g_fail;
    CK(cudaFree(dtree));
  }
}

// The wide pass's tensor-core scores as k_score_groups_tc must give them (0 ULP), from its arithmetic alone: a warp a
// tile of 16 A-rows (a = row * H + head, zeros past `rows`) by 8 groups, its fragments read from global memory (no
// shared memory, no pipelining, no grid of runs).  Each value's binary16 parts (FP32: kv16_of's high part and the
// nearest binary16 of the remainder; FP16 keys as they are; FP8 keys exact in binary16), mma.m16n8k16 over kd = 0 ..
// D / 16 - 1 into hi x hi and (hi x lo, lo x hi), the parts' sum times the FP8 scale, ReLU a head, the heads summed
// by lane shuffles (4, 8, 16), times rsqrt(D); a row's groups below its count, rows that see more groups than kept.
template <int D, int PREC>
__global__ void k_ref_score_tc(SparseIndex ix, const float* proj, IndexCache cache, int rows, float* scores, int stride,
                               int base, int groups) {
  const int lane = threadIdx.x & 31, g_lane = lane >> 2, t_lane = lane & 3, H = ix.heads;
  const int a0 = 16 * int(blockIdx.y), n0 = 8 * int(blockIdx.x);
  auto q_part = [&](int a, int d, bool low) {
    const int lr = a / H, h = a % H;
    const float v = lr < rows ? proj[(size_t(lr) * (H + 1) + h) * D + d] : 0.f;
    const __half hi = kv16_of(v);
    return low ? __float2half_rn(__fsub_rn(v, __half2float(hi))) : hi;
  };
  auto k_part = [&](int g, int d, bool low) {
    if (g >= groups) return __float2half_rn(0.f);
    if constexpr (PREC == kIndexFp32) {
      const float v = static_cast<const float*>(cache.groups)[size_t(g) * D + d];
      const __half hi = kv16_of(v);
      return low ? __float2half_rn(__fsub_rn(v, __half2float(hi))) : hi;
    } else if constexpr (PREC == kIndexFp16) {
      return static_cast<const kv16*>(cache.groups)[size_t(g) * D + d];
    } else {
      uint32_t hw[2];
      e4m3x4_to_f16bits(static_cast<const uint8_t*>(cache.groups)[size_t(g) * D + d], hw);
      return __ushort_as_half(static_cast<unsigned short>(hw[0] & 0xffffu));
    }
  };
  auto a_frag = [&](int kd, bool low, uint32_t (&a)[4]) {
    const int c = 16 * kd + 2 * t_lane;
    a[0] = pack_halves(q_part(a0 + g_lane, c, low), q_part(a0 + g_lane, c + 1, low));
    a[1] = pack_halves(q_part(a0 + g_lane + 8, c, low), q_part(a0 + g_lane + 8, c + 1, low));
    a[2] = pack_halves(q_part(a0 + g_lane, c + 8, low), q_part(a0 + g_lane, c + 9, low));
    a[3] = pack_halves(q_part(a0 + g_lane + 8, c + 8, low), q_part(a0 + g_lane + 8, c + 9, low));
  };
  auto b_frag = [&](int kd, bool low, uint32_t (&b)[2]) {
    const int c = 16 * kd + 2 * t_lane;
    b[0] = pack_halves(k_part(n0 + g_lane, c, low), k_part(n0 + g_lane, c + 1, low));
    b[1] = pack_halves(k_part(n0 + g_lane, c + 8, low), k_part(n0 + g_lane, c + 9, low));
  };
  float c_hi[4] = {0.f, 0.f, 0.f, 0.f}, c_lo[4] = {0.f, 0.f, 0.f, 0.f};
  for (int kd = 0; kd < D / 16; ++kd) {
    uint32_t ahi[4], bhi[2];
    a_frag(kd, false, ahi);
    b_frag(kd, false, bhi);
    mma_f16(c_hi, ahi, bhi);
    if constexpr (PREC == kIndexFp32) {
      uint32_t alo[4], blo[2];
      a_frag(kd, true, alo);
      b_frag(kd, true, blo);
      mma_f16(c_lo, ahi, blo);
      mma_f16(c_lo, alo, bhi);
    }
  }
  const int col = n0 + 2 * t_lane;
  float sc0 = 1.f, sc1 = 1.f;
  if constexpr (PREC == kIndexFp8) {
    sc0 = col < groups ? cache.group_scales[col] : 0.f;
    sc1 = col + 1 < groups ? cache.group_scales[col + 1] : 0.f;
  }
  float s[4];
  for (int i = 0; i < 4; ++i) {
    s[i] = c_hi[i];
    if constexpr (PREC == kIndexFp32) s[i] += c_lo[i];
    s[i] *= (i & 1) ? sc1 : sc0;
    s[i] = fmaxf(0.f, s[i]);
  }
  for (int m = 4; m < 4 * H; m *= 2)
    for (int i = 0; i < 4; ++i) s[i] += __shfl_xor_sync(0xffffffffu, s[i], m);
  if (g_lane % H) return;
  const float inv_sqrt_d = rsqrtf(float(D));
  for (int half = 0; half < 2; ++half) {
    const int lr = (a0 + g_lane + 8 * half) / H;
    if (lr >= rows) continue;
    const int n = (base + lr + 1) / ix.group;
    if (n <= ix.keep) continue;
    if (col < n) scores[size_t(lr) * stride + col] = s[2 * half] * inv_sqrt_d;
    if (col + 1 < n) scores[size_t(lr) * stride + col + 1] = s[2 * half + 1] * inv_sqrt_d;
  }
}

template <int D>
static void ref_score_tc(int prec, SparseIndex ix, const float* proj, IndexCache cache, int rows, float* scores,
                         int stride, int base, int groups) {
  const int max_n = (base + rows) / ix.group;
  const dim3 grid((max_n + 7) / 8, (rows * ix.heads + 15) / 16);
  if (prec == kIndexFp32)
    k_ref_score_tc<D, kIndexFp32><<<grid, 32>>>(ix, proj, cache, rows, scores, stride, base, groups);
  else if (prec == kIndexFp16)
    k_ref_score_tc<D, kIndexFp16><<<grid, 32>>>(ix, proj, cache, rows, scores, stride, base, groups);
  else
    k_ref_score_tc<D, kIndexFp8><<<grid, 32>>>(ix, proj, cache, rows, scores, stride, base, groups);
  CK(cudaGetLastError());
}

// qsa_score_groups on the wide pass's tensor cores (k_score_groups_tc: a block's run of K tiles, each read during the
// MMAs of the one before) bit for bit (0 ULP) against k_ref_score_tc's MMAs, at every indexer width it takes (dims 32,
// 64, 128 and 256 by 1, 2, 4 and 8 heads) and FP32, binary16 and FP8 keys: 512 rows over 4100 to 4108 groups (runs of
// many tiles, the last tile not whole), FP32 keys and queries past binary16's range (kv16_of's saturated high part);
// an odd score stride (single stores) and an even one (pairs), queries 8- but not 16-byte aligned; 96 rows from the
// row whose groups first outnumber those kept (rows before it scored nowhere, every cell they leave untouched); and
// the 512 rows again as passes of 16, 64 or 128 rows (Gate 4: a row's scores the same at any row count).
void test_qsa_score_tc_bits() {
  std::printf("qsa score TC == reference MMAs\n");
  const char* pnames[3] = {"fp32", "fp16", "fp8"};
  const int chunk_rows[] = {16, 64, 128};
  int which = 0;
  for (int prec = 0; prec < 3; ++prec)
    for (const int D : {32, 64, 128, 256})
      for (const int Q : {1, 2, 4, 8}) {
        const int G = 4, keep = 16, R = 512, ng = 4100 + 2 * (which % 5), chunk = chunk_rows[which % 3];
        ++which;
        if (!scores_index(Q, D, prec, true)) continue;
        seed("qsa score tc bits", prec, D, Q);
        IndexCache cache = make_index_cache(ng + 2, 64, D, prec);
        const size_t nk = size_t(ng) * D;
        if (prec == kIndexFp32) {
          Vec v = randv(nk);
          for (size_t i = 0; i < nk; i += 97) v[i] = (i & 1 ? -1.0 : 1.0) * (65504.0 + 300.0 * double(i % 101));
          const std::vector<float> keys = as_f32(v);
          CK(cuda_copy(cache.groups, keys.data(), nk * sizeof(float), cudaMemcpyHostToDevice));
        } else if (prec == kIndexFp16) {
          const Vec v = randv(nk);
          std::vector<uint16_t> keys(nk);
          for (size_t i = 0; i < nk; ++i) keys[i] = to_f16(v[i]);
          CK(cuda_copy(cache.groups, keys.data(), nk * sizeof(uint16_t), cudaMemcpyHostToDevice));
        } else {
          std::uniform_int_distribution<int> byte(0, 253);
          std::uniform_real_distribution<float> scale(0.5f, 2.f);
          std::vector<uint8_t> keys(nk);
          std::vector<float> scales(ng);
          for (size_t i = 0; i < nk; ++i) {
            const int b = byte(rng);
            keys[i] = uint8_t(b == 0x7f ? 0xfe : b);  // no NaN code
          }
          for (float& s : scales) s = scale(rng);
          CK(cuda_copy(cache.groups, keys.data(), nk, cudaMemcpyHostToDevice));
          CK(cuda_copy(cache.group_scales, scales.data(), ng * sizeof(float), cudaMemcpyHostToDevice));
        }
        const size_t width = size_t(Q + 1) * D;
        Vec qv = randv(size_t(R) * width + 2);
        for (size_t i = 0; i < qv.size(); i += 89) qv[i] = (i & 2 ? -1.0 : 1.0) * (65504.0 + 200.0 * double(i % 7));
        float* proj_mem = up(qv);
        SparseIndex ix{};
        ix.dim = D;
        ix.heads = Q;
        ix.group = G;
        ix.keep = keep;
        auto ref = [&](const float* proj, int rows, float* out, int stride, int base) {
          if (D == 32) ref_score_tc<32>(prec, ix, proj, cache, rows, out, stride, base, ng);
          else if (D == 64) ref_score_tc<64>(prec, ix, proj, cache, rows, out, stride, base, ng);
          else if (D == 128) ref_score_tc<128>(prec, ix, proj, cache, rows, out, stride, base, ng);
          else ref_score_tc<256>(prec, ix, proj, cache, rows, out, stride, base, ng);
        };
        size_t bad = 0, checked = 0;
        std::string first_bad;
        auto compare = [&](float* got, float* want, size_t cells, const std::string& where) {
          bad += count_bit_diffs(down_bits(got, cells), down_bits(want, cells), &first_bad, where);
          checked += cells;
        };
        struct Run {
          int rows, base, stride, proj_offset;
          const char* what;
        };
        const Run runs[] = {
            {R, ng * G - R, ng + 1, 0, "512 rows, odd stride"},
            {R, ng * G - R, ng + 2, 2, "512 rows, even stride, queries 8-byte aligned"},
            {96, (keep + 1) * G - 37, ng + 1, 0, "96 rows from the first scored"},
        };
        for (const Run& run : runs) {
          const size_t cells = size_t(run.rows) * run.stride;
          float *got = dev<float>(cells), *want = dev<float>(cells);
          fill_sentinel(got, cells);
          fill_sentinel(want, cells);
          DevParams* p = params(run.base);
          const float* proj = proj_mem + run.proj_offset;
          qsa_score_groups(ix, proj, cache, 0, run.rows, got, run.stride, p, nullptr, 0, true);
          ref(proj, run.rows, want, run.stride, run.base);
          compare(got, want, cells, run.what);
          if (run.rows == R && run.proj_offset) {
            // The same rows as passes of `chunk` rows (each pass's scores from its first row's).
            fill_sentinel(got, cells);
            for (int f = 0; f < run.rows; f += chunk)
              qsa_score_groups(ix, proj, cache, f, std::min(chunk, run.rows - f), got + size_t(f) * run.stride,
                               run.stride, p, nullptr, 0, true);
            compare(got, want, cells, std::to_string(chunk) + "-row passes");
          }
          CK(cudaFree(got));
          CK(cudaFree(want));
          CK(cudaFree(p));
        }
        std::printf("  %-4s score TC == reference MMAs (%s %d x %d, %d groups, %d-row passes too)", bad ? "FAIL" : "ok",
                    pnames[prec], Q, D, ng, chunk);
        if (bad) std::printf(": %zu of %zu differ, first at %s", bad, checked, first_bad.c_str());
        std::printf("\n");
        if (bad) ++g_fail;
        CK(cudaFree(proj_mem));
        CK(cudaFree(cache.groups));
        if (cache.group_scales) CK(cudaFree(cache.group_scales));
        CK(cudaFree(cache.raw));
      }
}

// A QSA layer's K/V in host memory, read through the device's cache (qsa_cache.cu): at Qwen4's widths (16 groups of 4
// kept), 24 steps of 3 rows from position 3000, each step's queries random so that its rows keep other groups, every
// other step a wide pass's tensor cores.  The outputs with the cache (positions below sink in place, 128 slots taken
// and given back across the steps, the ring's window a group) bit for bit as with every position in place, the same
// groups kept, the groups the cache found and fetched counted; and qsa_flush copying a pass's rows from the ring to
// host memory.  Binary16 or FP8.  `overflow`: steps of 20 rows (a tile the cache prepares in kQsaCacheTile rows at a
// time: 8, 8 and 4) and as many slots as a row keeps, so that most of the cache's tiles' groups outnumber the slots
// and the rest come into the spill cells, the same bits.
void test_qsa_cache(kv_storage::KvFormat fmt, bool overflow) {
  using kv_storage::KvFormat;
  const bool fp8 = fmt == KvFormat::fp8;
  const bool nvfp4 = fmt == KvFormat::nvfp4;
  const bool scaled = fmt != KvFormat::binary16;
  constexpr int D = 128, G = 4, Q = 4, keep = 16, nh = 4, nkv = 2, hd = 256, steps = 24, base0 = 3000;
  const int R = overflow ? 2 * kQsaCacheTile + 4 : 3;
  const int positions = base0 + (steps + 1) * R + 16, groups = positions / G;  // the steps, then a pass flushed
  const size_t elem = fp8 ? 1 : 2, row = size_t(kv_storage::row_bytes(nkv, hd, fmt));
  seed("qsa cache", int(fmt), overflow);
  // Every position's K and V (and FP8/NVFP4 scales), in place on the device and in host memory.
  std::vector<uint8_t> kbytes(size_t(positions) * row), vbytes(kbytes.size());
  std::vector<float> kscale(size_t(positions) * nkv), vscale(kscale.size());
  if (nvfp4) {
    const Vec kv = randv(size_t(positions) * nkv * hd * 2);
    std::vector<float> kf(size_t(nkv) * hd), vf(size_t(nkv) * hd);
    for (int p = 0; p < positions; ++p) {
      for (size_t i = 0; i < kf.size(); ++i) {
        kf[i] = float(kv[size_t(p) * kf.size() + i]);
        vf[i] = float(kv[size_t(positions) * kf.size() + size_t(p) * vf.size() + i]);
      }
      ops::kv_nvfp4_pack(kf.data(), nkv, hd, kbytes.data() + size_t(p) * row, kscale.data() + size_t(p) * nkv);
      ops::kv_nvfp4_pack(vf.data(), nkv, hd, vbytes.data() + size_t(p) * row, vscale.data() + size_t(p) * nkv);
    }
  } else if (fp8) {
    std::uniform_int_distribution<int> code(0, 0x7e);
    std::uniform_real_distribution<double> scale(0.01, 0.02);
    for (auto& b : kbytes) b = uint8_t(code(rng) | (rng() & 1 ? 0x80 : 0));
    for (auto& b : vbytes) b = uint8_t(code(rng) | (rng() & 1 ? 0x80 : 0));
    for (size_t i = 0; i < kscale.size(); ++i) kscale[i] = float(scale(rng)), vscale[i] = float(scale(rng));
  } else {
    const Vec kv = randv(kbytes.size() / 2 + vbytes.size() / 2);
    for (size_t i = 0; i < kbytes.size() / 2; ++i) {
      const uint16_t a = to_f16(kv[i]), b = to_f16(kv[kbytes.size() / 2 + i]);
      std::memcpy(&kbytes[2 * i], &a, 2);
      std::memcpy(&vbytes[2 * i], &b, 2);
    }
  }
  KvRef full{};
  full.fmt = fmt;
  full.k = upload_values(kbytes.data(), kbytes.size());
  full.v = upload_values(vbytes.data(), vbytes.size());
  if (scaled) full.ks = upload_values(kscale.data(), kscale.size()), full.vs = upload_values(vscale.data(), vscale.size());
  QsaCache c;
  c.group = G;
  c.keep = keep;
  c.sink = (keep + 1) * G;
  c.slots = overflow ? keep : kQsaCacheTile * keep;
  c.window = G;
  c.tail = std::max(c.window, 12) + std::max(std::max(R, 20), FLYX_MAX_ROWS) + 3 * G;
  c.nkv = nkv;
  c.row = int(row);
  c.host_k_row = int(row);
  c.host_v_row = int(row);
  auto pinned = [](const void* from, size_t bytes) {
    void* p = nullptr;
    CK(cudaHostAlloc(&p, bytes, cudaHostAllocMapped));
    std::memcpy(p, from, bytes);
    return p;
  };
  c.host_k = pinned(kbytes.data(), kbytes.size());
  c.host_v = pinned(vbytes.data(), vbytes.size());
  if (scaled) {
    c.host_ks = static_cast<float*>(pinned(kscale.data(), kscale.size() * 4));
    c.host_vs = static_cast<float*>(pinned(vscale.data(), vscale.size() * 4));
  }
  const int cells = c.sink + c.slots * G + c.tail;
  KvRef cached{};
  cached.fmt = fmt;
  cached.k = dev<uint8_t>(size_t(cells) * row);
  cached.v = dev<uint8_t>(size_t(cells) * row);
  if (scaled) cached.ks = dev<float>(size_t(cells) * nkv), cached.vs = dev<float>(size_t(cells) * nkv);
  cached.ring = cells;
  cached.sink = c.sink;
  cached.ring_pad = c.slots * G;
  c.map = dev<int>(size_t(groups) + 1);
  c.owner = dev<int>(size_t(c.slots));
  c.stamp = dev<int>(size_t(c.slots));
  c.misses = dev<int>(size_t(kQsaCacheTile) * keep);
  c.placed = dev<int>(size_t(kQsaCacheTile) * keep);
  c.ctl = dev<QsaCtl>(1);
  const size_t spill = size_t(kQsaCacheTile) * keep * G;
  c.spill.fmt = fmt;
  c.spill.k = dev<uint8_t>(spill * row);
  c.spill.v = dev<uint8_t>(spill * row);
  if (scaled) c.spill.ks = dev<float>(spill * nkv), c.spill.vs = dev<float>(spill * nkv);
  qsa_init(c, groups + 1, 0);
  // Position p's bytes to its cell (as a pass writes it).
  auto place = [&](int p) {
    const int cell = cached.slot_of(p);
    CK(cuda_copy(static_cast<uint8_t*>(cached.k) + size_t(cell) * row, kbytes.data() + size_t(p) * row, row,
                 cudaMemcpyHostToDevice));
    CK(cuda_copy(static_cast<uint8_t*>(cached.v) + size_t(cell) * row, vbytes.data() + size_t(p) * row, row,
                 cudaMemcpyHostToDevice));
    if (scaled) {
      CK(cuda_copy(cached.ks + size_t(cell) * nkv, kscale.data() + size_t(p) * nkv, nkv * 4, cudaMemcpyHostToDevice));
      CK(cuda_copy(cached.vs + size_t(cell) * nkv, vscale.data() + size_t(p) * nkv, nkv * 4, cudaMemcpyHostToDevice));
    }
  };
  for (int p = 0; p < c.sink; ++p) place(p);
  // Raw index keys before the first step (their coordinates every axis the position), the same for both, materialized
  // into each one's group keys; the steps' rows write their own.
  auto* ones = up(Vec(D, 1));
  SparseIndex ix{D, Q, G, keep, 0, 10000.0, MRoPE{}, ones, ones, 1e-6f, 0.f};
  const std::vector<float> raw_keys = as_f32(randv(size_t(base0) * D));
  IndexCache keys[2] = {make_index_cache(groups + 2, 256, D), make_index_cache(groups + 2, 256, D)};
  for (const IndexCache& k : keys) upload_index_prefix(ix, k, raw_keys, base0);
  float* scores = dev<float>(size_t(kIndexTile) * (groups + 1));
  int* selected[2] = {dev<int>(kIndexTile * keep), dev<int>(kIndexTile * keep)};
  float* out[2] = {dev<float>(R * nh * hd), dev<float>(R * nh * hd)};
  float* part = dev<float>(size_t(FLYX_MAX_ROWS) * nh * kQsaDecodeSplits * (hd + 2));
  const Launch per_row = per_row_launch();
  bool same = true, same_groups = true;
  int prepared = 0;  // tiles: kQsaCacheTile positions from a multiple of them
  for (int i = 0; i < steps; ++i) {
    const int base = base0 + i * R;
    prepared += (base + R + kQsaCacheTile - 1) / kQsaCacheTile - base / kQsaCacheTile;
    const bool tc = i % 2 == 1;
    for (int p = base - c.window; p < base + R; ++p) place(p);
    const Vec packed = randv(size_t(R) * (Q + 1) * D), q = randv(size_t(R) * nh * hd), gate = randv(R * nh * hd);
    float *packed_up = up(packed), *q_up = up(q), *gate_up = up(gate);
    DevParams* P = params(base);
    for (int k = 0; k < 2; ++k) {
      float* proj = dev<float>(packed.size());
      CK(cuda_copy(proj, packed_up, packed.size() * 4, cudaMemcpyDeviceToDevice));
      indexed_attention(ix, proj, keys[k], scores, groups + 1, selected[k], q_up, k ? cached : full, nh, nkv, hd,
                        gate_up, nh * hd, out[k], R, P, nullptr, 0, kIndexTile, part, tc ? 1 : kQsaDecodeSplits, tc,
                        nullptr, k ? &c : nullptr, 0, 0, nullptr, false, base);
    }
    const auto a = down(out[0], R * nh * hd), b = down(out[1], R * nh * hd);
    same = same && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
    same_groups = same_groups && down_i(selected[0], R * keep) == down_i(selected[1], R * keep);
  }
  QsaCtl ctl{};
  CK(cuda_copy(&ctl, c.ctl, sizeof ctl, cudaMemcpyDeviceToHost));
  const bool counted = ctl.hits > 0 && ctl.missed > uint64_t(c.slots) && ctl.now == prepared &&
                       (overflow ? ctl.overflow > 0 : ctl.overflow == 0);
  // A pass's rows from the ring to host memory: from host_hi (set) to the pass's end.
  const int at = base0 + steps * R;
  for (int p = at; p < at + R; ++p) place(p);
  std::memset(static_cast<uint8_t*>(c.host_k) + size_t(at) * row, 0, R * row);
  std::memset(static_cast<uint8_t*>(c.host_v) + size_t(at) * row, 0, R * row);
  if (scaled) std::memset(c.host_ks + size_t(at) * nkv, 0, R * nkv * 4);
  CK(cuda_copy(&c.ctl->host_hi, &at, sizeof at, cudaMemcpyHostToDevice));
  qsa_flush(c, cached, params(at), R, 0, 0);
  CK(cudaDeviceSynchronize());
  bool flushed = std::memcmp(static_cast<uint8_t*>(c.host_k) + size_t(at) * row, kbytes.data() + size_t(at) * row,
                             R * row) == 0 &&
                 std::memcmp(static_cast<uint8_t*>(c.host_v) + size_t(at) * row, vbytes.data() + size_t(at) * row,
                             R * row) == 0;
  if (scaled)
    flushed = flushed && std::memcmp(c.host_ks + size_t(at) * nkv, kscale.data() + size_t(at) * nkv, R * nkv * 4) == 0;
  CK(cuda_copy(&ctl, c.ctl, sizeof ctl, cudaMemcpyDeviceToHost));
  flushed = flushed && ctl.host_hi == at + R;
  // `coming`: host_hi past the rows the caller copies itself (a prompt pass's, on the copy stream), none of them
  // written by the flush; then the rows again as they were.
  std::memset(static_cast<uint8_t*>(c.host_k) + size_t(at) * row, 0xab, R * row);
  CK(cuda_copy(&c.ctl->host_hi, &at, sizeof at, cudaMemcpyHostToDevice));
  qsa_flush(c, cached, params(at), 0, R, 0);
  CK(cudaDeviceSynchronize());
  CK(cuda_copy(&ctl, c.ctl, sizeof ctl, cudaMemcpyDeviceToHost));
  const std::vector<uint8_t> marked(R * row, 0xab);
  flushed = flushed && ctl.host_hi == at + R &&
            std::memcmp(static_cast<uint8_t*>(c.host_k) + size_t(at) * row, marked.data(), R * row) == 0;
  CK(cuda_copy(&c.ctl->host_hi, &at, sizeof at, cudaMemcpyHostToDevice));
  qsa_flush(c, cached, params(at), R, 0, 0);
  CK(cudaDeviceSynchronize());
  if (nvfp4) {
    // Non-exact host_store under NVFP4 must throw explicitly across cache & attention entry points.
    auto must_throw = [&](auto fn) {
      try {
        fn();
        return false;
      } catch (const std::logic_error&) {
        return true;
      }
    };
    QsaCache bad = c;
    bad.host_store = kQsaStoreQ4_0;
    const QsaExactWindow bad_ew{c.sink, 12, kQsaStoreQ4_0, false};
    const bool refused =
        must_throw([&] { qsa_flush(bad, cached, params(at), 1, 0, 0); }) &&
        must_throw([&] { qsa_prepare(bad, selected[0], 0, 1, 1, cached, params(at), nullptr, 0); }) &&
        must_throw([&] { qsa_sync(bad, cached, at, at + 1, 0); }) &&
        must_throw([&] { qsa_stage_round(bad, cached, cached, c.sink, c.sink + 4, 0); }) &&
        must_throw([&] { qsa_encode(bad, cached, nullptr, nullptr, c.sink, c.sink + 4, 0); }) &&
        must_throw([&] { qsa_stage_decode(bad, cached, nullptr, nullptr, 0, 4, false, 0); }) &&
        must_throw([&] {
          qsa_selected_attention(ix, selected[0], out[0], cached, nh, nkv, hd, nullptr, nh * hd, out[1], 0, 1,
                                 params(at), nullptr, 0, part, kQsaDecodeSplits, false, c.map, c.spill, bad_ew);
        });
    const std::string f = std::string(kv_fmt_tag(fmt)) + (overflow ? ", tiles past the slots" : "");
    std::printf("  %-4s qsa cache, %s: non-exact host_store refused explicitly\n", refused ? "ok" : "FAIL", f.c_str());
    std::printf("  %-4s qsa cache, %s: the whole cache's outputs bit for bit (%llu groups found, %llu missed, %llu of "
                "them into spill)\n",
                same && same_groups ? "ok" : "FAIL", f.c_str(), (unsigned long long)ctl.hits,
                (unsigned long long)ctl.missed, (unsigned long long)ctl.overflow);
    std::printf("  %-4s qsa cache, %s: slots given back, counted\n", counted ? "ok" : "FAIL", f.c_str());
    std::printf("  %-4s qsa cache, %s: a pass's rows flushed to host memory\n", flushed ? "ok" : "FAIL", f.c_str());
    g_fail += !refused + !(same && same_groups) + !counted + !flushed;
    return;
  }
  // qsa_host_store (query-relative exact window: p < sink || p >= q - W exact, sink <= p < q - W store-rounded):
  // 1) Fetch rounding error bounds across q4_0 and k8v4 while leaving the exact ring untouched.
  auto hadamard = [](std::vector<double> v) {
    for (size_t s = 1; s < v.size(); s <<= 1)
      for (size_t i = 0; i < v.size(); ++i)
        if (!(i & s)) {
          const double u = v[i], w = v[i | s];
          v[i] = u + w, v[i | s] = u - w;
        }
    for (double& x : v) x /= std::sqrt(double(v.size()));
    return v;
  };
  const char* store_names[] = {"exact", "q4_0", "k8v4"};
  auto read_slot_bytes = [&](const KvRef& ref, int slot, std::vector<uint8_t>& kb, std::vector<uint8_t>& vb,
                             std::vector<float>& ks, std::vector<float>& vs) {
    CK(cuda_copy(kb.data(), static_cast<const uint8_t*>(ref.k) + size_t(slot) * row, row, cudaMemcpyDeviceToHost));
    CK(cuda_copy(vb.data(), static_cast<const uint8_t*>(ref.v) + size_t(slot) * row, row, cudaMemcpyDeviceToHost));
    if (fp8) {
      CK(cuda_copy(ks.data(), ref.ks + size_t(slot) * nkv, nkv * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(vs.data(), ref.vs + size_t(slot) * nkv, nkv * 4, cudaMemcpyDeviceToHost));
    }
  };
  void* const host_k_exact = c.host_k;
  void* const host_v_exact = c.host_v;
  auto make_packed_host = [&](int mode, void** out_k, void** out_v) {
    const int kr = qsa_host_k_row(mode, nkv, hd, fmt);
    const int vr = qsa_host_v_row(mode, nkv, hd, fmt);
    void *pk = nullptr, *pv = nullptr;
    CK(cudaHostAlloc(&pk, size_t(positions) * size_t(kr), cudaHostAllocMapped));
    CK(cudaHostAlloc(&pv, size_t(positions) * size_t(vr), cudaHostAllocMapped));
    std::memset(pk, 0, size_t(positions) * size_t(kr));
    std::memset(pv, 0, size_t(positions) * size_t(vr));
    QsaCache tmp = c;
    tmp.host_store = mode;
    tmp.host_k_row = kr;
    tmp.host_v_row = vr;
    const int cnt = positions - c.sink;
    const bool native_k = mode == kQsaStoreK8V4 && fp8;
    void* enc_k = native_k ? nullptr : dev<uint8_t>(size_t(cnt) * size_t(kr));
    void* enc_v = dev<uint8_t>(size_t(cnt) * size_t(vr));
    qsa_encode(tmp, full, enc_k, enc_v, c.sink, positions, 0);
    if (native_k)
      std::memcpy(static_cast<uint8_t*>(pk) + size_t(c.sink) * size_t(kr), kbytes.data() + size_t(c.sink) * row,
                  size_t(cnt) * size_t(kr));
    else
      CK(cuda_copy(static_cast<uint8_t*>(pk) + size_t(c.sink) * size_t(kr), enc_k, size_t(cnt) * size_t(kr),
                   cudaMemcpyDeviceToHost));
    CK(cuda_copy(static_cast<uint8_t*>(pv) + size_t(c.sink) * size_t(vr), enc_v, size_t(cnt) * size_t(vr),
                 cudaMemcpyDeviceToHost));
    CK(cudaDeviceSynchronize());
    *out_k = pk;
    *out_v = pv;
  };
  for (int mode : {kQsaStoreQ4_0, kQsaStoreK8V4}) {
    constexpr int W_f = 12;
    const int base_f = base0 + 20;  // 3020 (group 755); test groups before base_f (host) and >= base_f (ring)
    const int R_f = 20;             // base_f + R_f = 3040; last q = 3039, win_lo = 3027 -> group 755 [3020..3023] < win_lo
    for (int p = base_f - W_f; p < base_f + R_f; ++p) place(p);
    qsa_init(c, groups + 1, 0);
    const int hi_f = base_f + R_f;
    CK(cuda_copy(&c.ctl->host_hi, &hi_f, sizeof hi_f, cudaMemcpyHostToDevice));
    c.host_store = mode;
    c.host_k_row = qsa_host_k_row(mode, nkv, hd, fmt);
    c.host_v_row = qsa_host_v_row(mode, nkv, hd, fmt);
    c.exact_window = W_f;
    void *pk_k = nullptr, *pk_v = nullptr;
    make_packed_host(mode, &pk_k, &pk_v);
    c.host_k = pk_k;
    c.host_v = pk_v;
    // Verify packed qsa_flush matches qsa_encode bit-for-bit on [base_f, base_f + R_f), and qsa_encode +
    // qsa_stage_decode matches qsa_stage_round bit-for-bit.
    std::vector<uint8_t> ref_pk_k(size_t(R_f) * size_t(c.host_k_row)),
        ref_pk_v(size_t(R_f) * size_t(c.host_v_row));
    std::memcpy(ref_pk_k.data(), static_cast<uint8_t*>(pk_k) + size_t(base_f) * size_t(c.host_k_row),
                ref_pk_k.size());
    std::memcpy(ref_pk_v.data(), static_cast<uint8_t*>(pk_v) + size_t(base_f) * size_t(c.host_v_row),
                ref_pk_v.size());
    std::memset(static_cast<uint8_t*>(pk_k) + size_t(base_f) * size_t(c.host_k_row), 0, ref_pk_k.size());
    std::memset(static_cast<uint8_t*>(pk_v) + size_t(base_f) * size_t(c.host_v_row), 0, ref_pk_v.size());
    CK(cuda_copy(&c.ctl->host_hi, &base_f, sizeof base_f, cudaMemcpyHostToDevice));
    qsa_flush(c, cached, params(base_f), R_f, 0, 0);
    CK(cudaDeviceSynchronize());
    bool pack_ok =
        std::memcmp(static_cast<uint8_t*>(pk_k) + size_t(base_f) * size_t(c.host_k_row), ref_pk_k.data(),
                    ref_pk_k.size()) == 0 &&
        std::memcmp(static_cast<uint8_t*>(pk_v) + size_t(base_f) * size_t(c.host_v_row), ref_pk_v.data(),
                    ref_pk_v.size()) == 0;
    // qsa_encode + qsa_stage_decode vs qsa_stage_round on [base_f, base_f + R_f).
    const int stg_n = base_f + R_f - c.sink;
    KvRef stg_a{}, stg_b{};
    stg_a.k = dev<uint8_t>(size_t(stg_n) * row);
    stg_a.v = dev<uint8_t>(size_t(stg_n) * row);
    stg_b.k = dev<uint8_t>(size_t(stg_n) * row);
    stg_b.v = dev<uint8_t>(size_t(stg_n) * row);
    if (fp8) {
      stg_a.ks = dev<float>(size_t(stg_n) * nkv);
      stg_a.vs = dev<float>(size_t(stg_n) * nkv);
      stg_b.ks = dev<float>(size_t(stg_n) * nkv);
      stg_b.vs = dev<float>(size_t(stg_n) * nkv);
      CK(cuda_copy(stg_a.ks + size_t(base_f - c.sink) * nkv, kscale.data() + size_t(base_f) * nkv,
                   size_t(R_f) * nkv * 4, cudaMemcpyHostToDevice));
      CK(cuda_copy(stg_a.vs + size_t(base_f - c.sink) * nkv, vscale.data() + size_t(base_f) * nkv,
                   size_t(R_f) * nkv * 4, cudaMemcpyHostToDevice));
    }
    const bool native_k = mode == kQsaStoreK8V4 && fp8;
    void* enc_k = native_k ? nullptr : dev<uint8_t>(size_t(R_f) * size_t(c.host_k_row));
    void* enc_v = dev<uint8_t>(size_t(R_f) * size_t(c.host_v_row));
    if (native_k)
      CK(cuda_copy(static_cast<uint8_t*>(stg_a.k) + size_t(base_f - c.sink) * row,
                   static_cast<uint8_t*>(pk_k) + size_t(base_f) * size_t(c.host_k_row), size_t(R_f) * row,
                   cudaMemcpyHostToDevice));
    qsa_encode(c, cached, enc_k, enc_v, base_f, base_f + R_f, 0);
    qsa_stage_decode(c, stg_a, enc_k, enc_v, base_f - c.sink, R_f, native_k, 0);
    qsa_stage_round(c, stg_b, cached, base_f, base_f + R_f, 0);
    CK(cudaDeviceSynchronize());
    std::vector<uint8_t> ak(size_t(R_f) * row), av(size_t(R_f) * row), bk(size_t(R_f) * row), bv(size_t(R_f) * row);
    CK(cuda_copy(ak.data(), static_cast<uint8_t*>(stg_a.k) + size_t(base_f - c.sink) * row, ak.size(),
                 cudaMemcpyDeviceToHost));
    CK(cuda_copy(av.data(), static_cast<uint8_t*>(stg_a.v) + size_t(base_f - c.sink) * row, av.size(),
                 cudaMemcpyDeviceToHost));
    CK(cuda_copy(bk.data(), static_cast<uint8_t*>(stg_b.k) + size_t(base_f - c.sink) * row, bk.size(),
                 cudaMemcpyDeviceToHost));
    CK(cuda_copy(bv.data(), static_cast<uint8_t*>(stg_b.v) + size_t(base_f - c.sink) * row, bv.size(),
                 cudaMemcpyDeviceToHost));
    pack_ok = pack_ok && ak == bk && av == bv;
    // Select keep groups for the last row (r = R_f - 1, q = base_f + R_f - 1): include group 754 (< base_f, host) and
    // group 755 (>= base_f, ring), both strictly in [sink, q - W_f).
    std::vector<int> sel_f(keep);
    for (int k = 0; k < keep - 2; ++k) sel_f[size_t(k)] = c.sink / G + k;
    sel_f[keep - 2] = base_f / G - 1;  // host read (pos < base_f)
    sel_f[keep - 1] = base_f / G;      // ring read (pos >= base_f)
    int* d_sel_f = upload_values(sel_f.data(), sel_f.size());
    qsa_prepare(c, d_sel_f, R_f - 1, 1, R_f, cached, params(base_f), nullptr, 0);
    CK(cudaDeviceSynchronize());
    std::vector<int> map_h = down_i(c.map, groups + 1);
    bool rounded = pack_ok, changed = false;
    std::vector<uint8_t> got_k(row), got_v(row), ring_k(row), ring_v(row);
    std::vector<float> got_ks(nkv), got_vs(nkv), ring_ks(nkv), ring_vs(nkv);
    for (int g : {base_f / G - 1, base_f / G}) {
      const int m = map_h[size_t(g)];
      rounded = rounded && (m >= 0 || m <= -2);
      if (!(m >= 0 || m <= -2)) continue;
      for (int off = 0; off < G; ++off) {
        const int p = g * G + off;
        const KvRef& src_ref = m >= 0 ? cached : c.spill;
        const int cell = m >= 0 ? m + off : -2 - m + off;
        read_slot_bytes(src_ref, cell, got_k, got_v, got_ks, got_vs);
        // The exact ring must remain bit-exact untouched.
        read_slot_bytes(cached, cached.slot_of(p), ring_k, ring_v, ring_ks, ring_vs);
        rounded = rounded &&
                  std::memcmp(ring_k.data(), kbytes.data() + size_t(p) * row, row) == 0 &&
                  std::memcmp(ring_v.data(), vbytes.data() + size_t(p) * row, row) == 0;
        for (int part_i = 0; part_i < 2; ++part_i)
          for (int h = 0; h < nkv; ++h) {
            const uint8_t* src = (part_i ? vbytes : kbytes).data() + size_t(p) * row + size_t(h) * hd * elem;
            const uint8_t* got = (part_i ? got_v : got_k).data() + size_t(h) * hd * elem;
            const double scale = fp8 ? (part_i ? vscale : kscale)[size_t(p) * nkv + h] : 1.0;
            const double gscale = fp8 ? (part_i ? got_vs : got_ks)[size_t(h)] : 1.0;
            rounded = rounded && (!fp8 || gscale == scale);
            if (mode == kQsaStoreK8V4 && !part_i && fp8) {
              rounded = rounded && std::memcmp(got, src, size_t(hd)) == 0;
              continue;
            }
            auto value = [&](const uint8_t* at_, int j, double sc) {
              if (fp8) return ops::e4m3_to_double(at_[j]) * sc;
              uint16_t u;
              std::memcpy(&u, at_ + 2 * j, 2);
              return from_f16(u);
            };
            std::vector<double> x(hd), y(hd);
            for (int j = 0; j < hd; ++j)
              x[size_t(j)] = value(src, j, scale), y[size_t(j)] = value(got, j, gscale);
            double own = 0, err = 0, bound = 0;
            for (int j = 0; j < hd; ++j) {
              const double e = fp8 ? std::fabs(y[j]) / 16 + scale * std::ldexp(1.0, -9)
                                   : std::fabs(y[j]) * std::ldexp(1.0, -10);
              own += e * e, err += (y[j] - x[j]) * (y[j] - x[j]);
              changed = changed || y[j] != x[j];
            }
            const bool q4 = mode == kQsaStoreQ4_0 || part_i;
            const std::vector<double> tx = q4 ? hadamard(x) : x;
            const int block = q4 ? 32 : 64;
            for (int b = 0; b < hd / block; ++b) {
              double amax = 0;
              for (int j = 0; j < block; ++j) amax = std::max(amax, std::fabs(tx[size_t(b * block + j)]));
              const double most = amax / (q4 ? 16 : 254) * 1.002;
              bound += block * most * most;
            }
            rounded = rounded && std::sqrt(err) <= std::sqrt(bound) + std::sqrt(own) + 1e-9;
          }
      }
    }
    CK(cudaFreeHost(pk_k));
    CK(cudaFreeHost(pk_v));
    c.host_k = host_k_exact;
    c.host_v = host_v_exact;
    c.host_k_row = int(row);
    c.host_v_row = int(row);
    rounded = rounded && changed;
    std::printf("  %-4s qsa cache, %s: qsa_prepare(%s) rounds/decodes fetched groups while keeping ring exact\n",
                rounded ? "ok" : "FAIL", fp8 ? "FP8" : "binary16", store_names[mode]);
    g_fail += !rounded;
  }

  // 2) Query-relative exact window invariants (packed q4_0 & k8v4):
  //    a) Boundary-straddling groups at all 4 remainders (q - W) % 4 in {0, 1, 2, 3} against an explicit hybrid oracle
  //       (exact for p < sink || p >= q - W, store-rounded for sink <= p < q - W), for decode GQA, prefill TC, and
  //       uncached on-the-fly fallback; plus strict difference vs all-exact (host_store=0) and all-rounded (W=0).
  //    b) Multi-row R > W prefill pass (R=20, W=12) crossing q - W into in-pass rows: single pass vs 20x 1-row passes
  //       bit-for-bit on both decode GQA and prefill TC.
  //    c) Branching TreeRows draft tree with depth up to 13 > W=8: tree round vs plain 1-row decode along every branch
  //       path bit-for-bit.
  for (int mode : {kQsaStoreQ4_0, kQsaStoreK8V4}) {
    constexpr int W_win = 12, R_win = 20;
    const int base_w = base0;  // 3000 (group 750)
    void *pk_k = nullptr, *pk_v = nullptr;
    make_packed_host(mode, &pk_k, &pk_v);
    c.host_k = pk_k;
    c.host_v = pk_v;
    c.host_k_row = qsa_host_k_row(mode, nkv, hd, fmt);
    c.host_v_row = qsa_host_v_row(mode, nkv, hd, fmt);
    std::vector<uint8_t> pk_k_orig(size_t(positions) * size_t(c.host_k_row)),
        pk_v_orig(size_t(positions) * size_t(c.host_v_row));
    std::memcpy(pk_k_orig.data(), pk_k, pk_k_orig.size());
    std::memcpy(pk_v_orig.data(), pk_v, pk_v_orig.size());
    // Helper: capture store-rounded bytes for a set of groups into a host buffer by fetching them via qsa_prepare.
    std::vector<uint8_t> r_kbytes = kbytes, r_vbytes = vbytes;
    auto round_groups_host = [&](const std::vector<int>& gs) {
      qsa_init(c, groups + 1, 0);
      const int hi_all = positions;
      CK(cuda_copy(&c.ctl->host_hi, &hi_all, sizeof hi_all, cudaMemcpyHostToDevice));
      c.host_store = mode;
      c.exact_window = 0;
      for (size_t i = 0; i < gs.size(); i += size_t(keep)) {
        std::vector<int> batch(keep, gs[i]);
        for (size_t j = 0; j < size_t(keep) && i + j < gs.size(); ++j) batch[j] = gs[i + j];
        int* d_b = upload_values(batch.data(), batch.size());
        qsa_prepare(c, d_b, 0, 1, 1, cached, params(positions - 1), nullptr, 0);
        CK(cudaDeviceSynchronize());
        std::vector<int> mh = down_i(c.map, groups + 1);
        for (size_t j = 0; j < size_t(keep) && i + j < gs.size(); ++j) {
          const int g = gs[i + j], m = mh[size_t(g)];
          if (m >= 0 || m <= -2) {
            for (int off = 0; off < G; ++off) {
              const int p = g * G + off;
              const KvRef& ref = m >= 0 ? cached : c.spill;
              const int cell = m >= 0 ? m + off : -2 - m + off;
              CK(cuda_copy(r_kbytes.data() + size_t(p) * row,
                           static_cast<const uint8_t*>(ref.k) + size_t(cell) * row, row, cudaMemcpyDeviceToHost));
              CK(cuda_copy(r_vbytes.data() + size_t(p) * row,
                           static_cast<const uint8_t*>(ref.v) + size_t(cell) * row, row, cudaMemcpyDeviceToHost));
            }
          }
        }
      }
    };
    // Round all groups we will reference in the hybrid oracle: [sink/G, (base_w + R_win) / G].
    std::vector<int> oracle_groups;
    for (int g = c.sink / G; g <= (base_w + R_win) / G; ++g)
      if (g < c.sink / G + 20 || g >= base_w / G - 20) oracle_groups.push_back(g);
    round_groups_host(oracle_groups);
    KvRef full_rounded{};
    full_rounded.k = upload_values(r_kbytes.data(), r_kbytes.size());
    full_rounded.v = upload_values(r_vbytes.data(), r_vbytes.size());
    if (fp8) full_rounded.ks = full.ks, full_rounded.vs = full.vs;

    // 2a) Boundary-straddling groups for (q - W_win) % 4 in {0, 1, 2, 3}.
    bool boundary_ok = true, distinct_from_exact = true, distinct_from_all_round = true;
    float* out_a = dev<float>(size_t(R_win) * nh * hd);
    float* out_b = dev<float>(size_t(R_win) * nh * hd);
    float* out_c = dev<float>(size_t(R_win) * nh * hd);
    float* out_d = dev<float>(size_t(R_win) * nh * hd);
    const Vec q_one = randv(size_t(nh) * hd), g_one = randv(size_t(nh) * hd);
    float *d_q1 = up(q_one), *d_g1 = up(g_one);
    for (int rem = 0; rem < G; ++rem) {
      const int q_pos = base_w + rem;  // win_lo = 3000 + rem - 12 = 2988 + rem -> (win_lo % 4) == rem
      const int win_lo = q_pos - W_win;
      const int g_bound = win_lo / G;
      // Build selected groups: sink group 0, old store groups, g_bound - 1, g_bound (boundary!), g_bound + 1, g_bound + 2.
      std::vector<int> sel_b;
      sel_b.push_back(0);
      for (int k = 0; k < keep - 5; ++k) sel_b.push_back(c.sink / G + k);
      sel_b.push_back(g_bound - 1);
      sel_b.push_back(g_bound);
      sel_b.push_back(g_bound + 1);
      sel_b.push_back(g_bound + 2);
      int* d_sel_b = upload_values(sel_b.data(), sel_b.size());

      // Construct exact hybrid linear KvRef for this single query q_pos.
      std::vector<uint8_t> hyb_k = kbytes, hyb_v = vbytes;
      for (int g : sel_b)
        for (int off = 0; off < G; ++off) {
          const int p = g * G + off;
          if (p >= c.sink && p < win_lo) {
            std::memcpy(hyb_k.data() + size_t(p) * row, r_kbytes.data() + size_t(p) * row, row);
            std::memcpy(hyb_v.data() + size_t(p) * row, r_vbytes.data() + size_t(p) * row, row);
          }
        }
      KvRef hyb{};
      hyb.k = upload_values(hyb_k.data(), hyb_k.size());
      hyb.v = upload_values(hyb_v.data(), hyb_v.size());
      if (fp8) hyb.ks = full.ks, hyb.vs = full.vs;

      for (int p = q_pos - W_win - G; p <= q_pos; ++p) place(p);
      qsa_init(c, groups + 1, 0);
      CK(cuda_copy(&c.ctl->host_hi, &q_pos, sizeof q_pos, cudaMemcpyHostToDevice));
      c.host_store = mode;
      c.exact_window = W_win;
      qsa_prepare(c, d_sel_b, 0, 1, 1, cached, params(q_pos), nullptr, 0);
      const QsaExactWindow ew_fast{c.sink, W_win, mode, false};
      const QsaExactWindow ew_fb{c.sink, W_win, mode, true};
      for (bool tc : {false, true}) {
        const int sp = tc ? 1 : kQsaDecodeSplits;
        // Oracle on hybrid linear KvRef (host_store=0), on the per-row kernel a rounded store's passes take
        qsa_selected_attention(ix, d_sel_b, d_q1, hyb, nh, nkv, hd, d_g1, nh * hd, out_a, 0, 1, params(q_pos), nullptr,
                               0, part, sp, tc, nullptr, {}, {}, 0, tc ? &per_row : nullptr);
        // Cached (slots or spill) with exact window
        qsa_selected_attention(ix, d_sel_b, d_q1, cached, nh, nkv, hd, d_g1, nh * hd, out_b, 0, 1, params(q_pos),
                               nullptr, 0, part, sp, tc, c.map, c.spill, ew_fast);
        const auto va = down(out_a, nh * hd), vb = down(out_b, nh * hd);
        boundary_ok = boundary_ok && std::memcmp(va.data(), vb.data(), va.size() * sizeof(double)) == 0;
        if (!tc) {
          // Uncached on-the-fly fallback (group_to_slot == nullptr)
          qsa_selected_attention(ix, d_sel_b, d_q1, full, nh, nkv, hd, d_g1, nh * hd, out_c, 0, 1, params(q_pos),
                                 nullptr, 0, part, sp, false, nullptr, KvRef{}, ew_fb);
          const auto vc = down(out_c, nh * hd);
          boundary_ok = boundary_ok && std::memcmp(va.data(), vc.data(), va.size() * sizeof(double)) == 0;
          // Distinct from all-exact (host_store=0) and all-rounded (W=0)
          qsa_selected_attention(ix, d_sel_b, d_q1, full, nh, nkv, hd, d_g1, nh * hd, out_c, 0, 1, params(q_pos),
                                 nullptr, 0, part, sp, false);
          qsa_selected_attention(ix, d_sel_b, d_q1, full_rounded, nh, nkv, hd, d_g1, nh * hd, out_d, 0, 1,
                                 params(q_pos), nullptr, 0, part, sp, false);
          const auto vex = down(out_c, nh * hd), vrnd = down(out_d, nh * hd);
          distinct_from_exact = distinct_from_exact && std::memcmp(va.data(), vex.data(), va.size() * sizeof(double)) != 0;
          distinct_from_all_round =
              distinct_from_all_round && std::memcmp(va.data(), vrnd.data(), va.size() * sizeof(double)) != 0;
        }
      }
    }

    // 2b) Multi-row R > W prefill pass (R_win = 20, W_win = 12): single pass vs 20x 1-row passes (both decode GQA & TC).
    const Vec q_multi = randv(size_t(R_win) * nh * hd), g_multi = randv(size_t(R_win) * nh * hd);
    float *d_qm = up(q_multi), *d_gm = up(g_multi);
    std::vector<int> sel_m(size_t(R_win) * keep);
    for (int r = 0; r < R_win; ++r) {
      const int q_pos = base_w + r;
      const int g_bound = (q_pos - W_win) / G;
      sel_m[size_t(r) * keep + 0] = 0;
      for (int k = 1; k < keep - 4; ++k) sel_m[size_t(r) * keep + k] = c.sink / G + k + (r % 3);
      sel_m[size_t(r) * keep + keep - 4] = g_bound - 1;
      sel_m[size_t(r) * keep + keep - 3] = g_bound;
      sel_m[size_t(r) * keep + keep - 2] = g_bound + 1;
      sel_m[size_t(r) * keep + keep - 1] = g_bound + 2;
    }
    int* d_sel_m = upload_values(sel_m.data(), sel_m.size());
    bool r_gt_w_ok = true;
    for (bool tc : {false, true}) {
      const int sp = tc ? 1 : kQsaDecodeSplits;
      // Single R_win=20 pass with host_hi = base_w + R_win (prefill contract)
      for (int p = base_w - W_win - G; p < base_w + R_win; ++p) place(p);
      qsa_init(c, groups + 1, 0);
      const int hi_m = base_w + R_win;
      CK(cuda_copy(&c.ctl->host_hi, &hi_m, sizeof hi_m, cudaMemcpyHostToDevice));
      c.host_store = mode;
      c.exact_window = W_win;
      const QsaExactWindow ew_pass{c.sink, W_win, mode, R_win > W_win - G + 1};
      for (int at_t = 0; at_t < R_win; at_t += kQsaCacheTile) {
        const int m = std::min(kQsaCacheTile, R_win - at_t);
        qsa_prepare(c, d_sel_m + size_t(at_t) * keep, at_t, m, R_win, cached, params(base_w), nullptr, 0);
        qsa_selected_attention(ix, d_sel_m + size_t(at_t) * keep, d_qm, cached, nh, nkv, hd, d_gm, nh * hd, out_a,
                               at_t, m, params(base_w), nullptr, 0, part, sp, tc, c.map, c.spill, ew_pass);
      }
      // 20 separate 1-row passes (round_fallback = false, fast GQA / TC)
      qsa_init(c, groups + 1, 0);
      const QsaExactWindow ew_one{c.sink, W_win, mode, false};
      for (int r = 0; r < R_win; ++r) {
        const int q_pos = base_w + r;
        CK(cuda_copy(&c.ctl->host_hi, &q_pos, sizeof q_pos, cudaMemcpyHostToDevice));
        qsa_prepare(c, d_sel_m + size_t(r) * keep, 0, 1, 1, cached, params(q_pos), nullptr, 0);
        qsa_selected_attention(ix, d_sel_m + size_t(r) * keep, d_qm + size_t(r) * nh * hd, cached, nh, nkv, hd,
                               d_gm + size_t(r) * nh * hd, nh * hd, out_b + size_t(r) * nh * hd, 0, 1, params(q_pos),
                               nullptr, 0, part, sp, tc, c.map, c.spill, ew_one);
      }
      const auto va = down(out_a, size_t(R_win) * nh * hd), vb = down(out_b, size_t(R_win) * nh * hd);
      r_gt_w_ok = r_gt_w_ok && std::memcmp(va.data(), vb.data(), va.size() * sizeof(double)) == 0;
    }

    // 2c) Speculative TreeRows draft tree with depth up to 13 > W_t=8: tree round vs plain 1-row decode along every path.
    bool tree_ok = true;
    {
      constexpr int W_t = 8, N_t = 16;
      const int base_t = base0;  // 3000
      TreeRows tr{};
      tr.n = N_t;
      for (int r = 0; r < 14; ++r) {
        tr.depth[r] = r;
        for (int d = 0; d <= r; ++d) tr.path[r][d] = static_cast<unsigned char>(d);
      }
      // Second branch off depth 2 (row 2): row 14 (depth 3) -> row 15 (depth 4)
      tr.depth[14] = 3;
      tr.path[14][0] = 0; tr.path[14][1] = 1; tr.path[14][2] = 2; tr.path[14][3] = 14;
      tr.depth[15] = 4;
      tr.path[15][0] = 0; tr.path[15][1] = 1; tr.path[15][2] = 2; tr.path[15][3] = 14; tr.path[15][4] = 15;
      TreeRows* d_tr = dev<TreeRows>(1);
      CK(cuda_copy(d_tr, &tr, sizeof tr, cudaMemcpyHostToDevice));
      // Use distinct KV rows for tree slots [base_t .. base_t + N_t - 1] (copied from [base_t .. base_t + N_t - 1]).
      for (int p = base_t - W_t - G; p < base_t + N_t; ++p) place(p);
      std::vector<int> sel_t(size_t(N_t) * keep);
      for (int r = 0; r < N_t; ++r) {
        const int q_pos = base_t + tr.depth[r];
        const int g_max = (q_pos + 1) / G - 1;
        sel_t[size_t(r) * keep + 0] = 0;
        for (int k = 1; k < keep - 4; ++k) sel_t[size_t(r) * keep + k] = c.sink / G + k;
        sel_t[size_t(r) * keep + keep - 4] = g_max - 3;
        sel_t[size_t(r) * keep + keep - 3] = g_max - 2;
        sel_t[size_t(r) * keep + keep - 2] = g_max - 1;
        sel_t[size_t(r) * keep + keep - 1] = g_max;
      }
      int* d_sel_t = upload_values(sel_t.data(), sel_t.size());
      qsa_init(c, groups + 1, 0);
      CK(cuda_copy(&c.ctl->host_hi, &base_t, sizeof base_t, cudaMemcpyHostToDevice));
      c.host_store = mode;
      c.exact_window = W_t;
      const QsaExactWindow ew_tree{c.sink, W_t, mode, N_t > W_t - G + 1};
      for (int at_t = 0; at_t < N_t; at_t += kQsaCacheTile) {
        const int m = std::min(kQsaCacheTile, N_t - at_t);
        qsa_prepare(c, d_sel_t + size_t(at_t) * keep, at_t, m, N_t, cached, params(base_t), d_tr, 0);
        qsa_selected_attention(ix, d_sel_t + size_t(at_t) * keep, d_qm, cached, nh, nkv, hd, d_gm, nh * hd, out_a,
                               at_t, m, params(base_t), d_tr, 0, part, kQsaDecodeSplits, false, c.map, c.spill,
                               ew_tree);
      }
      // Compare each tree node r against plain 1-row decode along its exact ancestor path!
      const QsaExactWindow ew_plain{c.sink, W_t, mode, false};
      for (int r = 0; r < N_t; ++r) {
        const int q_pos = base_t + tr.depth[r];
        // Materialize node r's ancestor path into [base_t .. q_pos] in both ring and host_k/v.
        for (int p = base_t - W_t - G; p < base_t; ++p) place(p);
        for (int d = 0; d <= tr.depth[r]; ++d) {
          const int src_p = base_t + tr.path[r][d];
          const int dst_p = base_t + d;
          const int cell = cached.slot_of(dst_p);
          CK(cuda_copy(static_cast<uint8_t*>(cached.k) + size_t(cell) * row, kbytes.data() + size_t(src_p) * row, row,
                       cudaMemcpyHostToDevice));
          CK(cuda_copy(static_cast<uint8_t*>(cached.v) + size_t(cell) * row, vbytes.data() + size_t(src_p) * row, row,
                       cudaMemcpyHostToDevice));
          std::memcpy(static_cast<uint8_t*>(c.host_k) + size_t(dst_p) * size_t(c.host_k_row),
                      pk_k_orig.data() + size_t(src_p) * size_t(c.host_k_row), size_t(c.host_k_row));
          std::memcpy(static_cast<uint8_t*>(c.host_v) + size_t(dst_p) * size_t(c.host_v_row),
                      pk_v_orig.data() + size_t(src_p) * size_t(c.host_v_row), size_t(c.host_v_row));
          if (fp8) {
            CK(cuda_copy(cached.ks + size_t(cell) * nkv, kscale.data() + size_t(src_p) * nkv, nkv * 4,
                         cudaMemcpyHostToDevice));
            CK(cuda_copy(cached.vs + size_t(cell) * nkv, vscale.data() + size_t(src_p) * nkv, nkv * 4,
                         cudaMemcpyHostToDevice));
            std::memcpy(c.host_ks + size_t(dst_p) * nkv, kscale.data() + size_t(src_p) * nkv, nkv * 4);
            std::memcpy(c.host_vs + size_t(dst_p) * nkv, vscale.data() + size_t(src_p) * nkv, nkv * 4);
          }
        }
        qsa_init(c, groups + 1, 0);
        CK(cuda_copy(&c.ctl->host_hi, &q_pos, sizeof q_pos, cudaMemcpyHostToDevice));
        qsa_prepare(c, d_sel_t + size_t(r) * keep, 0, 1, 1, cached, params(q_pos), nullptr, 0);
        qsa_selected_attention(ix, d_sel_t + size_t(r) * keep, d_qm + size_t(r) * nh * hd, cached, nh, nkv, hd,
                               d_gm + size_t(r) * nh * hd, nh * hd, out_b + size_t(r) * nh * hd, 0, 1, params(q_pos),
                               nullptr, 0, part, kQsaDecodeSplits, false, c.map, c.spill, ew_plain);
      }
      // Restore host_k/v [base_t .. base_t + N_t) from packed originals for subsequent iterations.
      std::memcpy(static_cast<uint8_t*>(c.host_k) + size_t(base_t) * size_t(c.host_k_row),
                  pk_k_orig.data() + size_t(base_t) * size_t(c.host_k_row), size_t(N_t) * size_t(c.host_k_row));
      std::memcpy(static_cast<uint8_t*>(c.host_v) + size_t(base_t) * size_t(c.host_v_row),
                  pk_v_orig.data() + size_t(base_t) * size_t(c.host_v_row), size_t(N_t) * size_t(c.host_v_row));
      if (fp8) {
        std::memcpy(c.host_ks + size_t(base_t) * nkv, kscale.data() + size_t(base_t) * nkv, size_t(N_t) * nkv * 4);
        std::memcpy(c.host_vs + size_t(base_t) * nkv, vscale.data() + size_t(base_t) * nkv, size_t(N_t) * nkv * 4);
      }
      const auto va = down(out_a, size_t(N_t) * nh * hd), vb = down(out_b, size_t(N_t) * nh * hd);
      tree_ok = std::memcmp(va.data(), vb.data(), va.size() * sizeof(double)) == 0;
    }
    CK(cudaFreeHost(pk_k));
    CK(cudaFreeHost(pk_v));
    c.host_k = host_k_exact;
    c.host_v = host_v_exact;
    c.host_k_row = int(row);
    c.host_v_row = int(row);
    c.host_store = 0;
    c.exact_window = 0;
    const bool win_ok = boundary_ok && distinct_from_exact && distinct_from_all_round && r_gt_w_ok && tree_ok;
    std::printf("  %-4s qsa cache, %s%s: exact window (%s) boundary=%d distinct=(%d,%d) R>W=%d tree=%d\n",
                win_ok ? "ok" : "FAIL", fp8 ? "FP8" : "binary16", overflow ? ", spill" : "", store_names[mode],
                int(boundary_ok), int(distinct_from_exact), int(distinct_from_all_round), int(r_gt_w_ok), int(tree_ok));
    g_fail += !win_ok;
  }
  const std::string f = std::string(fp8 ? "FP8" : "binary16") + (overflow ? ", tiles past the slots" : "");
  std::printf("  %-4s qsa cache, %s: the whole cache's outputs bit for bit (%llu groups found, %llu missed, %llu of "
              "them into spill)\n",
              same && same_groups ? "ok" : "FAIL", f.c_str(), (unsigned long long)ctl.hits,
              (unsigned long long)ctl.missed, (unsigned long long)ctl.overflow);
  std::printf("  %-4s qsa cache, %s: slots given back, counted\n", counted ? "ok" : "FAIL", f.c_str());
  std::printf("  %-4s qsa cache, %s: a pass's rows flushed to host memory\n", flushed ? "ok" : "FAIL", f.c_str());
  g_fail += !(same && same_groups) + !counted + !flushed;
}

// Gate 1 for the packed host store: qsa_encode's bytes, and what qsa_stage_decode and qsa_stage_round write back into
// a cache, against ops/qsa/store.h bit for bit: every head size, binary16 and FP8 caches, q4_0 and k8v4.  Rows: zeros,
// a single one (a flat transform), a one at index 1 (a transform of +-1: the largest-magnitude tie), then random
// values at random octaves.
void test_qsa_store_bits() {
  constexpr int nkv = 2, N = 24;
  for (int hd : {32, 64, 128, 256})
    for (bool fp8 : {false, true})
      for (int mode : {kQsaStoreQ4_0, kQsaStoreK8V4}) {
        seed("qsa store bits", hd, fp8, mode);
        const size_t elem = fp8 ? 1 : 2, row = size_t(nkv) * hd * elem, cells = size_t(N) * nkv;
        std::vector<uint8_t> kb(N * row), vb(N * row);
        std::vector<float> ks(cells), vs(cells);
        std::normal_distribution<double> normal(0.0, 1.0);
        std::uniform_int_distribution<int> octave(-12, 4), code(0, 0x7e);
        std::uniform_real_distribution<double> scale(0.01, 0.02);
        auto fill = [&](uint8_t* at, int pos) {
          const double oct = std::ldexp(1.0, octave(rng));
          for (int j = 0; j < hd; ++j) {
            if (fp8) {
              at[j] = pos == 0 ? 0 : pos <= 2 ? uint8_t(j == pos - 1 ? 0x38 : 0)  // 0x38: 1.0
                                              : uint8_t(code(rng) | (rng() & 1 ? 0x80 : 0));
            } else {
              const uint16_t h = to_f16(pos == 0 ? 0.0 : pos <= 2 ? (j == pos - 1 ? 4.0 : 0.0) : normal(rng) * oct);
              std::memcpy(at + 2 * j, &h, 2);
            }
          }
        };
        for (int p = 0; p < N; ++p)
          for (int h = 0; h < nkv; ++h) {
            fill(kb.data() + p * row + h * hd * elem, p);
            fill(vb.data() + p * row + h * hd * elem, p);
            ks[size_t(p) * nkv + h] = float(scale(rng)), vs[size_t(p) * nkv + h] = float(scale(rng));
          }
        KvRef kv{};
        kv.k = upload_values(kb.data(), kb.size());
        kv.v = upload_values(vb.data(), vb.size());
        if (fp8) kv.ks = upload_values(ks.data(), cells), kv.vs = upload_values(vs.data(), cells);
        QsaCache c{};
        c.nkv = nkv;
        c.row = int(row);
        c.host_store = mode;
        const auto sfmt = fp8 ? kv_storage::KvFormat::fp8 : kv_storage::KvFormat::binary16;
        c.host_k_row = qsa_host_k_row(mode, nkv, hd, sfmt);
        c.host_v_row = qsa_host_v_row(mode, nkv, hd, sfmt);
        const bool native_k = mode == kQsaStoreK8V4 && fp8;
        uint8_t* enc_k = native_k ? nullptr : dev<uint8_t>(size_t(N) * c.host_k_row);
        uint8_t* enc_v = dev<uint8_t>(size_t(N) * c.host_v_row);
        qsa_encode(c, kv, enc_k, enc_v, 0, N, 0);
        KvRef dec{}, rnd{};
        for (KvRef* r : {&dec, &rnd}) {
          r->k = dev<uint8_t>(kb.size());
          r->v = dev<uint8_t>(vb.size());
          if (fp8) r->ks = dev<float>(cells), r->vs = dev<float>(cells);
        }
        if (fp8) {  // the decode reads the scales where the caller put them
          CK(cuda_copy(dec.ks, ks.data(), cells * 4, cudaMemcpyHostToDevice));
          CK(cuda_copy(dec.vs, vs.data(), cells * 4, cudaMemcpyHostToDevice));
        }
        if (native_k) CK(cuda_copy(dec.k, kv.k, kb.size(), cudaMemcpyDeviceToDevice));  // K DMA'd as it is
        qsa_stage_decode(c, dec, enc_k, enc_v, 0, N, native_k, 0);
        qsa_stage_round(c, rnd, kv, 0, N, 0);
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> got_k(native_k ? 0 : size_t(N) * c.host_k_row), got_v(size_t(N) * c.host_v_row);
        if (!native_k) CK(cuda_copy(got_k.data(), enc_k, got_k.size(), cudaMemcpyDeviceToHost));
        CK(cuda_copy(got_v.data(), enc_v, got_v.size(), cudaMemcpyDeviceToHost));
        std::vector<uint8_t> dk(kb.size()), dv(vb.size()), rk(kb.size()), rv(vb.size());
        CK(cuda_copy(dk.data(), dec.k, dk.size(), cudaMemcpyDeviceToHost));
        CK(cuda_copy(dv.data(), dec.v, dv.size(), cudaMemcpyDeviceToHost));
        CK(cuda_copy(rk.data(), rnd.k, rk.size(), cudaMemcpyDeviceToHost));
        CK(cuda_copy(rv.data(), rnd.v, rv.size(), cudaMemcpyDeviceToHost));
        bool enc_ok = true, dec_ok = true, rnd_ok = true;
        std::vector<float> x(hd), y(hd);
        std::vector<uint8_t> want(size_t(std::max(ops::qsa_q4_row_bytes(hd), ops::qsa_k8_row_bytes(hd))));
        std::vector<uint8_t> cell(hd * elem);
        for (int p = 0; p < N; ++p)
          for (int h = 0; h < nkv; ++h)
            for (int part = 0; part < 2; ++part) {
              const size_t at = size_t(p) * row + size_t(h) * hd * elem;
              const uint8_t* src = (part ? vb : kb).data() + at;
              const float rs = fp8 ? (part ? vs : ks)[size_t(p) * nkv + h] : 1.f;
              for (int j = 0; j < hd; ++j) {
                if (fp8) {
                  x[j] = float(ops::e4m3_to_double(src[j])) * rs;
                } else {
                  uint16_t u;
                  std::memcpy(&u, src + 2 * j, 2);
                  x[j] = float(from_f16(u));
                }
              }
              if (native_k && !part) {
                std::memcpy(cell.data(), src, cell.size());
              } else {
                const bool q4 = mode == kQsaStoreQ4_0 || part;
                const int bytes = q4 ? ops::qsa_q4_row_bytes(hd) : ops::qsa_k8_row_bytes(hd);
                if (q4) ops::qsa_pack_q4(x.data(), hd, want.data());
                else ops::qsa_pack_k8(x.data(), hd, want.data());
                const uint8_t* got = (part ? got_v : got_k).data() +
                                     size_t(p) * (part ? c.host_v_row : c.host_k_row) + size_t(h) * bytes;
                enc_ok = enc_ok && std::memcmp(got, want.data(), bytes) == 0;
                if (q4) ops::qsa_unpack_q4(want.data(), hd, y.data());
                else ops::qsa_unpack_k8(want.data(), hd, y.data());
                for (int j = 0; j < hd; ++j) {
                  if (fp8) {
                    const float q = y[j] / rs;
                    cell[j] = rs > 0.f ? uint8_t(ops::e4m3_nearest(std::fabs(q)) | (std::signbit(q) ? 0x80 : 0)) : 0;
                  } else {
                    const uint16_t u = to_f16(y[j]);
                    std::memcpy(cell.data() + 2 * j, &u, 2);
                  }
                }
              }
              dec_ok = dec_ok && std::memcmp((part ? dv : dk).data() + at, cell.data(), cell.size()) == 0;
              rnd_ok = rnd_ok && std::memcmp((part ? rv : rk).data() + at, cell.data(), cell.size()) == 0;
            }
        const bool ok = enc_ok && dec_ok && rnd_ok;
        std::printf("  %-4s qsa store, hd %d, %s, %s: encoded bytes%s, decoded%s and rounded%s values = "
                    "ops/qsa/store.h bit for bit\n",
                    ok ? "ok" : "FAIL", hd, fp8 ? "FP8" : "binary16", mode == kQsaStoreQ4_0 ? "q4_0" : "k8v4",
                    enc_ok ? "" : " (differ)", dec_ok ? "" : " (differ)", rnd_ok ? "" : " (differ)");
        g_fail += !ok;
      }
}

void test_ple() {
  constexpr int R = 13, H = 32, C = 2, W = H * C, S = W + 1, N = 3;
  uint64_t m[]{3, 5, 7}, of[]{0, 23}, mod[]{23, 29};
  const int ids[R] = {42, 43, 44, 2, 1, 6, 15, 13, 9, 4, 7, 8, 42};
  seed("PLE", R, H, C);
  flyx_ple_block b{};
  b.hidden = H;
  b.streams = C;
  b.ngram = N;
  b.heads_per_order = 1;
  b.row_width = H;
  b.eos = 9;
  b.taps = 4;
  b.dilation = 3;
  b.multipliers = upload_values(m, N);
  b.moduli = upload_values(mod, 2);
  b.offsets = upload_values(of, 2);
  PleWindow w{dev<float>(FLYX_ROUND_SLOTS * 9 * S), dev<float>(kGdnReplaySlots * R * S), 9 * S, R * S};
  auto* tokens = upload_values(ids, R);
  auto* keys = dev<int>(R * 2);
  auto* p = params(0);
  ple_hash(b, w, tokens, keys, R, p, nullptr, 0);
  int hits[R * 2];
  CK(cuda_copy(hits, keys, sizeof hits, cudaMemcpyDeviceToHost));
  {  // The ids straight into page-locked memory, and the ring for them: the host finds every id once it sees the word.
    struct Host {
      PleHandover words;
      int ids[R * 2];
    }* host = nullptr;
    CK(cudaHostAlloc(&host, sizeof *host, cudaHostAllocMapped));
    volatile uint32_t &asked = host->words.asked, &answered = host->words.answered;
    for (const bool last : {false, true}) {
      std::fill_n(host->ids, R * 2, -1);
      asked = 0;
      answered = 1;  // an earlier round's
      ple_hash(b, w, tokens, host->ids, R, p, nullptr, 0, nullptr, {&host->words, last});
      (void)cudaStreamQuery(0);  // Windows keeps a launch back until something asks for it
      uint32_t word = 0;
      for (const auto since = std::chrono::steady_clock::now();
           !(word = asked) &&
           std::chrono::steady_clock::now() - since < std::chrono::seconds(5);)
        std::this_thread::yield();
      std::atomic_thread_fence(std::memory_order_acquire);
      if (word != (uint32_t(R) | (last ? kPleLastAsk : 0u)) || std::memcmp(host->ids, hits, sizeof hits) || answered) {
        ++g_fail;
        std::printf("  FAIL ple_hash into host memory (word %x)\n", word);
      }
      CK(cudaDeviceSynchronize());
    }
    // What follows ple_await runs once the host has answered: an answer there before, or after a while; eagerly
    // and in a graph, launched twice.
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    auto* seen = dev<uint32_t>(1);
    auto after = [&] {
      ple_await(&host->words, st);
      CK(cudaMemcpyAsync(seen, const_cast<uint32_t*>(&host->words.answered), sizeof *seen, cudaMemcpyHostToDevice, st));
    };
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    after();
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, 0));
    for (const bool captured : {false, true, true})
      for (const int ms : {0, 2, 20}) {
        answered = ms ? 0 : 7;
        CK(cudaMemset(seen, 0, sizeof *seen));
        if (captured) CK(cudaGraphLaunch(exec, st));
        else after();
        if (ms) {
          std::this_thread::sleep_for(std::chrono::milliseconds(ms));
          const bool waits = cudaStreamQuery(st) == cudaErrorNotReady;
          answered = 7;
          if (!waits) ++g_fail, std::printf("  FAIL ple_await did not wait (%d ms, captured %d)\n", ms, captured);
        }
        CK(cudaStreamSynchronize(st));
        uint32_t got = 0;
        CK(cuda_copy(&got, seen, sizeof got, cudaMemcpyDeviceToHost));
        if (got != 7) ++g_fail, std::printf("  FAIL ple_await: %u (%d ms, captured %d)\n", got, ms, captured);
      }
    // An answer that never comes: the stream goes on and says so; one that came says nothing.
    for (const bool never : {false, true}) {
      answered = !never;
      host->words.late = 0;
      ple_await(&host->words, st, 8'000'000);
      CK(cudaStreamSynchronize(st));
      if (host->words.late != never) ++g_fail, std::printf("  FAIL ple_await: late %u\n", unsigned(host->words.late));
    }
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    CK(cudaStreamDestroy(st));
    CK(cudaFreeHost(host));
  }
  {  // Row 0 anchor-only hash (tokens == nullptr) must match tokens[0] bit-for-bit, with history too.
    DevParams dp{};
    dp.position = 2;
    dp.anchor = ids[0];
    auto* dp_dev = dev<DevParams>(1);
    CK(cuda_copy(dp_dev, &dp, sizeof dp, cudaMemcpyHostToDevice));
    std::vector<float> win_h(FLYX_ROUND_SLOTS * 9 * S, 0.f);
    std::memcpy(&win_h[size_t(7) * S + (S - 1)], &ids[1], sizeof(int));
    std::memcpy(&win_h[size_t(8) * S + (S - 1)], &ids[2], sizeof(int));
    CK(cuda_copy(w.win, win_h.data(), win_h.size() * sizeof(float), cudaMemcpyHostToDevice));
    auto* k_tok = dev<int>(2);
    auto* k_anc = dev<int>(2);
    ple_hash(b, w, tokens, k_tok, 1, dp_dev, nullptr, 0);
    ple_hash(b, w, nullptr, k_anc, 1, dp_dev, nullptr, 0);
    int ht[2], ha[2];
    CK(cuda_copy(ht, k_tok, sizeof ht, cudaMemcpyDeviceToHost));
    CK(cuda_copy(ha, k_anc, sizeof ha, cudaMemcpyDeviceToHost));
    if (ht[0] != ha[0] || ht[1] != ha[1]) ++g_fail;
    CK(cudaMemset(w.win, 0, win_h.size() * sizeof(float)));
  }
  b.multipliers = m;
  b.moduli = mod;
  b.offsets = of;
  Vec embed = randv(52 * H), gather(R * 2 * H);
  for (int r = 0; r < R; ++r) {
    int prior[2] = {r ? ids[r - 1] : 9, r > 1 ? ids[r - 2] : 9}, want[2];
    ops::ple_indices(ids[r], prior, std::min(r, 2), b, want);
    for (int j = 0; j < 2; ++j) {
      if (want[j] != hits[2 * r + j]) ++g_fail;
      std::copy_n(embed.data() + want[j] * H, H, gather.data() + (2 * r + j) * H);
    }
  }
  auto* emb = dev<float>(gather.size());
  ple_decode(reinterpret_cast<uint8_t*>(up(embed)), H * sizeof(float), FLYX_DT_F32, H, keys, R * 2, emb, 0);
  expect("packed PLE gather", down(emb, gather.size()), gather, 1e-7);
  constexpr int width = 160;
  Vec expected(R * 2 * width);
  auto* decoded = dev<float>(expected.size());
  for (const int dtype : {FLYX_DT_BF16, FLYX_DT_F16, FLYX_DT_F8E4M3, FLYX_DT_GGML_Q8_0,
                          FLYX_DT_GGML_Q5_0, FLYX_DT_GGML_Q4_0, FLYX_DT_GGML_IQ4_NL, FLYX_DT_GGML_Q5_1,
                          FLYX_DT_GGML_Q4_1}) {
    const int block = flyx_block_bytes(dtype),
              stride = block ? (width / 32) * block : (dtype == FLYX_DT_F8E4M3 ? width : 2 * width);
    const float scale = dtype == FLYX_DT_F8E4M3 ? 0.375f : 1.f;
    std::vector<uint8_t> payload(52 * stride), staged(2 * R * stride);
    for (int i = 0; i < 52; ++i) {
      uint8_t *row = payload.data() + i * stride;
      for (int j = 0; j < stride; ++j) {
        uint8_t v = uint8_t(17 * i + 31 * j);
        if (dtype == FLYX_DT_F8E4M3 && (v & 0x7fu) == 0x7fu) v ^= 1u;  // avoid E4M3 NaN
        row[j] = v;
      }
      if (dtype != FLYX_DT_F8E4M3) {
        const int step = block ? block : 2;
        for (int j = 0; j < stride; j += step) {
          row[j + 1] = uint8_t(0x38 + (j / step + i) % 8);
          // Q5_1 / Q4_1: a finite minimum (binary16 at bytes 2-3), positive or negative
          if (dtype == FLYX_DT_GGML_Q5_1 || dtype == FLYX_DT_GGML_Q4_1)
            row[j + 3] = uint8_t(0x30 + (j / step + i) % 16 * 8);
        }
      }
    }
    flyx_tensor_view source{};
    source.dtype = dtype;
    source.data = payload.data();
    for (int i = 0; i < 2 * R; ++i) {
      std::copy_n(payload.data() + hits[i] * stride, stride,
                  staged.data() + i * stride);
      for (int j = 0; j < width; ++j)
        expected[i * width + j] = float(ops::load(&source, hits[i] * width + j)) * scale;
    }
    ple_decode(upload_values(payload.data(), payload.size()), stride, dtype, width,
               keys, 2 * R, decoded, 0, scale);
    const auto resident = down(decoded, expected.size());
    ple_decode(upload_values(staged.data(), staged.size()), stride, dtype, width,
               nullptr, 2 * R, decoded, 0, scale);
    if (resident != down(decoded, expected.size()) || resident != expected) {
      std::printf("FAIL PLE row decode dtype %d, width %d\n", dtype, width);
      ++g_fail;
    }
  }
  Vec k = randv(R * W), q = randv(R * W), v = randv(R * H), branch(R * W), u = randv(R * S), cw = randv(W * 4),
      wide(R * W);
  auto* y = dev<float>(R * W);
  ple_gates(up(k), up(q), up(v), H, C, R, y, 0);
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < C; ++c) {
      const int at = (r * C + c) * H;
      const double gate = ops::ple_gate(k.data() + at, q.data() + at, H);
      for (int j = 0; j < H; ++j) branch[at + j] = v[r * H + j] * gate;
    }
  expect("PLE gate", down(y, branch.size()), branch, 2e-6);
  auto* output = dev<float>(wide.size());
  ple_convolve(b, w, up(cw), y, up(u), output, tokens, R, p, nullptr, true, -1, -1, -1, 0);
  for (int r = 0; r < R; ++r)
    for (int d = 0; d < W; ++d) {
      double a = 0;
      for (int j = 0; j < 4; ++j)
        if (r >= 9 - 3 * j) a += cw[4 * d + j] * u[(r - 9 + 3 * j) * S + d];
      wide[r * W + d] = branch[r * W + d] + ops::silu(a);
    }
  expect("PLE convolution", down(output, wide.size()), wide, 3e-6);
  TreeRows tree{};
  tree.n = 4;
  tree.n_taken = 2;
  tree.taken[1] = 2;
  tree.taken[2] = 3;
  ple_compact(w, S, p, upload_values(&tree, 1), 0);
  const auto compacted = down(w.replay, 3 * S);
  for (int r = 0; r < 3; ++r)
    for (int d = 0; d < W; ++d)
      if (float(u[tree.taken[r] * S + d]) != compacted[r * S + d]) {
        ++g_fail;
        return;
      }

  // Extended PLE verification: warp-coalesced decode (all 10 dtypes + 2-byte aligned GGML blocks), scalar fallback
  // (non-multiple-of-32 width and misaligned base pointers), and full sequential PDL chain bit-identity (0 ULP).
  {
    seed("PLE_ext", R, H, C);
    KernelOptions ko_pdl{};
    ko_pdl.pdl = true;
    Launch L_pdl{};
    L_pdl.opt = &ko_pdl;
    auto same_bits = [](const float* a, const float* b, size_t n) {
      CK(cudaDeviceSynchronize());
      std::vector<float> ha(n), hb(n);
      CK(cuda_copy(ha.data(), a, n * sizeof(float), cudaMemcpyDeviceToHost));
      CK(cuda_copy(hb.data(), b, n * sizeof(float), cudaMemcpyDeviceToHost));
      return std::memcmp(ha.data(), hb.data(), n * sizeof(float)) == 0;
    };
    auto check_decode = [&](int dtype, int w_cols, size_t byte_off, const char* label) {
      const int blk = flyx_block_bytes(dtype);
      const size_t stride = blk ? size_t(w_cols / 32) * size_t(blk)
                                : (dtype == FLYX_DT_F32     ? size_t(w_cols) * 4
                                   : dtype == FLYX_DT_F8E4M3 ? size_t(w_cols)
                                                             : size_t(w_cols) * 2);
      const float scale = dtype == FLYX_DT_F8E4M3 ? 0.375f : 1.f;
      std::vector<uint8_t> payload(size_t(52) * stride), staged(size_t(2 * R) * stride);
      if (dtype == FLYX_DT_F32) {
        const std::vector<float> f32 = as_f32(randv(size_t(52) * w_cols));
        std::memcpy(payload.data(), f32.data(), payload.size());
      } else {
        for (int i = 0; i < 52; ++i) {
          uint8_t* row = payload.data() + size_t(i) * stride;
          for (size_t j = 0; j < stride; ++j) {
            uint8_t val = uint8_t(17 * i + 31 * int(j));
            if (dtype == FLYX_DT_F8E4M3 && (val & 0x7fu) == 0x7fu) val ^= 1u;
            row[j] = val;
          }
          if (dtype != FLYX_DT_F8E4M3) {
            const size_t step = blk ? size_t(blk) : 2;
            for (size_t j = 0; j < stride; j += step) {
              row[j + 1] = uint8_t(0x38 + (int(j / step) + i) % 8);
              if (dtype == FLYX_DT_GGML_Q5_1 || dtype == FLYX_DT_GGML_Q4_1)
                row[j + 3] = uint8_t(0x30 + (int(j / step) + i) % 16 * 8);
            }
          }
        }
      }
      flyx_tensor_view src{};
      src.dtype = dtype;
      src.data = payload.data();
      std::vector<float> ref(size_t(2 * R) * w_cols);
      for (int i = 0; i < 2 * R; ++i) {
        std::copy_n(payload.data() + size_t(hits[i]) * stride, stride, staged.data() + size_t(i) * stride);
        for (int j = 0; j < w_cols; ++j)
          ref[size_t(i) * w_cols + j] = float(ops::load(&src, size_t(hits[i]) * w_cols + j)) * scale;
      }
      auto* d_pay_raw = dev<uint8_t>(payload.size() + byte_off);
      auto* d_stg_raw = dev<uint8_t>(staged.size() + byte_off);
      CK(cuda_copy(d_pay_raw + byte_off, payload.data(), payload.size(), cudaMemcpyHostToDevice));
      CK(cuda_copy(d_stg_raw + byte_off, staged.data(), staged.size(), cudaMemcpyHostToDevice));
      auto* d_out_res = dev<float>(ref.size());
      auto* d_out_stg = dev<float>(ref.size());
      auto* d_out_pdl = dev<float>(ref.size());
      CK(cudaMemset(d_out_res, 0xff, ref.size() * sizeof(float)));
      CK(cudaMemset(d_out_stg, 0xff, ref.size() * sizeof(float)));
      CK(cudaMemset(d_out_pdl, 0xff, ref.size() * sizeof(float)));
      ple_decode(d_pay_raw + byte_off, stride, dtype, w_cols, keys, 2 * R, d_out_res, 0, scale);
      ple_decode(d_stg_raw + byte_off, stride, dtype, w_cols, nullptr, 2 * R, d_out_stg, 0, scale);
      ple_decode(d_pay_raw + byte_off, stride, dtype, w_cols, keys, 2 * R, d_out_pdl, 0, scale, &L_pdl);
      std::vector<float> got(ref.size());
      CK(cudaDeviceSynchronize());
      CK(cuda_copy(got.data(), d_out_res, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
      const bool ok = std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) == 0 &&
                      same_bits(d_out_res, d_out_stg, ref.size()) && same_bits(d_out_res, d_out_pdl, ref.size());
      if (!ok) {
        std::printf("FAIL PLE decode %s dtype %d width %d off %zu\n", label, dtype, w_cols, byte_off);
        ++g_fail;
      }
      CK(cudaFree(d_pay_raw));
      CK(cudaFree(d_stg_raw));
      CK(cudaFree(d_out_res));
      CK(cudaFree(d_out_stg));
      CK(cudaFree(d_out_pdl));
    };
    // Warp-coalesced 160-wide across all 10 dtypes (including F32) and 2-byte aligned GGML blocks (offset +2).
    for (const int dtype : {FLYX_DT_F32, FLYX_DT_BF16, FLYX_DT_F16, FLYX_DT_F8E4M3, FLYX_DT_GGML_Q8_0,
                            FLYX_DT_GGML_Q5_0, FLYX_DT_GGML_Q4_0, FLYX_DT_GGML_IQ4_NL, FLYX_DT_GGML_Q5_1,
                            FLYX_DT_GGML_Q4_1}) {
      check_decode(dtype, 160, 0, "warp160");
      if (flyx_block_bytes(dtype) > 0) check_decode(dtype, 160, 2, "warp160_off2");
    }
    // Scalar fallback: odd width (37) and genuinely misaligned base pointers on warp-eligible width (64), plus
    // odd-byte-aligned F8E4M3 (warp path, 1-byte alignment).
    for (const int dtype : {FLYX_DT_F32, FLYX_DT_BF16, FLYX_DT_F16, FLYX_DT_F8E4M3})
      check_decode(dtype, 37, 0, "scalar37");
    check_decode(FLYX_DT_F32, 64, 2, "scalar64_f32_off2");
    check_decode(FLYX_DT_F32, 64, 1, "scalar64_f32_off1");
    for (const int dtype : {FLYX_DT_F16, FLYX_DT_BF16, FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_Q5_0, FLYX_DT_GGML_Q4_0,
                            FLYX_DT_GGML_IQ4_NL, FLYX_DT_GGML_Q5_1, FLYX_DT_GGML_Q4_1})
      check_decode(dtype, 64, 1, "scalar64_off1");
    check_decode(FLYX_DT_F8E4M3, 64, 1, "warp64_off1");

    // Full sequential PLE PDL chain (ple_hash -> ple_decode -> ple_gates -> ple_convolve -> ple_compact)
    // bit-identical to non-PDL.
    flyx_ple_block b_dev = b;
    auto* d_m = upload_values(m, N);
    auto* d_mod = upload_values(mod, 2);
    auto* d_of = upload_values(of, 2);
    b_dev.multipliers = d_m;
    b_dev.moduli = d_mod;
    b_dev.offsets = d_of;
    PleWindow w0{dev<float>(FLYX_ROUND_SLOTS * 9 * S), dev<float>(kGdnReplaySlots * R * S), 9 * S, R * S};
    PleWindow w1{dev<float>(FLYX_ROUND_SLOTS * 9 * S), dev<float>(kGdnReplaySlots * R * S), 9 * S, R * S};
    CK(cudaMemset(w0.win, 0, size_t(FLYX_ROUND_SLOTS) * 9 * S * sizeof(float)));
    CK(cudaMemset(w1.win, 0, size_t(FLYX_ROUND_SLOTS) * 9 * S * sizeof(float)));
    CK(cudaMemset(w0.replay, 0, size_t(kGdnReplaySlots) * R * S * sizeof(float)));
    CK(cudaMemset(w1.replay, 0, size_t(kGdnReplaySlots) * R * S * sizeof(float)));
    auto* d_k0 = dev<int>(2 * R);
    auto* d_k1 = dev<int>(2 * R);
    auto* d_tbl = up(embed);
    auto* d_e0 = dev<float>(gather.size());
    auto* d_e1 = dev<float>(gather.size());
    auto* d_pk = up(k);
    auto* d_pq = up(q);
    auto* d_pv = up(v);
    auto* d_y0 = dev<float>(R * W);
    auto* d_y1 = dev<float>(R * W);
    auto* d_cw = up(cw);
    auto* d_u0 = up(u);
    auto* d_u1 = up(u);
    auto* d_o0 = up(wide);
    auto* d_o1 = up(wide);
    auto* d_tr = upload_values(&tree, 1);
    ple_hash(b_dev, w0, tokens, d_k0, R, p, nullptr, 0);
    ple_decode(reinterpret_cast<const uint8_t*>(d_tbl), H * sizeof(float), FLYX_DT_F32, H, d_k0, 2 * R, d_e0, 0);
    ple_gates(d_pk, d_pq, d_pv, H, C, R, d_y0, 0);
    ple_convolve(b_dev, w0, d_cw, d_y0, d_u0, d_o0, tokens, R, p, nullptr, true, kSlotNext, -1, -1, 0);
    ple_compact(w0, S, p, d_tr, 0);
    ple_hash(b_dev, w1, tokens, d_k1, R, p, nullptr, 0, &L_pdl);
    ple_decode(reinterpret_cast<const uint8_t*>(d_tbl), H * sizeof(float), FLYX_DT_F32, H, d_k1, 2 * R, d_e1, 0, 1.f,
               &L_pdl);
    ple_gates(d_pk, d_pq, d_pv, H, C, R, d_y1, 0, &L_pdl);
    ple_convolve(b_dev, w1, d_cw, d_y1, d_u1, d_o1, tokens, R, p, nullptr, true, kSlotNext, -1, -1, 0, &L_pdl);
    ple_compact(w1, S, p, d_tr, 0, &L_pdl);
    int k0_h[2 * R], k1_h[2 * R];
    CK(cudaDeviceSynchronize());
    CK(cuda_copy(k0_h, d_k0, sizeof k0_h, cudaMemcpyDeviceToHost));
    CK(cuda_copy(k1_h, d_k1, sizeof k1_h, cudaMemcpyDeviceToHost));
    const bool pdl_ok = std::memcmp(k0_h, k1_h, sizeof k0_h) == 0 && same_bits(d_e0, d_e1, gather.size()) &&
                        same_bits(d_y0, d_y1, size_t(R) * W) && same_bits(d_o0, d_o1, wide.size()) &&
                        same_bits(w0.win, w1.win, size_t(FLYX_ROUND_SLOTS) * 9 * S) &&
                        same_bits(w0.replay, w1.replay, size_t(3) * S);
    if (!pdl_ok) {
      std::printf("FAIL PLE sequential PDL chain != non-PDL\n");
      ++g_fail;
    }
    for (void* ptr :
         std::initializer_list<void*>{d_m, d_mod, d_of, w0.win, w0.replay, w1.win, w1.replay, d_k0, d_k1, d_tbl, d_e0,
                                      d_e1, d_pk, d_pq, d_pv, d_y0, d_y1, d_cw, d_u0, d_u1, d_o0, d_o1, d_tr})
      CK(cudaFree(ptr));
  }
}

void test_hc() {
  constexpr int R = 3, C = 4, H = 32;
  seed("hyper connection", R, C, H);
  Vec x = randv(R * H), u = randv(R * C * H), a = randv(R * C * H), j = randv(R * C), router = randv(H);
  auto* dx = up(x);
  auto* dw = dev<float>(u.size());
  auto* du = up(u);
  auto* da = up(a);
  auto* dj = up(j);
  Vec wide(u.size()), mixed(x.size(), 0);
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < C; ++c)
      for (int i = 0; i < H; ++i) {
        const size_t k = (r * C + c) * H + i;
        wide[k] = x[r * H + i];
        mixed[r * H + i] += u[k] * ops::sigmoid(a[k]) / C;
      }
  hc_rows(FLYX_HC_EXPAND, dx, dw, nullptr, nullptr, nullptr, R, C, H, 0);
  expect("expand", down(dw, wide.size()), wide, 1e-7);
  hc_rows(FLYX_HC_MIX, dx, dw, du, dj, da, R, C, H, 0);
  expect("mix", down(dx, x.size()), mixed, 1e-6);
  hc_rows(FLYX_HC_SCATTER, dx, dw, nullptr, dj, nullptr, R, C, H, 0);
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < C; ++c)
      for (int i = 0; i < H; ++i) wide[(r * C + c) * H + i] += 2 * ops::sigmoid(j[r * C + c] / C) * mixed[r * H + i];
  expect("scatter", down(dw, wide.size()), wide, 1e-6);
  hc_down_silu(du, u.size(), C, 0);
  for (auto& v : u) v = ops::silu(v / C);
  expect("scaled SiLU", down(du, u.size()), u, 1e-6);
  shared_expert_add(dx, up(x), up(router), da, R, H, 0);
  for (int r = 0; r < R; ++r) {
    double v = 0;
    for (int i = 0; i < H; ++i) v += x[r * H + i] * router[i];
    for (int i = 0; i < H; ++i) mixed[r * H + i] += ops::sigmoid(v) * a[r * H + i];
  }
  expect("shared expert gate", down(dx, mixed.size()), mixed, 1e-6);

  // HC stream-mean tap_copy (FLYX_TAP_HC_MEAN): exact stream mean into tap slot 1 of a 2-slot buffer.
  const int ld_feats = 2 * H, slot = 1;
  auto* d_feats = dev<float>(size_t(R) * ld_feats);
  CK(cudaMemset(d_feats, 0, size_t(R) * ld_feats * sizeof(float)));
  tap_copy(dw, H, d_feats, ld_feats, slot, R, 0, C);
  Vec tap_ref(size_t(R) * ld_feats, 0.0);
  for (int r = 0; r < R; ++r)
    for (int i = 0; i < H; ++i) {
      double s = 0;
      for (int c = 0; c < C; ++c) s += wide[(r * C + c) * H + i];
      tap_ref[size_t(r) * ld_feats + size_t(slot) * H + i] = s / C;
    }
  expect("hc mean tap", down(d_feats, tap_ref.size()), tap_ref, 1e-6);

  // Multi-stream HC mtp_gather with chunked row_offset (ring at r=0, hn[r-1] for r>0).
  const int W = C * H;
  Vec ring(size_t(kHring) * W, 0.0), emb = randv(size_t(R) * H), we = randv(H), wh = randv(W);
  const int base_pos = 3;
  Vec h_prev = randv(W);
  std::copy(h_prev.begin(), h_prev.end(), ring.begin() + size_t((base_pos - 1) % kHring) * W);
  DevParams hp{};
  hp.position = base_pos;
  auto* d_P = upload_values(&hp, 1);
  auto* d_ring = up(ring);
  auto* d_emb = up(emb);
  auto* d_we = up(we);
  auto* d_wh = up(wh);
  std::vector<int> toks(R, 0);
  auto* d_toks = upload_values(toks.data(), toks.size());
  const double eps = 1e-6, offset = 1.0;
  for (int chunk = 1; chunk <= R; chunk += 2) {
    auto* d_cat = dev<float>(size_t(R) * C * 2 * H);
    for (int r0 = 0; r0 < R; r0 += chunk) {
      const int cnt = std::min(chunk, R - r0);
      mtp_gather(d_P, kPosPosition, false, nullptr, d_ring, dw, W, d_toks, nullptr, d_emb, d_we, d_wh, float(offset),
                 float(eps), H, cnt, d_cat + size_t(r0) * C * 2 * H, 0, C, r0);
    }
    Vec cat_ref(size_t(R) * C * 2 * H, 0.0);
    for (int r = 0; r < R; ++r) {
      const double* hw = r == 0 ? h_prev.data() : wide.data() + size_t(r - 1) * W;
      Vec en(H);
      ops::rmsnorm(&emb[size_t(r) * H], we.data(), H, eps, offset, en.data());
      for (int c = 0; c < C; ++c) {
        Vec hn(H);
        ops::rmsnorm(hw + size_t(c) * H, wh.data() + size_t(c) * H, H, eps, offset, hn.data());
        double* dst = &cat_ref[(size_t(r) * C + c) * 2 * H];
        std::copy(en.begin(), en.end(), dst);
        std::copy(hn.begin(), hn.end(), dst + H);
      }
    }
    expect("hc mtp_gather", down(d_cat, cat_ref.size()), cat_ref, 1e-5);
    CK(cudaFree(d_cat));
  }

  // Fused HC decode kernels: hc_down_silu_split, hc_rmsnorm, hc_scatter_rmsnorm, hc_up_mix(_q8), wide_copy,
  // shared_expert_add(base).
  {
    auto read_q8 = [](const Scratch& sc, int rows, int K) {
      CK(cudaDeviceSynchronize());
      Q8Rows r;
      r.q.resize(size_t(rows) * K);
      r.d.resize(size_t(rows) * K / 32);
      CK(cuda_copy(r.q.data(), sc.q8, r.q.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(r.d.data(), sc.q8_scale, r.d.size() * 4, cudaMemcpyDeviceToHost));
      if (rows <= 16) {
        r.sums.resize(size_t(rows) * K / 16);
        CK(cuda_copy(r.sums.data(), sc.q8_sums, r.sums.size() * 4, cudaMemcpyDeviceToHost));
      }
      return r;
    };
    auto same_f32_bits = [](const float* a, const float* b, size_t n) {
      CK(cudaDeviceSynchronize());
      std::vector<float> ha(n), hb(n);
      CK(cuda_copy(ha.data(), a, n * sizeof(float), cudaMemcpyDeviceToHost));
      CK(cuda_copy(hb.data(), b, n * sizeof(float), cudaMemcpyDeviceToHost));
      return std::memcmp(ha.data(), hb.data(), n * sizeof(float)) == 0;
    };
    auto check_flag = [](bool ok, const std::string& label) {
      std::printf("  %-4s %-48s\n", ok ? "ok" : "FAIL", label.c_str());
      g_fail += !ok;
    };
    auto poison_moe_q8 = [](const MoeScratch& s, int byte, size_t n) {
      CK(cudaMemset(s.q8_a, byte, n));
      CK(cudaMemset(s.q8_d, byte, (n / 32) * sizeof(float)));
      CK(cudaMemset(s.q8_s, byte, (n / 16) * sizeof(float)));
    };
    auto all_bytes = [](const std::vector<uint8_t>& v, uint8_t b) {
      return std::all_of(v.begin(), v.end(), [b](uint8_t x) { return x == b; });
    };
    auto host_moe_sums = [](const std::vector<int8_t>& qa, const std::vector<float>& qd, int rows, int K) {
      const int units = K / 32;
      std::vector<float> sums(size_t(rows) * units * 2);
      for (int r = 0; r < rows; ++r)
        for (int g = 0; g < units; ++g) {
          const float dg = qd[size_t(r) * units + g];
          for (int half = 0; half < 2; ++half) {
            int s16 = 0;
            for (int l = 0; l < 16; ++l) s16 += qa[size_t(r) * K + 32 * g + 16 * half + l];
            sums[(size_t(r) * units + g) * 2 + half] = dg * float(s16);
          }
        }
      return sums;
    };

    // ko: the launches' options (null: the defaults, the kernels' own rules).
    auto run_hc_shape = [&](int r_rows, int streams, int hidden, int rank, bool check_f64_up, const std::string& tag,
                            const KernelOptions* ko = nullptr) {
      const int wide = streams * hidden;
      const size_t sc_bytes = scratch_bytes(16, wide, true);
      auto* sc_mem = dev<uint8_t>(sc_bytes);
      const Scratch sc = scratch_in(sc_mem, sc_bytes, 16, wide, true);
      Launch L{0, &sc};
      L.opt = ko;

      if (rank > 0) {
        const int ld_di = rank + streams;
        Vec di = randv(size_t(r_rows) * ld_di);
        auto* d_di = up(di);
        auto* d_down = dev<float>(size_t(r_rows) * rank);
        auto* d_inj = dev<float>(size_t(r_rows) * streams);
        hc_down_silu_split(d_di, ld_di, d_down, d_inj, r_rows, rank, streams, 0);
        Vec down_ref(size_t(r_rows) * rank), inj_ref(size_t(r_rows) * streams);
        for (int r = 0; r < r_rows; ++r) {
          for (int i = 0; i < rank; ++i)
            down_ref[size_t(r) * rank + i] = ops::silu(di[size_t(r) * ld_di + i] / streams);
          for (int c = 0; c < streams; ++c) inj_ref[size_t(r) * streams + c] = di[size_t(r) * ld_di + rank + c];
        }
        expect(tag + " hc_down_silu_split down", down(d_down, down_ref.size()), down_ref, 1e-6);
        for (double& v : inj_ref) v = double(float(v));
        expect(tag + " hc_down_silu_split inject", down(d_inj, inj_ref.size()), inj_ref, 0);
        CK(cudaFree(d_di));
        CK(cudaFree(d_down));
        CK(cudaFree(d_inj));
      }

      Vec rms_w = randv(wide), w_in = randv(size_t(r_rows) * wide), body = randv(size_t(r_rows) * hidden),
          inj = randv(size_t(r_rows) * streams);
      auto* d_rmsw = up(rms_w);
      auto* d_win = up(w_in);
      auto* d_body = up(body);
      auto* d_inj_in = up(inj);
      auto* d_rms = dev<float>(size_t(r_rows) * wide);
      auto* d_rms_u = dev<float>(size_t(r_rows) * wide);
      hc_rmsnorm(d_win, wide, d_rmsw, float(offset), float(eps), d_rms, wide, r_rows, streams, hidden, 0);
      for (int c = 0; c < streams; ++c)
        rmsnorm(d_win + size_t(c) * hidden, wide, d_rmsw + size_t(c) * hidden, float(offset), float(eps),
                d_rms_u + size_t(c) * hidden, wide, r_rows, hidden, 0);
      check_flag(same_f32_bits(d_rms, d_rms_u, size_t(r_rows) * wide), tag + " hc_rmsnorm == per-stream rmsnorm");
      Vec rms_ref(size_t(r_rows) * wide);
      for (int r = 0; r < r_rows; ++r)
        for (int c = 0; c < streams; ++c)
          ops::rmsnorm(&w_in[(size_t(r) * streams + c) * hidden], &rms_w[size_t(c) * hidden], hidden, eps, offset,
                       &rms_ref[(size_t(r) * streams + c) * hidden]);
      expect(tag + " hc_rmsnorm", down(d_rms, rms_ref.size()), rms_ref, 1e-5);

      auto* d_wstate = up(w_in);
      auto* d_wcopy = dev<float>(size_t(r_rows) * wide);
      auto* d_srms = dev<float>(size_t(r_rows) * wide);
      hc_scatter_rmsnorm(d_body, d_inj_in, d_wstate, d_wcopy, d_rmsw, float(offset), float(eps), d_srms, r_rows,
                         streams, hidden, L, true, true);
      const Q8Rows got_srms_q8 = read_q8(sc, r_rows, wide);

      // Gate 2: unfused hc_rows(FLYX_HC_SCATTER) + per-stream rmsnorm, bit-for-bit.
      auto* d_wstate_u = up(w_in);
      auto* d_wcopy_u = dev<float>(size_t(r_rows) * wide);
      auto* d_srms_u = dev<float>(size_t(r_rows) * wide);
      hc_rows(FLYX_HC_SCATTER, d_body, d_wstate_u, nullptr, d_inj_in, nullptr, r_rows, streams, hidden, 0, d_wcopy_u);
      for (int c = 0; c < streams; ++c)
        rmsnorm(d_wstate_u + size_t(c) * hidden, wide, d_rmsw + size_t(c) * hidden, float(offset), float(eps),
                d_srms_u + size_t(c) * hidden, wide, r_rows, hidden, 0);
      check_flag(same_f32_bits(d_wstate, d_wstate_u, size_t(r_rows) * wide) &&
                     same_f32_bits(d_wcopy, d_wcopy_u, size_t(r_rows) * wide) &&
                     same_f32_bits(d_srms, d_srms_u, size_t(r_rows) * wide),
                 tag + " hc_scatter_rmsnorm == unfused, bit for bit");

      Vec scat_ref = w_in, srms_ref(size_t(r_rows) * wide);
      for (int r = 0; r < r_rows; ++r)
        for (int c = 0; c < streams; ++c) {
          const double g = 2.0 * ops::sigmoid(inj[size_t(r) * streams + c] / streams);
          for (int i = 0; i < hidden; ++i) scat_ref[(size_t(r) * streams + c) * hidden + i] += g * body[size_t(r) * hidden + i];
          ops::rmsnorm(&scat_ref[(size_t(r) * streams + c) * hidden], &rms_w[size_t(c) * hidden], hidden, eps, offset,
                       &srms_ref[(size_t(r) * streams + c) * hidden]);
        }
      expect(tag + " hc_scatter_rmsnorm state", down(d_wstate, scat_ref.size()), scat_ref, 1e-6);
      expect(tag + " hc_scatter_rmsnorm wide_copy", down(d_wcopy, scat_ref.size()), scat_ref, 1e-6);
      expect(tag + " hc_scatter_rmsnorm norm", down(d_srms, srms_ref.size()), srms_ref, 1e-5);
      blocks_stage(d_srms, wide, wide, r_rows, L, true);
      check_flag(got_srms_q8 == read_q8(sc, r_rows, wide), tag + " hc_scatter_rmsnorm q8 == blocks_stage");

      // hc_scatter_rmsnorm with x_scat == nullptr (multi-CTA spread path): bit-for-bit vs per-stream rmsnorm + Q8.
      {
        auto* d_nsrms = dev<float>(size_t(r_rows) * wide);
        hc_scatter_rmsnorm(nullptr, nullptr, d_win, nullptr, d_rmsw, float(offset), float(eps), d_nsrms, r_rows,
                           streams, hidden, L, true, true);
        const Q8Rows got_nsrms_q8 = read_q8(sc, r_rows, wide);
        check_flag(same_f32_bits(d_nsrms, d_rms_u, size_t(r_rows) * wide),
                   tag + " hc_scatter_rmsnorm(no-scatter) == per-stream rmsnorm, bit for bit");
        blocks_stage(d_nsrms, wide, wide, r_rows, L, true);
        check_flag(got_nsrms_q8 == read_q8(sc, r_rows, wide),
                   tag + " hc_scatter_rmsnorm(no-scatter) q8 == blocks_stage");
        CK(cudaFree(d_nsrms));
      }

      if (rank > 0) {
        // hc_down_silu_q8: stacked Q8_0, separate Q8_0, separate BF16 inject, and collapse (no inject).
        {
          const int down_n = rank + streams;
          Vec di_w = randv(size_t(down_n) * wide, 0.15);
          round_bf16(di_w);
          auto* d_di_bf16 = up_bf16(di_w);
          auto* d_di_pay = dev<uint8_t>(size_t(down_n) * wide);
          auto* d_di_sc = dev<uint16_t>(size_t(down_n) * (wide / 32));
          quantize_q8_0(d_di_bf16, down_n, wide, d_di_pay, d_di_sc, 0);
          const BlockMat stacked_q8{d_di_pay, d_di_sc, FLYX_DT_GGML_Q8_0, down_n, true};
          const BlockMat down_only_q8{d_di_pay, d_di_sc, FLYX_DT_GGML_Q8_0, rank, true};
          const BlockMat inj_only_q8{d_di_pay + size_t(rank) * wide, d_di_sc + size_t(rank) * (wide / 32),
                                     FLYX_DT_GGML_Q8_0, streams, true};
          const bf16* d_inj_bf16 = d_di_bf16 + size_t(rank) * wide;

          auto* d_act_st = dev<float>(size_t(r_rows) * rank);
          auto* d_inj_st = dev<float>(size_t(r_rows) * streams);
          auto* d_act_sq = dev<float>(size_t(r_rows) * rank);
          auto* d_inj_sq = dev<float>(size_t(r_rows) * streams);
          auto* d_act_bf = dev<float>(size_t(r_rows) * rank);
          auto* d_inj_bf = dev<float>(size_t(r_rows) * streams);
          auto* d_act_col = dev<float>(size_t(r_rows) * rank);
          auto* d_proj_u = dev<float>(size_t(r_rows) * down_n);
          auto* d_act_u = dev<float>(size_t(r_rows) * rank);
          auto* d_inj_u = dev<float>(size_t(r_rows) * streams);
          auto* d_inj_bf_u = dev<float>(size_t(r_rows) * streams);

          // Stage d_srms into sc (same round_q8_at layout as hc_scatter_rmsnorm).
          blocks_stage(d_srms, wide, wide, r_rows, L, true);
          hc_down_silu_q8(stacked_q8, nullptr, nullptr, nullptr, d_act_st, d_inj_st, r_rows, streams, hidden, rank, L);
          hc_down_silu_q8(down_only_q8, &inj_only_q8, nullptr, nullptr, d_act_sq, d_inj_sq, r_rows, streams, hidden,
                          rank, L);
          hc_down_silu_q8(down_only_q8, nullptr, d_inj_bf16, d_srms, d_act_bf, d_inj_bf, r_rows, streams, hidden, rank,
                          L);
          hc_down_silu_q8(down_only_q8, nullptr, nullptr, nullptr, d_act_col, nullptr, r_rows, streams, hidden, rank,
                          L);

          // All 4 modes compute identical act bits; stacked and separate Q8_0 compute identical inject bits.
          check_flag(same_f32_bits(d_act_st, d_act_sq, size_t(r_rows) * rank) &&
                         same_f32_bits(d_act_st, d_act_bf, size_t(r_rows) * rank) &&
                         same_f32_bits(d_act_st, d_act_col, size_t(r_rows) * rank) &&
                         same_f32_bits(d_inj_st, d_inj_sq, size_t(r_rows) * streams),
                     tag + " hc_down_silu_q8 modes bit-identical");

          // Gate 2: unfused blocks_stage + gemm_blocks_staged + hc_down_silu_split, and BF16 gemm for inject.
          gemm_blocks_staged(stacked_q8, wide, d_proj_u, down_n, r_rows, false, L);
          hc_down_silu_split(d_proj_u, down_n, d_act_u, d_inj_u, r_rows, rank, streams, 0);
          gemm(d_srms, wide, d_inj_bf16, streams, wide, d_inj_bf_u, streams, r_rows, false, L);
          expect(tag + " hc_down_silu_q8 act vs unfused", down(d_act_st, size_t(r_rows) * rank),
                 down(d_act_u, size_t(r_rows) * rank), 1e-5);
          expect(tag + " hc_down_silu_q8 inj_q8 vs unfused", down(d_inj_st, size_t(r_rows) * streams),
                 down(d_inj_u, size_t(r_rows) * streams), 1e-5);
          expect(tag + " hc_down_silu_q8 inj_bf16 vs unfused", down(d_inj_bf, size_t(r_rows) * streams),
                 down(d_inj_bf_u, size_t(r_rows) * streams), 1e-5);

          // Gate 1: float64 reference (Q8_0 input-rounded dot + silu(v / streams), BF16 inject dot).
          if (check_f64_up) {
            std::vector<int8_t> h_pay(size_t(down_n) * wide);
            std::vector<uint16_t> h_sc(size_t(down_n) * (wide / 32));
            CK(cuda_copy(h_pay.data(), d_di_pay, h_pay.size(), cudaMemcpyDeviceToHost));
            CK(cuda_copy(h_sc.data(), d_di_sc, h_sc.size() * 2, cudaMemcpyDeviceToHost));
            const Vec srms_got = down(d_srms, size_t(r_rows) * wide);
            Vec x_q8(size_t(r_rows) * wide, 0.0);
            for (int r = 0; r < r_rows; ++r) {
              std::vector<int8_t> xq(wide);
              std::vector<float> xd(wide / 32);
              ops::round_q8(&srms_got[size_t(r) * wide], wide, xq.data(), xd.data());
              for (int k = 0; k < wide; ++k) x_q8[size_t(r) * wide + k] = double(xq[k]) * double(xd[k / 32]);
            }
            Vec act_ref(size_t(r_rows) * rank, 0.0), inj_q8_ref(size_t(r_rows) * streams, 0.0),
                inj_bf_ref(size_t(r_rows) * streams, 0.0);
            for (int r = 0; r < r_rows; ++r) {
              for (int n = 0; n < rank; ++n) {
                double dot = 0.0;
                for (int k = 0; k < wide; ++k)
                  dot += double(h_pay[size_t(n) * wide + k]) * ops::ggml::half(h_sc[size_t(n) * (wide / 32) + k / 32]) *
                         x_q8[size_t(r) * wide + k];
                act_ref[size_t(r) * rank + n] = ops::silu(dot / streams);
              }
              for (int c = 0; c < streams; ++c) {
                double dq = 0.0, db = 0.0;
                for (int k = 0; k < wide; ++k) {
                  dq += double(h_pay[size_t(rank + c) * wide + k]) *
                        ops::ggml::half(h_sc[size_t(rank + c) * (wide / 32) + k / 32]) * x_q8[size_t(r) * wide + k];
                  db += di_w[size_t(rank + c) * wide + k] * srms_got[size_t(r) * wide + k];
                }
                inj_q8_ref[size_t(r) * streams + c] = dq;
                inj_bf_ref[size_t(r) * streams + c] = db;
              }
            }
            expect(tag + " hc_down_silu_q8 act vs float64", down(d_act_st, act_ref.size()), act_ref, 1e-5);
            expect(tag + " hc_down_silu_q8 inj_q8 vs float64", down(d_inj_st, inj_q8_ref.size()), inj_q8_ref, 1e-5);
            expect(tag + " hc_down_silu_q8 inj_bf16 vs float64", down(d_inj_bf, inj_bf_ref.size()), inj_bf_ref, 1e-5);
          }

          // Gate 4: R=1 row 0 == R=r_rows row 0, bit-for-bit (for both Q8_0 and BF16 inject).
          if (r_rows > 1) {
            auto* d_act_r1 = dev<float>(size_t(rank));
            auto* d_inj_r1 = dev<float>(size_t(streams));
            auto* d_act_sq_r1 = dev<float>(size_t(rank));
            auto* d_inj_sq_r1 = dev<float>(size_t(streams));
            auto* d_act_bf_r1 = dev<float>(size_t(rank));
            auto* d_inj_bf_r1 = dev<float>(size_t(streams));
            auto* d_act_col_r1 = dev<float>(size_t(rank));
            bool all_rows_exact = true;
            for (int r = 0; r < r_rows; ++r) {
              const float* row_srms = d_srms + size_t(r) * wide;
              blocks_stage(row_srms, wide, wide, 1, L, true);
              hc_down_silu_q8(stacked_q8, nullptr, nullptr, nullptr, d_act_r1, d_inj_r1, 1, streams, hidden, rank, L);
              hc_down_silu_q8(down_only_q8, &inj_only_q8, nullptr, nullptr, d_act_sq_r1, d_inj_sq_r1, 1, streams,
                              hidden, rank, L);
              hc_down_silu_q8(down_only_q8, nullptr, d_inj_bf16, row_srms, d_act_bf_r1, d_inj_bf_r1, 1, streams,
                              hidden, rank, L);
              hc_down_silu_q8(down_only_q8, nullptr, nullptr, nullptr, d_act_col_r1, nullptr, 1, streams, hidden, rank,
                              L);
              all_rows_exact =
                  all_rows_exact &&
                  same_f32_bits(d_act_r1, d_act_st + size_t(r) * rank, size_t(rank)) &&
                  same_f32_bits(d_inj_r1, d_inj_st + size_t(r) * streams, size_t(streams)) &&
                  same_f32_bits(d_act_sq_r1, d_act_sq + size_t(r) * rank, size_t(rank)) &&
                  same_f32_bits(d_inj_sq_r1, d_inj_sq + size_t(r) * streams, size_t(streams)) &&
                  same_f32_bits(d_act_bf_r1, d_act_bf + size_t(r) * rank, size_t(rank)) &&
                  same_f32_bits(d_inj_bf_r1, d_inj_bf + size_t(r) * streams, size_t(streams)) &&
                  same_f32_bits(d_act_col_r1, d_act_col + size_t(r) * rank, size_t(rank));
            }
            check_flag(all_rows_exact,
                       tag + " hc_down_silu_q8 Gate 4 every row == R=1 bit-exact (R=" + std::to_string(r_rows) + ")");
            CK(cudaFree(d_act_r1));
            CK(cudaFree(d_inj_r1));
            CK(cudaFree(d_act_sq_r1));
            CK(cudaFree(d_inj_sq_r1));
            CK(cudaFree(d_act_bf_r1));
            CK(cudaFree(d_inj_bf_r1));
            CK(cudaFree(d_act_col_r1));
          }

          CK(cudaFree(d_di_bf16));
          CK(cudaFree(d_di_pay));
          CK(cudaFree(d_di_sc));
          CK(cudaFree(d_act_st));
          CK(cudaFree(d_inj_st));
          CK(cudaFree(d_act_sq));
          CK(cudaFree(d_inj_sq));
          CK(cudaFree(d_act_bf));
          CK(cudaFree(d_inj_bf));
          CK(cudaFree(d_act_col));
          CK(cudaFree(d_proj_u));
          CK(cudaFree(d_act_u));
          CK(cudaFree(d_inj_u));
          CK(cudaFree(d_inj_bf_u));
        }

        Vec s_act = randv(size_t(r_rows) * rank), up_w = randv(size_t(wide) * rank, 0.25);
        round_bf16(up_w);
        auto* d_sact = up(s_act);
        auto* d_upw = up_bf16(up_w);
        auto* d_mix = dev<float>(size_t(r_rows) * hidden);
        auto* d_alpha_u = dev<float>(size_t(r_rows) * wide);
        auto* d_mix_u = dev<float>(size_t(r_rows) * hidden);
        const size_t stage_elems = size_t(r_rows) * hidden;
        MoeScratch msc{};
        msc.stage_elems = stage_elems;
        msc.q8_a = dev<int8_t>(stage_elems);
        msc.q8_d = dev<float>(stage_elems / 32);
        msc.q8_s = dev<float>(stage_elems / 16);

        auto verify_moe_staging = [&](const float* d_src, const std::vector<int8_t>& got_a,
                                      const std::vector<float>& got_d, const std::vector<uint8_t>& got_s_bytes,
                                      bool mins, const std::string& kname) {
          poison_moe_q8(msc, 0xa5, stage_elems);
          const bool use_gpu_mins = mins && (hidden % 128 == 0);
          moe_stage_q8(d_src, hidden, hidden, r_rows, msc, use_gpu_mins, 0);
          std::vector<int8_t> ref_a(stage_elems);
          std::vector<float> ref_d(stage_elems / 32), ref_s(stage_elems / 16);
          CK(cudaDeviceSynchronize());
          CK(cuda_copy(ref_a.data(), msc.q8_a, ref_a.size(), cudaMemcpyDeviceToHost));
          CK(cuda_copy(ref_d.data(), msc.q8_d, ref_d.size() * 4, cudaMemcpyDeviceToHost));
          bool ok = got_a == ref_a && std::memcmp(got_d.data(), ref_d.data(), ref_d.size() * 4) == 0;
          if (!mins) {
            ok = ok && all_bytes(got_s_bytes, 0x5a);
          } else if (use_gpu_mins) {
            CK(cuda_copy(ref_s.data(), msc.q8_s, ref_s.size() * 4, cudaMemcpyDeviceToHost));
            ok = ok && std::memcmp(got_s_bytes.data(), ref_s.data(), ref_s.size() * 4) == 0;
          } else {
            const std::vector<float> host_s = host_moe_sums(ref_a, ref_d, r_rows, hidden);
            ok = ok && std::memcmp(got_s_bytes.data(), host_s.data(), host_s.size() * 4) == 0;
          }
          check_flag(ok, tag + " " + kname + (mins ? " moe_q8 mins=1" : " moe_q8 mins=0 (q8_s untouched)"));
        };

        // BF16 hc_up_mix: mins = false and mins = true, Gate 1 + Gate 2 unfused gemm + hc_rows(FLYX_HC_MIX).
        for (bool mins : {false, true}) {
          poison_moe_q8(msc, 0x5a, stage_elems);
          hc_up_mix(d_sact, d_upw, d_srms, d_mix, r_rows, streams, hidden, rank, L, true, true, &msc, mins);
          const Q8Rows got_mix_q8 = read_q8(sc, r_rows, hidden);
          std::vector<int8_t> got_ma(stage_elems);
          std::vector<float> got_md(stage_elems / 32);
          std::vector<uint8_t> got_ms_bytes((stage_elems / 16) * 4);
          CK(cudaDeviceSynchronize());
          CK(cuda_copy(got_ma.data(), msc.q8_a, got_ma.size(), cudaMemcpyDeviceToHost));
          CK(cuda_copy(got_md.data(), msc.q8_d, got_md.size() * 4, cudaMemcpyDeviceToHost));
          CK(cuda_copy(got_ms_bytes.data(), msc.q8_s, got_ms_bytes.size(), cudaMemcpyDeviceToHost));
          if (!mins) {
            const Vec got_mix = down(d_mix, size_t(r_rows) * hidden);
            if (check_f64_up) {
              Vec mix_ref(size_t(r_rows) * hidden, 0.0);
              for (int r = 0; r < r_rows; ++r)
                for (int c = 0; c < streams; ++c)
                  for (int i = 0; i < hidden; ++i) {
                    double dot = 0.0;
                    const int row = c * hidden + i;
                    for (int k = 0; k < rank; ++k) dot += up_w[size_t(row) * rank + k] * s_act[size_t(r) * rank + k];
                    mix_ref[size_t(r) * hidden + i] += srms_ref[size_t(r) * wide + row] * ops::sigmoid(dot) / streams;
                  }
              expect(tag + " hc_up_mix bf16 vs float64", got_mix, mix_ref, 1e-5);
            }
            gemm(d_sact, rank, d_upw, wide, rank, d_alpha_u, wide, r_rows, false, L);
            hc_rows(FLYX_HC_MIX, d_mix_u, nullptr, d_srms, nullptr, d_alpha_u, r_rows, streams, hidden, 0);
            expect(tag + " hc_up_mix bf16 vs unfused", got_mix, down(d_mix_u, size_t(r_rows) * hidden), 1e-5);
            blocks_stage(d_mix, hidden, hidden, r_rows, L, true);
            check_flag(got_mix_q8 == read_q8(sc, r_rows, hidden), tag + " hc_up_mix q8 == blocks_stage");
          }
          verify_moe_staging(d_mix, got_ma, got_md, got_ms_bytes, mins, "hc_up_mix");
        }

        // Q8_0 hc_up_mix_q8: mins = false and mins = true, Gate 1 + Gate 2 unfused blocks_stage + gemm_blocks_staged + hc_rows.
        auto* d_up_pay = dev<uint8_t>(size_t(wide) * rank);
        auto* d_up_sc = dev<uint16_t>(size_t(wide) * (rank / 32));
        quantize_q8_0(d_upw, wide, rank, d_up_pay, d_up_sc, 0);
        const BlockMat up_q8{d_up_pay, d_up_sc, FLYX_DT_GGML_Q8_0, wide, true};
        auto* d_mix_q8 = dev<float>(size_t(r_rows) * hidden);
        for (bool mins : {false, true}) {
          poison_moe_q8(msc, 0x5a, stage_elems);
          hc_up_mix_q8(d_sact, up_q8, d_srms, d_mix_q8, r_rows, streams, hidden, rank, L, true, true, &msc, mins);
          const Q8Rows got_q8_staged = read_q8(sc, r_rows, hidden);
          std::vector<int8_t> got_ma(stage_elems);
          std::vector<float> got_md(stage_elems / 32);
          std::vector<uint8_t> got_ms_bytes((stage_elems / 16) * 4);
          CK(cudaDeviceSynchronize());
          CK(cuda_copy(got_ma.data(), msc.q8_a, got_ma.size(), cudaMemcpyDeviceToHost));
          CK(cuda_copy(got_md.data(), msc.q8_d, got_md.size() * 4, cudaMemcpyDeviceToHost));
          CK(cuda_copy(got_ms_bytes.data(), msc.q8_s, got_ms_bytes.size(), cudaMemcpyDeviceToHost));
          if (!mins) {
            const Vec got_q8_out = down(d_mix_q8, size_t(r_rows) * hidden);
            if (check_f64_up) {
              std::vector<int8_t> h_pay(size_t(wide) * rank);
              std::vector<uint16_t> h_sc(size_t(wide) * (rank / 32));
              CK(cuda_copy(h_pay.data(), d_up_pay, h_pay.size(), cudaMemcpyDeviceToHost));
              CK(cuda_copy(h_sc.data(), d_up_sc, h_sc.size() * 2, cudaMemcpyDeviceToHost));
              Vec act_q8(size_t(r_rows) * rank, 0.0);
              for (int r = 0; r < r_rows; ++r) {
                std::vector<int8_t> aq(rank);
                std::vector<float> ad(rank / 32);
                ops::round_q8(&s_act[size_t(r) * rank], rank, aq.data(), ad.data());
                for (int k = 0; k < rank; ++k) act_q8[size_t(r) * rank + k] = double(aq[k]) * double(ad[k / 32]);
              }
              Vec mix_q8_ref(size_t(r_rows) * hidden, 0.0);
              for (int r = 0; r < r_rows; ++r)
                for (int c = 0; c < streams; ++c)
                  for (int i = 0; i < hidden; ++i) {
                    double dot = 0.0;
                    const int row = c * hidden + i;
                    for (int k = 0; k < rank; ++k) {
                      const double w = double(h_pay[size_t(row) * rank + k]) *
                                       ops::ggml::half(h_sc[size_t(row) * (rank / 32) + k / 32]);
                      dot += w * act_q8[size_t(r) * rank + k];
                    }
                    mix_q8_ref[size_t(r) * hidden + i] += srms_ref[size_t(r) * wide + row] * ops::sigmoid(dot) / streams;
                  }
              expect(tag + " hc_up_mix_q8 vs float64", got_q8_out, mix_q8_ref, 1e-5);
            }
            blocks_stage(d_sact, rank, rank, r_rows, L, true);
            gemm_blocks_staged(up_q8, rank, d_alpha_u, wide, r_rows, false, L);
            hc_rows(FLYX_HC_MIX, d_mix_u, nullptr, d_srms, nullptr, d_alpha_u, r_rows, streams, hidden, 0);
            expect(tag + " hc_up_mix_q8 vs unfused", got_q8_out, down(d_mix_u, size_t(r_rows) * hidden), 1e-5);
            blocks_stage(d_mix_q8, hidden, hidden, r_rows, L, true);
            check_flag(got_q8_staged == read_q8(sc, r_rows, hidden), tag + " hc_up_mix_q8 q8 == blocks_stage");
          }
          verify_moe_staging(d_mix_q8, got_ma, got_md, got_ms_bytes, mins, "hc_up_mix_q8");
        }
        if (r_rows > 1) {
          auto* d_mix_r1 = dev<float>(size_t(hidden));
          auto* d_mix_noq8 = dev<float>(size_t(r_rows) * hidden);
          hc_up_mix_q8(d_sact, up_q8, d_srms, d_mix_noq8, r_rows, streams, hidden, rank, L, false, false, nullptr,
                       false);
          bool all_rows_exact = same_f32_bits(d_mix_noq8, d_mix_q8, size_t(r_rows) * hidden);
          for (int r = 0; r < r_rows; ++r) {
            hc_up_mix_q8(d_sact + size_t(r) * rank, up_q8, d_srms + size_t(r) * wide, d_mix_r1, 1, streams, hidden,
                         rank, L, false, false, nullptr, false);
            all_rows_exact = all_rows_exact && same_f32_bits(d_mix_r1, d_mix_q8 + size_t(r) * hidden, size_t(hidden));
          }
          check_flag(all_rows_exact,
                     tag + " hc_up_mix_q8 Gate 4 every row == R=1 bit-exact (R=" + std::to_string(r_rows) + ")");
          // Verify PDL-enabled path matches non-PDL bit-for-bit on x and staged linear/MoE Q8.
          KernelOptions ko_pdl = opts(L);
          ko_pdl.pdl = true;
          Launch L_pdl = L;
          L_pdl.opt = &ko_pdl;
          auto* d_mix_pdl = dev<float>(size_t(r_rows) * hidden);
          hc_up_mix_q8(d_sact, up_q8, d_srms, d_mix_pdl, r_rows, streams, hidden, rank, L_pdl, true, true, &msc, true);
          const Q8Rows got_pdl_q8 = read_q8(sc, r_rows, hidden);
          blocks_stage(d_mix_q8, hidden, hidden, r_rows, L, true);
          check_flag(same_f32_bits(d_mix_pdl, d_mix_q8, size_t(r_rows) * hidden) &&
                         got_pdl_q8 == read_q8(sc, r_rows, hidden),
                     tag + " hc_up_mix_q8 PDL == non-PDL bit-exact");
          CK(cudaFree(d_mix_pdl));
          CK(cudaFree(d_mix_noq8));
          CK(cudaFree(d_mix_r1));
        }

        CK(cudaFree(d_sact));
        CK(cudaFree(d_upw));
        CK(cudaFree(d_mix));
        CK(cudaFree(d_alpha_u));
        CK(cudaFree(d_mix_u));
        CK(cudaFree(msc.q8_a));
        CK(cudaFree(msc.q8_d));
        CK(cudaFree(msc.q8_s));
        CK(cudaFree(d_up_pay));
        CK(cudaFree(d_up_sc));
        CK(cudaFree(d_mix_q8));
      }

      CK(cudaFree(d_rmsw));
      CK(cudaFree(d_win));
      CK(cudaFree(d_body));
      CK(cudaFree(d_inj_in));
      CK(cudaFree(d_rms));
      CK(cudaFree(d_rms_u));
      CK(cudaFree(d_wstate));
      CK(cudaFree(d_wcopy));
      CK(cudaFree(d_srms));
      CK(cudaFree(d_wstate_u));
      CK(cudaFree(d_wcopy_u));
      CK(cudaFree(d_srms_u));
      CK(cudaFree(sc_mem));
    };

    // The GPU tables' launches of a round's HC projections (KernelOptions::hc_down_slices, hc_up_rows4): the down
    // projection's K in 8 slices over clusters of 8 blocks from one row, the up projection 4 rows a block of 32
    // columns from 5 rows to 16.
    KernelOptions ko_tables{};
    ko_tables.hc_down_slices = 1;
    ko_tables.hc_up_rows4 = FLYX_MAX_ROWS;

    // Tiny (H=32, C=4, rank=32, R=3) + multi-CTA-Y (R=5 & R=16, exercising blockIdx.y > 0) + real Flash-Next
    // (H=2560, C=4, rank=320, R=1 & R=4) + real qwen4exp (H=2048, C=4, rank=512, R=1 & R=4) + real Qwen4-35B-A3B
    // (H=2048, C=4, rank=256: every row count the Q8_0 kernels pick a tile for, R=1, 2, 4, 8, 12 and 15 (two y blocks,
    // the second partial) and 16, each against float64, the unfused path and, row by row, R=1; and so with the
    // tables' launches) + multi-pass streams (C=8) + H > 2560 (H=5632: k_hc_scatter_rmsnorm's Cache=kNormCache).
    run_hc_shape(R, C, H, 32, true, "hc tiny(R=3,H=32)");
    run_hc_shape(5, 4, 256, 64, true, "hc multi-y(R=5,H=256)");
    run_hc_shape(16, 4, 256, 64, true, "hc multi-y(R=16,H=256)");
    run_hc_shape(1, 4, 2560, 320, true, "hc flash-next(R=1,H=2560)");
    run_hc_shape(4, 4, 2560, 320, true, "hc flash-next(R=4,H=2560)");
    run_hc_shape(1, 4, 2048, 512, true, "hc qwen4(R=1,H=2048)");
    run_hc_shape(4, 4, 2048, 512, true, "hc qwen4(R=4,H=2048)");
    run_hc_shape(2, 8, 64, 96, true, "hc streams8(R=2,C=8,H=64)");
    run_hc_shape(11, 8, 64, 96, true, "hc streams8(R=11,C=8,H=64)");
    for (int r_rows : {1, 2, 4, 8, 12, 15, 16})
      run_hc_shape(r_rows, 4, 2048, 256, true, "hc qwen4(R=" + std::to_string(r_rows) + ",H=2048,rk=256)");
    for (int r_rows : {1, 2, 4, 6, 8, 12, 16})
      run_hc_shape(r_rows, 4, 2048, 256, true, "hc qwen4 tables(R=" + std::to_string(r_rows) + ",H=2048,rk=256)",
                   &ko_tables);
    run_hc_shape(2, 2, 5632, 0, false, "hc wide(R=2,H=5632)");

    // The tables' launches byte for byte the kernels' own rules, with programmatic dependent launch and without: every
    // round's rows at Qwen4-35B-A3B's shape (C=4, H=2048, rank 256); five groups a lane (C=8, H=2560, rank 320: one
    // inject cluster of 8 columns); fewer groups than a cluster's lanes take and a last cluster of 4 columns (C=4,
    // H=1008, rank 100: the down projection alone).  The down projection with its inject stacked, apart (Q8_0, and
    // BF16: the kernels' own launch whatever the options) and none; the up projection with the next input staged in
    // 8 bits and the MoE's (its sums too), and with nothing staged.  Every output poisoned before each call.
    {
      KernelOptions ko_tables_pdl = ko_tables;
      ko_tables_pdl.pdl = true;
      const KernelOptions ko_rules{};
      struct HcShape {
        int streams, hidden, rank;
        std::vector<int> rows;
      };
      std::vector<int> every_round;
      for (int r = 1; r <= FLYX_MAX_ROWS; ++r) every_round.push_back(r);
      const HcShape shapes[] = {{4, 2048, 256, every_round}, {8, 2560, 320, {1, 5, 16}}, {4, 1008, 100, {1, 3, 9}}};
      for (const HcShape& sh : shapes) {
        const int most = FLYX_MAX_ROWS, wide = sh.streams * sh.hidden, down_n = sh.rank + sh.streams;
        const bool up_q8 = sh.rank % 32 == 0 && sh.hidden % 32 == 0;
        const std::string tag = "hc tables(C=" + std::to_string(sh.streams) + ",H=" + std::to_string(sh.hidden) +
                                ",rk=" + std::to_string(sh.rank) + ")";
        seed("hc tables", sh.streams, sh.hidden, sh.rank);
        const size_t sc_bytes = scratch_bytes(most, wide, true);
        auto* sc_mem = dev<uint8_t>(sc_bytes);
        const Scratch sc = scratch_in(sc_mem, sc_bytes, most, wide, true);
        Vec di_w = randv(size_t(down_n) * wide, 0.15), up_w = randv(size_t(wide) * sh.rank, 0.25);
        round_bf16(di_w);
        round_bf16(up_w);
        auto* d_di_bf16 = up_bf16(di_w);
        auto* d_di_pay = dev<uint8_t>(size_t(down_n) * wide);
        auto* d_di_sc = dev<uint16_t>(size_t(down_n) * (wide / 32));
        quantize_q8_0(d_di_bf16, down_n, wide, d_di_pay, d_di_sc, 0);
        const BlockMat stacked_q8{d_di_pay, d_di_sc, FLYX_DT_GGML_Q8_0, down_n, true};
        const BlockMat down_only_q8{d_di_pay, d_di_sc, FLYX_DT_GGML_Q8_0, sh.rank, true};
        const BlockMat inj_only_q8{d_di_pay + size_t(sh.rank) * wide, d_di_sc + size_t(sh.rank) * (wide / 32),
                                   FLYX_DT_GGML_Q8_0, sh.streams, true};
        const bf16* d_inj_bf16 = d_di_bf16 + size_t(sh.rank) * wide;
        auto* d_upw = up_bf16(up_w);
        auto* d_up_pay = dev<uint8_t>(size_t(wide) * sh.rank);
        auto* d_up_sc = dev<uint16_t>(size_t(wide) * (sh.rank / 32 + 1));
        if (up_q8) quantize_q8_0(d_upw, wide, sh.rank, d_up_pay, d_up_sc, 0);
        const BlockMat up_q8m{d_up_pay, d_up_sc, FLYX_DT_GGML_Q8_0, wide, true};
        auto* d_norm = up(randv(size_t(most) * wide));
        auto* d_act_in = up(randv(size_t(most) * sh.rank));
        auto* d_act = dev<float>(size_t(most) * sh.rank);
        auto* d_inj = dev<float>(size_t(most) * sh.streams);
        auto* d_x = dev<float>(size_t(most) * sh.hidden);
        MoeScratch msc{};
        msc.stage_elems = size_t(most) * sh.hidden;
        msc.q8_a = dev<int8_t>(msc.stage_elems);
        msc.q8_d = dev<float>(msc.stage_elems / 32);
        msc.q8_s = dev<float>(msc.stage_elems / 16);
        // Every byte the calls of R rows write.
        auto outputs = [&](const KernelOptions& ko, int R) {
          Launch L{0, &sc};
          L.opt = &ko;
          std::vector<uint8_t> out;
          auto take = [&](const void* p, size_t bytes) {
            CK(cudaDeviceSynchronize());
            const size_t at = out.size();
            out.resize(at + bytes);
            CK(cuda_copy(out.data() + at, p, bytes, cudaMemcpyDeviceToHost));
          };
          auto poison = [&] {
            CK(cudaMemset(d_act, 0xff, size_t(most) * sh.rank * sizeof(float)));
            CK(cudaMemset(d_inj, 0xff, size_t(most) * sh.streams * sizeof(float)));
            CK(cudaMemset(d_x, 0xff, size_t(most) * sh.hidden * sizeof(float)));
          };
          const size_t act_bytes = size_t(R) * sh.rank * sizeof(float), inj_bytes = size_t(R) * sh.streams * 4;
          blocks_stage(d_norm, wide, wide, R, L, true);
          poison();
          hc_down_silu_q8(stacked_q8, nullptr, nullptr, nullptr, d_act, d_inj, R, sh.streams, sh.hidden, sh.rank, L);
          take(d_act, act_bytes);
          take(d_inj, inj_bytes);
          poison();
          hc_down_silu_q8(down_only_q8, &inj_only_q8, nullptr, nullptr, d_act, d_inj, R, sh.streams, sh.hidden,
                          sh.rank, L);
          take(d_act, act_bytes);
          take(d_inj, inj_bytes);
          poison();
          hc_down_silu_q8(down_only_q8, nullptr, d_inj_bf16, d_norm, d_act, d_inj, R, sh.streams, sh.hidden, sh.rank,
                          L);
          take(d_act, act_bytes);
          take(d_inj, inj_bytes);
          poison();
          hc_down_silu_q8(down_only_q8, nullptr, nullptr, nullptr, d_act, nullptr, R, sh.streams, sh.hidden, sh.rank,
                          L);
          take(d_act, act_bytes);
          if (up_q8) {
            const size_t x_bytes = size_t(R) * sh.hidden * sizeof(float), n = size_t(R) * sh.hidden;
            poison();
            poison_q8(sc, n);
            poison_moe_q8(msc, 0x5a, msc.stage_elems);
            hc_up_mix_q8(d_act_in, up_q8m, d_norm, d_x, R, sh.streams, sh.hidden, sh.rank, L, true, true, &msc, true);
            take(d_x, x_bytes);
            take(sc.q8, n);
            take(sc.q8_scale, n / 32 * sizeof(float));
            take(sc.q8_sums, n / 16 * sizeof(float));
            take(msc.q8_a, n);
            take(msc.q8_d, n / 32 * sizeof(float));
            take(msc.q8_s, n / 16 * sizeof(float));
            poison();
            hc_up_mix_q8(d_act_in, up_q8m, d_norm, d_x, R, sh.streams, sh.hidden, sh.rank, L, false, false, nullptr,
                         false);
            take(d_x, x_bytes);
          }
          return out;
        };
        bool same = true, same_pdl = true;
        for (const int R : sh.rows) {
          const std::vector<uint8_t> want = outputs(ko_rules, R);
          same = same && outputs(ko_tables, R) == want;
          same_pdl = same_pdl && outputs(ko_tables_pdl, R) == want;
        }
        check_flag(same, tag + " the tables' launches == the kernels' rules, byte for byte");
        check_flag(same_pdl, tag + " the tables' launches with PDL == the kernels' rules, byte for byte");
        for (void* p : std::initializer_list<void*>{sc_mem, d_di_bf16, d_di_pay, d_di_sc, d_upw, d_up_pay, d_up_sc,
                                                    d_norm, d_act_in, d_act, d_inj, d_x, msc.q8_a, msc.q8_d, msc.q8_s})
          CK(cudaFree(p));
      }
    }

    // Decode skip_norm in hc_up_mix_q8 (0-ULP bit-identical to writing/reading float32 hc_norm) and hc_rmsnorm PDL:
    // covers SINGLE_C (C=4) and multi-stream (C=8), R=1..16 (including multi-CTA-Y and ko_tables hc_up_rows4),
    // scattered (k_hc_scatter_rmsnorm) and no-scatter spread (k_hc_rmsnorm_spread), offset=0 and offset=1, linear Q8
    // + MoE Q8 (mins=0/1), non-staged, non-multiple-of-32 tails (H=48, 50), Gate 4 (R=1 == R), and back-to-back PDL.
    {
      KernelOptions ko_pdl{};
      ko_pdl.pdl = true;
      KernelOptions ko_tbl_pdl = ko_tables;
      ko_tbl_pdl.pdl = true;
      for (const int rh : {256, 2048, 5632}) {
        const int rc = 4, rr = 8, rw = rc * rh;
        seed("hc_rmsnorm_pdl", rr, rh);
        auto* d_w = up(randv(size_t(rr) * rw));
        auto* d_rw = up(randv(rw, 0.5));
        auto* d_y0 = dev<float>(size_t(rr) * rw);
        auto* d_y1 = dev<float>(size_t(rr) * rw);
        Launch Lp{0, nullptr};
        Lp.opt = &ko_pdl;
        hc_rmsnorm(d_w, rw, d_rw, 1.f, 1e-6f, d_y0, rw, rr, rc, rh, 0);
        hc_rmsnorm(d_w, rw, d_rw, 1.f, 1e-6f, d_y1, rw, rr, rc, rh, 0, &Lp);
        check_flag(same_f32_bits(d_y0, d_y1, size_t(rr) * rw),
                   "hc_rmsnorm(H=" + std::to_string(rh) + ") PDL == non-PDL bit-exact");
        CK(cudaFree(d_w));
        CK(cudaFree(d_rw));
        CK(cudaFree(d_y0));
        CK(cudaFree(d_y1));
      }
      struct SkipCase {
        int streams, hidden, rank;
        float off;
        std::vector<int> rows;
        bool try_tables;
      };
      const SkipCase cases[] = {
          {4, 32, 32, 1.f, {3}, false},
          {4, 256, 64, 0.f, {4, 5, 16}, true},
          {4, 2048, 256, 1.f, {1, 2, 4, 8, 12, 15, 16}, true},
          {4, 2560, 320, 1.f, {1, 4}, false},
          {8, 64, 96, 1.f, {2, 11}, true},
          {4, 48, 64, 0.f, {1, 4, 12}, false},
          {4, 50, 64, 1.f, {1, 4, 12}, false},
      };
      for (const SkipCase& scase : cases) {
        const int cs = scase.streams, ch = scase.hidden, crk = scase.rank, cw = cs * ch;
        const bool can_q8 = (ch % 32 == 0);
        const int rmax = *std::max_element(scase.rows.begin(), scase.rows.end());
        seed("hc_decode_skip_norm", cs, ch, crk, int(scase.off));
        const size_t sc_b = can_q8 ? scratch_bytes(16, cw, true) : 64;
        auto* sc_mem = dev<uint8_t>(sc_b);
        Scratch sc_buf{};
        if (can_q8) sc_buf = scratch_in(sc_mem, sc_b, 16, cw, true);
        Vec rms_w = randv(cw, 0.5), w_in = randv(size_t(rmax) * cw), body = randv(size_t(rmax) * ch),
            inj = randv(size_t(rmax) * cs), act = randv(size_t(rmax) * crk), up_w = randv(size_t(cw) * crk, 0.25);
        round_bf16(up_w);
        auto* d_rmsw = up(rms_w);
        auto* d_win = up(w_in);
        auto* d_body = up(body);
        auto* d_inj = up(inj);
        auto* d_act = up(act);
        auto* d_upw = up_bf16(up_w);
        auto* d_up_pay = dev<uint8_t>(size_t(cw) * crk);
        auto* d_up_sc = dev<uint16_t>(size_t(cw) * (crk / 32));
        quantize_q8_0(d_upw, cw, crk, d_up_pay, d_up_sc, 0);
        const BlockMat up_q8m{d_up_pay, d_up_sc, FLYX_DT_GGML_Q8_0, cw, true};
        auto* d_w_ref = dev<float>(size_t(rmax) * cw);
        auto* d_w_skip = dev<float>(size_t(rmax) * cw);
        auto* d_norm = dev<float>(size_t(rmax) * cw);
        auto* d_inv = dev<float>(size_t(rmax) * cs);
        auto* d_x_ref = dev<float>(size_t(rmax) * ch);
        auto* d_x_skip = dev<float>(size_t(rmax) * ch);
        auto* d_x_r1 = dev<float>(size_t(ch));
        MoeScratch msc_ref{}, msc_skip{};
        if (can_q8) {
          const size_t se = size_t(rmax) * ch;
          msc_ref.stage_elems = msc_skip.stage_elems = se;
          msc_ref.q8_a = dev<int8_t>(se);
          msc_ref.q8_d = dev<float>(se / 32);
          msc_ref.q8_s = dev<float>(se / 16);
          msc_skip.q8_a = dev<int8_t>(se);
          msc_skip.q8_d = dev<float>(se / 32);
          msc_skip.q8_s = dev<float>(se / 16);
        }
        bool all_ok = true;
        for (const int rr : scase.rows) {
          const std::vector<const KernelOptions*> opt_list =
              scase.try_tables ? std::vector<const KernelOptions*>{nullptr, &ko_pdl, &ko_tables, &ko_tbl_pdl}
                               : std::vector<const KernelOptions*>{nullptr, &ko_pdl};
          for (const KernelOptions* ko : opt_list) {
            Launch L{0, can_q8 ? &sc_buf : nullptr};
            L.opt = ko;
            // Scattered hc_scatter_rmsnorm -> hc_up_mix_q8 (non-skip vs skip_norm).
            CK(cuda_copy(d_w_ref, d_win, size_t(rr) * cw * sizeof(float), cudaMemcpyDeviceToDevice));
            CK(cuda_copy(d_w_skip, d_win, size_t(rr) * cw * sizeof(float), cudaMemcpyDeviceToDevice));
            CK(cudaMemset(d_norm, 0xff, size_t(rr) * cw * sizeof(float)));
            CK(cudaMemset(d_inv, 0xff, size_t(rr) * cs * sizeof(float)));
            hc_scatter_rmsnorm(d_body, d_inj, d_w_ref, nullptr, d_rmsw, scase.off, 1e-6f, d_norm, rr, cs, ch, L,
                               can_q8, can_q8, nullptr);
            const Q8Rows ref_srms_q8 = can_q8 ? read_q8(sc_buf, rr, cw) : Q8Rows{};
            hc_scatter_rmsnorm(d_body, d_inj, d_w_skip, nullptr, d_rmsw, scase.off, 1e-6f,
                               can_q8 ? nullptr : d_norm, rr, cs, ch, L, can_q8, can_q8, d_inv);
            const Q8Rows skip_srms_q8 = can_q8 ? read_q8(sc_buf, rr, cw) : Q8Rows{};
            all_ok = all_ok && same_f32_bits(d_w_ref, d_w_skip, size_t(rr) * cw) &&
                     (!can_q8 || ref_srms_q8 == skip_srms_q8);
            if (can_q8) {
              for (const bool mins : {false, true}) {
                const size_t n = size_t(rr) * ch;
                CK(cudaMemset(d_x_ref, 0xff, n * sizeof(float)));
                CK(cudaMemset(d_x_skip, 0xff, n * sizeof(float)));
                poison_q8(sc_buf, n);
                poison_moe_q8(msc_ref, 0x5a, n);
                hc_up_mix_q8(d_act, up_q8m, d_norm, d_x_ref, rr, cs, ch, crk, L, true, true, &msc_ref, mins);
                const Q8Rows ref_q8 = read_q8(sc_buf, rr, ch);
                poison_q8(sc_buf, n);
                poison_moe_q8(msc_skip, 0x5a, n);
                // Re-run scatter+norm -> up_mix_q8 back-to-back without sync to also exercise PDL handoff.
                CK(cuda_copy(d_w_skip, d_win, size_t(rr) * cw * sizeof(float), cudaMemcpyDeviceToDevice));
                hc_scatter_rmsnorm(d_body, d_inj, d_w_skip, nullptr, d_rmsw, scase.off, 1e-6f, nullptr, rr, cs, ch, L,
                                   true, true, d_inv);
                hc_up_mix_q8(d_act, up_q8m, nullptr, d_x_skip, rr, cs, ch, crk, L, true, true, &msc_skip, mins,
                             d_w_skip, d_rmsw, scase.off, d_inv);
                const Q8Rows skip_q8 = read_q8(sc_buf, rr, ch);
                std::vector<int8_t> ma0(n), ma1(n);
                std::vector<float> md0(n / 32), md1(n / 32);
                std::vector<uint8_t> ms0((n / 16) * 4), ms1((n / 16) * 4);
                CK(cuda_copy(ma0.data(), msc_ref.q8_a, n, cudaMemcpyDeviceToHost));
                CK(cuda_copy(ma1.data(), msc_skip.q8_a, n, cudaMemcpyDeviceToHost));
                CK(cuda_copy(md0.data(), msc_ref.q8_d, md0.size() * 4, cudaMemcpyDeviceToHost));
                CK(cuda_copy(md1.data(), msc_skip.q8_d, md1.size() * 4, cudaMemcpyDeviceToHost));
                CK(cuda_copy(ms0.data(), msc_ref.q8_s, ms0.size(), cudaMemcpyDeviceToHost));
                CK(cuda_copy(ms1.data(), msc_skip.q8_s, ms1.size(), cudaMemcpyDeviceToHost));
                all_ok = all_ok && same_f32_bits(d_x_ref, d_x_skip, n) && ref_q8 == skip_q8 && ma0 == ma1 &&
                         std::memcmp(md0.data(), md1.data(), md0.size() * 4) == 0 && ms0 == ms1 &&
                         (mins || all_bytes(ms1, 0x5a));
              }
            }
            // Non-staged hc_up_mix_q8 skip_norm + Gate 4 (R=1 row-by-row) + no-scatter spread path.
            CK(cudaMemset(d_x_ref, 0xff, size_t(rr) * ch * sizeof(float)));
            CK(cudaMemset(d_x_skip, 0xff, size_t(rr) * ch * sizeof(float)));
            hc_up_mix_q8(d_act, up_q8m, d_norm, d_x_ref, rr, cs, ch, crk, L, false, false, nullptr, false);
            hc_up_mix_q8(d_act, up_q8m, nullptr, d_x_skip, rr, cs, ch, crk, L, false, false, nullptr, false, d_w_skip,
                         d_rmsw, scase.off, d_inv);
            all_ok = all_ok && same_f32_bits(d_x_ref, d_x_skip, size_t(rr) * ch);
            if (rr > 1 && ko == nullptr) {
              for (int r = 0; r < rr; ++r) {
                hc_up_mix_q8(d_act + size_t(r) * crk, up_q8m, nullptr, d_x_r1, 1, cs, ch, crk, L, false, false, nullptr,
                             false, d_w_skip + size_t(r) * cw, d_rmsw, scase.off, d_inv + size_t(r) * cs);
                all_ok = all_ok && same_f32_bits(d_x_r1, d_x_skip + size_t(r) * ch, size_t(ch));
              }
            }
            if (can_q8 && ko == nullptr) {
              // No-scatter spread path (k_hc_rmsnorm_spread writing inv_rms, hc_norm null) -> skip_norm.
              CK(cudaMemset(d_inv, 0xff, size_t(rr) * cs * sizeof(float)));
              hc_scatter_rmsnorm(nullptr, nullptr, d_win, nullptr, d_rmsw, scase.off, 1e-6f, d_norm, rr, cs, ch, L,
                                 true, true, nullptr);
              hc_up_mix_q8(d_act, up_q8m, d_norm, d_x_ref, rr, cs, ch, crk, L, false, false, nullptr, false);
              hc_scatter_rmsnorm(nullptr, nullptr, d_win, nullptr, d_rmsw, scase.off, 1e-6f, nullptr, rr, cs, ch, L,
                                 true, true, d_inv);
              hc_up_mix_q8(d_act, up_q8m, nullptr, d_x_skip, rr, cs, ch, crk, L, false, false, nullptr, false, d_win,
                           d_rmsw, scase.off, d_inv);
              all_ok = all_ok && same_f32_bits(d_x_ref, d_x_skip, size_t(rr) * ch);
            }
          }
        }
        check_flag(all_ok, "hc_up_mix_q8 decode skip_norm(C=" + std::to_string(cs) + ",H=" + std::to_string(ch) +
                               ",rk=" + std::to_string(crk) + ",off=" + std::to_string(int(scase.off)) +
                               ") == hc_norm 0-ULP");
        for (void* p : std::initializer_list<void*>{sc_mem, d_rmsw, d_win, d_body, d_inj, d_act, d_upw, d_up_pay,
                                                    d_up_sc, d_w_ref, d_w_skip, d_norm, d_inv, d_x_ref, d_x_skip,
                                                    d_x_r1, msc_ref.q8_a, msc_ref.q8_d, msc_ref.q8_s, msc_skip.q8_a,
                                                    msc_skip.q8_d, msc_skip.q8_s})
          if (p) CK(cudaFree(p));
      }
    }

    // hc_scatter_rmsnorm R=16 (spread) vs R=17 (non-spread) boundary bit-identity.
    {
      const int ws = 4, wh = 256, wwide = ws * wh, wmax_r = 17;
      seed("hc_scatter_spread_boundary", ws, wh);
      const size_t wsc_bytes = scratch_bytes(wmax_r, wwide, true);
      auto* wsc_mem = dev<unsigned char>(wsc_bytes);
      Scratch wsc = scratch_in(wsc_mem, wsc_bytes, wmax_r, wwide, true);
      Launch WL = TL;
      WL.scratch = &wsc;

      Vec w_rmsw = randv(wwide, 0.5), w_in = randv(size_t(wmax_r) * wwide);
      auto* d_wrmsw = up(w_rmsw);
      auto* d_win = up(w_in);
      auto* d_wnorm16 = dev<float>(size_t(16) * wwide);
      auto* d_wnorm17 = dev<float>(size_t(17) * wwide);

      // R=16 (k_hc_rmsnorm_spread) vs R=17 (k_hc_row) with x_scat == nullptr: bit-identical rows 0..15.
      hc_scatter_rmsnorm(nullptr, nullptr, d_win, nullptr, d_wrmsw, 1.f, 1e-6f, d_wnorm16, 16, ws, wh, WL, true, true);
      std::vector<float> sc16(size_t(16) * (wwide / 32));
      CK(cuda_copy(sc16.data(), wsc.q8_scale, sc16.size() * 4, cudaMemcpyDeviceToHost));
      hc_scatter_rmsnorm(nullptr, nullptr, d_win, nullptr, d_wrmsw, 1.f, 1e-6f, d_wnorm17, 17, ws, wh, WL, true, true);
      std::vector<float> sc17(size_t(16) * (wwide / 32));
      CK(cuda_copy(sc17.data(), wsc.q8_scale, sc17.size() * 4, cudaMemcpyDeviceToHost));
      check_flag(same_f32_bits(d_wnorm16, d_wnorm17, size_t(16) * wwide) &&
                     std::memcmp(sc16.data(), sc17.data(), sc16.size() * 4) == 0,
                 "hc_scatter_rmsnorm R=16 spread == R=17 non-spread bit-exact");

      CK(cudaFree(d_wrmsw));
      CK(cudaFree(d_win));
      CK(cudaFree(d_wnorm16));
      CK(cudaFree(d_wnorm17));
      CK(cudaFree(wsc_mem));
    }

    // hc_scatter_rmsnorm(stage=false, q8=false, inv_rms_out=nullptr) — the exact HC_SCATTER -> PleBlock fusion path:
    // 0-ULP bit-identical to hc_rows(FLYX_HC_SCATTER) + hc_rmsnorm for decode (R <= 16: k_hc_scatter_rmsnorm's Cache=4
    // at H=256, Cache=kNormCache at H=3072) and prefill (R=33: a pass's row kernel, hc_row_kernel_takes).
    for (int ph : {256, 3072}) {
      for (int pr : {1, 7, 16, 33}) {
        const int pc = 4, pw = pc * ph;
        seed("hc_scatter_ple_nostage", ph, pr);
        Vec p_rmsw = randv(pw, 0.5), p_win = randv(size_t(pr) * pw), p_body = randv(size_t(pr) * ph),
            p_inj = randv(size_t(pr) * pc);
        auto* d_prmsw = up(p_rmsw);
        auto* d_pbody = up(p_body);
        auto* d_pinj = up(p_inj);
        auto* d_pw_f = up(p_win);
        auto* d_pw_u = up(p_win);
        auto* d_pn_f = dev<float>(size_t(pr) * pw);
        auto* d_pn_u = dev<float>(size_t(pr) * pw);
        hc_scatter_rmsnorm(d_pbody, d_pinj, d_pw_f, nullptr, d_prmsw, 1.f, 1e-6f, d_pn_f, pr, pc, ph, TL, false, false,
                           nullptr);
        hc_rows(FLYX_HC_SCATTER, d_pbody, d_pw_u, nullptr, d_pinj, nullptr, pr, pc, ph, 0);
        hc_rmsnorm(d_pw_u, pw, d_prmsw, 1.f, 1e-6f, d_pn_u, pw, pr, pc, ph, 0);
        check_flag(same_f32_bits(d_pw_f, d_pw_u, size_t(pr) * pw) && same_f32_bits(d_pn_f, d_pn_u, size_t(pr) * pw),
                   "hc_scatter_rmsnorm(stage=false, H=" + std::to_string(ph) + ", R=" + std::to_string(pr) +
                       ") == hc_rows(SCATTER) + hc_rmsnorm, bit for bit");
        CK(cudaFree(d_prmsw));
        CK(cudaFree(d_pbody));
        CK(cudaFree(d_pinj));
        CK(cudaFree(d_pw_f));
        CK(cudaFree(d_pw_u));
        CK(cudaFree(d_pn_f));
        CK(cudaFree(d_pn_u));
      }
    }

    // Non-multiple-of-32 and non-multiple-of-16 hidden (H=48, H=50) without Q8 staging: ensures both COLS=16/NW=16
    // (R<=4) and COLS=32/NW=32 (R>=5) handle partial tails cleanly with Gate 4 bit-identity across R=1, R=4, R=12.
    for (const int th : {48, 50}) {
      const int tc = 4, trk = 64, tr = 12, tw = tc * th;
      Vec t_act = randv(size_t(tr) * trk), t_norm = randv(size_t(tr) * tw), t_upw = randv(size_t(tw) * trk, 0.25);
      round_bf16(t_upw);
      auto* d_ta = up(t_act);
      auto* d_tn = up(t_norm);
      auto* d_tu = up_bf16(t_upw);
      auto* d_tpay = dev<uint8_t>(size_t(tw) * trk);
      auto* d_tsc = dev<uint16_t>(size_t(tw) * (trk / 32));
      quantize_q8_0(d_tu, tw, trk, d_tpay, d_tsc, 0);
      const BlockMat t_up_q8{d_tpay, d_tsc, FLYX_DT_GGML_Q8_0, tw, true};
      auto* d_tout = dev<float>(size_t(tr) * th);
      auto* d_tr4 = dev<float>(size_t(4) * th);
      auto* d_tr1 = dev<float>(size_t(th));
      hc_up_mix_q8(d_ta, t_up_q8, d_tn, d_tout, tr, tc, th, trk, TL, false, false, nullptr, false);
      hc_up_mix_q8(d_ta, t_up_q8, d_tn, d_tr4, 4, tc, th, trk, TL, false, false, nullptr, false);
      std::vector<int8_t> h_pay(size_t(tw) * trk);
      std::vector<uint16_t> h_sc(size_t(tw) * (trk / 32));
      CK(cuda_copy(h_pay.data(), d_tpay, h_pay.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(h_sc.data(), d_tsc, h_sc.size() * 2, cudaMemcpyDeviceToHost));
      Vec ref_tail(size_t(tr) * th, 0.0);
      for (int r = 0; r < tr; ++r) {
        std::vector<int8_t> aq(trk);
        std::vector<float> ad(trk / 32);
        ops::round_q8(&t_act[size_t(r) * trk], trk, aq.data(), ad.data());
        for (int c = 0; c < tc; ++c)
          for (int i = 0; i < th; ++i) {
            double dot = 0.0;
            const int row = c * th + i;
            for (int k = 0; k < trk; ++k)
              dot += double(h_pay[size_t(row) * trk + k]) * ops::ggml::half(h_sc[size_t(row) * (trk / 32) + k / 32]) *
                     double(aq[k]) * double(ad[k / 32]);
            ref_tail[size_t(r) * th + i] += t_norm[size_t(r) * tw + row] * ops::sigmoid(dot) / tc;
          }
      }
      const std::string ttag = "hc_up_mix_q8 tail(H=" + std::to_string(th) + ")";
      expect(ttag + " vs float64", down(d_tout, ref_tail.size()), ref_tail, 1e-5);
      bool tail_r1_exact = same_f32_bits(d_tr4, d_tout, size_t(4) * th);
      for (int r = 0; r < tr; ++r) {
        hc_up_mix_q8(d_ta + size_t(r) * trk, t_up_q8, d_tn + size_t(r) * tw, d_tr1, 1, tc, th, trk, TL, false, false,
                     nullptr, false);
        tail_r1_exact = tail_r1_exact && same_f32_bits(d_tr1, d_tout + size_t(r) * th, size_t(th));
      }
      check_flag(tail_r1_exact, ttag + " Gate 4 R=12 == R=4 == R=1 bit-exact");
      CK(cudaFree(d_ta));
      CK(cudaFree(d_tn));
      CK(cudaFree(d_tu));
      CK(cudaFree(d_tpay));
      CK(cudaFree(d_tsc));
      CK(cudaFree(d_tout));
      CK(cudaFree(d_tr4));
      CK(cudaFree(d_tr1));
    }

    // Precondition checks: non-multiple-of-32 hidden or rank and invalid Q8/scratch arguments rejected cleanly.
    {
      auto expect_throws = [&](auto fn, const std::string& label) {
        bool threw = false;
        try {
          fn();
        } catch (const std::runtime_error&) {
          threw = true;
        }
        check_flag(threw, label);
      };
      MoeScratch dummy_msc{};
      dummy_msc.q8_a = reinterpret_cast<int8_t*>(1);
      BlockMat dummy_bm{};
      Launch no_sc = TL;
      no_sc.scratch = nullptr;
      expect_throws([&] { hc_scatter_rmsnorm(nullptr, nullptr, nullptr, nullptr, nullptr, 0.f, 1e-6f, nullptr, 1, 4, 48, TL, true, true); },
                    "hc_scatter_rmsnorm rejects hidden%32!=0 for q8");
      expect_throws([&] { hc_up_mix(nullptr, nullptr, nullptr, nullptr, 1, 4, 48, 32, TL, true, true, nullptr, false); },
                    "hc_up_mix rejects hidden%32!=0 for stage_q8");
      expect_throws([&] { hc_up_mix(nullptr, nullptr, nullptr, nullptr, 1, 4, 48, 32, TL, false, false, &dummy_msc, false); },
                    "hc_up_mix rejects hidden%32!=0 for moe_q8");
      expect_throws([&] { hc_up_mix_q8(nullptr, dummy_bm, nullptr, nullptr, 1, 4, 32, 48, TL, false, false, nullptr, false); },
                    "hc_up_mix_q8 rejects rank%32!=0");
      expect_throws([&] { hc_up_mix_q8(nullptr, dummy_bm, nullptr, nullptr, 1, 4, 48, 32, TL, true, true, nullptr, false); },
                    "hc_up_mix_q8 rejects hidden%32!=0 for stage_q8");
      const BlockMat valid_bm{reinterpret_cast<const uint8_t*>(16), reinterpret_cast<const uint16_t*>(16),
                              FLYX_DT_GGML_Q8_0, 128, true};
      const float* dummy_f = reinterpret_cast<const float*>(16);
      expect_throws([&] { hc_up_mix_q8(nullptr, valid_bm, nullptr, nullptr, 1, 4, 32, 32, TL, false, false, nullptr, false); },
                    "hc_up_mix_q8 rejects both hc_norm and inv_rms null");
      expect_throws([&] { hc_up_mix_q8(nullptr, valid_bm, nullptr, nullptr, 1, 4, 32, 32, TL, false, false, nullptr, false, nullptr, dummy_f, 0.f, dummy_f); },
                    "hc_up_mix_q8 rejects skip_norm with null hc_wide");
      expect_throws([&] { hc_up_mix_q8(nullptr, valid_bm, nullptr, nullptr, 1, 4, 32, 32, TL, false, false, nullptr, false, dummy_f, nullptr, 0.f, dummy_f); },
                    "hc_up_mix_q8 rejects skip_norm with null norm_w");
      expect_throws([&] { hc_down_silu_q8(dummy_bm, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 4, 32, 32, TL); },
                    "hc_down_silu_q8 rejects rows <= 0");
      expect_throws([&] { hc_down_silu_q8(dummy_bm, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 4, 12, 32, TL); },
                    "hc_down_silu_q8 rejects W%32!=0");
      expect_throws([&] { hc_down_silu_q8(dummy_bm, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 4, 32, 32, no_sc); },
                    "hc_down_silu_q8 rejects missing scratch");
      expect_throws([&] { hc_down_silu_q8(dummy_bm, nullptr, nullptr, nullptr, nullptr, nullptr, FLYX_MAX_ROWS + 1, 4, 32, 32, TL); },
                    "hc_down_silu_q8 rejects rows > FLYX_MAX_ROWS");
    }

    // shared_expert_add with separate base and dst == input (MoE body_only zero-copy path).
    Vec base_v = randv(size_t(R) * H), se_v = randv(size_t(R) * H);
    auto* d_inout = up(x);
    shared_expert_add(d_inout, d_inout, up(router), up(se_v), R, H, 0, up(base_v));
    Vec base_ref(size_t(R) * H);
    for (int r = 0; r < R; ++r) {
      double g = 0.0;
      for (int i = 0; i < H; ++i) g += x[size_t(r) * H + i] * router[i];
      const double sg = ops::sigmoid(g);
      for (int i = 0; i < H; ++i) base_ref[size_t(r) * H + i] = base_v[size_t(r) * H + i] + sg * se_v[size_t(r) * H + i];
    }
    expect("shared_expert_add in-place with base", down(d_inout, base_ref.size()), base_ref, 1e-6);

    // shared_expert_add: real Flash-Next (H=2560), multi-CTA disjoint spread (H=5632), odd scalar fallback (H=139),
    // base == nullptr spread path, unaligned-pointer fallback with hidden % 4 == 0, and Gate 4 R=1 == R=8 bit-exact.
    for (const int sh_h : {2560, 5632, 139}) {
      const int sh_r = 8;
      seed("shared_expert_add_shapes", sh_r, sh_h);
      Vec sx = randv(size_t(sh_r) * sh_h), srot = randv(sh_h, 0.25), sexp = randv(size_t(sh_r) * sh_h),
          sbase = randv(size_t(sh_r) * sh_h);
      Vec sref(size_t(sh_r) * sh_h), sref_nb(size_t(sh_r) * sh_h);
      for (int r = 0; r < sh_r; ++r) {
        double g = 0.0;
        for (int i = 0; i < sh_h; ++i) g += sx[size_t(r) * sh_h + i] * srot[i];
        const double sg = ops::sigmoid(g);
        for (int i = 0; i < sh_h; ++i) {
          sref[size_t(r) * sh_h + i] = sbase[size_t(r) * sh_h + i] + sg * sexp[size_t(r) * sh_h + i];
          sref_nb[size_t(r) * sh_h + i] = sx[size_t(r) * sh_h + i] + sg * sexp[size_t(r) * sh_h + i];
        }
      }
      auto* d_sx = up(sx);
      auto* d_srot = up(srot);
      auto* d_sexp = up(sexp);
      auto* d_sbase = up(sbase);
      auto* d_disj = dev<float>(size_t(sh_r) * sh_h);
      auto* d_inpl = up(sx);
      auto* d_r1 = dev<float>(size_t(sh_h));
      shared_expert_add(d_disj, d_sx, d_srot, d_sexp, sh_r, sh_h, 0, d_sbase, &TL);
      shared_expert_add(d_inpl, d_inpl, d_srot, d_sexp, sh_r, sh_h, 0, d_sbase, &TL);
      shared_expert_add(d_r1, d_sx, d_srot, d_sexp, 1, sh_h, 0, d_sbase, &TL);
      const std::string tag = "shared_expert_add(H=" + std::to_string(sh_h) + ")";
      expect(tag + " disjoint vs float64", down(d_disj, sref.size()), sref, 1e-5);
      check_flag(same_f32_bits(d_disj, d_inpl, size_t(sh_r) * sh_h), tag + " disjoint == in-place bit-exact");
      check_flag(same_f32_bits(d_r1, d_disj, size_t(sh_h)), tag + " Gate 4 R=1 == R=8 bit-exact");
      if (sh_h == 2560) {
        auto* d_nb_disj = up(sx);
        auto* d_nb_inpl = up(sx);
        auto* d_nb_r1 = up(Vec(sx.begin(), sx.begin() + sh_h));
        shared_expert_add(d_nb_disj, d_sx, d_srot, d_sexp, sh_r, sh_h, 0, nullptr, &TL);
        shared_expert_add(d_nb_inpl, d_nb_inpl, d_srot, d_sexp, sh_r, sh_h, 0, nullptr, &TL);
        shared_expert_add(d_nb_r1, d_sx, d_srot, d_sexp, 1, sh_h, 0, nullptr, &TL);
        expect(tag + " base==null spread vs float64", down(d_nb_disj, sref_nb.size()), sref_nb, 1e-5);
        check_flag(same_f32_bits(d_nb_disj, d_nb_inpl, size_t(sh_r) * sh_h),
                   tag + " base==null disjoint == in-place bit-exact");
        check_flag(same_f32_bits(d_nb_r1, d_nb_disj, size_t(sh_h)),
                   tag + " base==null Gate 4 R=1 == R=8 bit-exact");
        CK(cudaFree(d_nb_disj));
        CK(cudaFree(d_nb_inpl));
        CK(cudaFree(d_nb_r1));
      }
      CK(cudaFree(d_sx));
      CK(cudaFree(d_srot));
      CK(cudaFree(d_sexp));
      CK(cudaFree(d_sbase));
      CK(cudaFree(d_disj));
      CK(cudaFree(d_inpl));
      CK(cudaFree(d_r1));
    }

    // Unaligned-pointer fallback when hidden % 4 == 0: offset pointers by +1 float (4 bytes) so vec4 alignment fails
    // and k_shared_add_scalar runs cleanly.
    for (const int uh : {64, 2560}) {
      const int ur = 4;
      seed("shared_expert_add_unaligned", ur, uh);
      Vec ux = randv(size_t(ur) * uh), urot = randv(uh, 0.25), uexp = randv(size_t(ur) * uh),
          ubase = randv(size_t(ur) * uh);
      Vec uref(size_t(ur) * uh);
      for (int r = 0; r < ur; ++r) {
        double g = 0.0;
        for (int i = 0; i < uh; ++i) g += ux[size_t(r) * uh + i] * urot[i];
        const double sg = ops::sigmoid(g);
        for (int i = 0; i < uh; ++i)
          uref[size_t(r) * uh + i] = ubase[size_t(r) * uh + i] + sg * uexp[size_t(r) * uh + i];
      }
      auto up_off1 = [](const Vec& v) {
        Vec pad(v.size() + 1, 0.0);
        std::copy(v.begin(), v.end(), pad.begin() + 1);
        return up(pad);
      };
      auto* d_ux_raw = up_off1(ux);
      auto* d_urot_raw = up_off1(urot);
      auto* d_uexp_raw = up_off1(uexp);
      auto* d_ubase_raw = up_off1(ubase);
      auto* d_uout_raw = dev<float>(size_t(ur) * uh + 1);
      auto* d_ur1_raw = dev<float>(size_t(uh) + 1);
      shared_expert_add(d_uout_raw + 1, d_ux_raw + 1, d_urot_raw + 1, d_uexp_raw + 1, ur, uh, 0, d_ubase_raw + 1, &TL);
      shared_expert_add(d_ur1_raw + 1, d_ux_raw + 1, d_urot_raw + 1, d_uexp_raw + 1, 1, uh, 0, d_ubase_raw + 1, &TL);
      const std::string utag = "shared_expert_add unaligned(H=" + std::to_string(uh) + ")";
      expect(utag + " vs float64", down(d_uout_raw + 1, uref.size()), uref, 1e-5);
      check_flag(same_f32_bits(d_ur1_raw + 1, d_uout_raw + 1, size_t(uh)), utag + " Gate 4 R=1 == R=4 bit-exact");
      CK(cudaFree(d_ux_raw));
      CK(cudaFree(d_urot_raw));
      CK(cudaFree(d_uexp_raw));
      CK(cudaFree(d_ubase_raw));
      CK(cudaFree(d_uout_raw));
      CK(cudaFree(d_ur1_raw));
    }

    // moe_sum_slots_shared: Gate 1 float64, Gate 2 bit-exact vs moe_sum_slots + shared_expert_add, Gate 4 R=1 == R=8,
    // and in-place x == input (zero-copy MoE body path).
    for (const int ms_h : {2048, 2560}) {
      const int ms_r = 8, ms_k = 8;
      seed("moe_sum_slots_shared", ms_r, ms_h);
      Vec slots = randv(size_t(ms_r) * ms_k * ms_h), ew = randv(size_t(ms_r) * ms_k, 0.25);
      Vec sx = randv(size_t(ms_r) * ms_h), srot = randv(ms_h, 0.25), sexp = randv(size_t(ms_r) * ms_h);
      Vec sref(size_t(ms_r) * ms_h);
      for (int r = 0; r < ms_r; ++r) {
        double g = 0.0;
        for (int i = 0; i < ms_h; ++i) g += sx[size_t(r) * ms_h + i] * srot[i];
        const double sg = ops::sigmoid(g);
        for (int i = 0; i < ms_h; ++i) {
          double sum = 0.0;
          for (int k = 0; k < ms_k; ++k) sum += ew[size_t(r) * ms_k + k] * slots[(size_t(r) * ms_k + k) * ms_h + i];
          sref[size_t(r) * ms_h + i] = sum + sg * sexp[size_t(r) * ms_h + i];
        }
      }
      auto* d_sl = up(slots);
      auto* d_ew = up(ew);
      auto* d_sx = up(sx);
      auto* d_srot = up(srot);
      auto* d_sexp = up(sexp);
      auto* d_base = dev<float>(size_t(ms_r) * ms_h);
      auto* d_unfused = up(sx);
      auto* d_fused = up(sx);
      auto* d_r1 = up(Vec(sx.begin(), sx.begin() + ms_h));
      moe_sum_slots(d_sl, d_ew, ms_r, ms_k, ms_h, d_base, false, 0, true);
      shared_expert_add(d_unfused, d_unfused, d_srot, d_sexp, ms_r, ms_h, 0, d_base, &TL);
      moe_sum_slots_shared(d_sl, d_ew, ms_r, ms_k, ms_h, d_fused, d_fused, d_srot, d_sexp, TL);
      moe_sum_slots_shared(d_sl, d_ew, 1, ms_k, ms_h, d_r1, d_r1, d_srot, d_sexp, TL);
      const std::string mtag = "moe_sum_slots_shared(H=" + std::to_string(ms_h) + ")";
      expect(mtag + " vs float64", down(d_fused, sref.size()), sref, 1e-5);
      check_flag(same_f32_bits(d_fused, d_unfused, size_t(ms_r) * ms_h),
                 mtag + " == moe_sum_slots + shared_expert_add bit-exact");
      check_flag(same_f32_bits(d_r1, d_fused, size_t(ms_h)), mtag + " Gate 4 R=1 == R=8 bit-exact");
      CK(cudaFree(d_sl));
      CK(cudaFree(d_ew));
      CK(cudaFree(d_sx));
      CK(cudaFree(d_srot));
      CK(cudaFree(d_sexp));
      CK(cudaFree(d_base));
      CK(cudaFree(d_unfused));
      CK(cudaFree(d_fused));
      CK(cudaFree(d_r1));
    }

    // hc_moe_scatter & hc_moe_scatter_rmsnorm: Gate 1 float64, Gate 2 bit-exact vs moe_sum_slots_shared +
    // hc_rows(FLYX_HC_SCATTER) / hc_scatter_rmsnorm (stage=false, stage=true q8, wide_copy, inv_rms_out), Gate 4 R=1 == R=8.
    for (const int ms_h : {512, 2048}) {
      const int ms_r = 8, ms_k = 8, ms_c = 4, ms_w = ms_c * ms_h;
      seed("hc_moe_scatter", ms_r, ms_h);
      Vec slots = randv(size_t(ms_r) * ms_k * ms_h), ew = randv(size_t(ms_r) * ms_k, 0.25);
      Vec sx = randv(size_t(ms_r) * ms_h), srot = randv(ms_h, 0.25), sexp = randv(size_t(ms_r) * ms_h);
      Vec wide0 = randv(size_t(ms_r) * ms_w), inj = randv(size_t(ms_r) * ms_c, 0.5), rmsw = randv(ms_w, 0.5);
      auto* d_sl = up(slots);
      auto* d_ew = up(ew);
      auto* d_srot = up(srot);
      auto* d_sexp = up(sexp);
      auto* d_inj = up(inj);
      auto* d_rmsw = up(rmsw);

      // 1) hc_moe_scatter vs moe_sum_slots_shared + hc_rows(FLYX_HC_SCATTER), in-place x == moe_input + wide_copy.
      auto* d_x_ref = up(sx);
      auto* d_w_ref = up(wide0);
      auto* d_wc_ref = dev<float>(size_t(ms_r) * ms_w);
      moe_sum_slots_shared(d_sl, d_ew, ms_r, ms_k, ms_h, d_x_ref, d_x_ref, d_srot, d_sexp, TL);
      hc_rows(FLYX_HC_SCATTER, d_x_ref, d_w_ref, nullptr, d_inj, nullptr, ms_r, ms_c, ms_h, 0, d_wc_ref);

      auto* d_x_fus = up(sx);
      auto* d_w_fus = up(wide0);
      auto* d_wc_fus = dev<float>(size_t(ms_r) * ms_w);
      hc_moe_scatter(d_sl, d_ew, ms_k, d_x_fus, d_srot, d_sexp, d_x_fus, d_inj, d_w_fus, d_wc_fus, ms_r, ms_c, ms_h,
                     TL);
      auto* d_x_r1 = up(Vec(sx.begin(), sx.begin() + ms_h));
      auto* d_w_r1 = up(Vec(wide0.begin(), wide0.begin() + ms_w));
      hc_moe_scatter(d_sl, d_ew, ms_k, d_x_r1, d_srot, d_sexp, d_x_r1, d_inj, d_w_r1, nullptr, 1, ms_c, ms_h, TL);

      const std::string htag = "hc_moe_scatter(H=" + std::to_string(ms_h) + ")";
      check_flag(same_f32_bits(d_x_fus, d_x_ref, size_t(ms_r) * ms_h), htag + " x bit-exact");
      check_flag(same_f32_bits(d_w_fus, d_w_ref, size_t(ms_r) * ms_w), htag + " wide bit-exact");
      check_flag(same_f32_bits(d_wc_fus, d_wc_ref, size_t(ms_r) * ms_w), htag + " wide_copy bit-exact");
      check_flag(same_f32_bits(d_x_r1, d_x_fus, size_t(ms_h)), htag + " Gate 4 x R=1 == R=8 bit-exact");
      check_flag(same_f32_bits(d_w_r1, d_w_fus, size_t(ms_w)), htag + " Gate 4 wide R=1 == R=8 bit-exact");

      // 2) hc_moe_scatter_rmsnorm vs moe_sum_slots_shared + hc_scatter_rmsnorm (stage=true q8 + hc_norm + wide_copy).
      auto* d_w_nref = up(wide0);
      auto* d_wc_nref = dev<float>(size_t(ms_r) * ms_w);
      auto* d_norm_ref = dev<float>(size_t(ms_r) * ms_w);
      auto* d_inv_ref = dev<float>(size_t(ms_r) * ms_c);
      const size_t sc_b = scratch_bytes(ms_r, ms_w, true);
      auto* sc_ref_mem = dev<unsigned char>(sc_b);
      auto* sc_fus_mem = dev<unsigned char>(sc_b);
      Scratch sc_ref = scratch_in(sc_ref_mem, sc_b, ms_r, ms_w, true);
      Scratch sc_fus = scratch_in(sc_fus_mem, sc_b, ms_r, ms_w, true);
      Launch L_ref = TL, L_fus = TL;
      L_ref.scratch = &sc_ref;
      L_fus.scratch = &sc_fus;
      hc_scatter_rmsnorm(d_x_ref, d_inj, d_w_nref, d_wc_nref, d_rmsw, 1.f, 1e-6f, d_norm_ref, ms_r, ms_c, ms_h, L_ref,
                         true, true, d_inv_ref);

      auto* d_in_orig = up(sx);
      auto* d_w_nfus = up(wide0);
      auto* d_wc_nfus = dev<float>(size_t(ms_r) * ms_w);
      auto* d_norm_fus = dev<float>(size_t(ms_r) * ms_w);
      auto* d_inv_fus = dev<float>(size_t(ms_r) * ms_c);
      hc_moe_scatter_rmsnorm(d_sl, d_ew, ms_k, d_in_orig, d_srot, d_sexp, d_inj, d_w_nfus, d_wc_nfus, d_rmsw, 1.f,
                             1e-6f, d_norm_fus, ms_r, ms_c, ms_h, L_fus, true, true, d_inv_fus);

      // Gate 4: R=1 vs R=8 bit-exact.
      auto* d_w_nr1 = up(Vec(wide0.begin(), wide0.begin() + ms_w));
      auto* d_norm_r1 = dev<float>(size_t(ms_w));
      const size_t sc1_b = scratch_bytes(1, ms_w, true);
      auto* sc_r1_mem = dev<unsigned char>(sc1_b);
      Scratch sc_r1 = scratch_in(sc_r1_mem, sc1_b, 1, ms_w, true);
      Launch L_r1 = TL;
      L_r1.scratch = &sc_r1;
      hc_moe_scatter_rmsnorm(d_sl, d_ew, ms_k, d_in_orig, d_srot, d_sexp, d_inj, d_w_nr1, nullptr, d_rmsw, 1.f, 1e-6f,
                             d_norm_r1, 1, ms_c, ms_h, L_r1, true, true, nullptr);

      const std::string ntag = "hc_moe_scatter_rmsnorm(H=" + std::to_string(ms_h) + ")";
      check_flag(same_f32_bits(d_w_nfus, d_w_nref, size_t(ms_r) * ms_w), ntag + " wide bit-exact");
      check_flag(same_f32_bits(d_wc_nfus, d_wc_nref, size_t(ms_r) * ms_w), ntag + " wide_copy bit-exact");
      check_flag(same_f32_bits(d_norm_fus, d_norm_ref, size_t(ms_r) * ms_w), ntag + " hc_norm bit-exact");
      check_flag(same_f32_bits(d_inv_fus, d_inv_ref, size_t(ms_r) * ms_c), ntag + " inv_rms bit-exact");
      check_flag(same_f32_bits(d_w_nr1, d_w_nfus, size_t(ms_w)), ntag + " Gate 4 wide R=1 == R=8 bit-exact");
      check_flag(same_f32_bits(d_norm_r1, d_norm_fus, size_t(ms_w)), ntag + " Gate 4 hc_norm R=1 == R=8 bit-exact");
      std::vector<int8_t> q8_ref(size_t(ms_r) * ms_w), q8_fus(size_t(ms_r) * ms_w);
      std::vector<float> q8d_ref(size_t(ms_r) * (ms_w / 32)), q8d_fus(size_t(ms_r) * (ms_w / 32));
      CK(cuda_copy(q8_ref.data(), sc_ref.q8, q8_ref.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(q8_fus.data(), sc_fus.q8, q8_fus.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(q8d_ref.data(), sc_ref.q8_scale, q8d_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CK(cuda_copy(q8d_fus.data(), sc_fus.q8_scale, q8d_fus.size() * sizeof(float), cudaMemcpyDeviceToHost));
      check_flag(q8_ref == q8_fus && q8d_ref == q8d_fus, ntag + " Q8 staged bit-exact");

      CK(cudaFree(sc_ref_mem));
      CK(cudaFree(sc_fus_mem));
      CK(cudaFree(sc_r1_mem));
      CK(cudaFree(d_sl));
      CK(cudaFree(d_ew));
      CK(cudaFree(d_srot));
      CK(cudaFree(d_sexp));
      CK(cudaFree(d_inj));
      CK(cudaFree(d_rmsw));
      CK(cudaFree(d_x_ref));
      CK(cudaFree(d_w_ref));
      CK(cudaFree(d_wc_ref));
      CK(cudaFree(d_x_fus));
      CK(cudaFree(d_w_fus));
      CK(cudaFree(d_wc_fus));
      CK(cudaFree(d_x_r1));
      CK(cudaFree(d_w_r1));
      CK(cudaFree(d_w_nref));
      CK(cudaFree(d_wc_nref));
      CK(cudaFree(d_norm_ref));
      CK(cudaFree(d_inv_ref));
      CK(cudaFree(d_in_orig));
      CK(cudaFree(d_w_nfus));
      CK(cudaFree(d_wc_nfus));
      CK(cudaFree(d_norm_fus));
      CK(cudaFree(d_inv_fus));
      CK(cudaFree(d_w_nr1));
      CK(cudaFree(d_norm_r1));
    }

    // hc_moe_scatter_rmsnorm in a round of each size 1..16 (hidden 2048, 4 streams, top 8), launched as a round's HC
    // block launches it (inputs_ahead: its reads but the experts' rows, and the gate, before pdl_wait) and not, with
    // PDL and without: byte for byte moe_sum_slots_shared + hc_scatter_rmsnorm's streams, hc_norm, 1 / rms and 8-bit
    // rows, and each row's streams and hc_norm those of the 16-row launch (Gate 4).
    {
      const int H = 2048, C = 4, K = 8, Wd = C * H, RM = 16;
      seed("hc_moe_scatter_rmsnorm_rounds", RM, H);
      const Vec slots = randv(size_t(RM) * K * H), ew = randv(size_t(RM) * K, 0.25);
      const Vec sx = randv(size_t(RM) * H), srot = randv(H, 0.25), sexp = randv(size_t(RM) * H);
      const Vec wide0 = randv(size_t(RM) * Wd), inj = randv(size_t(RM) * C, 0.5), rmsw = randv(Wd, 0.5);
      const std::vector<float> wide0_f = as_f32(wide0), sx_f = as_f32(sx);  // as up() leaves them
      auto* d_sl = up(slots);
      auto* d_ew = up(ew);
      auto* d_in = up(sx);
      auto* d_srot = up(srot);
      auto* d_sexp = up(sexp);
      auto* d_inj = up(inj);
      auto* d_rmsw = up(rmsw);
      auto* d_x = dev<float>(size_t(RM) * H);
      auto* d_wide = dev<float>(size_t(RM) * Wd);
      auto* d_copy = dev<float>(size_t(RM) * Wd);
      auto* d_norm = dev<float>(size_t(RM) * Wd);
      auto* d_inv = dev<float>(size_t(RM) * C);
      const size_t sc_b = scratch_bytes(RM, Wd, true);
      auto* sc_mem = dev<unsigned char>(sc_b);
      KernelOptions ko_pdl = opts(TL);
      ko_pdl.pdl = true;
      struct Got {
        std::vector<float> wide, copy, norm, inv;
        Q8Rows q8;
      };
      // way: 0 the pair unfused, 1 fused, 2 fused with its inputs ahead
      auto run = [&](int R, int way, bool pdl) {
        Scratch sc = scratch_in(sc_mem, sc_b, R, Wd, true);
        Launch L = TL;
        L.scratch = &sc;
        if (pdl) L.opt = &ko_pdl;
        CK(cuda_copy(d_wide, wide0_f.data(), size_t(R) * Wd * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_copy, 0, size_t(RM) * Wd * sizeof(float)));
        CK(cudaMemset(d_norm, 0, size_t(RM) * Wd * sizeof(float)));
        CK(cudaMemset(d_inv, 0, size_t(RM) * C * sizeof(float)));
        CK(cudaMemset(sc_mem, 0x5a, sc_b));
        CK(cudaDeviceSynchronize());  // the inputs whole before a launch that reads them ahead of pdl_wait
        if (way == 0) {
          CK(cuda_copy(d_x, sx_f.data(), size_t(R) * H * sizeof(float), cudaMemcpyHostToDevice));
          moe_sum_slots_shared(d_sl, d_ew, R, K, H, d_x, d_x, d_srot, d_sexp, L);
          hc_scatter_rmsnorm(d_x, d_inj, d_wide, d_copy, d_rmsw, 1.f, 1e-6f, d_norm, R, C, H, L, true, true, d_inv);
        } else {
          hc_moe_scatter_rmsnorm(d_sl, d_ew, K, d_in, d_srot, d_sexp, d_inj, d_wide, d_copy, d_rmsw, 1.f, 1e-6f,
                                 d_norm, R, C, H, L, true, true, d_inv, way == 2);
        }
        CK(cudaGetLastError());
        auto host = [](const float* p, size_t n) {
          std::vector<float> h(n);
          CK(cuda_copy(h.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost));
          return h;
        };
        Got g;
        g.q8 = read_q8(sc, R, Wd);  // (synchronizes)
        g.wide = host(d_wide, size_t(R) * Wd);
        g.copy = host(d_copy, size_t(R) * Wd);
        g.norm = host(d_norm, size_t(R) * Wd);
        g.inv = host(d_inv, size_t(R) * C);
        return g;
      };
      // a's first b.size() floats b's bytes
      auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
        return a.size() >= b.size() && std::memcmp(a.data(), b.data(), b.size() * sizeof(float)) == 0;
      };
      const Got all16 = run(RM, 0, false);
      bool fused_same = true, rows_same = true;
      for (int R = 1; R <= RM; ++R) {
        const Got ref = run(R, 0, false);
        rows_same = rows_same && same(all16.wide, ref.wide) && same(all16.norm, ref.norm);
        for (int way = 1; way <= 2; ++way)
          for (const bool pdl : {false, true}) {
            const Got got = run(R, way, pdl);
            const bool ok = got.wide.size() == ref.wide.size() && same(got.wide, ref.wide) &&
                            same(got.copy, ref.copy) && same(got.norm, ref.norm) && same(got.inv, ref.inv) &&
                            got.q8 == ref.q8;
            if (!ok)
              std::printf("    hc_moe_scatter_rmsnorm R=%d %s%s differs from the unfused pair\n", R,
                          way == 2 ? "inputs ahead" : "fused", pdl ? " (PDL)" : "");
            fused_same = fused_same && ok;
          }
      }
      check_flag(fused_same, "hc_moe_scatter_rmsnorm R=1..16 (ahead, PDL) == unfused bytes");
      check_flag(rows_same, "hc_moe_scatter_rmsnorm Gate 4: R=1..16 rows == R=16's");

      // hc_moe_scatter_rmsnorm(hc_norm=null, inv_rms_out=d_inv) -> hc_up_mix_q8(skip_norm) == non-skip 0-ULP
      // across R in {1, 4, 8, 16}, inputs_ahead in {false, true}, and PDL in {false, true}.
      {
        const int rk = 256;
        Vec act_v = randv(size_t(RM) * rk), up_v = randv(size_t(Wd) * rk, 0.25);
        round_bf16(up_v);
        auto* d_act_m = up(act_v);
        auto* d_up_bf = up_bf16(up_v);
        auto* d_up_p = dev<uint8_t>(size_t(Wd) * rk);
        auto* d_up_s = dev<uint16_t>(size_t(Wd) * (rk / 32));
        quantize_q8_0(d_up_bf, Wd, rk, d_up_p, d_up_s, 0);
        const BlockMat up_m{d_up_p, d_up_s, FLYX_DT_GGML_Q8_0, Wd, true};
        auto* d_xm0 = dev<float>(size_t(RM) * H);
        auto* d_xm1 = dev<float>(size_t(RM) * H);
        bool moe_skip_ok = true;
        for (const int R : {1, 4, 8, 16}) {
          Scratch sc_m = scratch_in(sc_mem, sc_b, R, Wd, true);
          for (const bool ahead : {false, true})
            for (const bool pdl : {false, true}) {
              Launch Lm = TL;
              Lm.scratch = &sc_m;
              if (pdl) Lm.opt = &ko_pdl;
              CK(cuda_copy(d_wide, wide0_f.data(), size_t(R) * Wd * sizeof(float), cudaMemcpyHostToDevice));
              CK(cudaMemset(d_norm, 0xff, size_t(R) * Wd * sizeof(float)));
              CK(cudaMemset(d_xm0, 0xff, size_t(R) * H * sizeof(float)));
              CK(cudaDeviceSynchronize());
              hc_moe_scatter_rmsnorm(d_sl, d_ew, K, d_in, d_srot, d_sexp, d_inj, d_wide, nullptr, d_rmsw, 1.f, 1e-6f,
                                     d_norm, R, C, H, Lm, true, true, nullptr, ahead);
              hc_up_mix_q8(d_act_m, up_m, d_norm, d_xm0, R, C, H, rk, Lm, true, true, nullptr, false);
              const Q8Rows q0 = read_q8(sc_m, R, H);

              CK(cuda_copy(d_wide, wide0_f.data(), size_t(R) * Wd * sizeof(float), cudaMemcpyHostToDevice));
              CK(cudaMemset(d_inv, 0xff, size_t(R) * C * sizeof(float)));
              CK(cudaMemset(d_xm1, 0xff, size_t(R) * H * sizeof(float)));
              CK(cudaDeviceSynchronize());
              hc_moe_scatter_rmsnorm(d_sl, d_ew, K, d_in, d_srot, d_sexp, d_inj, d_wide, nullptr, d_rmsw, 1.f, 1e-6f,
                                     nullptr, R, C, H, Lm, true, true, d_inv, ahead);
              hc_up_mix_q8(d_act_m, up_m, nullptr, d_xm1, R, C, H, rk, Lm, true, true, nullptr, false, d_wide, d_rmsw,
                           1.f, d_inv);
              const Q8Rows q1 = read_q8(sc_m, R, H);
              moe_skip_ok = moe_skip_ok && same_f32_bits(d_xm0, d_xm1, size_t(R) * H) && q0 == q1;
            }
        }
        check_flag(moe_skip_ok, "hc_moe_scatter_rmsnorm + hc_up_mix_q8 skip_norm (ahead, PDL) == hc_norm 0-ULP");
        for (void* p : std::initializer_list<void*>{d_act_m, d_up_bf, d_up_p, d_up_s, d_xm0, d_xm1}) CK(cudaFree(p));
      }
      for (float* p : {d_sl, d_ew, d_in, d_srot, d_sexp, d_inj, d_rmsw, d_x, d_wide, d_copy, d_norm, d_inv})
        CK(cudaFree(p));
      CK(cudaFree(sc_mem));
    }

    // 128-thread float4 vec4 kernels (k_hc_scatter_rmsnorm_vec4, k_hc_rmsnorm_spread_vec4,
    // k_hc_moe_scatter_rmsnorm_vec4) vs 512-thread scalar fallback (+1-float misaligned pointers) + Gate 1 float64
    // + Gate 4 R=1/4/8/16 row invariance + PDL Rule 5 write_late verification across all NormStage outputs.
    {
      auto copy_bytes = [](const void* p, size_t bytes) {
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> h(bytes);
        if (bytes) CK(cuda_copy(h.data(), p, bytes, cudaMemcpyDeviceToHost));
        return h;
      };
      auto up_pad1 = [](const Vec& v) {
        std::vector<float> f(v.size() + 1, 0.f);
        for (size_t i = 0; i < v.size(); ++i) f[i + 1] = float(v[i]);
        float* d = dev<float>(f.size());
        CK(cuda_copy(d, f.data(), f.size() * sizeof(float), cudaMemcpyHostToDevice));
        return d;
      };
      KernelOptions ko_pdl = opts(TL);
      ko_pdl.pdl = true;

      // 1) hc_scatter_rmsnorm: H = 512, 2048 (Qwen4, Cache=4), 2560 (Flash-Next, Cache=5), 4096 (Cache=8 boundary),
      //    4128 (Cache=8 + partial Q8 tail), 5632 (Cache=8 + full tail), 48 (H%4==0, !Q8), 50 (H%4!=0 fallback).
      struct ScatVec4Case {
        int streams, hidden;
      };
      const ScatVec4Case sc_cases[] = {
          {4, 512},  {4, 2048}, {4, 2560}, {2, 4096},
          {2, 4128}, {2, 5632}, {4, 48},   {4, 50},
      };
      for (const ScatVec4Case& scase : sc_cases) {
        const int sc_c = scase.streams, sc_h = scase.hidden, sc_w = sc_c * sc_h, sc_rmax = 16;
        const bool can_q8 = (sc_h % 32 == 0);
        seed("hc_scatter_rmsnorm_vec4", sc_c, sc_h);
        const Vec v_wide = randv(size_t(sc_rmax) * sc_w);
        const Vec v_x = randv(size_t(sc_rmax) * sc_h);
        const Vec v_inj = randv(size_t(sc_rmax) * sc_c, 0.5);
        const Vec v_w = randv(sc_w, 0.5);
        const std::vector<float> f_wide = as_f32(v_wide);

        auto* d_w = up(v_w);
        auto* d_x = up(v_x);
        auto* d_inj = up(v_inj);
        auto* d_wide_a = dev<float>(size_t(sc_rmax) * sc_w);
        auto* d_copy_a = dev<float>(size_t(sc_rmax) * sc_w);
        auto* d_norm_a = dev<float>(size_t(sc_rmax) * sc_w);
        auto* d_inv_a = dev<float>(size_t(sc_rmax) * sc_c);

        // +1-float misaligned buffers force the 512-thread scalar fallback kernels.
        auto* d_w_p1 = up_pad1(v_w);
        auto* d_x_p1 = up_pad1(v_x);
        auto* d_wide_p1 = dev<float>(size_t(sc_rmax) * sc_w + 1);
        auto* d_copy_p1 = dev<float>(size_t(sc_rmax) * sc_w + 1);
        auto* d_norm_p1 = dev<float>(size_t(sc_rmax) * sc_w + 1);
        auto* d_inv_b = dev<float>(size_t(sc_rmax) * sc_c);

        const size_t sc_b = scratch_bytes(sc_rmax, sc_w, true);
        auto* sc_mem_a = dev<uint8_t>(sc_b);
        auto* sc_mem_b = dev<uint8_t>(sc_b);
        const Scratch sc_a = scratch_in(sc_mem_a, sc_b, sc_rmax, sc_w, true);
        const Scratch sc_b_buf = scratch_in(sc_mem_b, sc_b, sc_rmax, sc_w, true);

        bool vec4_vs_scalar = true, gate4_ok = true;
        std::vector<uint8_t> r16_wide[2], r16_norm[2], r16_inv[2];
        Q8Rows r16_q8[2];

        for (const int rr : {16, 1, 4, 8}) {
          const size_t nw = size_t(rr) * sc_w;
          const size_t nw_b = nw * sizeof(float);
          const size_t inv_b = size_t(rr) * sc_c * sizeof(float);
          Launch La{0, &sc_a};
          Launch Lb{0, &sc_b_buf};
          if (rr == 4 || rr == 16) {
            La.opt = &ko_pdl;
            Lb.opt = &ko_pdl;
          }
          for (const int ds : {1, 0}) {
            const bool do_scat = (ds != 0);
            // (a) Plain (stage=false, q8=false) + wide_copy + inv_rms_out
            CK(cuda_copy(d_wide_a, f_wide.data(), nw_b, cudaMemcpyHostToDevice));
            CK(cuda_copy(d_wide_p1 + 1, f_wide.data(), nw_b, cudaMemcpyHostToDevice));
            CK(cudaMemset(d_copy_a, 0x5a, nw_b));
            CK(cudaMemset(d_copy_p1 + 1, 0x5a, nw_b));
            CK(cudaMemset(d_norm_a, 0xff, nw_b));
            CK(cudaMemset(d_norm_p1 + 1, 0xff, nw_b));
            CK(cudaMemset(d_inv_a, 0xff, inv_b));
            CK(cudaMemset(d_inv_b, 0xff, inv_b));
            hc_scatter_rmsnorm(do_scat ? d_x : nullptr, do_scat ? d_inj : nullptr, d_wide_a, d_copy_a, d_w, 1.f, 1e-6f,
                               d_norm_a, rr, sc_c, sc_h, La, false, false, d_inv_a);
            hc_scatter_rmsnorm(do_scat ? (d_x_p1 + 1) : nullptr, do_scat ? d_inj : nullptr, d_wide_p1 + 1,
                               d_copy_p1 + 1, d_w_p1 + 1, 1.f, 1e-6f, d_norm_p1 + 1, rr, sc_c, sc_h, Lb, false, false,
                               d_inv_b);
            const auto wb_a = copy_bytes(d_wide_a, nw_b), wb_b = copy_bytes(d_wide_p1 + 1, nw_b);
            const auto cb_a = copy_bytes(d_copy_a, nw_b), cb_b = copy_bytes(d_copy_p1 + 1, nw_b);
            const auto nb_a = copy_bytes(d_norm_a, nw_b), nb_b = copy_bytes(d_norm_p1 + 1, nw_b);
            const auto ib_a = copy_bytes(d_inv_a, inv_b), ib_b = copy_bytes(d_inv_b, inv_b);
            vec4_vs_scalar = vec4_vs_scalar && (wb_a == wb_b) && (cb_a == cb_b) && (nb_a == nb_b) && (ib_a == ib_b);
            if (rr == 16) {
              r16_wide[ds] = wb_a;
              r16_norm[ds] = nb_a;
              r16_inv[ds] = ib_a;
            } else {
              gate4_ok = gate4_ok && std::equal(wb_a.begin(), wb_a.end(), r16_wide[ds].begin()) &&
                         std::equal(nb_a.begin(), nb_a.end(), r16_norm[ds].begin()) &&
                         std::equal(ib_a.begin(), ib_a.end(), r16_inv[ds].begin());
            }

            // (b) Split3 (stage=true, q8=false, R <= 16) + o.also (hc_norm)
            CK(cuda_copy(d_wide_a, f_wide.data(), nw_b, cudaMemcpyHostToDevice));
            CK(cuda_copy(d_wide_p1 + 1, f_wide.data(), nw_b, cudaMemcpyHostToDevice));
            CK(cudaMemset(d_norm_a, 0xff, nw_b));
            CK(cudaMemset(d_norm_p1 + 1, 0xff, nw_b));
            for (int pl = 0; pl < 3; ++pl) {
              CK(cudaMemset(sc_a.plane(pl, rr, sc_w, "test"), 0x5a, nw * sizeof(bf16)));
              CK(cudaMemset(sc_b_buf.plane(pl, rr, sc_w, "test"), 0x5a, nw * sizeof(bf16)));
            }
            hc_scatter_rmsnorm(do_scat ? d_x : nullptr, do_scat ? d_inj : nullptr, d_wide_a, nullptr, d_w, 0.f, 1e-6f,
                               d_norm_a, rr, sc_c, sc_h, La, true, false, nullptr);
            hc_scatter_rmsnorm(do_scat ? (d_x_p1 + 1) : nullptr, do_scat ? d_inj : nullptr, d_wide_p1 + 1, nullptr,
                               d_w_p1 + 1, 0.f, 1e-6f, d_norm_p1 + 1, rr, sc_c, sc_h, Lb, true, false, nullptr);
            vec4_vs_scalar = vec4_vs_scalar && (copy_bytes(d_norm_a, nw_b) == copy_bytes(d_norm_p1 + 1, nw_b));
            for (int pl = 0; pl < 3; ++pl) {
              vec4_vs_scalar =
                  vec4_vs_scalar &&
                  (copy_bytes(sc_a.plane(pl, rr, sc_w, "test"), nw * sizeof(bf16)) ==
                   copy_bytes(sc_b_buf.plane(pl, rr, sc_w, "test"), nw * sizeof(bf16)));
            }

            // (c) Q8 (stage=true, q8=true): both hc_norm != nullptr (o.also) and hc_norm == nullptr (skip_norm)
            if (can_q8) {
              for (const bool with_norm : {true, false}) {
                CK(cuda_copy(d_wide_a, f_wide.data(), nw_b, cudaMemcpyHostToDevice));
                CK(cuda_copy(d_wide_p1 + 1, f_wide.data(), nw_b, cudaMemcpyHostToDevice));
                CK(cudaMemset(d_norm_a, 0xff, nw_b));
                CK(cudaMemset(d_norm_p1 + 1, 0xff, nw_b));
                CK(cudaMemset(d_inv_a, 0xff, inv_b));
                CK(cudaMemset(d_inv_b, 0xff, inv_b));
                poison_q8(sc_a, nw);
                poison_q8(sc_b_buf, nw);
                hc_scatter_rmsnorm(do_scat ? d_x : nullptr, do_scat ? d_inj : nullptr, d_wide_a, nullptr, d_w, 1.f,
                                   1e-6f, with_norm ? d_norm_a : nullptr, rr, sc_c, sc_h, La, true, true, d_inv_a);
                hc_scatter_rmsnorm(do_scat ? (d_x_p1 + 1) : nullptr, do_scat ? d_inj : nullptr, d_wide_p1 + 1, nullptr,
                                   d_w_p1 + 1, 1.f, 1e-6f, with_norm ? (d_norm_p1 + 1) : nullptr, rr, sc_c, sc_h, Lb,
                                   true, true, d_inv_b);
                const Q8Rows qa = q8_rows_of(sc_a, 0, rr, sc_w, true);
                const Q8Rows qb = q8_rows_of(sc_b_buf, 0, rr, sc_w, true);
                vec4_vs_scalar = vec4_vs_scalar && (qa == qb) &&
                                 (copy_bytes(d_wide_a, nw_b) == copy_bytes(d_wide_p1 + 1, nw_b)) &&
                                 (copy_bytes(d_inv_a, inv_b) == copy_bytes(d_inv_b, inv_b));
                if (with_norm) {
                  vec4_vs_scalar =
                      vec4_vs_scalar && (copy_bytes(d_norm_a, nw_b) == copy_bytes(d_norm_p1 + 1, nw_b));
                } else if (rr == 16) {
                  r16_q8[ds] = qa;
                } else {
                  gate4_ok = gate4_ok && std::equal(qa.q.begin(), qa.q.end(), r16_q8[ds].q.begin()) &&
                             std::memcmp(qa.d.data(), r16_q8[ds].d.data(), qa.d.size() * sizeof(float)) == 0 &&
                             std::memcmp(qa.sums.data(), r16_q8[ds].sums.data(), qa.sums.size() * sizeof(float)) == 0;
                }
              }
            }
          }
        }

        // Gate 1 float64 reference on R = 4, do_scat = true (verifies vec4 / scalar against float64).
        {
          const int rr = 4;
          const size_t nw = size_t(rr) * sc_w;
          CK(cuda_copy(d_wide_a, f_wide.data(), nw * sizeof(float), cudaMemcpyHostToDevice));
          hc_scatter_rmsnorm(d_x, d_inj, d_wide_a, nullptr, d_w, 1.f, 1e-6f, d_norm_a, rr, sc_c, sc_h, TL, false,
                             false, nullptr);
          Vec ref_wide(v_wide.begin(), v_wide.begin() + std::ptrdiff_t(nw)), ref_norm(nw, 0.0);
          for (int r = 0; r < rr; ++r)
            for (int c = 0; c < sc_c; ++c) {
              const double g = 2.0 * ops::sigmoid(v_inj[size_t(r) * sc_c + c] / sc_c);
              for (int i = 0; i < sc_h; ++i)
                ref_wide[(size_t(r) * sc_c + c) * sc_h + i] += g * v_x[size_t(r) * sc_h + i];
              ops::rmsnorm(&ref_wide[(size_t(r) * sc_c + c) * sc_h], &v_w[size_t(c) * sc_h], sc_h, 1e-6, 1.0,
                           &ref_norm[(size_t(r) * sc_c + c) * sc_h]);
            }
          const std::string stag =
              "hc_scatter_rmsnorm vec4(C=" + std::to_string(sc_c) + ",H=" + std::to_string(sc_h) + ")";
          expect(stag + " wide vs float64", down(d_wide_a, nw), ref_wide, 1e-6);
          expect(stag + " norm vs float64", down(d_norm_a, nw), ref_norm, 1e-5);
          check_flag(vec4_vs_scalar, stag + " == 512-thread scalar (0-ULP)");
          check_flag(gate4_ok, stag + " Gate 4 R=1,4,8 == R=16 (0-ULP)");
        }

        for (void* p : std::initializer_list<void*>{d_w, d_x, d_inj, d_wide_a, d_copy_a, d_norm_a, d_inv_a, d_w_p1,
                                                    d_x_p1, d_wide_p1, d_copy_p1, d_norm_p1, d_inv_b, sc_mem_a,
                                                    sc_mem_b})
          CK(cudaFree(p));
      }

      // 2) hc_scatter_rmsnorm wide/prefill stages (R = 17, H = 4128 > kHcRowMaxHidden so k_hc_scatter_rmsnorm_vec4<S, 8>
      //    runs directly for HiOnly, F32, and wide-round Q8, with do_scat in {false, true}) vs 512-thread scalar.
      {
        const int sc_r = 17, sc_c = 2, sc_h = 4128, sc_w = sc_c * sc_h;
        seed("hc_scatter_rmsnorm_vec4_wide", sc_r, sc_h);
        const Vec v_wide = randv(size_t(sc_r) * sc_w), v_x = randv(size_t(sc_r) * sc_h);
        const Vec v_inj = randv(size_t(sc_r) * sc_c, 0.5), v_w = randv(sc_w, 0.5);
        const std::vector<float> f_wide = as_f32(v_wide);
        const size_t nw = size_t(sc_r) * sc_w, nw_b = nw * sizeof(float);

        auto* d_w = up(v_w);
        auto* d_x = up(v_x);
        auto* d_inj = up(v_inj);
        auto* d_wide_a = dev<float>(nw);
        auto* d_norm_a = dev<float>(nw);
        auto* d_w_p1 = up_pad1(v_w);
        auto* d_x_p1 = up_pad1(v_x);
        auto* d_wide_p1 = dev<float>(nw + 1);
        auto* d_norm_p1 = dev<float>(nw + 1);

        ScratchRoom room{};
        room.round_q8 = nw;
        const size_t sb_hi = scratch_bytes(sc_r, sc_w, true, false, true, true, kPlanesStaged, room);
        const size_t sb_f32 = scratch_bytes(sc_r, sc_w, true, true);
        auto* m_hi_a = dev<uint8_t>(sb_hi);
        auto* m_hi_b = dev<uint8_t>(sb_hi);
        auto* m_f32_a = dev<uint8_t>(sb_f32);
        auto* m_f32_b = dev<uint8_t>(sb_f32);
        const Scratch s_hi_a = scratch_in(m_hi_a, sb_hi, sc_r, sc_w, true, false, kPlanesStaged, room);
        const Scratch s_hi_b = scratch_in(m_hi_b, sb_hi, sc_r, sc_w, true, false, kPlanesStaged, room);
        const Scratch s_f32_a = scratch_in(m_f32_a, sb_f32, sc_r, sc_w, true, true);
        const Scratch s_f32_b = scratch_in(m_f32_b, sb_f32, sc_r, sc_w, true, true);

        bool wide_ok = true;
        for (const bool do_scat : {true, false}) {
          // HiOnly (abuf)
          Launch La{0, &s_hi_a}, Lb{0, &s_hi_b};
          CK(cuda_copy(d_wide_a, f_wide.data(), nw_b, cudaMemcpyHostToDevice));
          CK(cuda_copy(d_wide_p1 + 1, f_wide.data(), nw_b, cudaMemcpyHostToDevice));
          CK(cudaMemset(s_hi_a.abuf, 0x5a, nw * sizeof(bf16)));
          CK(cudaMemset(s_hi_b.abuf, 0x5a, nw * sizeof(bf16)));
          CK(cudaMemset(d_norm_a, 0xff, nw_b));
          CK(cudaMemset(d_norm_p1 + 1, 0xff, nw_b));
          hc_scatter_rmsnorm(do_scat ? d_x : nullptr, do_scat ? d_inj : nullptr, d_wide_a, nullptr, d_w, 1.f, 1e-6f,
                             d_norm_a, sc_r, sc_c, sc_h, La, true, false, nullptr);
          hc_scatter_rmsnorm(do_scat ? (d_x_p1 + 1) : nullptr, do_scat ? d_inj : nullptr, d_wide_p1 + 1, nullptr,
                             d_w_p1 + 1, 1.f, 1e-6f, d_norm_p1 + 1, sc_r, sc_c, sc_h, Lb, true, false, nullptr);
          wide_ok = wide_ok && (copy_bytes(s_hi_a.abuf, nw * sizeof(bf16)) ==
                                copy_bytes(s_hi_b.abuf, nw * sizeof(bf16))) &&
                    (copy_bytes(d_norm_a, nw_b) == copy_bytes(d_norm_p1 + 1, nw_b));

          // F32 (af32)
          Launch Lfa{0, &s_f32_a}, Lfb{0, &s_f32_b};
          CK(cuda_copy(d_wide_a, f_wide.data(), nw_b, cudaMemcpyHostToDevice));
          CK(cuda_copy(d_wide_p1 + 1, f_wide.data(), nw_b, cudaMemcpyHostToDevice));
          CK(cudaMemset(s_f32_a.af32, 0x5a, nw_b));
          CK(cudaMemset(s_f32_b.af32, 0x5a, nw_b));
          hc_scatter_rmsnorm(do_scat ? d_x : nullptr, do_scat ? d_inj : nullptr, d_wide_a, nullptr, d_w, 1.f, 1e-6f,
                             nullptr, sc_r, sc_c, sc_h, Lfa, true, false, nullptr);
          hc_scatter_rmsnorm(do_scat ? (d_x_p1 + 1) : nullptr, do_scat ? d_inj : nullptr, d_wide_p1 + 1, nullptr,
                             d_w_p1 + 1, 1.f, 1e-6f, nullptr, sc_r, sc_c, sc_h, Lfb, true, false, nullptr);
          wide_ok = wide_ok && (copy_bytes(s_f32_a.af32, nw_b) == copy_bytes(s_f32_b.af32, nw_b));

          // Wide-round Q8 (L.round_rows = true -> round_q8_at + q8_sums on R = 17)
          La.round_rows = true;
          Lb.round_rows = true;
          CK(cuda_copy(d_wide_a, f_wide.data(), nw_b, cudaMemcpyHostToDevice));
          CK(cuda_copy(d_wide_p1 + 1, f_wide.data(), nw_b, cudaMemcpyHostToDevice));
          poison_q8(s_hi_a, nw);
          poison_q8(s_hi_b, nw);
          hc_scatter_rmsnorm(do_scat ? d_x : nullptr, do_scat ? d_inj : nullptr, d_wide_a, nullptr, d_w, 1.f, 1e-6f,
                             nullptr, sc_r, sc_c, sc_h, La, true, true, nullptr);
          hc_scatter_rmsnorm(do_scat ? (d_x_p1 + 1) : nullptr, do_scat ? d_inj : nullptr, d_wide_p1 + 1, nullptr,
                             d_w_p1 + 1, 1.f, 1e-6f, nullptr, sc_r, sc_c, sc_h, Lb, true, true, nullptr);
          wide_ok = wide_ok && (q8_rows_of(s_hi_a, 0, sc_r, sc_w, true) == q8_rows_of(s_hi_b, 0, sc_r, sc_w, true));
        }
        check_flag(wide_ok, "hc_scatter_rmsnorm vec4(R=17,H=4128) HiOnly/F32/wideQ8 == scalar (0-ULP)");
        for (void* p : std::initializer_list<void*>{d_w, d_x, d_inj, d_wide_a, d_norm_a, d_w_p1, d_x_p1, d_wide_p1,
                                                    d_norm_p1, m_hi_a, m_hi_b, m_f32_a, m_f32_b})
          CK(cudaFree(p));
      }

      // 3) Individual pointer misalignment fallbacks + PDL Rule 5 write_late test for hc_scatter_rmsnorm (H=2048).
      {
        const int pr = 4, pc = 4, ph = 2048, pw = pc * ph;
        seed("hc_scatter_rmsnorm_vec4_pdl", pr, ph);
        const Vec v_wide = randv(size_t(pr) * pw), v_x = randv(size_t(pr) * ph);
        const Vec v_inj = randv(size_t(pr) * pc, 0.5), v_w = randv(pw, 0.5);
        const std::vector<float> f_wide = as_f32(v_wide);
        const size_t nw = size_t(pr) * pw, nw_b = nw * sizeof(float), nx_b = size_t(pr) * ph * sizeof(float),
                     ni_b = size_t(pr) * pc * sizeof(float);
        auto* d_w = up(v_w);
        auto* d_x = up(v_x);
        auto* d_inj = up(v_inj);
        auto* d_wide_src = up(v_wide);
        auto* d_wide_ref = up(v_wide);
        auto* d_copy_ref = dev<float>(nw);
        auto* d_norm_ref = dev<float>(nw);
        auto* d_inv_ref = dev<float>(size_t(pr) * pc);
        const size_t sc_b = scratch_bytes(pr, pw, true);
        auto* sc_m0 = dev<uint8_t>(sc_b);
        auto* sc_m1 = dev<uint8_t>(sc_b);
        const Scratch sc0 = scratch_in(sc_m0, sc_b, pr, pw, true);
        const Scratch sc1 = scratch_in(sc_m1, sc_b, pr, pw, true);
        Launch L0{0, &sc0};
        hc_scatter_rmsnorm(d_x, d_inj, d_wide_ref, d_copy_ref, d_w, 1.f, 1e-6f, d_norm_ref, pr, pc, ph, L0, true, true,
                           d_inv_ref);
        const Q8Rows q_ref = q8_rows_of(sc0, 0, pr, pw, true);
        const auto w_ref_b = copy_bytes(d_wide_ref, nw_b), c_ref_b = copy_bytes(d_copy_ref, nw_b),
                   n_ref_b = copy_bytes(d_norm_ref, nw_b), i_ref_b = copy_bytes(d_inv_ref, ni_b);

        // Single-pointer +1 float misalignment on each pointer in turn (x_scat, wide_copy, w, hc_norm).
        auto* d_w_p1 = up_pad1(v_w);
        auto* d_x_p1 = up_pad1(v_x);
        auto* d_wide_t = dev<float>(nw);
        auto* d_copy_p1 = dev<float>(nw + 1);
        auto* d_norm_p1 = dev<float>(nw + 1);
        auto* d_inv_t = dev<float>(size_t(pr) * pc);
        bool mis_ok = true;
        for (int which = 0; which < 4; ++which) {
          CK(cuda_copy(d_wide_t, f_wide.data(), nw_b, cudaMemcpyHostToDevice));
          CK(cudaMemset(d_copy_p1, 0x5a, (nw + 1) * sizeof(float)));
          CK(cudaMemset(d_norm_p1, 0xff, (nw + 1) * sizeof(float)));
          poison_q8(sc1, nw);
          Launch Lt{0, &sc1};
          float* cp = (which == 1) ? (d_copy_p1 + 1) : d_copy_p1;
          float* np = (which == 3) ? (d_norm_p1 + 1) : d_norm_p1;
          hc_scatter_rmsnorm(which == 0 ? (d_x_p1 + 1) : d_x, d_inj, d_wide_t, cp, which == 2 ? (d_w_p1 + 1) : d_w, 1.f,
                             1e-6f, np, pr, pc, ph, Lt, true, true, d_inv_t);
          mis_ok = mis_ok && (copy_bytes(d_wide_t, nw_b) == w_ref_b) && (copy_bytes(cp, nw_b) == c_ref_b) &&
                   (copy_bytes(np, nw_b) == n_ref_b) && (copy_bytes(d_inv_t, ni_b) == i_ref_b) &&
                   (q8_rows_of(sc1, 0, pr, pw, true) == q_ref);
        }
        check_flag(mis_ok, "hc_scatter_rmsnorm single-ptr misaligned fallback == vec4 (0-ULP)");

        // PDL Rule 5 write_late check (both scattered vec4 and no-scatter spread vec4).
        auto* d_x_late = dev<float>(size_t(pr) * ph);
        auto* d_inj_late = dev<float>(size_t(pr) * pc);
        auto* d_wide_late = dev<float>(nw);
        auto* d_norm_ns = dev<float>(nw);
        auto* d_inv_ns = dev<float>(size_t(pr) * pc);
        hc_scatter_rmsnorm(nullptr, nullptr, d_wide_src, nullptr, d_w, 1.f, 1e-6f, d_norm_ns, pr, pc, ph, L0, true,
                           true, d_inv_ns);
        const Q8Rows q_ns_ref = q8_rows_of(sc0, 0, pr, pw, true);
        const auto n_ns_ref = copy_bytes(d_norm_ns, nw_b), i_ns_ref = copy_bytes(d_inv_ns, ni_b);

        cudaStream_t lst = late_stream();
        Launch Llate{lst, &sc1};
        Llate.opt = &ko_pdl;
        poison_q8(sc1, nw);
        CK(cudaMemset(d_copy_p1, 0x5a, nw_b));
        CK(cudaMemset(d_norm_p1, 0xff, nw_b));
        const LateSpan scat_spans[3] = {{d_x_late, d_x, nx_b}, {d_inj_late, d_inj, ni_b}, {d_wide_late, d_wide_src, nw_b}};
        write_late(scat_spans, 3, lst);
        hc_scatter_rmsnorm(d_x_late, d_inj_late, d_wide_late, d_copy_p1, d_w, 1.f, 1e-6f, d_norm_p1, pr, pc, ph, Llate,
                           true, true, d_inv_t);
        const bool pdl_scat_ok = (copy_bytes(d_wide_late, nw_b) == w_ref_b) &&
                                 (copy_bytes(d_copy_p1, nw_b) == c_ref_b) &&
                                 (copy_bytes(d_norm_p1, nw_b) == n_ref_b) && (copy_bytes(d_inv_t, ni_b) == i_ref_b) &&
                                 (q8_rows_of(sc1, 0, pr, pw, true) == q_ref);

        poison_q8(sc1, nw);
        CK(cudaMemset(d_norm_p1, 0xff, nw_b));
        const LateSpan ns_span[1] = {{d_wide_late, d_wide_src, nw_b}};
        write_late(ns_span, 1, lst);
        hc_scatter_rmsnorm(nullptr, nullptr, d_wide_late, nullptr, d_w, 1.f, 1e-6f, d_norm_p1, pr, pc, ph, Llate, true,
                           true, d_inv_t);
        const bool pdl_ns_ok = (copy_bytes(d_norm_p1, nw_b) == n_ns_ref) && (copy_bytes(d_inv_t, ni_b) == i_ns_ref) &&
                               (q8_rows_of(sc1, 0, pr, pw, true) == q_ns_ref);
        check_flag(pdl_scat_ok && pdl_ns_ok, "hc_scatter_rmsnorm vec4 PDL write_late (scatter & spread) 0-ULP");

        for (void* p : std::initializer_list<void*>{d_w, d_x, d_inj, d_wide_src, d_wide_ref, d_copy_ref, d_norm_ref,
                                                    d_inv_ref, sc_m0, sc_m1, d_w_p1, d_x_p1, d_wide_t, d_copy_p1,
                                                    d_norm_p1, d_inv_t, d_x_late, d_inj_late, d_wide_late, d_norm_ns,
                                                    d_inv_ns})
          CK(cudaFree(p));
      }

      // 4) hc_moe_scatter_rmsnorm 128-thread vec4 (zero s_x[2048]) vs 512-thread scalar fallback (+1-float
      //    misaligned wide/wide_copy/w/hc_norm) + Gate 1 float64 + Gate 4 R=1/4/8/16 + PDL Rule 5 write_late.
      struct MoeVec4Case {
        int streams, hidden, top_k;
        bool zero_shared;
      };
      const MoeVec4Case moe_cases[] = {
          {4, 32, 3, false},    // partial single stripe, odd top_k
          {4, 48, 7, false},    // H%4==0, H%32!=0 (!Q8), odd top_k
          {4, 512, 1, false},   // single full stripe, top_k=1 (pure odd tail)
          {4, 2048, 8, false},  // Qwen4-35B-A3B exact shape
          {4, 2048, 5, false},  // Qwen4 width, odd top_k=5
          {4, 2048, 8, true},   // zero shared_router & shared_expert edge case
      };
      for (const MoeVec4Case& mc : moe_cases) {
        const int c_n = mc.streams, h_n = mc.hidden, k_n = mc.top_k, w_n = c_n * h_n, rmax = 16;
        const bool can_q8 = (h_n % 32 == 0);
        seed("hc_moe_scatter_rmsnorm_vec4", c_n, h_n, k_n, int(mc.zero_shared));
        const Vec v_sl = randv(size_t(rmax) * k_n * h_n);
        const Vec v_ew = randv(size_t(rmax) * k_n, 0.25);
        const Vec v_in = randv(size_t(rmax) * h_n);
        const Vec v_srot = mc.zero_shared ? Vec(size_t(h_n), 0.0) : randv(h_n, 0.25);
        const Vec v_sexp = mc.zero_shared ? Vec(size_t(rmax) * h_n, 0.0) : randv(size_t(rmax) * h_n);
        const Vec v_wide = randv(size_t(rmax) * w_n);
        const Vec v_inj = randv(size_t(rmax) * c_n, 0.5);
        const Vec v_w = randv(w_n, 0.5);
        const std::vector<float> f_wide = as_f32(v_wide);

        auto* d_sl = up(v_sl);
        auto* d_ew = up(v_ew);
        auto* d_in = up(v_in);
        auto* d_srot = up(v_srot);
        auto* d_sexp = up(v_sexp);
        auto* d_inj = up(v_inj);
        auto* d_w = up(v_w);
        auto* d_wide_a = dev<float>(size_t(rmax) * w_n);
        auto* d_copy_a = dev<float>(size_t(rmax) * w_n);
        auto* d_norm_a = dev<float>(size_t(rmax) * w_n);
        auto* d_inv_a = dev<float>(size_t(rmax) * c_n);

        // +1-float misaligned wide/wide_copy/w/hc_norm force the 512-thread scalar k_hc_moe_scatter_rmsnorm<AHEAD>.
        auto* d_w_p1 = up_pad1(v_w);
        auto* d_wide_p1 = dev<float>(size_t(rmax) * w_n + 1);
        auto* d_copy_p1 = dev<float>(size_t(rmax) * w_n + 1);
        auto* d_norm_p1 = dev<float>(size_t(rmax) * w_n + 1);
        auto* d_inv_b = dev<float>(size_t(rmax) * c_n);

        const size_t sc_b = scratch_bytes(rmax, w_n, true);
        auto* sc_ma = dev<uint8_t>(sc_b);
        auto* sc_mb = dev<uint8_t>(sc_b);
        const Scratch sc_a = scratch_in(sc_ma, sc_b, rmax, w_n, true);
        const Scratch sc_b_buf = scratch_in(sc_mb, sc_b, rmax, w_n, true);

        bool vec4_vs_scalar = true, gate4_ok = true;
        std::vector<uint8_t> r16_wide, r16_norm, r16_inv;
        Q8Rows r16_q8;

        for (const int rr : {16, 1, 4, 8}) {
          const size_t nw = size_t(rr) * w_n, nw_b = nw * sizeof(float);
          const size_t inv_b = size_t(rr) * c_n * sizeof(float);
          for (const bool ahead : {false, true}) {
            const std::vector<bool> pdl_modes =
                (h_n == 2048 && k_n == 8 && !mc.zero_shared) ? std::vector<bool>{false, true}
                                                             : std::vector<bool>{rr == 4 || rr == 16};
            for (const bool pdl : pdl_modes) {
              Launch La{0, &sc_a}, Lb{0, &sc_b_buf};
              if (pdl) {
                La.opt = &ko_pdl;
                Lb.opt = &ko_pdl;
              }
              // (a) Plain (stage=false, q8=false) + wide_copy + inv_rms_out
              CK(cuda_copy(d_wide_a, f_wide.data(), nw_b, cudaMemcpyHostToDevice));
              CK(cuda_copy(d_wide_p1 + 1, f_wide.data(), nw_b, cudaMemcpyHostToDevice));
              CK(cudaMemset(d_copy_a, 0x5a, nw_b));
              CK(cudaMemset(d_copy_p1 + 1, 0x5a, nw_b));
              CK(cudaMemset(d_norm_a, 0xff, nw_b));
              CK(cudaMemset(d_norm_p1 + 1, 0xff, nw_b));
              CK(cudaMemset(d_inv_a, 0xff, inv_b));
              CK(cudaMemset(d_inv_b, 0xff, inv_b));
              CK(cudaDeviceSynchronize());
              hc_moe_scatter_rmsnorm(d_sl, d_ew, k_n, d_in, d_srot, d_sexp, d_inj, d_wide_a, d_copy_a, d_w, 1.f, 1e-6f,
                                     d_norm_a, rr, c_n, h_n, La, false, false, d_inv_a, ahead);
              hc_moe_scatter_rmsnorm(d_sl, d_ew, k_n, d_in, d_srot, d_sexp, d_inj, d_wide_p1 + 1, d_copy_p1 + 1,
                                     d_w_p1 + 1, 1.f, 1e-6f, d_norm_p1 + 1, rr, c_n, h_n, Lb, false, false, d_inv_b,
                                     ahead);
              const auto wb_a = copy_bytes(d_wide_a, nw_b), wb_b = copy_bytes(d_wide_p1 + 1, nw_b);
              const auto cb_a = copy_bytes(d_copy_a, nw_b), cb_b = copy_bytes(d_copy_p1 + 1, nw_b);
              const auto nb_a = copy_bytes(d_norm_a, nw_b), nb_b = copy_bytes(d_norm_p1 + 1, nw_b);
              const auto ib_a = copy_bytes(d_inv_a, inv_b), ib_b = copy_bytes(d_inv_b, inv_b);
              vec4_vs_scalar = vec4_vs_scalar && (wb_a == wb_b) && (cb_a == cb_b) && (nb_a == nb_b) && (ib_a == ib_b);
              if (rr == 16 && !ahead && !pdl) {
                r16_wide = wb_a;
                r16_norm = nb_a;
                r16_inv = ib_a;
              } else if (rr == 16 && r16_wide.empty()) {
                r16_wide = wb_a;
                r16_norm = nb_a;
                r16_inv = ib_a;
              } else {
                gate4_ok = gate4_ok && std::equal(wb_a.begin(), wb_a.end(), r16_wide.begin()) &&
                           std::equal(nb_a.begin(), nb_a.end(), r16_norm.begin()) &&
                           std::equal(ib_a.begin(), ib_a.end(), r16_inv.begin());
              }

              // (b) Split3 (stage=true, q8=false) + hc_norm (o.also)
              CK(cuda_copy(d_wide_a, f_wide.data(), nw_b, cudaMemcpyHostToDevice));
              CK(cuda_copy(d_wide_p1 + 1, f_wide.data(), nw_b, cudaMemcpyHostToDevice));
              CK(cudaMemset(d_norm_a, 0xff, nw_b));
              CK(cudaMemset(d_norm_p1 + 1, 0xff, nw_b));
              for (int pl = 0; pl < 3; ++pl) {
                CK(cudaMemset(sc_a.plane(pl, rr, w_n, "test"), 0x5a, nw * sizeof(bf16)));
                CK(cudaMemset(sc_b_buf.plane(pl, rr, w_n, "test"), 0x5a, nw * sizeof(bf16)));
              }
              CK(cudaDeviceSynchronize());
              hc_moe_scatter_rmsnorm(d_sl, d_ew, k_n, d_in, d_srot, d_sexp, d_inj, d_wide_a, nullptr, d_w, 0.f, 1e-6f,
                                     d_norm_a, rr, c_n, h_n, La, true, false, nullptr, ahead);
              hc_moe_scatter_rmsnorm(d_sl, d_ew, k_n, d_in, d_srot, d_sexp, d_inj, d_wide_p1 + 1, nullptr, d_w_p1 + 1,
                                     0.f, 1e-6f, d_norm_p1 + 1, rr, c_n, h_n, Lb, true, false, nullptr, ahead);
              vec4_vs_scalar = vec4_vs_scalar && (copy_bytes(d_norm_a, nw_b) == copy_bytes(d_norm_p1 + 1, nw_b));
              for (int pl = 0; pl < 3; ++pl) {
                vec4_vs_scalar =
                    vec4_vs_scalar &&
                    (copy_bytes(sc_a.plane(pl, rr, w_n, "test"), nw * sizeof(bf16)) ==
                     copy_bytes(sc_b_buf.plane(pl, rr, w_n, "test"), nw * sizeof(bf16)));
              }

              // (c) Q8 (stage=true, q8=true): both hc_norm != nullptr and hc_norm == nullptr (skip_norm)
              if (can_q8) {
                for (const bool with_norm : {true, false}) {
                  CK(cuda_copy(d_wide_a, f_wide.data(), nw_b, cudaMemcpyHostToDevice));
                  CK(cuda_copy(d_wide_p1 + 1, f_wide.data(), nw_b, cudaMemcpyHostToDevice));
                  CK(cudaMemset(d_norm_a, 0xff, nw_b));
                  CK(cudaMemset(d_norm_p1 + 1, 0xff, nw_b));
                  CK(cudaMemset(d_inv_a, 0xff, inv_b));
                  CK(cudaMemset(d_inv_b, 0xff, inv_b));
                  poison_q8(sc_a, nw);
                  poison_q8(sc_b_buf, nw);
                  CK(cudaDeviceSynchronize());
                  hc_moe_scatter_rmsnorm(d_sl, d_ew, k_n, d_in, d_srot, d_sexp, d_inj, d_wide_a, nullptr, d_w, 1.f,
                                         1e-6f, with_norm ? d_norm_a : nullptr, rr, c_n, h_n, La, true, true, d_inv_a,
                                         ahead);
                  hc_moe_scatter_rmsnorm(d_sl, d_ew, k_n, d_in, d_srot, d_sexp, d_inj, d_wide_p1 + 1, nullptr,
                                         d_w_p1 + 1, 1.f, 1e-6f, with_norm ? (d_norm_p1 + 1) : nullptr, rr, c_n, h_n,
                                         Lb, true, true, d_inv_b, ahead);
                  const Q8Rows qa = q8_rows_of(sc_a, 0, rr, w_n, true);
                  const Q8Rows qb = q8_rows_of(sc_b_buf, 0, rr, w_n, true);
                  vec4_vs_scalar = vec4_vs_scalar && (qa == qb) &&
                                   (copy_bytes(d_wide_a, nw_b) == copy_bytes(d_wide_p1 + 1, nw_b)) &&
                                   (copy_bytes(d_inv_a, inv_b) == copy_bytes(d_inv_b, inv_b));
                  if (with_norm) {
                    vec4_vs_scalar =
                        vec4_vs_scalar && (copy_bytes(d_norm_a, nw_b) == copy_bytes(d_norm_p1 + 1, nw_b));
                  } else if (rr == 16 && r16_q8.q.empty()) {
                    r16_q8 = qa;
                  } else if (!r16_q8.q.empty()) {
                    gate4_ok = gate4_ok && std::equal(qa.q.begin(), qa.q.end(), r16_q8.q.begin()) &&
                               std::memcmp(qa.d.data(), r16_q8.d.data(), qa.d.size() * sizeof(float)) == 0 &&
                               std::memcmp(qa.sums.data(), r16_q8.sums.data(), qa.sums.size() * sizeof(float)) == 0;
                  }
                }
              }
            }
          }
        }

        // Gate 1 float64 reference on R = 4.
        {
          const int rr = 4;
          const size_t nw = size_t(rr) * w_n;
          CK(cuda_copy(d_wide_a, f_wide.data(), nw * sizeof(float), cudaMemcpyHostToDevice));
          hc_moe_scatter_rmsnorm(d_sl, d_ew, k_n, d_in, d_srot, d_sexp, d_inj, d_wide_a, nullptr, d_w, 1.f, 1e-6f,
                                 d_norm_a, rr, c_n, h_n, TL, false, false, nullptr, false);
          Vec ref_wide(v_wide.begin(), v_wide.begin() + std::ptrdiff_t(nw)), ref_norm(nw, 0.0);
          for (int r = 0; r < rr; ++r) {
            double dot = 0.0;
            for (int i = 0; i < h_n; ++i) dot += v_in[size_t(r) * h_n + i] * v_srot[i];
            const double gate = ops::sigmoid(dot);
            Vec x_moe(size_t(h_n), 0.0);
            for (int i = 0; i < h_n; ++i) {
              double sum = 0.0;
              for (int k = 0; k < k_n; ++k)
                sum += v_ew[size_t(r) * k_n + k] * v_sl[(size_t(r) * k_n + k) * h_n + i];
              x_moe[i] = sum + gate * v_sexp[size_t(r) * h_n + i];
            }
            for (int c = 0; c < c_n; ++c) {
              const double g = 2.0 * ops::sigmoid(v_inj[size_t(r) * c_n + c] / c_n);
              for (int i = 0; i < h_n; ++i)
                ref_wide[(size_t(r) * c_n + c) * h_n + i] += g * x_moe[i];
              ops::rmsnorm(&ref_wide[(size_t(r) * c_n + c) * h_n], &v_w[size_t(c) * h_n], h_n, 1e-6, 1.0,
                           &ref_norm[(size_t(r) * c_n + c) * h_n]);
            }
          }
          const std::string mtag = "hc_moe_scatter_rmsnorm vec4(H=" + std::to_string(h_n) + ",K=" +
                                   std::to_string(k_n) + (mc.zero_shared ? ",zero_sh" : "") + ")";
          expect(mtag + " wide vs float64", down(d_wide_a, nw), ref_wide, 1e-5);
          expect(mtag + " norm vs float64", down(d_norm_a, nw), ref_norm, 1e-5);
          check_flag(vec4_vs_scalar, mtag + " == 512-thread scalar (0-ULP)");
          check_flag(gate4_ok, mtag + " Gate 4 R=1,4,8 == R=16 (0-ULP)");
        }

        // PDL Rule 5 write_late verification on Qwen4 shape (H=2048, K=8, non-zero shared):
        // AHEAD=false poisons all 6 producer buffers; AHEAD=true poisons down_buf + shared_expert.
        if (h_n == 2048 && k_n == 8 && !mc.zero_shared) {
          const int pr = 4;
          const size_t nw = size_t(pr) * w_n, nw_b = nw * sizeof(float);
          const size_t nsl_b = size_t(pr) * k_n * h_n * sizeof(float);
          const size_t new_b = size_t(pr) * k_n * sizeof(float);
          const size_t nin_b = size_t(pr) * h_n * sizeof(float);
          const size_t ninj_b = size_t(pr) * c_n * sizeof(float);
          auto* d_wide_src = up(Vec(v_wide.begin(), v_wide.begin() + std::ptrdiff_t(nw)));
          auto* d_sl_l = dev<float>(size_t(pr) * k_n * h_n);
          auto* d_ew_l = dev<float>(size_t(pr) * k_n);
          auto* d_in_l = dev<float>(size_t(pr) * h_n);
          auto* d_sexp_l = dev<float>(size_t(pr) * h_n);
          auto* d_inj_l = dev<float>(size_t(pr) * c_n);
          auto* d_wide_l = dev<float>(nw);

          Launch Lref{0, &sc_a};
          CK(cuda_copy(d_wide_a, f_wide.data(), nw_b, cudaMemcpyHostToDevice));
          CK(cudaMemset(d_copy_a, 0x5a, nw_b));
          CK(cudaMemset(d_norm_a, 0xff, nw_b));
          poison_q8(sc_a, nw);
          hc_moe_scatter_rmsnorm(d_sl, d_ew, k_n, d_in, d_srot, d_sexp, d_inj, d_wide_a, d_copy_a, d_w, 1.f, 1e-6f,
                                 d_norm_a, pr, c_n, h_n, Lref, true, true, d_inv_a, false);
          const Q8Rows q_ref = q8_rows_of(sc_a, 0, pr, w_n, true);
          const auto w_ref_b = copy_bytes(d_wide_a, nw_b), c_ref_b = copy_bytes(d_copy_a, nw_b),
                     n_ref_b = copy_bytes(d_norm_a, nw_b), i_ref_b = copy_bytes(d_inv_a, ninj_b);

          cudaStream_t lst = late_stream();
          Launch Llate{lst, &sc_b_buf};
          Llate.opt = &ko_pdl;
          bool pdl_moe_ok = true;
          for (const bool ahead : {false, true}) {
            poison_q8(sc_b_buf, nw);
            CK(cudaMemset(d_copy_a, 0x5a, nw_b));
            CK(cudaMemset(d_norm_a, 0xff, nw_b));
            CK(cudaMemset(d_inv_b, 0xff, ninj_b));
            if (!ahead) {
              const LateSpan spans[6] = {{d_sl_l, d_sl, nsl_b},     {d_ew_l, d_ew, new_b},
                                         {d_in_l, d_in, nin_b},     {d_sexp_l, d_sexp, nin_b},
                                         {d_inj_l, d_inj, ninj_b},  {d_wide_l, d_wide_src, nw_b}};
              write_late(spans, 6, lst);
            } else {
              CK(cuda_copy(d_ew_l, d_ew, new_b, cudaMemcpyDeviceToDevice));
              CK(cuda_copy(d_in_l, d_in, nin_b, cudaMemcpyDeviceToDevice));
              CK(cuda_copy(d_inj_l, d_inj, ninj_b, cudaMemcpyDeviceToDevice));
              CK(cuda_copy(d_wide_l, d_wide_src, nw_b, cudaMemcpyDeviceToDevice));
              const LateSpan spans[2] = {{d_sl_l, d_sl, nsl_b}, {d_sexp_l, d_sexp, nin_b}};
              write_late(spans, 2, lst);
            }
            hc_moe_scatter_rmsnorm(d_sl_l, d_ew_l, k_n, d_in_l, d_srot, d_sexp_l, d_inj_l, d_wide_l, d_copy_a, d_w, 1.f,
                                   1e-6f, d_norm_a, pr, c_n, h_n, Llate, true, true, d_inv_b, ahead);
            pdl_moe_ok = pdl_moe_ok && (copy_bytes(d_wide_l, nw_b) == w_ref_b) &&
                         (copy_bytes(d_copy_a, nw_b) == c_ref_b) && (copy_bytes(d_norm_a, nw_b) == n_ref_b) &&
                         (copy_bytes(d_inv_b, ninj_b) == i_ref_b) && (q8_rows_of(sc_b_buf, 0, pr, w_n, true) == q_ref);
          }
          check_flag(pdl_moe_ok, "hc_moe_scatter_rmsnorm vec4 PDL write_late (ahead=0,1) 0-ULP");
          for (void* p : std::initializer_list<void*>{d_wide_src, d_sl_l, d_ew_l, d_in_l, d_sexp_l, d_inj_l, d_wide_l})
            CK(cudaFree(p));
        }

        for (void* p : std::initializer_list<void*>{d_sl, d_ew, d_in, d_srot, d_sexp, d_inj, d_w, d_wide_a, d_copy_a,
                                                    d_norm_a, d_inv_a, d_w_p1, d_wide_p1, d_copy_p1, d_norm_p1, d_inv_b,
                                                    sc_ma, sc_mb})
          CK(cudaFree(p));
      }
    }

    // moe_sum_slots_shared with binary16 pairs (prefill down16 path): Gate 1 float64, Gate 2 bit-exact vs
    // moe_sum_slots(fast=true/false, pairs16) + shared_expert_add (in-place and out-of-place/SPREAD), Gate 4 R=1 == R=37,
    // and 8-byte alignment acceptance/rejection in moe_sum_slots_shared_takes.
    for (const int ms_h : {2048, 2560}) {
      const int ms_r = 37, ms_k = 8;
      seed("moe_sum_slots_shared_f16", ms_r, ms_h);
      Vec slots = randv(size_t(ms_r) * ms_k * ms_h);
      round_f16(slots);
      Vec ew = randv(size_t(ms_r) * ms_k, 0.25);
      Vec sx = randv(size_t(ms_r) * ms_h), srot = randv(ms_h, 0.25), sexp = randv(size_t(ms_r) * ms_h);
      Vec sref(size_t(ms_r) * ms_h);
      for (int r = 0; r < ms_r; ++r) {
        double g = 0.0;
        for (int i = 0; i < ms_h; ++i) g += sx[size_t(r) * ms_h + i] * srot[i];
        const double sg = ops::sigmoid(g);
        for (int i = 0; i < ms_h; ++i) {
          double sum = 0.0;
          for (int k = 0; k < ms_k; ++k) sum += ew[size_t(r) * ms_k + k] * slots[(size_t(r) * ms_k + k) * ms_h + i];
          sref[size_t(r) * ms_h + i] = sum + sg * sexp[size_t(r) * ms_h + i];
        }
      }
      auto* d_sl16 = up_f16(slots);
      auto* d_ew = up(ew);
      auto* d_sx = up(sx);
      auto* d_srot = up(srot);
      auto* d_sexp = up(sexp);
      auto* d_base_fast = dev<float>(size_t(ms_r) * ms_h);
      auto* d_base_slow = dev<float>(size_t(ms_r) * ms_h);
      auto* d_unfused_fast = up(sx);
      auto* d_unfused_slow = up(sx);
      auto* d_unfused_oop = dev<float>(size_t(ms_r) * ms_h);
      auto* d_fused_ip = up(sx);
      auto* d_fused_oop = dev<float>(size_t(ms_r) * ms_h);
      auto* d_r1 = up(Vec(sx.begin(), sx.begin() + ms_h));
      moe_sum_slots(nullptr, d_ew, ms_r, ms_k, ms_h, d_base_fast, false, 0, true, d_sl16);
      moe_sum_slots(nullptr, d_ew, ms_r, ms_k, ms_h, d_base_slow, false, 0, false, d_sl16);
      shared_expert_add(d_unfused_fast, d_unfused_fast, d_srot, d_sexp, ms_r, ms_h, 0, d_base_fast, &TL);
      shared_expert_add(d_unfused_slow, d_unfused_slow, d_srot, d_sexp, ms_r, ms_h, 0, d_base_slow, &TL);
      shared_expert_add(d_unfused_oop, d_sx, d_srot, d_sexp, ms_r, ms_h, 0, d_base_fast, &TL);
      moe_sum_slots_shared(nullptr, d_ew, ms_r, ms_k, ms_h, d_fused_ip, d_fused_ip, d_srot, d_sexp, TL, d_sl16);
      moe_sum_slots_shared(nullptr, d_ew, ms_r, ms_k, ms_h, d_fused_oop, d_sx, d_srot, d_sexp, TL, d_sl16);
      moe_sum_slots_shared(nullptr, d_ew, 1, ms_k, ms_h, d_r1, d_r1, d_srot, d_sexp, TL, d_sl16);
      const std::string mtag = "moe_sum_slots_shared_f16(H=" + std::to_string(ms_h) + ")";
      expect(mtag + " vs float64", down(d_fused_ip, sref.size()), sref, 1e-5);
      check_flag(same_f32_bits(d_fused_ip, d_unfused_fast, size_t(ms_r) * ms_h),
                 mtag + " in-place == moe_sum_slots(fast,f16) + shared_expert_add bit-exact");
      check_flag(same_f32_bits(d_fused_ip, d_unfused_slow, size_t(ms_r) * ms_h),
                 mtag + " in-place == moe_sum_slots(slow,f16) + shared_expert_add bit-exact");
      check_flag(same_f32_bits(d_fused_oop, d_unfused_oop, size_t(ms_r) * ms_h),
                 mtag + " out-of-place == moe_sum_slots(f16) + shared_expert_add(SPREAD) bit-exact");
      check_flag(same_f32_bits(d_r1, d_fused_ip, size_t(ms_h)), mtag + " Gate 4 R=1 == R=37 bit-exact");
      // 8-byte aligned pairs16 (+4 halves) accepted and bit-exact; 4-byte aligned (+2 halves) rejected.
      auto* d_sl16_pad = dev<kv16>(size_t(ms_k) * ms_h + 4);
      CK(cuda_copy(d_sl16_pad + 4, d_sl16, size_t(ms_k) * ms_h * sizeof(kv16), cudaMemcpyDeviceToDevice));
      check_flag(moe_sum_slots_shared_takes(nullptr, d_r1, d_r1, d_srot, d_sexp, ms_k, ms_h, d_sl16_pad + 4),
                 mtag + " accepts 8-byte aligned pairs16");
      check_flag(!moe_sum_slots_shared_takes(nullptr, d_r1, d_r1, d_srot, d_sexp, ms_k, ms_h, d_sl16_pad + 2),
                 mtag + " rejects 4-byte aligned pairs16");
      check_flag(!moe_sum_slots_shared_takes(nullptr, d_r1, d_r1, d_srot, d_sexp, kMoeRouteMaxTopK + 1, ms_h, d_sl16),
                 mtag + " rejects top_k > kMoeRouteMaxTopK");
      check_flag(!moe_sum_slots_shared_takes(nullptr, d_r1, d_r1, d_srot, d_sexp, ms_k, ms_h + 2, d_sl16),
                 mtag + " rejects H % 4 != 0");
      auto* d_r1_8b = up(Vec(sx.begin(), sx.begin() + ms_h));
      moe_sum_slots_shared(nullptr, d_ew, 1, ms_k, ms_h, d_r1_8b, d_r1_8b, d_srot, d_sexp, TL, d_sl16_pad + 4);
      check_flag(same_f32_bits(d_r1_8b, d_r1, size_t(ms_h)), mtag + " 8-byte aligned pairs16 bit-exact");
      CK(cudaFree(d_sl16));
      CK(cudaFree(d_sl16_pad));
      CK(cudaFree(d_ew));
      CK(cudaFree(d_sx));
      CK(cudaFree(d_srot));
      CK(cudaFree(d_sexp));
      CK(cudaFree(d_base_fast));
      CK(cudaFree(d_base_slow));
      CK(cudaFree(d_unfused_fast));
      CK(cudaFree(d_unfused_slow));
      CK(cudaFree(d_unfused_oop));
      CK(cudaFree(d_fused_ip));
      CK(cudaFree(d_fused_oop));
      CK(cudaFree(d_r1));
      CK(cudaFree(d_r1_8b));
    }
    // moe_route_counted: Gate 2 bit-exact vs moe_route + moe_place_ids(slots=nullptr), including UINT_MAX saturation.
    {
      const int rc_r = 8, rc_e = 256, rc_k = 8;
      seed("moe_route_counted", rc_r, rc_e);
      const Vec logits = randv(size_t(rc_r) * rc_e, 1.0);
      auto* d_lg = up(logits);
      auto* d_i0 = dev<int>(size_t(rc_r) * rc_k);
      auto* d_i1 = dev<int>(size_t(rc_r) * rc_k);
      auto* d_w0 = dev<float>(size_t(rc_r) * rc_k);
      auto* d_w1 = dev<float>(size_t(rc_r) * rc_k);
      std::vector<uint32_t> h_init(rc_e, 0u);
      h_init[0] = UINT_MAX;
      h_init[1] = UINT_MAX - 1u;
      auto* d_c0 = dev<uint32_t>(rc_e);
      auto* d_c1 = dev<uint32_t>(rc_e);
      CK(cuda_copy(d_c0, h_init.data(), size_t(rc_e) * sizeof(uint32_t), cudaMemcpyHostToDevice));
      CK(cuda_copy(d_c1, h_init.data(), size_t(rc_e) * sizeof(uint32_t), cudaMemcpyHostToDevice));
      moe_route(d_lg, nullptr, rc_r, rc_e, rc_k, false, true, 1e-6f, 1.f, d_i0, d_w0, TL);
      moe_place_ids(d_i0, rc_r * rc_k, rc_e, nullptr, d_c0, nullptr, 0);
      moe_route_counted(d_lg, nullptr, rc_r, rc_e, rc_k, false, true, 1e-6f, 1.f, d_i1, d_w1, d_c1, TL);
      std::vector<int> hi0(size_t(rc_r) * rc_k), hi1(size_t(rc_r) * rc_k);
      std::vector<uint32_t> hc0(rc_e), hc1(rc_e);
      CK(cuda_copy(hi0.data(), d_i0, hi0.size() * sizeof(int), cudaMemcpyDeviceToHost));
      CK(cuda_copy(hi1.data(), d_i1, hi1.size() * sizeof(int), cudaMemcpyDeviceToHost));
      CK(cuda_copy(hc0.data(), d_c0, hc0.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
      CK(cuda_copy(hc1.data(), d_c1, hc1.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
      check_flag(hi0 == hi1 && same_f32_bits(d_w0, d_w1, size_t(rc_r) * rc_k) && hc0 == hc1,
                 "moe_route_counted(E=256, K=8, R=8) == moe_route + moe_place_ids bit-exact");
      // Also verify single-warp R=1 and fused single-CTA task grouping across R=1, 2, 8, 16, softmax & sigmoid + bias,
      // and each of them with an expert's scale on every weight (Gemma 4's routers).
      for (const int test_r : {1, 2, 8, 16}) {
        for (const int sig : {0, 1, 2, 3}) {
          const bool scaled = sig >= 2;
          seed("moe_route_group", test_r * 10 + sig, rc_e);
          Vec lg = randv(size_t(test_r) * rc_e, 1.0);
          // Inject ties and a NaN to verify exact tie-breaking and NaN-to-bottom ordering vs moe_route.
          if (test_r >= 2) {
            lg[3] = lg[7];
            lg[size_t(rc_e) + 11] = std::numeric_limits<double>::quiet_NaN();
          }
          const Vec bvec = sig & 1 ? randv(rc_e, 0.25) : Vec{};
          Vec svec = scaled ? randv(rc_e, 0.5) : Vec{};
          for (double& v : svec) v = std::exp(v);
          auto* dl = up(lg);
          auto* db = sig & 1 ? up(bvec) : nullptr;
          auto* ds = scaled ? up(svec) : nullptr;
          const int M = test_r * rc_k;
          auto* di0 = dev<int>(M);
          auto* di1 = dev<int>(M);
          auto* dw0 = dev<float>(M);
          auto* dw1 = dev<float>(M);
          auto* dc0 = dev<uint32_t>(rc_e);
          auto* dc1 = dev<uint32_t>(rc_e);
          CK(cuda_copy(dc0, h_init.data(), size_t(rc_e) * sizeof(uint32_t), cudaMemcpyHostToDevice));
          CK(cuda_copy(dc1, h_init.data(), size_t(rc_e) * sizeof(uint32_t), cudaMemcpyHostToDevice));
          MoeScratch gsc{};
          gsc.pairs = dev<int>(M);
          gsc.tasks = dev<MoeTask>(M);
          gsc.n_tasks = dev<int>(1);
          CK(cudaMemset(gsc.n_tasks, 0, sizeof(int)));
          moe_route(dl, db, test_r, rc_e, rc_k, (sig & 1) != 0, true, 1e-6f, 1.f, di0, dw0, TL, nullptr, false, ds);
          moe_place_ids(di0, M, rc_e, nullptr, dc0, nullptr, 0);
          const bool grouped = moe_route_counted(dl, db, test_r, rc_e, rc_k, (sig & 1) != 0, true, 1e-6f, 1.f, di1, dw1,
                                                 dc1, TL, test_r >= 2 ? &gsc : nullptr, test_r >= 2 ? 4 : 0, ds);
          std::vector<int> i0(M), i1(M);
          std::vector<uint32_t> c0(rc_e), c1(rc_e);
          CK(cuda_copy(i0.data(), di0, size_t(M) * sizeof(int), cudaMemcpyDeviceToHost));
          CK(cuda_copy(i1.data(), di1, size_t(M) * sizeof(int), cudaMemcpyDeviceToHost));
          CK(cuda_copy(c0.data(), dc0, size_t(rc_e) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
          CK(cuda_copy(c1.data(), dc1, size_t(rc_e) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
          bool ok = (i0 == i1) && same_f32_bits(dw0, dw1, size_t(M)) && (c0 == c1) && (grouped == (test_r >= 2));
          if (grouped) {
            int nt = 0;
            CK(cuda_copy(&nt, gsc.n_tasks, sizeof(int), cudaMemcpyDeviceToHost));
            std::vector<MoeTask> tasks(size_t(std::max(nt, 0)));
            std::vector<int> pairs(M);
            if (nt > 0) CK(cuda_copy(tasks.data(), gsc.tasks, size_t(nt) * sizeof(MoeTask), cudaMemcpyDeviceToHost));
            CK(cuda_copy(pairs.data(), gsc.pairs, size_t(M) * sizeof(int), cudaMemcpyDeviceToHost));
            std::vector<int> seen(M, 0), exp_cnt(rc_e, 0);
            for (int id : i1)
              if (id >= 0 && id < rc_e) ++exp_cnt[id];
            int total_nb = 0, prev_e = -1;
            for (const MoeTask& tk : tasks) {
              ok &= tk.expert >= prev_e && tk.expert < rc_e && tk.nb > 0 && tk.nb <= 4 && tk.p0 >= 0 &&
                    tk.p0 + tk.nb <= M;
              prev_e = tk.expert;
              total_nb += tk.nb;
              for (int j = 0; j < tk.nb; ++j) {
                const int pid = pairs[tk.p0 + j];
                ok &= pid >= 0 && pid < M && i1[pid] == tk.expert && ++seen[pid] == 1;
              }
            }
            int want_nt = 0;
            for (int c : exp_cnt) want_nt += (c + 3) / 4;
            ok &= (nt == want_nt) && (total_nb == M);
          }
          char msg[128];
          std::snprintf(msg, sizeof(msg), "moe_route_counted(R=%d, E=%d, K=%d, sig=%d, scales=%d, grp=%d) bit-exact",
                        test_r, rc_e, rc_k, sig & 1, int(scaled), int(grouped));
          check_flag(ok, msg);
          for (void* p : std::initializer_list<void*>{dl, db, ds, di0, di1, dw0, dw1, dc0, dc1, gsc.pairs, gsc.tasks,
                                                      gsc.n_tasks})
            if (p) CK(cudaFree(p));
        }
      }
      // More than 256 experts (k_moe_route_512 and its counts), with and without the experts' scales.
      for (const bool scaled : {false, true}) {
        const int e512 = 384, r512 = 3, m512 = r512 * rc_k;
        seed("moe_route_counted_512", e512, int(scaled));
        Vec lg = randv(size_t(r512) * e512, 1.0), svec = scaled ? randv(e512, 0.5) : Vec{};
        lg[5] = lg[300];
        for (double& v : svec) v = std::exp(v);
        auto* dl = up(lg);
        auto* ds = scaled ? up(svec) : nullptr;
        auto* di0 = dev<int>(m512);
        auto* di1 = dev<int>(m512);
        auto* dw0 = dev<float>(m512);
        auto* dw1 = dev<float>(m512);
        auto* dc0 = dev<uint32_t>(e512);
        auto* dc1 = dev<uint32_t>(e512);
        CK(cudaMemset(dc0, 0, size_t(e512) * sizeof(uint32_t)));
        CK(cudaMemset(dc1, 0, size_t(e512) * sizeof(uint32_t)));
        moe_route(dl, nullptr, r512, e512, rc_k, false, true, 1e-6f, 1.f, di0, dw0, TL, nullptr, /*force_generic=*/true,
                  ds);
        moe_place_ids(di0, m512, e512, nullptr, dc0, nullptr, 0);
        moe_route_counted(dl, nullptr, r512, e512, rc_k, false, true, 1e-6f, 1.f, di1, dw1, dc1, TL, nullptr, 0, ds);
        std::vector<int> i0(m512), i1(m512);
        std::vector<uint32_t> c0(e512), c1(e512);
        CK(cuda_copy(i0.data(), di0, size_t(m512) * sizeof(int), cudaMemcpyDeviceToHost));
        CK(cuda_copy(i1.data(), di1, size_t(m512) * sizeof(int), cudaMemcpyDeviceToHost));
        CK(cuda_copy(c0.data(), dc0, size_t(e512) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CK(cuda_copy(c1.data(), dc1, size_t(e512) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        check_flag(i0 == i1 && same_f32_bits(dw0, dw1, size_t(m512)) && c0 == c1,
                   scaled ? "moe_route_counted(E=384, K=8, R=3, scales) == k_moe_route + moe_place_ids bit-exact"
                          : "moe_route_counted(E=384, K=8, R=3) == k_moe_route + moe_place_ids bit-exact");
        for (void* p : std::initializer_list<void*>{dl, ds, di0, di1, dw0, dw1, dc0, dc1})
          if (p) CK(cudaFree(p));
      }
      // Every round width, 1 to 16 rows, on random logits (a NaN and an infinity in one row from 3 rows on) and on
      // tie-heavy ones (each logit one of five values, the first four experts the largest in every row, row 0
      // repeated from 4 rows on): softmax, and sigmoid with a bias, moe_route_counted grouped where it groups and a
      // launch a row where it does not, against moe_route + moe_place_ids bit for bit; the histogram saturating (the
      // first four experts' counts from UINT_MAX - 20 to UINT_MAX); the tasks and pairs those experts make; and the
      // experts and weights of every finite row against ops::moe_route.
      {
        std::vector<uint32_t> h_sat(rc_e, 7u);
        h_sat[0] = UINT_MAX;
        h_sat[1] = UINT_MAX - 1u;
        h_sat[2] = UINT_MAX - 3u;
        h_sat[3] = UINT_MAX - 20u;
        std::uniform_int_distribution<int> five(0, 4), three(0, 2);
        for (const int tie : {0, 1})
          for (const int sig : {0, 1})
            for (int R = 1; R <= 16; ++R) {
              seed("moe_route_rows", R, tie, sig);
              const int M = R * rc_k;
              Vec lg = randv(size_t(R) * rc_e, 1.0), bvec = sig ? randv(rc_e, 0.25) : Vec{};
              std::vector<char> finite(size_t(R), 1);
              if (tie) {
                for (double& v : lg) v = 0.5 * (five(rng) - 2);
                for (int r = 0; r < R; ++r)
                  for (int e = 0; e < 4; ++e) lg[size_t(r) * rc_e + e] = 1.0;
                for (int r = 1; r < R && R >= 4; r += 2)
                  std::copy(lg.begin(), lg.begin() + rc_e, lg.begin() + size_t(r) * rc_e);
                for (double& v : bvec) v = 0.25 * (three(rng) - 1);
                for (int e = 0; e < 4 && sig; ++e) bvec[size_t(e)] = 0.25;
              } else if (R >= 3) {
                lg[size_t(2) * rc_e + 5] = std::numeric_limits<double>::quiet_NaN();
                lg[size_t(2) * rc_e + 9] = -std::numeric_limits<double>::infinity();
                finite[2] = 0;
              }
              auto* dl = up(lg);
              auto* db = sig ? up(bvec) : nullptr;
              auto* di0 = dev<int>(M);
              auto* dw0 = dev<float>(M);
              auto* dc0 = dev<uint32_t>(rc_e);
              CK(cuda_copy(dc0, h_sat.data(), size_t(rc_e) * sizeof(uint32_t), cudaMemcpyHostToDevice));
              moe_route(dl, db, R, rc_e, rc_k, sig != 0, true, 1e-6f, 1.f, di0, dw0, TL);
              moe_place_ids(di0, M, rc_e, nullptr, dc0, nullptr, 0);
              std::vector<int> i0(M);
              std::vector<float> w0(M);
              std::vector<uint32_t> c0(rc_e);
              CK(cuda_copy(i0.data(), di0, size_t(M) * sizeof(int), cudaMemcpyDeviceToHost));
              CK(cuda_copy(w0.data(), dw0, size_t(M) * sizeof(float), cudaMemcpyDeviceToHost));
              CK(cuda_copy(c0.data(), dc0, size_t(rc_e) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
              // ops::moe_route on the float32 logits the kernels read
              bool ref_ok = true;
              const std::vector<float> lg32 = as_f32(lg), b32 = as_f32(bvec);
              const Vec br(b32.begin(), b32.end());
              for (int r = 0; r < R; ++r) {
                if (!finite[size_t(r)]) continue;
                const Vec lr(lg32.begin() + size_t(r) * rc_e, lg32.begin() + size_t(r + 1) * rc_e);
                std::vector<int32_t> want_i(rc_k);
                Vec want_w(rc_k);
                ops::moe_route(lr.data(), sig ? br.data() : nullptr, rc_e, rc_k, sig != 0, true, 1e-6, 1.0,
                               want_i.data(), want_w.data());
                for (int k = 0; k < rc_k; ++k) {
                  const size_t p = size_t(r) * rc_k + k;
                  ref_ok &= i0[p] == want_i[size_t(k)] && std::fabs(w0[p] - want_w[size_t(k)]) <= 1e-5;
                }
              }
              for (const int grp : {0, 1}) {
                if (grp && R < 2) continue;
                auto* di1 = dev<int>(M);
                auto* dw1 = dev<float>(M);
                auto* dc1 = dev<uint32_t>(rc_e);
                CK(cuda_copy(dc1, h_sat.data(), size_t(rc_e) * sizeof(uint32_t), cudaMemcpyHostToDevice));
                MoeScratch gsc{};
                gsc.pairs = dev<int>(M);
                gsc.tasks = dev<MoeTask>(M);
                gsc.n_tasks = dev<int>(1);
                const bool grouped = moe_route_counted(dl, db, R, rc_e, rc_k, sig != 0, true, 1e-6f, 1.f, di1, dw1, dc1,
                                                       TL, grp ? &gsc : nullptr, grp ? 4 : 0);
                std::vector<int> i1(M);
                std::vector<uint32_t> c1(rc_e);
                CK(cuda_copy(i1.data(), di1, size_t(M) * sizeof(int), cudaMemcpyDeviceToHost));
                CK(cuda_copy(c1.data(), dc1, size_t(rc_e) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                bool ok = ref_ok && grouped == (grp != 0) && i0 == i1 && same_f32_bits(dw0, dw1, size_t(M)) && c0 == c1;
                // the histogram as the saturating sum of each expert's pairs
                std::vector<int> per(rc_e, 0);
                for (int id : i1)
                  if (id >= 0 && id < rc_e) ++per[size_t(id)];
                for (int e = 0; e < rc_e; ++e) {
                  const uint64_t sum = uint64_t(h_sat[size_t(e)]) + uint64_t(per[size_t(e)]);
                  ok &= c1[size_t(e)] == uint32_t(std::min<uint64_t>(sum, UINT_MAX));
                }
                if (grouped) {  // the tasks exactly as the experts' counts make them, each expert's pairs its own
                  int nt = 0;
                  CK(cuda_copy(&nt, gsc.n_tasks, sizeof(int), cudaMemcpyDeviceToHost));
                  std::vector<MoeTask> want;
                  int p = 0;
                  for (int e = 0; e < rc_e; ++e) {
                    for (int off = 0; off < per[size_t(e)]; off += 4)
                      want.push_back(MoeTask{e, p + off, std::min(4, per[size_t(e)] - off)});
                    p += per[size_t(e)];
                  }
                  ok &= nt == int(want.size());
                  std::vector<MoeTask> tasks(want.size());
                  std::vector<int> pairs(M);
                  if (ok && nt > 0)
                    CK(cuda_copy(tasks.data(), gsc.tasks, size_t(nt) * sizeof(MoeTask), cudaMemcpyDeviceToHost));
                  CK(cuda_copy(pairs.data(), gsc.pairs, size_t(M) * sizeof(int), cudaMemcpyDeviceToHost));
                  for (size_t t = 0; ok && t < want.size(); ++t)
                    ok &= tasks[t].expert == want[t].expert && tasks[t].p0 == want[t].p0 && tasks[t].nb == want[t].nb;
                  std::vector<int> seen(M, 0);
                  for (size_t t = 0; ok && t < want.size(); ++t)
                    for (int j = 0; j < want[t].nb; ++j) {
                      const int pid = pairs[size_t(want[t].p0 + j)];
                      ok &= pid >= 0 && pid < M && i1[size_t(pid)] == want[t].expert && ++seen[size_t(pid)] == 1;
                    }
                }
                char msg[128];
                std::snprintf(msg, sizeof(msg), "moe_route_counted(R=%d, %s, sig=%d, grp=%d) bit-exact, float64", R,
                              tie ? "ties" : "random", sig, grp);
                check_flag(ok, msg);
                for (void* q : std::initializer_list<void*>{di1, dw1, dc1, gsc.pairs, gsc.tasks, gsc.n_tasks})
                  CK(cudaFree(q));
              }
              for (void* q : std::initializer_list<void*>{dl, db, di0, dw0, dc0})
                if (q) CK(cudaFree(q));
            }
      }
      for (void* p : std::initializer_list<void*>{d_lg, d_i0, d_i1, d_w0, d_w1, d_c0, d_c1}) CK(cudaFree(p));
    }
  }
}

void test_gdn(const GdnDims d, const int rows, const double tol) {
  const bool floored = d.g_min < 0.f;  // a decay floor (decay_min < 0) at one update
  std::printf("gated delta net (dk %d, dv %d, %d rows%s)\n", d.dk, d.dv, rows, floored ? ", a decay floor" : "");
  seed(floored ? "gated delta net, decay floor" : "gated delta net", d.nk, d.nv, d.dk, d.dv, rows);
  const int C = d.C(), vd = d.nv * d.dv, ld = C + vd + 2 * d.nv;
  // proj rows: [mixed (C) | z (vd) | b (nv) | a (nv)]
  Vec proj = randv(size_t(rows) * ld), convw = randv(size_t(C) * d.ck, 0.5), alog = randv(d.nv, 0.5),
      dtb = randv(d.nv, 0.5), gw = randv(d.dv, 0.3), S0 = randv(size_t(d.nv) * d.dv * d.dk, 0.2),
      W0 = randv(size_t(d.ck - 1) * C);
  for (auto& g : gw) g += 1.0;
  // reference: rows in order from (S0, W0)
  Vec S = S0, win = W0, y(size_t(rows) * vd);
  const int kd = d.nk * d.dk, rep = d.nv / d.nk;
  int raised = 0;  // decays the floor raised
  for (int r = 0; r < rows; ++r) {
    const double* mixed = &proj[size_t(r) * ld];
    Vec conv(C);
    ops::conv_row(win.data(), mixed, convw.data(), C, d.ck, conv.data());
    ops::conv_push(win.data(), mixed, C, d.ck);
    for (int kh = 0; kh < d.nk; ++kh) {
      ops::l2norm(&conv[kh * d.dk], d.dk, 1e-6);
      ops::l2norm(&conv[kd + kh * d.dk], d.dk, 1e-6);
      for (int i = 0; i < d.dk; ++i) conv[kh * d.dk + i] /= std::sqrt(double(d.dk));
    }
    for (int h = 0; h < d.nv; ++h) {
      const int kh = h / rep;
      double beta = ops::sigmoid(proj[size_t(r) * ld + C + vd + h]);
      double g = -std::exp(alog[h]) * ops::softplus(proj[size_t(r) * ld + C + vd + d.nv + h] + dtb[h]);
      if (floored && g < d.g_min) {
        g = d.g_min;
        ++raised;
      }
      Vec o(d.dv), on(d.dv);
      ops::gdn_row(&S[size_t(h) * d.dv * d.dk], &conv[kh * d.dk], &conv[kd + kh * d.dk], &conv[2 * kd + h * d.dv], beta, g,
                   d.dk, d.dv, o.data());
      ops::rmsnorm(o.data(), gw.data(), d.dv, 1e-6, 0.0, on.data());
      for (int j = 0; j < d.dv; ++j) {
        const double z = proj[size_t(r) * ld + C + h * d.dv + j];
        y[size_t(r) * vd + h * d.dv + j] = on[j] * (d.sigmoid_output ? ops::sigmoid(z) : ops::silu(z));
      }
    }
  }
  if (floored) {
    const bool binds = raised > 0 && raised < rows * d.nv;
    std::printf("  %-4s %-48s\n", binds ? "ok" : "FAIL",
                ("the floor raises " + std::to_string(raised) + " of " + std::to_string(rows * d.nv) + " decays")
                    .c_str());
    g_fail += !binds;
  }
  // device: slot 1 holds the start state; rounds read it (round = 1).
  const size_t s_stride = S0.size(), w_stride = W0.size();
  Vec S4(4 * s_stride, 0.0), W4(4 * w_stride, 0.0);
  std::copy(S0.begin(), S0.end(), S4.begin() + s_stride);
  std::copy(W0.begin(), W0.end(), W4.begin() + w_stride);
  float *dS = up(S4), *dW = up(W4), *dproj = up(proj), *dcw = up(convw), *dal = up(alog), *ddt = up(dtb), *dgw = up(gw);
  float *dout = dev<float>(size_t(rows) * vd), *dy = dev<float>(size_t(rows) * vd);
  GdnBufs bf = GdnBufs::round(std::max(16, rows), d);
  const bool qn_omitted = bf.o_kn() == bf.o_v() + size_t(bf.rows_cap) * d.nv * d.dv;
  std::printf("  %-4s %-48s\n", qn_omitted ? "ok" : "FAIL", "round replay buffer omits qn");
  g_fail += !qn_omitted;
  bf.base = dev<float>(4 * bf.slot_stride);
  bf.qn = dev<float>(size_t(bf.rows_cap) * d.nk * d.dk);
  DevParams* P = params(0, 1);
  // verify-style pass: outputs, state untouched
  gdn_conv(dproj, ld, dcw, dW, w_stride, kSlotCur, -1, kSkipNever, bf, kSlotCur, P, rows, 0);
  gdn_prep(bf, kSlotCur, dproj + C + vd, dproj + C + vd + d.nv, ld, dal, ddt, P, rows, 0);
  gdn_recur(dS, s_stride, kSlotCur, -1, bf, kSlotCur, P, dout, rows, nullptr, false, 0);
  gdn_gated_norm(dout, dproj + C, ld, dgw, 1e-6f, dy, rows, d, 0);
  expect("outputs", down(dy, y.size()), y, tol);
  Vec Sdev = down(dS, 4 * s_stride);
  expect("verify leaves the state alone", Vec(Sdev.begin() + s_stride, Sdev.begin() + 2 * s_stride), S0, 1e-7);
  // The round path in one kernel (rows <= 16): the bits of the four kernels,
  // outputs and replay buffers; with one row and a next slot (plain decoding),
  // also the advanced window and state.
  if (rows <= 16) {
    const Vec y4 = down(dy, y.size()), bufs4 = down(bf.base + bf.slot_stride, bf.floats()), S4dev = Sdev;
    float* dy1 = dev<float>(y.size());
    // Both forms of the one kernel: clusters of blocks (sm_90 and later) and one CTA a head (every GPU; the only one
    // before sm_90), each the four kernels' bits.
    for (const bool cluster : {true, false}) {
      KernelOptions ko = opts(TL);
      ko.gdn_round_cluster = cluster;
      Launch RL = TL;
      RL.opt = &ko;
      const std::string form = cluster ? "" : " (no cluster)";
      CK(cudaMemset(bf.base + bf.slot_stride, 0, bf.floats() * 4));
      if (gdn_round(dproj, ld, dcw, dW, w_stride, dS, s_stride, -1, dal, ddt, dgw, 1e-6f, bf, P, rows, dy1, RL)) {
        expect("one kernel" + form + ": same output bits", down(dy1, y.size()), y4, 0);
        expect("one kernel" + form + ": same replay buffer bits", down(bf.base + bf.slot_stride, bf.floats()), bufs4, 0);
        expect("one kernel" + form + ": state alone", down(dS, 4 * s_stride), S4dev, 0);
        if (d.dv % 32 == 0) {  // its output in 8 bits (block weights that take them): the rows blocks_stage leaves
          blocks_stage(dy1, vd, vd, rows, TL, true);
          const Q8Rows staged = q8_rows(rows, vd);
          gdn_round(dproj, ld, dcw, dW, w_stride, dS, s_stride, -1, dal, ddt, dgw, 1e-6f, bf, P, rows, nullptr, RL, true);
          const bool same8 = q8_rows(rows, vd) == staged;
          std::printf("  %-4s %-48s\n", same8 ? "ok" : "FAIL", ("one kernel in 8 bits" + form + ": blocks_stage's rows").c_str());
          g_fail += !same8;
        }
        // Into the split (y null), `also` takes the output in float32 beside it, the rows a GDN block's out adapter
        // reads: the bits of y, whether the split holds bf16 parts or 8 bits; for a batch's slice (row_offset) at the
        // slice's rows, those before it untouched.
        const int off = 3, total = rows + off;
        float* dalso = dev<float>(size_t(total) * vd);
        for (const bool q8 : {false, true}) {
          if (q8 && d.dv % 32 != 0) continue;
          for (const int at : {0, off}) {
            CK(cudaMemset(dalso, 0xff, size_t(total) * vd * 4));  // NaN: what is not written stays so
            gdn_round(dproj, ld, dcw, dW, w_stride, dS, s_stride, -1, dal, ddt, dgw, 1e-6f, bf, P, rows, nullptr, RL, q8,
                      rows + at, at, dalso + size_t(at) * vd);
            const std::string how = std::string(q8 ? "8 bits" : "bf16 parts") + (at ? ", a slice" : "");
            expect("one kernel" + form + ", also beside the split (" + how + "): the output's bits",
                   down(dalso + size_t(at) * vd, y.size()), y4, 0);
            const Vec before = down(dalso, size_t(at) * vd);
            const bool untouched = std::all_of(before.begin(), before.end(), [](double v) { return std::isnan(v); });
            std::printf("  %-4s %-48s\n", untouched ? "ok" : "FAIL", ("also (" + how + "): no row outside it").c_str());
            g_fail += !untouched;
          }
        }
        float *dSa = up(S4), *dWa = up(W4), *dSb = up(S4), *dWb = up(W4);
        float *dya = dev<float>(vd), *dyb = dev<float>(vd);
        gdn_round(dproj, ld, dcw, dWa, w_stride, dSa, s_stride, kSlotNext, dal, ddt, dgw, 1e-6f, bf, P, 1, dya, RL);
        gdn_conv(dproj, ld, dcw, dWb, w_stride, kSlotCur, kSlotNext, kSkipIfStopped, bf, kSlotCur, P, 1, 0);
        gdn_prep(bf, kSlotCur, dproj + C + vd, dproj + C + vd + d.nv, ld, dal, ddt, P, 1, 0);
        gdn_recur(dSb, s_stride, kSlotCur, kSlotNext, bf, kSlotCur, P, dout, 1, nullptr, kSkipIfStopped, 0);
        gdn_gated_norm(dout, dproj + C, ld, dgw, 1e-6f, dyb, 1, d, 0);
        expect("one kernel" + form + ", plain decoding: same output bits", down(dya, vd), down(dyb, vd), 0);
        expect("one kernel" + form + ", plain decoding: same next state bits", down(dSa, 4 * s_stride), down(dSb, 4 * s_stride), 0);
        expect("one kernel" + form + ", plain decoding: same next window bits", down(dWa, 4 * w_stride), down(dWb, 4 * w_stride), 0);
        // A round launched after the sequence stopped (P->stopped, an in-flight no-op round) writes its outputs but
        // neither the next state and window nor the replay buffers.
        {
          DevParams hp{};
          hp.round = 1;
          hp.stopped = 1;
          DevParams* Ps = dev<DevParams>(1);
          CK(cuda_copy(Ps, &hp, sizeof(hp), cudaMemcpyHostToDevice));
          float *dSs = up(S4), *dWs = up(W4), *dys = dev<float>(size_t(rows) * vd);
          const Vec S_up = down(dSs, 4 * s_stride), W_up = down(dWs, 4 * w_stride);
          CK(cudaMemset(bf.base + bf.slot_stride, 0x7f, bf.floats() * 4));
          const Vec before = down(bf.base + bf.slot_stride, bf.floats());
          gdn_round(dproj, ld, dcw, dWs, w_stride, dSs, s_stride, kSlotNext, dal, ddt, dgw, 1e-6f, bf, Ps, rows, dys,
                    RL);
          expect("one kernel" + form + ", stopped: same output bits", down(dys, y.size()), y4, 0);
          expect("one kernel" + form + ", stopped: no state written", down(dSs, 4 * s_stride), S_up, 0);
          expect("one kernel" + form + ", stopped: no window written", down(dWs, 4 * w_stride), W_up, 0);
          expect("one kernel" + form + ", stopped: no replay written", down(bf.base + bf.slot_stride, bf.floats()), before,
                 0);
          CK(cuda_copy(bf.base + bf.slot_stride, std::vector<float>(bufs4.begin(), bufs4.end()).data(),
                       bufs4.size() * 4, cudaMemcpyHostToDevice));
          for (void* q : std::initializer_list<void*>{Ps, dSs, dWs, dys}) CK(cudaFree(q));
        }
      } else {
        std::printf("  (one-kernel round path: not for these shapes)\n");
        const std::vector<float> f(bufs4.begin(), bufs4.end());
        CK(cuda_copy(bf.base + bf.slot_stride, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
      }
    }
  }
  // fold all rows from slot 1 into slot 3 (explicit slots); poison qn scratch to prove fold never reads it.
  CK(cudaMemset(bf.qn, 0xff, size_t(bf.rows_cap) * d.nk * d.dk * sizeof(float)));
  gdn_recur(dS, s_stride, kSlotExplicit + 1, kSlotExplicit + 3, bf, kSlotExplicit + 1, P, nullptr, rows, nullptr, false, 0);
  gdn_conv_fold(dW, w_stride, kSlotExplicit + 1, kSlotExplicit + 3, bf, kSlotExplicit + 1, P, rows, nullptr, false, 0);
  Sdev = down(dS, 4 * s_stride);
  Vec Wdev = down(dW, 4 * w_stride);
  expect("fold: state", Vec(Sdev.begin() + 3 * s_stride, Sdev.begin() + 4 * s_stride), S, tol);
  expect("fold: conv window", Vec(Wdev.begin() + 3 * w_stride, Wdev.begin() + 4 * w_stride), win, 1e-6);
  // A round's commit of every layer in two launches (gdn_fold_layers: slot P->last_slot to the next over P->last_n + 1
  // rows of replay slot P->last_round) and the commit a round leaves to the next round's start (gdn_fold_due, both
  // layers a launch, a layer a launch and gdn_fold_piece's layers): each layer's state and window the explicit fold's
  // bits where P->fold_due, untouched where not, and P->fold_due cleared.
  if (gdn_fold_layers_take(d)) {
    const Vec S_fold(Sdev.begin() + 3 * s_stride, Sdev.begin() + 4 * s_stride),
        W_fold(Wdev.begin() + 3 * w_stride, Wdev.begin() + 4 * w_stride);
    DevParams hp{};
    hp.round = 2;
    hp.last_slot = 1;
    hp.last_round = 1;
    hp.last_n = rows - 1;
    DevParams* Pc = dev<DevParams>(1);
    GdnLayer* dl = dev<GdnLayer>(2);
    auto flag = [](bool ok, const std::string& what) {
      std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
      g_fail += !ok;
    };
    struct Case {
      int due, piece;  // due -1: the round's own commit (kSkipIfNoop); piece: gdn_fold_due's (0: gdn_fold_piece's)
    };
    for (const Case c : {Case{-1, 0}, Case{1, 2}, Case{1, 1}, Case{1, 0}, Case{0, 1}}) {
      const int due = c.due;
      hp.fold_due = due > 0;
      CK(cuda_copy(Pc, &hp, sizeof(hp), cudaMemcpyHostToDevice));
      float *Sa = up(S4), *Wa = up(W4), *Sb = up(S4), *Wb = up(W4);
      const Vec S_up = down(Sa, 4 * s_stride), W_up = down(Wa, 4 * w_stride);  // as stored (float)
      const GdnLayer layers[2] = {{Sa, Wa, bf.base}, {Sb, Wb, bf.base}};
      CK(cuda_copy(dl, layers, sizeof(layers), cudaMemcpyHostToDevice));
      const bool took = due < 0 ? gdn_fold_layers(dl, 2, s_stride, w_stride, bf, kSlotLast, kSlotAfterLast, kSlotLast,
                                                  Pc, &Pc->last_n, 0)
                                : gdn_fold_due(dl, 2, s_stride, w_stride, bf, Pc, 0, c.piece);
      const std::string tag = due < 0 ? "commit of two layers"
                                      : std::string(due ? "fold left, due, " : "fold left, not due, ") +
                                            (c.piece == 0   ? "gdn_fold_piece's layers a launch"
                                             : c.piece == 1 ? "a layer a launch"
                                                            : "both layers a launch");
      flag(took, tag + ": the lanes kernels take it");
      for (float* q : {Sa, Sb}) {
        const Vec got = down(q, 4 * s_stride);
        if (due)
          expect(tag + ": the explicit fold's state bits", Vec(got.begin() + 2 * s_stride, got.begin() + 3 * s_stride),
                 S_fold, 0);
        else
          expect(tag + ": the state untouched", got, S_up, 0);
      }
      for (float* q : {Wa, Wb}) {
        const Vec got = down(q, 4 * w_stride);
        if (due)
          expect(tag + ": the explicit fold's window bits", Vec(got.begin() + 2 * w_stride, got.begin() + 3 * w_stride),
                 W_fold, 0);
        else
          expect(tag + ": the window untouched", got, W_up, 0);
      }
      DevParams after{};
      CK(cuda_copy(&after, Pc, sizeof(after), cudaMemcpyDeviceToHost));
      flag(after.fold_due == 0 && after.last_n == hp.last_n && after.last_slot == hp.last_slot,
           tag + ": P->fold_due clear after, the rest as it was");
      for (void* q : std::initializer_list<void*>{Sa, Wa, Sb, Wb}) CK(cudaFree(q));
    }
    CK(cudaFree(Pc));
    CK(cudaFree(dl));
  }
  // prefill-style pass: in place on slot 1, must give the same state
  gdn_conv(dproj, ld, dcw, dW, w_stride, kSlotCur, kSlotCur, kSkipNever, bf, kSlotCur, P, rows, 0);
  gdn_prep(bf, kSlotCur, dproj + C + vd, dproj + C + vd + d.nv, ld, dal, ddt, P, rows, 0);
  gdn_recur(dS, s_stride, kSlotCur, kSlotCur, bf, kSlotCur, P, dout, rows, nullptr, false, 0);
  Sdev = down(dS, 4 * s_stride);
  Wdev = down(dW, 4 * w_stride);
  expect("in place: state", Vec(Sdev.begin() + s_stride, Sdev.begin() + 2 * s_stride), S, tol);
  // A fold (no outputs) leaves the bits of the pass that wrote outputs: plain
  // decoding folds, speculation keeps the verification's rows.
  expect("fold and in place: same state bits", Vec(Sdev.begin() + 3 * s_stride, Sdev.begin() + 4 * s_stride),
         Vec(Sdev.begin() + s_stride, Sdev.begin() + 2 * s_stride), 0);
  expect("in place: conv window", Vec(Wdev.begin() + w_stride, Wdev.begin() + 2 * w_stride), win, 1e-6);
  // The same rows one at a time (decode) give the bits of all rows at once (prefill).
  const Vec all_out = down(dout, size_t(rows) * vd);
  Vec S4b(4 * s_stride, 0.0), W4b(4 * w_stride, 0.0);
  std::copy(S0.begin(), S0.end(), S4b.begin() + 2 * s_stride);
  std::copy(W0.begin(), W0.end(), W4b.begin() + 2 * w_stride);
  float *dS2 = up(S4b), *dW2 = up(W4b), *dout1 = dev<float>(size_t(rows) * vd);
  const int one = kSlotExplicit + 2;
  for (int r = 0; r < rows; ++r) {
    const float* pr = dproj + size_t(r) * ld;
    gdn_conv(pr, ld, dcw, dW2, w_stride, one, one, kSkipNever, bf, one, P, 1, 0);
    gdn_prep(bf, one, pr + C + vd, pr + C + vd + d.nv, ld, dal, ddt, P, 1, 0);
    gdn_recur(dS2, s_stride, one, one, bf, one, P, dout1 + size_t(r) * vd, 1, nullptr, false, 0);
  }
  expect("row by row: same output bits", down(dout1, size_t(rows) * vd), all_out, 0);
  const Vec S2 = down(dS2, 4 * s_stride), W2 = down(dW2, 4 * w_stride);
  expect("row by row: same state bits", Vec(S2.begin() + 2 * s_stride, S2.begin() + 3 * s_stride),
         Vec(Sdev.begin() + s_stride, Sdev.begin() + 2 * s_stride), 0);
  expect("row by row: same window bits", Vec(W2.begin() + 2 * w_stride, W2.begin() + 3 * w_stride),
         Vec(Wdev.begin() + w_stride, Wdev.begin() + 2 * w_stride), 0);
}

// gdn_fold_due's layers a launch (gdn_fold_piece) against its rule: at least one, and more only while their lanes
// blocks (nv * ceil(dv / 32) a layer) stay within the GPU's SMs, as many as do.  On 36, 84 and 170 SMs (RTX 5060 Ti,
// 5080, 5090) and this GPU's, for the tiny model's dims, two of test_gdn's, Qwen4-35B-A3B's (32 value heads of 128:
// 128 lanes blocks a layer) and Qwen3.8-27B's (48 of 128: 192): a layer of the last two alone has more blocks than
// some of those GPUs have SMs.  Then gdn_fold_due's own launches on this GPU over 7 layers, captured and not run: a
// lanes launch and a conv launch a piece, every layer in one of each, the lanes launches as the rule says, and the
// kernel that clears P->fold_due.
void test_gdn_fold_piece() {
  std::printf("gated delta nets' fold left to the next round: layers a launch\n");
  int sms_here = 0;
  CK(cudaDeviceGetAttribute(&sms_here, cudaDevAttrMultiProcessorCount, 0));
  const GdnDims shapes[] = {GdnDims{2, 4, 16, 16, 4}, GdnDims{2, 4, 64, 48, 4}, GdnDims{4, 8, 128, 128, 4},
                            GdnDims{16, 32, 128, 128, 4}, GdnDims{16, 48, 128, 128, 4}};
  const auto blocks_of = [](const GdnDims& d) { return d.nv * ((d.dv + 31) / 32); };
  int wrong = 0, checked = 0;
  for (const GdnDims& d : shapes)
    for (const int sms : {36, 84, 170, sms_here}) {
      const int blocks = blocks_of(d), piece = gdn_fold_piece(d, sms);
      const bool ok = piece >= 1 && (piece == 1 || piece * blocks <= sms) && (piece + 1) * blocks > sms;
      if (!ok)
        std::printf("  FAIL %d value heads of %d (%d lanes blocks a layer) on %d SMs: %d layers a launch\n", d.nv,
                    d.dv, blocks, sms, piece);
      wrong += !ok;
      ++checked;
    }
  std::printf("  %-4s gdn_fold_piece's rule on 36, 84, 170 and this GPU's %d SMs (%d of %d wrong)\n",
              wrong ? "FAIL" : "ok", sms_here, wrong, checked);
  g_fail += wrong != 0;
  constexpr int n = 7;
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  DevParams* P = dev<DevParams>(1);
  GdnLayer* layers = dev<GdnLayer>(n);
  for (const GdnDims& d : shapes) {
    if (!gdn_fold_layers_take(d)) continue;
    GdnBufs bufs{};
    bufs.d = d;
    cudaGraph_t g;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    const bool took = gdn_fold_due(layers, n, 0, 0, bufs, P, st);
    CK(cudaStreamEndCapture(st, &g));
    size_t count = 0;
    CK(cudaGraphGetNodes(g, nullptr, &count));
    std::vector<cudaGraphNode_t> all(count);
    CK(cudaGraphGetNodes(g, all.data(), &count));
    const int blocks = blocks_of(d), piece = gdn_fold_piece(d, sms_here), launches = (n + piece - 1) / piece;
    int lanes = 0, lanes_layers = 0, conv = 0, conv_layers = 0, done = 0;
    bool rule = true;
    for (cudaGraphNode_t node : all) {
      cudaKernelNodeParams kp{};
      CK(cudaGraphKernelNodeGetParams(node, &kp));
      const int z = int(kp.gridDim.z);
      if (kp.blockDim.x == 128) {  // k_gdn_recur_lanes: a layer's lanes blocks in x and y, its layers in z
        ++lanes;
        lanes_layers += z;
        rule = rule && int(kp.gridDim.x * kp.gridDim.y) == blocks && z <= piece && (z == 1 || z * blocks <= sms_here);
      } else if (kp.blockDim.x == 256) {  // k_gdn_conv_fold: its layers in y
        ++conv;
        conv_layers += int(kp.gridDim.y);
      } else {
        done += kp.blockDim.x == 1 && kp.gridDim.x * kp.gridDim.y * z == 1;  // k_fold_done
      }
    }
    CK(cudaGraphDestroy(g));
    const bool ok = took && rule && lanes == launches && lanes_layers == n && conv == launches && conv_layers == n &&
                    done == 1 && int(count) == 2 * launches + 1;
    std::printf("  %-4s gdn_fold_due, %d value heads of %d (%d lanes blocks a layer) on %d SMs: %d layers, at most "
                "%d a launch (launches: %d)\n",
                ok ? "ok" : "FAIL", d.nv, d.dv, blocks, sms_here, n, piece, lanes);
    g_fail += !ok;
  }
  CK(cudaFree(P));
  CK(cudaFree(layers));
  CK(cudaStreamDestroy(st));
}

// gdn_conv_prep (a prefill pass's conv and prep in one kernel) against gdn_conv then gdn_prep: the same bits in
// every buffer they write (v, normalised q and k, beta, g), the advanced window and a snapshot's window (before the
// first row, inside a block, at a block's end, after the last row), float32 and bf16 rows; against float64 too (g
// floored where d.g_min < 0, the floor raising some decays); and a row's bits do not depend on the rows after it or
// on the rows a block takes (Gate 4).
// A finite float32 value's bf16 (round to nearest even): __float2bfloat16_rn's bits.
static uint16_t bf16_bits_rn(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  u += 0x7fffu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}

void test_gdn_conv_prep(const GdnDims d, const bool bf16_rows) {
  std::printf("gdn conv + prep in one kernel (nk %d, nv %d, dk %d, dv %d, ck %d, %s rows)\n", d.nk, d.nv, d.dk, d.dv,
              d.ck, bf16_rows ? "bf16" : "float32");
  const bool floored = d.g_min < 0.f;  // a decay floor (decay_min < 0) at one update
  seed(floored ? "gdn conv prep, decay floor" : "gdn conv prep", d.nk, d.nv, d.dk, d.dv, d.ck, int(bf16_rows));
  const int C = d.C(), vd = d.nv * d.dv, kd = d.nk * d.dk, ld = C + vd + 2 * d.nv, cap = 1024;
  Vec proj = randv(size_t(cap) * ld), convw = randv(size_t(C) * d.ck, 0.5), alog = randv(d.nv, 0.5),
      dtb = randv(d.nv, 0.5), W0 = randv(size_t(d.ck - 1) * C);
  if (bf16_rows) round_bf16(proj);
  float* dproj = bf16_rows ? nullptr : up(proj);
  bf16* dproj16 = bf16_rows ? up_bf16(proj) : nullptr;
  float *dcw = up(convw), *dal = up(alog), *ddt = up(dtb);
  const size_t w_stride = W0.size();
  Vec W4(4 * w_stride, 0.0);  // slot 1 holds the window (round 1: kSlotCur); a snapshot goes to slot 2
  std::copy(W0.begin(), W0.end(), W4.begin() + w_stride);
  DevParams* P = params(0, 1);
  GdnBufs bf = GdnBufs::prefill(cap, d);  // one layout for every row count: rows compare at the same offsets
  bf.base = dev<float>(bf.floats());
  float* dW = dev<float>(W4.size());
  const std::vector<float> W4f = as_f32(W4);
  struct Run {
    std::vector<float> bufs, win;
  };
  auto run = [&](int rows, int snap_row, bool fused, int r_step = 0, bool out16 = false) {
    CK(cudaMemset(bf.base, 0xff, bf.floats() * 4));  // NaN: what is not written stays so in both
    CK(cuda_copy(dW, W4f.data(), W4f.size() * 4, cudaMemcpyHostToDevice));
    const int snap_sel = snap_row >= 0 ? kSlotExplicit + 2 : -1;
    if (out16) {  // gdn_conv_prep_out16: q and k in bf16
      const bool took =
          bf16_rows
              ? gdn_conv_prep_out16(dproj16, ld, dproj16 + C + vd, dproj16 + C + vd + d.nv, ld, dcw, dW, w_stride,
                                    kSlotCur, kSlotCur, bf, kSlotCur, dal, ddt, P, rows, 0, snap_sel, snap_row, r_step)
              : gdn_conv_prep_out16(dproj, ld, dproj + C + vd, dproj + C + vd + d.nv, ld, dcw, dW, w_stride, kSlotCur,
                                    kSlotCur, bf, kSlotCur, dal, ddt, P, rows, 0, snap_sel, snap_row, r_step);
      if (!took) {
        std::printf("  FAIL gdn_conv_prep_out16 does not take these shapes\n");
        ++g_fail;
      }
    } else if (fused) {
      const bool took =
          bf16_rows ? gdn_conv_prep(dproj16, ld, dproj16 + C + vd, dproj16 + C + vd + d.nv, ld, dcw, dW, w_stride,
                                    kSlotCur, kSlotCur, bf, kSlotCur, dal, ddt, P, rows, 0, snap_sel, snap_row, r_step)
                    : gdn_conv_prep(dproj, ld, dproj + C + vd, dproj + C + vd + d.nv, ld, dcw, dW, w_stride, kSlotCur,
                                    kSlotCur, bf, kSlotCur, dal, ddt, P, rows, 0, snap_sel, snap_row, r_step);
      if (!took) {
        std::printf("  FAIL gdn_conv_prep does not take these shapes\n");
        ++g_fail;
      }
    } else if (bf16_rows) {
      gdn_conv(dproj16, ld, dcw, dW, w_stride, kSlotCur, kSlotCur, bf, kSlotCur, P, rows, 0, snap_sel, snap_row);
      gdn_prep(bf, kSlotCur, dproj16 + C + vd, dproj16 + C + vd + d.nv, ld, dal, ddt, P, rows, 0);
    } else {
      gdn_conv(dproj, ld, dcw, dW, w_stride, kSlotCur, kSlotCur, kSkipNever, bf, kSlotCur, P, rows, 0, snap_sel,
               snap_row);
      gdn_prep(bf, kSlotCur, dproj + C + vd, dproj + C + vd + d.nv, ld, dal, ddt, P, rows, 0);
    }
    CK(cudaDeviceSynchronize());
    Run r{std::vector<float>(bf.floats()), std::vector<float>(W4.size())};
    CK(cuda_copy(r.bufs.data(), bf.base, r.bufs.size() * 4, cudaMemcpyDeviceToHost));
    CK(cuda_copy(r.win.data(), dW, r.win.size() * 4, cudaMemcpyDeviceToHost));
    return r;
  };
  auto same = [](const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; };
  auto check = [&](bool ok, const std::string& what) {
    std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
    g_fail += !ok;
  };
  // The per-row regions of the prefill set: (offset, floats a row).
  const std::pair<size_t, int> regions[] = {
      {bf.o_v(), vd}, {bf.o_qn(), kd}, {bf.o_kn(), kd}, {bf.o_beta(), d.nv}, {bf.o_g(), d.nv}};
  for (const int rows : {17, 64, 65, 257, 1024}) {
    const Run plain = run(rows, -1, false), one = run(rows, -1, true);
    check(same(one.bufs.data(), plain.bufs.data(), one.bufs.size()) &&
              same(one.win.data(), plain.win.data(), one.win.size()),
          std::to_string(rows) + " rows: the bits of conv then prep (rows, advanced window)");
    for (const int snap : {0, rows / 2 + 1, 64, rows}) {
      if (snap > rows) continue;
      const Run ps = run(rows, snap, false), fs = run(rows, snap, true);
      check(same(fs.bufs.data(), ps.bufs.data(), fs.bufs.size()) && same(fs.win.data(), ps.win.data(), fs.win.size()),
            std::to_string(rows) + " rows, snapshot before row " + std::to_string(snap) + ": the same bits");
    }
  }
  // Rows a block takes: the same bits at any (8, the least the launcher takes, to 256).
  const Run base = run(257, 100, true);
  for (const int r_step : {8, 16, 128, 256}) {
    const Run o = run(257, 100, true, r_step);
    check(same(o.bufs.data(), base.bufs.data(), o.bufs.size()) && same(o.win.data(), base.win.data(), o.win.size()),
          "257 rows, " + std::to_string(r_step) + " rows a block: the bits of the launcher's choice");
  }
  // A row's bits do not depend on the rows after it (65 rows: blocks of 32; 257: of 64), and the window after 65
  // rows is the snapshot before row 65 of a longer pass.
  {
    const Run shorter = run(65, -1, true), longer = run(257, 65, true);
    bool prefix = true;
    for (const auto& [off, width] : regions)
      prefix &= same(shorter.bufs.data() + off, longer.bufs.data() + off, size_t(65) * width);
    check(prefix, "the first 65 rows of 257: the bits of 65 rows alone");
    check(same(shorter.win.data() + w_stride, longer.win.data() + 2 * w_stride, w_stride),
          "the window after 65 rows: the snapshot before row 65 of 257");
  }
  // q and k in bf16 (gdn_conv_prep_out16): each the float32 kernel's value rounded once to nearest, in the first half
  // of its region; v, beta, g, the snapshot and the advanced window the float32 kernel's bits.
  for (const int rows : {17, 257, 1024}) {
    const int snap = rows / 2 + 1;
    const Run f32 = run(rows, snap, true), h = run(rows, snap, true, 0, true);
    bool ok = same(h.win.data(), f32.win.data(), h.win.size());
    for (const auto& [off, width] : regions)
      if (off != bf.o_qn() && off != bf.o_kn())
        ok = ok && same(h.bufs.data() + off, f32.bufs.data() + off, size_t(rows) * width);
    for (const size_t off : {bf.o_qn(), bf.o_kn()}) {
      const auto* got = reinterpret_cast<const uint16_t*>(h.bufs.data() + off);
      for (size_t i = 0; i < size_t(rows) * kd && ok; ++i) ok = got[i] == bf16_bits_rn(f32.bufs[off + i]);
    }
    check(ok, std::to_string(rows) + " rows, q and k in bf16: the float32 kernel's values rounded, the rest its bits");
  }
  // q, k and v in bf16 (gdn_conv_prep_all16, bf16 input rows): q, k, v are the float32 kernel's values rounded once
  // to nearest in the first half of each region; beta, g, snapshot and advanced window keep the float32 bits.
  if (bf16_rows) {
    for (const int rows : {17, 257}) {
      const int snap = rows / 2 + 1;
      const Run f32 = run(rows, snap, true);
      CK(cudaMemset(bf.base, 0xff, bf.floats() * 4));
      CK(cuda_copy(dW, W4f.data(), W4f.size() * 4, cudaMemcpyHostToDevice));
      const bool took = gdn_conv_prep_all16(dproj16, ld, dproj16 + C + vd, dproj16 + C + vd + d.nv, ld, dcw, dW,
                                            w_stride, kSlotCur, kSlotCur, bf, kSlotCur, dal, ddt, P, rows, 0,
                                            kSlotExplicit + 2, snap, 0);
      CK(cudaDeviceSynchronize());
      Run h{std::vector<float>(bf.floats()), std::vector<float>(W4.size())};
      CK(cuda_copy(h.bufs.data(), bf.base, h.bufs.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(h.win.data(), dW, h.win.size() * 4, cudaMemcpyDeviceToHost));
      bool ok = took && same(h.win.data(), f32.win.data(), h.win.size()) &&
                same(h.bufs.data() + bf.o_beta(), f32.bufs.data() + bf.o_beta(), size_t(rows) * d.nv) &&
                same(h.bufs.data() + bf.o_g(), f32.bufs.data() + bf.o_g(), size_t(rows) * d.nv);
      check(ok, std::to_string(rows) + " rows, gdn_conv_prep_all16: exact beta, g, snapshot and window");
      for (const auto& [name, off, width] :
           std::vector<std::tuple<const char*, size_t, int>>{{"q", bf.o_qn(), kd}, {"k", bf.o_kn(), kd}, {"v", bf.o_v(), vd}}) {
        const auto* got16 = reinterpret_cast<const uint16_t*>(h.bufs.data() + off);
        Vec got(size_t(rows) * width), want(size_t(rows) * width);
        for (size_t i = 0; i < got.size(); ++i) {
          got[i] = from_bf16(got16[i]);
          want[i] = f32.bufs[off + i];
        }
        expect(std::to_string(rows) + " rows, gdn_conv_prep_all16 bf16 " + name + " vs f32", got, want, 1e-2);
      }
    }
  }
  // Against float64: v, normalised q (with 1/sqrt(dk)) and k, beta, g of 257 rows; the advanced window.
  {
    const int rows = 257;
    const Run o = run(rows, -1, true);
    Vec win = W0, got_v, want_v, got_qk, want_qk, got_bg, want_bg;
    int raised = 0;  // decays the floor raised
    for (int r = 0; r < rows; ++r) {
      const double* mixed = &proj[size_t(r) * ld];
      Vec conv(C);
      ops::conv_row(win.data(), mixed, convw.data(), C, d.ck, conv.data());
      ops::conv_push(win.data(), mixed, C, d.ck);
      for (int kh = 0; kh < d.nk; ++kh) {
        ops::l2norm(&conv[kh * d.dk], d.dk, 1e-6);
        ops::l2norm(&conv[kd + kh * d.dk], d.dk, 1e-6);
        for (int i = 0; i < d.dk; ++i) conv[kh * d.dk + i] /= std::sqrt(double(d.dk));
      }
      for (int i = 0; i < kd; ++i) {
        want_qk.push_back(conv[i]);
        got_qk.push_back(o.bufs[bf.o_qn() + size_t(r) * kd + i]);
        want_qk.push_back(conv[kd + i]);
        got_qk.push_back(o.bufs[bf.o_kn() + size_t(r) * kd + i]);
      }
      for (int i = 0; i < vd; ++i) {
        want_v.push_back(conv[2 * kd + i]);
        got_v.push_back(o.bufs[bf.o_v() + size_t(r) * vd + i]);
      }
      for (int h = 0; h < d.nv; ++h) {
        want_bg.push_back(ops::sigmoid(mixed[C + vd + h]));
        got_bg.push_back(o.bufs[bf.o_beta() + size_t(r) * d.nv + h]);
        const double g = -std::exp(alog[h]) * ops::softplus(mixed[C + vd + d.nv + h] + dtb[h]);
        raised += floored && g < d.g_min;
        want_bg.push_back(floored ? std::max(g, double(d.g_min)) : g);
        got_bg.push_back(o.bufs[bf.o_g() + size_t(r) * d.nv + h]);
      }
    }
    if (floored) {
      const bool binds = raised > 0 && raised < rows * d.nv;
      std::printf("  %-4s %-48s\n", binds ? "ok" : "FAIL",
                  ("the floor raises " + std::to_string(raised) + " of " + std::to_string(rows * d.nv) + " decays")
                      .c_str());
      g_fail += !binds;
    }
    expect("v vs float64", got_v, want_v, 1e-5);
    expect("q, k normalised vs float64", got_qk, want_qk, 1e-5);
    expect("beta, g vs float64", got_bg, want_bg, 1e-5);
    expect("advanced window vs float64", Vec(o.win.begin() + w_stride, o.win.begin() + 2 * w_stride), win, 1e-6);
  }
  CK(cudaFree(bf.base));
  CK(cudaFree(dW));
}

// The chunked prefill recurrence (gdn_chunk) against the float64 rows, and the
// bits it promises: a pass that starts at a multiple of the alignment gives the
// bits of one pass over the same positions, and a row's output does not depend
// on where its pass ends.  pos0: the position of the first row.
void test_gdn_chunk(const GdnDims d, const int rows, const int pos0, const double tol) {
  std::printf("chunked gated delta net (nk %d, nv %d, dk %d, dv %d, %d rows from position %d)\n", d.nk, d.nv, d.dk,
              d.dv, rows, pos0);
  if (!gdn_chunk_device()) {
    std::printf("  (not on this GPU: the recurrence stays float32 there, as llama.cpp's)\n");
    return;
  }
  seed("chunked gated delta net", d.nk, d.nv, d.dk, d.dv, rows, pos0);
  const int kd = d.nk * d.dk, rep = d.nv / d.nk, C = d.C(), vd = d.nv * d.dv;
  // per-row inputs: normalised q (with 1/sqrt(dk)) and k per key head, v per value head, beta, g
  Vec q(size_t(rows) * kd), k(size_t(rows) * kd), v = randv(size_t(rows) * vd), beta(size_t(rows) * d.nv),
      g(size_t(rows) * d.nv);
  for (int r = 0; r < rows; ++r)
    for (int kh = 0; kh < d.nk; ++kh) {
      Vec a = randv(d.dk), b = randv(d.dk);
      ops::l2norm(a.data(), d.dk, 1e-6);
      ops::l2norm(b.data(), d.dk, 1e-6);
      for (int i = 0; i < d.dk; ++i) {
        q[(size_t(r) * d.nk + kh) * d.dk + i] = a[i] / std::sqrt(double(d.dk));
        k[(size_t(r) * d.nk + kh) * d.dk + i] = b[i];
      }
    }
  std::uniform_real_distribution<double> ub(0.05, 0.95), ug(-1.5, -0.01);
  for (auto& x : beta) x = ub(rng);
  for (auto& x : g) x = ug(rng);
  const Vec S0 = randv(size_t(d.nv) * d.dv * d.dk, 0.2);
  // reference, row by row
  Vec S = S0, o(size_t(rows) * vd);
  for (int r = 0; r < rows; ++r)
    for (int h = 0; h < d.nv; ++h) {
      const int kh = h / rep;
      ops::gdn_row(&S[size_t(h) * d.dv * d.dk], &q[(size_t(r) * d.nk + kh) * d.dk], &k[(size_t(r) * d.nk + kh) * d.dk],
                   &v[size_t(r) * vd + h * d.dv], beta[size_t(r) * d.nv + h], g[size_t(r) * d.nv + h], d.dk, d.dv,
                   &o[size_t(r) * vd + h * d.dv]);
    }
  // A prefill set holding rows [r0, r1) of the inputs, the state in slot 1 (round 1).
  const size_t s_stride = S0.size();
  struct Pass {
    float *S, *out;
    GdnBufs bf;
  };
  auto pass = [&](int r0, int r1, float* dS, bool in16 = false) {
    const int n = r1 - r0;
    GdnBufs bf = GdnBufs::prefill(std::max(n, gdn_chunk_rows()), d);  // a prefill set is never smaller
    std::vector<float> host(bf.floats(), 0.f);
    auto* q16 = reinterpret_cast<uint16_t*>(host.data() + bf.o_qn());
    auto* k16 = reinterpret_cast<uint16_t*>(host.data() + bf.o_kn());
    for (int r = 0; r < n; ++r) {
      for (int i = 0; i < kd; ++i) {
        const float qv = float(q[size_t(r0 + r) * kd + i]), kv = float(k[size_t(r0 + r) * kd + i]);
        if (in16) {  // gdn_conv_prep_out16's layout: bf16 in the first half of each region
          q16[size_t(r) * kd + i] = bf16_bits_rn(qv);
          k16[size_t(r) * kd + i] = bf16_bits_rn(kv);
        } else {
          host[bf.o_qn() + size_t(r) * kd + i] = qv;
          host[bf.o_kn() + size_t(r) * kd + i] = kv;
        }
      }
      for (int i = 0; i < vd; ++i) host[bf.o_v() + size_t(r) * vd + i] = float(v[size_t(r0 + r) * vd + i]);
      for (int h = 0; h < d.nv; ++h) {
        host[bf.o_beta() + size_t(r) * d.nv + h] = float(beta[size_t(r0 + r) * d.nv + h]);
        host[bf.o_g() + size_t(r) * d.nv + h] = float(g[size_t(r0 + r) * d.nv + h]);
      }
    }
    bf.base = dev<float>(host.size());
    CK(cuda_copy(bf.base, host.data(), host.size() * 4, cudaMemcpyHostToDevice));
    float* dout = dev<float>(size_t(n) * vd);
    if (!gdn_chunk_fits(dS, s_stride, bf, dout, n)) {
      std::printf("  FAIL gdn_chunk_fits does not take these shapes\n");
      ++g_fail;
    }
    const bool took = in16 ? gdn_chunk_in16(dS, s_stride, kSlotCur, bf, params(pos0 + r0, 1), pos0 + r0, dout, n, 0)
                           : gdn_chunk(dS, s_stride, kSlotCur, bf, params(pos0 + r0, 1), pos0 + r0, dout, n, 0);
    if (!took) {
      std::printf("  FAIL gdn_chunk%s does not take these shapes\n", in16 ? "_in16" : "");
      ++g_fail;
    }
    return Pass{dS, dout, bf};
  };
  Vec S4(4 * s_stride, 0.0);
  std::copy(S0.begin(), S0.end(), S4.begin() + s_stride);
  const Pass one = pass(0, rows, up(S4));
  const Vec out1 = down(one.out, size_t(rows) * vd), state1 = down(one.S, 4 * s_stride);
  expect("outputs", out1, o, tol);
  expect("state", Vec(state1.begin() + s_stride, state1.begin() + 2 * s_stride), S, tol);
  // q and k in bf16 (gdn_chunk_in16 on gdn_conv_prep_out16's layout): the bits of the float32 rows (rounded so anyway).
  {
    const Pass h = pass(0, rows, up(S4), true);
    expect("q and k in bf16: the float32 rows' output bits", down(h.out, size_t(rows) * vd), out1, 0);
    expect("q and k in bf16: the float32 rows' state bits", down(h.S, 4 * s_stride), state1, 0);
  }
  // Two passes split where an aligned chunk starts: the bits of one pass.
  const int A = gdn_chunk_align();
  const int cut = (pos0 / A + 1) * A - pos0 + A;  // the second aligned position after pos0
  if (cut < rows) {
    float* dS = up(S4);
    const Pass a = pass(0, cut, dS), b = pass(cut, rows, dS);
    Vec out2 = down(a.out, size_t(cut) * vd);
    const Vec tail = down(b.out, size_t(rows - cut) * vd);
    out2.insert(out2.end(), tail.begin(), tail.end());
    expect("passes split at an aligned position: same output bits", out2, out1, 0);
    expect("passes split at an aligned position: same state bits", down(dS, 4 * s_stride), state1, 0);
  }
  // A shorter pass: the same bits for its rows.
  const int n1 = std::max(1, rows / 2 + 7);
  if (n1 < rows) {
    const Pass s = pass(0, n1, up(S4));
    expect("a row's output does not depend on the pass end", down(s.out, size_t(n1) * vd),
           Vec(out1.begin(), out1.begin() + size_t(n1) * vd), 0);
  }
  // Warp-local bf16 q/k/v -> bf16 o scan (gdn_chunk_all16) and bf16 gated norm + Q8 staging
  // (gdn_gated_norm_split_o16) against float64 reference.
  {
    GdnBufs bfa = GdnBufs::prefill(std::max(rows, gdn_chunk_rows()), d);
    std::vector<float> host(bfa.floats(), 0.f);
    auto* q16 = reinterpret_cast<uint16_t*>(host.data() + bfa.o_qn());
    auto* k16 = reinterpret_cast<uint16_t*>(host.data() + bfa.o_kn());
    auto* v16 = reinterpret_cast<uint16_t*>(host.data() + bfa.o_v());
    for (int r = 0; r < rows; ++r) {
      for (int i = 0; i < kd; ++i) {
        q16[size_t(r) * kd + i] = bf16_bits_rn(float(q[size_t(r) * kd + i]));
        k16[size_t(r) * kd + i] = bf16_bits_rn(float(k[size_t(r) * kd + i]));
      }
      for (int i = 0; i < vd; ++i) v16[size_t(r) * vd + i] = bf16_bits_rn(float(v[size_t(r) * vd + i]));
      for (int h = 0; h < d.nv; ++h) {
        host[bfa.o_beta() + size_t(r) * d.nv + h] = float(beta[size_t(r) * d.nv + h]);
        host[bfa.o_g() + size_t(r) * d.nv + h] = float(g[size_t(r) * d.nv + h]);
      }
    }
    bfa.base = dev<float>(host.size());
    CK(cuda_copy(bfa.base, host.data(), host.size() * 4, cudaMemcpyHostToDevice));
    float* dS16 = up(S4);
    bf16* dout16 = dev<bf16>(size_t(rows) * vd);
    const bool took = gdn_chunk_all16(dS16, s_stride, kSlotCur, bfa, params(pos0, 1), pos0, dout16, rows, 0);
    if (!took) {
      std::printf("  FAIL gdn_chunk_all16 does not take these shapes\n");
      ++g_fail;
    }
    const Vec out_all16 = down_bf16(dout16, size_t(rows) * vd);
    const Vec st_all16 = down(dS16, 4 * s_stride);
    expect("gdn_chunk_all16 bf16 outputs vs float64", out_all16, o, std::max(tol, 1.5e-2));
    expect("gdn_chunk_all16 state vs float64", Vec(st_all16.begin() + s_stride, st_all16.begin() + 2 * s_stride), S,
           std::max(tol, 1.5e-2));
    if (gdn_gated_norm_o16_takes(d)) {
      Vec z = randv(size_t(rows) * vd, 0.8), nw = randv(size_t(d.dv), 0.5);
      round_bf16(z);
      bf16* dz16 = up_bf16(z);
      float* dnw = up(nw);
      const size_t sc_bytes = scratch_bytes(rows, vd, true);
      auto* sc_mem = dev<uint8_t>(sc_bytes);
      const Scratch sc = scratch_in(sc_mem, sc_bytes, rows, vd, true);
      Launch L = TL;
      L.scratch = &sc;
      gdn_gated_norm_split_o16(dout16, dz16, vd, dnw, 1e-6f, rows, d, L, true);
      CK(cudaDeviceSynchronize());
      std::vector<int8_t> hq(size_t(rows) * vd);
      std::vector<float> hd(hq.size() / 32);
      CK(cuda_copy(hq.data(), sc.q8, hq.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(hd.data(), sc.q8_scale, hd.size() * 4, cudaMemcpyDeviceToHost));
      Vec got_q8(hq.size()), want_gn(hq.size()), tmp(d.dv);
      for (size_t i = 0; i < hq.size(); ++i) got_q8[i] = double(hq[i]) * hd[i / 32];
      for (int r = 0; r < rows; ++r)
        for (int h = 0; h < d.nv; ++h) {
          const size_t off = size_t(r) * vd + size_t(h) * d.dv;
          ops::rmsnorm(&out_all16[off], nw.data(), d.dv, 1e-6, 0.0, tmp.data());
          for (int i = 0; i < d.dv; ++i) want_gn[off + i] = tmp[i] * ops::silu(z[off + i]);
        }
      expect("gdn_gated_norm_split_o16 Q8 staged vs float64", got_q8, want_gn, 1.5e-2);
      // The 8-bit rows fusion=0 stages (gdn_gated_norm_split on float32 O holding those values), bit for bit.
      const size_t n = size_t(rows) * vd;
      float *do32 = up(out_all16), *dz32 = up(z), *dy = dev<float>(3 * n);
      gdn_gated_norm_split(do32, dz16, vd, dnw, 1e-6f, rows, d, L, true);
      CK(cudaDeviceSynchronize());
      std::vector<int8_t> hq32(hq.size());
      std::vector<float> hd32(hd.size());
      CK(cuda_copy(hq32.data(), sc.q8, hq32.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(hd32.data(), sc.q8_scale, hd32.size() * 4, cudaMemcpyDeviceToHost));
      const bool q8_same = hq32 == hq && std::memcmp(hd32.data(), hd.data(), hd.size() * 4) == 0;
      std::printf("  %-4s gdn_gated_norm_split_o16: gdn_gated_norm_split's 8-bit rows from float32 O\n",
                  q8_same ? "ok" : "FAIL");
      g_fail += !q8_same;
      // The float32 rows a GEMM that reads them gets (gdn_layer's bf16 rows pass where gemm takes them to per-row
      // INT8): on bf16 z, and on bf16 O and z, the bits of gdn_gated_norm on float32 O and z holding those values,
      // which fusion=0 computes.
      gdn_gated_norm(do32, dz32, vd, dnw, 1e-6f, dy, rows, d, 0);
      gdn_gated_norm(do32, dz16, vd, dnw, 1e-6f, dy + n, rows, d, 0);
      gdn_gated_norm(dout16, dz16, vd, dnw, 1e-6f, dy + 2 * n, rows, d, 0);
      CK(cudaDeviceSynchronize());
      std::vector<float> hy(3 * n);
      CK(cuda_copy(hy.data(), dy, hy.size() * 4, cudaMemcpyDeviceToHost));
      const bool z16_same = std::memcmp(hy.data(), hy.data() + n, n * 4) == 0;
      const bool o16_same = std::memcmp(hy.data(), hy.data() + 2 * n, n * 4) == 0;
      std::printf("  %-4s gdn_gated_norm on bf16 z: float32 z's bits\n", z16_same ? "ok" : "FAIL");
      std::printf("  %-4s gdn_gated_norm on bf16 O and z: float32 O's and z's bits\n", o16_same ? "ok" : "FAIL");
      g_fail += !z16_same + !o16_same;
      expect("gdn_gated_norm on bf16 O and z vs float64", Vec(hy.begin() + 2 * n, hy.end()), want_gn, 1e-5);
      CK(cudaFree(do32));
      CK(cudaFree(dz32));
      CK(cudaFree(dy));
      CK(cudaFree(dz16));
      CK(cudaFree(dnw));
      CK(cudaFree(sc_mem));
    }
    CK(cudaFree(bfa.base));
    CK(cudaFree(dS16));
    CK(cudaFree(dout16));
  }
}

void test_grouped_conv() {
  std::printf("grouped conv\n");
  seed("grouped conv");
  const int B = 16, H = 64, taps = 2, group = 16, G = H / group, ld_delta = 2 * taps * G;
  Vec x = randv(size_t(B) * H), delta = randv(size_t(B) * ld_delta, 0.3), base = randv(size_t(taps) * H, 0.5),
      y0 = randv(size_t(B) * H);
  Vec d0(size_t(B) * taps * G);
  for (int r = 0; r < B; ++r)
    for (int i = 0; i < taps * G; ++i) d0[size_t(r) * taps * G + i] = delta[size_t(r) * ld_delta + taps * G + i];
  Vec want(x.size());
  ops::grouped_conv(x.data(), d0.data(), base.data(), B, H, taps, group, B, want.data());
  for (size_t i = 0; i < want.size(); ++i) want[i] += y0[i];
  float *dx = up(x), *dd = up(delta), *db = up(base), *dy = up(y0);
  grouped_conv(dx, H, dd + taps * G, ld_delta, db, H, taps, group, dy, H, B, true, 0);
  expect("side 1, accumulate", down(dy, want.size()), want, 1e-6);

  // Gate 1/2/4: grouped_conv_split (q8=true and q8=false 3-plane bf16) matches grouped_conv + staging bit-for-bit.
  float* dy0 = dev<float>(size_t(B) * H);
  grouped_conv(dx, H, dd, ld_delta, db, H, taps, group, dy0, H, B, false, 0);
  blocks_stage(dy0, H, H, B, TL, true);
  const Q8Rows ref_q8 = q8_rows(B, H);
  grouped_conv_split(dx, H, dd, ld_delta, db, H, taps, group, B, TL, true);
  const bool q8_ok = q8_rows(B, H) == ref_q8;
  std::printf("  %-4s %-48s\n", q8_ok ? "ok" : "FAIL", "grouped_conv_split q8 == grouped_conv + blocks_stage");
  g_fail += !q8_ok;

  // Row-independence (Gate 4): shorter block prefix matches first rows bit-for-bit.
  const int B_sub = 5;
  grouped_conv_split(dx, H, dd, ld_delta, db, H, taps, group, B_sub, TL, true);
  const Q8Rows sub_q8 = q8_rows(B_sub, H);
  blocks_stage(dy0, H, H, B_sub, TL, true);
  const bool sub_ok = sub_q8 == q8_rows(B_sub, H);
  std::printf("  %-4s %-48s\n", sub_ok ? "ok" : "FAIL", "grouped_conv_split q8 prefix row-independent");
  g_fail += !sub_ok;

  // 3-plane bf16 split (q8=false): bit-identical to grouped_conv output split into (hi, mid, lo).
  grouped_conv_split(dx, H, dd, ld_delta, db, H, taps, group, B, TL, false);
  const Vec ref_f = down(dy0, size_t(B) * H);
  const size_t n = size_t(B) * H;
  std::vector<uint16_t> hi(n), mid(n), lo(n);
  CK(cuda_copy(hi.data(), TL.scratch->plane(0, B, H, "test"), n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
  CK(cuda_copy(mid.data(), TL.scratch->plane(1, B, H, "test"), n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
  CK(cuda_copy(lo.data(), TL.scratch->plane(2, B, H, "test"), n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
  bool split_ok = true;
  for (size_t i = 0; i < n; ++i) {
    const float v = static_cast<float>(ref_f[i]);
    const bf16 h = __float2bfloat16_rn(v);
    const float r1 = v - __bfloat162float(h);
    const bf16 m = __float2bfloat16_rn(r1);
    const bf16 l = __float2bfloat16_rn(r1 - __bfloat162float(m));
    uint16_t hb, mb, lb;
    std::memcpy(&hb, &h, 2);
    std::memcpy(&mb, &m, 2);
    std::memcpy(&lb, &l, 2);
    if (hi[i] != hb || mid[i] != mb || lo[i] != lb) {
      split_ok = false;
      break;
    }
  }
  std::printf("  %-4s %-48s\n", split_ok ? "ok" : "FAIL", "grouped_conv_split bf16 3-plane exact");
  g_fail += !split_ok;

  // hi_only=true (NVFP4 single-plane): writes plane 0 bit-exact and leaves planes 1 & 2 untouched.
  {
    for (int p = 0; p < 3; ++p)
      CK(cudaMemset(TL.scratch->plane(p, B, H, "clr"), 0xA5, n * sizeof(uint16_t)));
    grouped_conv_split(dx, H, dd, ld_delta, db, H, taps, group, B, TL, false, /*hi_only=*/true);
    std::vector<uint16_t> h0(n), h1(n), h2(n);
    CK(cuda_copy(h0.data(), TL.scratch->plane(0, B, H, "hi"), n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CK(cuda_copy(h1.data(), TL.scratch->plane(1, B, H, "hi"), n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CK(cuda_copy(h2.data(), TL.scratch->plane(2, B, H, "hi"), n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    const bool untouched = std::all_of(h1.begin(), h1.end(), [](uint16_t v) { return v == 0xA5A5u; }) &&
                           std::all_of(h2.begin(), h2.end(), [](uint16_t v) { return v == 0xA5A5u; });
    const bool hi_ok = (h0 == hi) && untouched;
    std::printf("  %-4s %-48s\n", hi_ok ? "ok" : "FAIL", "grouped_conv_split bf16 hi_only exact");
    g_fail += !hi_ok;
  }

  // Gate 1/2/4: grouped_conv_add_rmsnorm matches grouped_conv(accumulate=true) + rmsnorm / rmsnorm_split bit-for-bit
  // across stage=false, stage=true (q8, bf16 3-plane, and hi_only), norm_from > 0 (DFlash2 draft_from), wide widths
  // within kNormCache (H = 5120..8192), the post-kNormCache tail loop (H = 8704 > kNormCache * 512), non-power-of-two
  // groups, and R=1 vs R=16 row-count independence.
  auto same_f32 = [](const float* a, const float* b, size_t count) {
    CK(cudaDeviceSynchronize());
    std::vector<uint32_t> ha(count), hb(count);
    CK(cuda_copy(ha.data(), a, count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cuda_copy(hb.data(), b, count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    return ha == hb;
  };
  auto check_add_norm = [&](int rows, int h_dim, int grp, int n_from, int n_rows, bool stage, bool q8,
                            const char* label) {
    const int g_cnt = h_dim / grp, ld_d = 2 * taps * g_cnt;
    seed("grouped conv add norm", rows, h_dim, n_from, stage ? (q8 ? 2 : 1) : 0);
    Vec vx = randv(size_t(rows) * h_dim), vd = randv(size_t(rows) * ld_d, 0.3),
        vb = randv(size_t(taps) * h_dim, 0.5), vy0 = randv(size_t(rows) * h_dim), vw = randv(h_dim, 0.4);
    const float offset = 1.f, eps = 1e-6f;
    float *d_x = up(vx), *d_d = up(vd), *d_b = up(vb), *d_w = up(vw);
    float *d_y_ref = up(vy0), *d_y_got = up(vy0);
    float *d_n_ref = dev<float>(size_t(n_rows) * h_dim), *d_n_got = dev<float>(size_t(n_rows) * h_dim);

    const size_t sc_bytes = scratch_bytes(16, h_dim, false);
    auto* sc_mem = dev<uint8_t>(sc_bytes);
    const Scratch sc = scratch_in(sc_mem, sc_bytes, 16, h_dim, false);
    Launch L = TL;
    L.scratch = &sc;

    grouped_conv(d_x, h_dim, d_d + taps * g_cnt, ld_d, d_b, h_dim, taps, grp, d_y_ref, h_dim, rows, true, 0);
    if (stage) {
      rmsnorm_split(d_y_ref + size_t(n_from) * h_dim, h_dim, d_w, offset, eps, n_rows, h_dim, L, q8, d_n_ref);
    } else {
      rmsnorm(d_y_ref + size_t(n_from) * h_dim, h_dim, d_w, offset, eps, d_n_ref, h_dim, n_rows, h_dim, 0);
    }
    CK(cudaDeviceSynchronize());
    std::vector<int8_t> ref_q;
    std::vector<float> ref_d, ref_s;
    std::vector<uint16_t> ref_hi, ref_mid, ref_lo;
    if (stage && q8) {
      const size_t nq = size_t(n_rows) * h_dim;
      ref_q.resize(nq), ref_d.resize(nq / 32), ref_s.resize(nq / 16);
      CK(cuda_copy(ref_q.data(), sc.q8, nq, cudaMemcpyDeviceToHost));
      CK(cuda_copy(ref_d.data(), sc.q8_scale, ref_d.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(ref_s.data(), sc.q8_sums, ref_s.size() * 4, cudaMemcpyDeviceToHost));
    } else if (stage && !q8) {
      const size_t np = size_t(n_rows) * h_dim;
      ref_hi.resize(np), ref_mid.resize(np), ref_lo.resize(np);
      CK(cuda_copy(ref_hi.data(), sc.plane(0, n_rows, h_dim, "ref"), np * 2, cudaMemcpyDeviceToHost));
      CK(cuda_copy(ref_mid.data(), sc.plane(1, n_rows, h_dim, "ref"), np * 2, cudaMemcpyDeviceToHost));
      CK(cuda_copy(ref_lo.data(), sc.plane(2, n_rows, h_dim, "ref"), np * 2, cudaMemcpyDeviceToHost));
    }

    CK(cudaMemset(d_n_got, 0xFF, size_t(n_rows) * h_dim * sizeof(float)));
    grouped_conv_add_rmsnorm(d_x, h_dim, d_d + taps * g_cnt, ld_d, d_b, h_dim, taps, grp, d_y_got, h_dim, rows, d_w,
                             offset, eps, n_from, n_rows, d_n_got, h_dim, L, stage, q8);
    bool ok = same_f32(d_y_got, d_y_ref, size_t(rows) * h_dim) &&
              same_f32(d_n_got, d_n_ref, size_t(n_rows) * h_dim);
    if (stage && q8) {
      const size_t nq = size_t(n_rows) * h_dim;
      std::vector<int8_t> got_q(nq);
      std::vector<float> got_d(nq / 32), got_s(nq / 16);
      CK(cuda_copy(got_q.data(), sc.q8, nq, cudaMemcpyDeviceToHost));
      CK(cuda_copy(got_d.data(), sc.q8_scale, got_d.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(got_s.data(), sc.q8_sums, got_s.size() * 4, cudaMemcpyDeviceToHost));
      ok = ok && got_q == ref_q &&
           std::memcmp(got_d.data(), ref_d.data(), ref_d.size() * 4) == 0 &&
           std::memcmp(got_s.data(), ref_s.data(), ref_s.size() * 4) == 0;
    } else if (stage && !q8) {
      const size_t np = size_t(n_rows) * h_dim;
      std::vector<uint16_t> got_hi(np), got_mid(np), got_lo(np);
      CK(cuda_copy(got_hi.data(), sc.plane(0, n_rows, h_dim, "got"), np * 2, cudaMemcpyDeviceToHost));
      CK(cuda_copy(got_mid.data(), sc.plane(1, n_rows, h_dim, "got"), np * 2, cudaMemcpyDeviceToHost));
      CK(cuda_copy(got_lo.data(), sc.plane(2, n_rows, h_dim, "got"), np * 2, cudaMemcpyDeviceToHost));
      ok = ok && got_hi == ref_hi && got_mid == ref_mid && got_lo == ref_lo;
      // Also verify hi_only=true (NVFP4 DFlash2 path): matches plane 0 and leaves planes 1 & 2 untouched.
      if (n_rows <= 16) {
        CK(cuda_copy(d_y_got, as_f32(vy0).data(), vy0.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_n_got, 0xFF, size_t(n_rows) * h_dim * sizeof(float)));
        for (int p = 0; p < 3; ++p) CK(cudaMemset(sc.plane(p, n_rows, h_dim, "clr"), 0xA5, np * 2));
        grouped_conv_add_rmsnorm(d_x, h_dim, d_d + taps * g_cnt, ld_d, d_b, h_dim, taps, grp, d_y_got, h_dim, rows, d_w,
                                 offset, eps, n_from, n_rows, d_n_got, h_dim, L, true, false, /*hi_only=*/true);
        std::vector<uint16_t> hi_only_p0(np), hi_only_p1(np), hi_only_p2(np);
        CK(cuda_copy(hi_only_p0.data(), sc.plane(0, n_rows, h_dim, "hi"), np * 2, cudaMemcpyDeviceToHost));
        CK(cuda_copy(hi_only_p1.data(), sc.plane(1, n_rows, h_dim, "hi"), np * 2, cudaMemcpyDeviceToHost));
        CK(cuda_copy(hi_only_p2.data(), sc.plane(2, n_rows, h_dim, "hi"), np * 2, cudaMemcpyDeviceToHost));
        const bool untouched =
            std::all_of(hi_only_p1.begin(), hi_only_p1.end(), [](uint16_t v) { return v == 0xA5A5u; }) &&
            std::all_of(hi_only_p2.begin(), hi_only_p2.end(), [](uint16_t v) { return v == 0xA5A5u; });
        ok = ok && same_f32(d_y_got, d_y_ref, size_t(rows) * h_dim) &&
             same_f32(d_n_got, d_n_ref, size_t(n_rows) * h_dim) && (hi_only_p0 == ref_hi) && untouched;
      }
    }
    std::printf("  %-4s %-48s\n", ok ? "ok" : "FAIL", label);
    g_fail += !ok;
    if (!stage && n_from == 0) {
      // Gate 1: float64 reference on the fused output.
      Vec vd1(size_t(rows) * taps * g_cnt);
      for (int r = 0; r < rows; ++r)
        for (int i = 0; i < taps * g_cnt; ++i)
          vd1[size_t(r) * taps * g_cnt + i] = vd[size_t(r) * ld_d + taps * g_cnt + i];
      Vec y64(size_t(rows) * h_dim), n64(size_t(n_rows) * h_dim);
      ops::grouped_conv(vx.data(), vd1.data(), vb.data(), rows, h_dim, taps, grp, rows, y64.data());
      for (size_t i = 0; i < y64.size(); ++i) y64[i] += vy0[i];
      for (int r = 0; r < n_rows; ++r)
        ops::rmsnorm(&y64[size_t(r) * h_dim], vw.data(), h_dim, eps, offset, &n64[size_t(r) * h_dim]);
      expect(std::string(label) + " vs float64", down(d_n_got, n64.size()), n64, 1e-5);
    }
    for (void* p : {static_cast<void*>(d_x), static_cast<void*>(d_d), static_cast<void*>(d_b), static_cast<void*>(d_w),
                    static_cast<void*>(d_y_ref), static_cast<void*>(d_y_got), static_cast<void*>(d_n_ref),
                    static_cast<void*>(d_n_got), static_cast<void*>(sc_mem)})
      CK(cudaFree(p));
  };
  check_add_norm(8, 2048, 32, 0, 8, false, false, "grouped_conv_add_rmsnorm f32 (H=2048)");
  check_add_norm(8, 2048, 32, 0, 8, true, true, "grouped_conv_add_rmsnorm q8 (H=2048)");
  check_add_norm(8, 2048, 32, 0, 8, true, false, "grouped_conv_add_rmsnorm bf16 3-plane (H=2048)");
  check_add_norm(8, 2048, 32, 1, 7, true, true, "grouped_conv_add_rmsnorm draft_from=1 q8");
  check_add_norm(8, 2048, 32, 1, 7, false, false, "grouped_conv_add_rmsnorm draft_from=1 f32");
  check_add_norm(16, 4096, 16, 0, 16, true, false, "grouped_conv_add_rmsnorm bf16 + hi_only (H=4096)");
  check_add_norm(16, 5120, 32, 0, 16, true, false, "grouped_conv_add_rmsnorm bf16 + hi_only (H=5120)");
  check_add_norm(16, 6656, 16, 0, 16, true, false, "grouped_conv_add_rmsnorm bf16 + hi_only (H=6656)");
  check_add_norm(16, 6656, 16, 1, 15, true, false, "grouped_conv_add_rmsnorm draft_from=1 (H=6656)");
  check_add_norm(16, 8192, 32, 0, 16, true, true, "grouped_conv_add_rmsnorm q8 (H=8192)");
  check_add_norm(4, 8704, 32, 0, 4, true, false, "grouped_conv_add_rmsnorm tail bf16 (H=8704)");
  check_add_norm(4, 5632, 32, 0, 4, true, true, "grouped_conv_add_rmsnorm wide q8 (H=5632)");
  check_add_norm(4, 5632, 32, 0, 4, true, false, "grouped_conv_add_rmsnorm wide bf16 (H=5632)");
  check_add_norm(4, 384, 3, 0, 4, false, false, "grouped_conv_add_rmsnorm odd group=3 (H=384)");
  check_add_norm(4, 4098, 6, 0, 4, true, false, "grouped_conv_add_rmsnorm non-pow2 group=6 (H=4098)");

  // Gate 4: R=1 vs R=16 row-count independence at Muse 30B DFlash2 width (H=6656, group=16, hi_only & 3-plane).
  {
    const int H6 = 6656, grp6 = 16, G6 = H6 / grp6, ld_d6 = 2 * taps * G6;
    seed("grouped_conv_add_rmsnorm_gate4", H6, grp6);
    Vec vx = randv(size_t(16) * H6), vd = randv(size_t(16) * ld_d6, 0.3),
        vb = randv(size_t(taps) * H6, 0.5), vy0 = randv(size_t(16) * H6), vw = randv(H6, 0.4);
    float *d_x = up(vx), *d_d = up(vd), *d_b = up(vb), *d_w = up(vw);
    float *d_y16 = up(vy0), *d_y1 = up(Vec(vy0.begin(), vy0.begin() + H6));
    float *d_n16 = dev<float>(size_t(16) * H6), *d_n1 = dev<float>(size_t(H6));
    const size_t sc_bytes = scratch_bytes(16, H6, false);
    auto* sc_mem = dev<uint8_t>(sc_bytes);
    const Scratch sc = scratch_in(sc_mem, sc_bytes, 16, H6, false);
    Launch L = TL;
    L.scratch = &sc;
    grouped_conv_add_rmsnorm(d_x, H6, d_d + taps * G6, ld_d6, d_b, H6, taps, grp6, d_y16, H6, 16, d_w, 1.f, 1e-6f,
                             0, 16, d_n16, H6, L, true, false, /*hi_only=*/true);
    std::vector<uint16_t> p0_16(H6);
    CK(cuda_copy(p0_16.data(), sc.plane(0, 16, H6, "g4"), size_t(H6) * 2, cudaMemcpyDeviceToHost));
    grouped_conv_add_rmsnorm(d_x, H6, d_d + taps * G6, ld_d6, d_b, H6, taps, grp6, d_y1, H6, 1, d_w, 1.f, 1e-6f,
                             0, 1, d_n1, H6, L, true, false, /*hi_only=*/true);
    std::vector<uint16_t> p0_1(H6);
    CK(cuda_copy(p0_1.data(), sc.plane(0, 1, H6, "g4"), size_t(H6) * 2, cudaMemcpyDeviceToHost));
    const bool ok = same_f32(d_y1, d_y16, size_t(H6)) && same_f32(d_n1, d_n16, size_t(H6)) && (p0_1 == p0_16);
    std::printf("  %-4s %-48s\n", ok ? "ok" : "FAIL", "grouped_conv_add_rmsnorm Gate 4 R=1 vs R=16 (H=6656)");
    g_fail += !ok;
    for (void* p : {static_cast<void*>(d_x), static_cast<void*>(d_d), static_cast<void*>(d_b), static_cast<void*>(d_w),
                    static_cast<void*>(d_y16), static_cast<void*>(d_y1), static_cast<void*>(d_n16),
                    static_cast<void*>(d_n1), static_cast<void*>(sc_mem)})
      CK(cudaFree(p));
  }
}



// Hyper-Connection prefill up projection fused with the stream mix (gemm_q8_0_tma_hc_mix, sm_120a): the bits of
// hc_scatter_rmsnorm + gemm_q8_0_tma into [rows][streams H] + hc_rows (gate 2), reading hc_norm or recomputing it from
// wide and inv_rms; at the table's runs the configured block kernels' bits (the unfused layer's GEMM); each row's bits
// whatever the pass's rows (gate 4); float64 on the rounded inputs (gate 1).  Also: a prefill pass's norm staged in 8
// bits gives blocks_stage's rows of hc_norm (hc_layer stages hc.down's input so where it skips hc_norm).
void test_hc_prefill_tma_mix() {
  if (!gemm_q8_0_tma_supported()) {
    std::printf("  skip hc prefill TMA mix: gemm_q8_0_tma does not run here (sm_120a only)\n");
    return;
  }
  auto raw = [](const float* p, size_t n) {
    CK(cudaDeviceSynchronize());
    std::vector<float> h(n);
    CK(cuda_copy(h.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost));
    return h;
  };
  auto same = [](const std::vector<float>& a, const std::vector<float>& b, size_t n) {
    return a.size() >= n && b.size() >= n && std::memcmp(a.data(), b.data(), n * sizeof(float)) == 0;
  };
  auto check_flag = [](bool ok, const std::string& label) {
    std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", label.c_str());
    g_fail += !ok;
  };
  constexpr int kMaxRows = 128;
  const double eps = 1e-6, offset = 1.0;
  for (int streams : {2, 4})
    for (int H : {128, 192, 99, 2048})
      for (int rank : {256, 512}) {
        if (H == 99 && rank == 512) continue;
        seed("hc prefill tma mix", streams, H, rank);
        const int W = streams * H, windows = rank / 256;
        const std::string shape =
            "hc prefill C=" + std::to_string(streams) + " H=" + std::to_string(H) + " rank=" + std::to_string(rank);
        const size_t sc_bytes = scratch_bytes(kMaxRows, std::max(W, rank), true);
        auto* sc_mem = dev<uint8_t>(sc_bytes);
        const Scratch sc = scratch_in(sc_mem, sc_bytes, kMaxRows, std::max(W, rank), true);
        Launch L = TL;  // the tests' generic options: gemm_blocks on the configured block kernels, not q8_tma's
        L.scratch = &sc;
        const int tuning = L.opt ? L.opt->tuning : -1;

        const Vec wide0 = randv(size_t(kMaxRows) * W), xs = randv(size_t(kMaxRows) * H);
        const Vec inj = randv(size_t(kMaxRows) * streams), nw = randv(W, 0.2), act = randv(size_t(kMaxRows) * rank);
        Vec up_w = randv(size_t(W) * rank, 0.1);
        round_bf16(up_w);
        bf16* d_upb = up_bf16(up_w);
        auto* d_pay = dev<uint8_t>(size_t(W) * rank);
        auto* d_usc = dev<uint16_t>(size_t(W) * (rank / 32));
        quantize_q8_0(d_upb, W, rank, d_pay, d_usc, 0);
        const BlockMat upq{d_pay, d_usc, FLYX_DT_GGML_Q8_0, W, true};
        float *d_xs = up(xs), *d_inj = up(inj), *d_nw = up(nw), *d_act = up(act);
        const std::vector<float> wide0_f = as_f32(wide0);
        auto* d_wide = dev<float>(wide0.size());
        auto* d_norm = dev<float>(wide0.size());
        auto* d_inv = dev<float>(size_t(kMaxRows) * streams);
        auto* d_proj = dev<float>(size_t(kMaxRows) * W);
        auto* d_proj_b = dev<float>(size_t(kMaxRows) * W);
        auto* d_x = dev<float>(size_t(kMaxRows) * H);
        auto reset_wide = [&] {
          CK(cuda_copy(d_wide, wide0_f.data(), wide0_f.size() * sizeof(float), cudaMemcpyHostToDevice));
        };
        bool takes = true;
        // The pass's x as the unfused layer leaves it, from the scattered wide (x_scat: a pending scatter folded in).
        auto unfused = [&](int rows, int phase, int runs, bool scat) {
          reset_wide();
          hc_scatter_rmsnorm(scat ? d_xs : nullptr, d_inj, d_wide, nullptr, d_nw, float(offset), float(eps), d_norm,
                             rows, streams, H, L);
          blocks_stage(d_act, rank, rank, rows, L, true);
          takes = gemm_q8_0_tma(sc.q8, sc.q8_scale, upq.data, upq.scales, W, rank, d_proj, W, rows, false, runs, 0) &&
                  takes;
          hc_rows(phase, d_x, d_wide, d_norm, nullptr, d_proj, rows, streams, H, 0);
          return raw(d_x, size_t(rows) * H);
        };
        // Fused: hc_norm read (inv_rms null), or skipped (the norm staged in 8 bits where H allows, 1 / rms kept).
        auto fused = [&](int rows, int runs, bool scat, bool skip) {
          reset_wide();
          const bool stage = skip && H % 32 == 0;
          hc_scatter_rmsnorm(scat ? d_xs : nullptr, d_inj, d_wide, nullptr, d_nw, float(offset), float(eps),
                             stage ? nullptr : d_norm, rows, streams, H, L, stage, stage, skip ? d_inv : nullptr);
          blocks_stage(d_act, rank, rank, rows, L, true);
          CK(cudaMemset(d_x, 0xFF, size_t(rows) * H * sizeof(float)));
          takes = gemm_q8_0_tma_hc_mix(sc.q8, sc.q8_scale, upq.data, upq.scales, d_wide, d_nw, float(offset),
                                       skip ? d_inv : nullptr, skip ? nullptr : d_norm, d_x, rows, streams, H, rank,
                                       runs, 0) &&
                  takes;
          return raw(d_x, size_t(rows) * H);
        };

        // Gate 1's gains in float64, on the act's 8-bit rows and the Q8_0 weights (every rows' prefix of them).
        blocks_stage(d_act, rank, rank, kMaxRows, L, true);
        CK(cudaDeviceSynchronize());
        std::vector<int8_t> aq(size_t(kMaxRows) * rank), wq(size_t(W) * rank);
        std::vector<float> ad(aq.size() / 32);
        std::vector<uint16_t> wd(wq.size() / 32);
        CK(cuda_copy(aq.data(), sc.q8, aq.size(), cudaMemcpyDeviceToHost));
        CK(cuda_copy(ad.data(), sc.q8_scale, ad.size() * 4, cudaMemcpyDeviceToHost));
        CK(cuda_copy(wq.data(), upq.data, wq.size(), cudaMemcpyDeviceToHost));
        CK(cuda_copy(wd.data(), upq.scales, wd.size() * 2, cudaMemcpyDeviceToHost));
        Vec a64(aq.size()), w64(wq.size()), gain(size_t(kMaxRows) * W);
        for (size_t i = 0; i < aq.size(); ++i) a64[i] = double(aq[i]) * ad[i / 32];
        for (size_t i = 0; i < wq.size(); ++i) w64[i] = double(wq[i]) * from_f16(wd[i / 32]);
        for (int r = 0; r < kMaxRows; ++r)
          for (int n = 0; n < W; ++n) {
            double v = 0;
            for (int k = 0; k < rank; ++k) v += a64[size_t(r) * rank + k] * w64[size_t(n) * rank + k];
            gain[size_t(r) * W + n] = v;
          }

        const int table_runs = gemm_blocks_q8_runs(tuning, W, rank);
        std::vector<int> run_set{table_runs};
        for (int r = 1; r <= windows; ++r)
          if (r != table_runs) run_set.push_back(r);
        for (int runs : run_set)
          for (int phase : {FLYX_HC_MIX, FLYX_HC_COLLAPSE})
            for (bool scat : {false, true}) {
              const std::string tag = shape + " runs=" + std::to_string(runs) +
                                      (phase == FLYX_HC_MIX ? " mix" : " collapse") + (scat ? " +scatter" : "");
              bool by_norm = true, by_inv = true, by_blocks = true, staged = true;
              std::vector<float> full;
              for (int rows : {32, 65, kMaxRows}) {
                const std::vector<float> want = unfused(rows, phase, runs, scat);
                if (runs == table_runs) {  // the layer's own GEMM (the configured kernels): the TMA kernel's bits
                  CK(cudaMemset(d_proj_b, 0xFF, size_t(rows) * W * sizeof(float)));
                  gemm_blocks(d_act, rank, upq, rank, d_proj_b, W, rows, false, L);
                  by_blocks = by_blocks && same(raw(d_proj, size_t(rows) * W), raw(d_proj_b, size_t(rows) * W),
                                                size_t(rows) * W);
                }
                by_norm = by_norm && same(fused(rows, runs, scat, false), want, size_t(rows) * H);
                const std::vector<float> got = fused(rows, runs, scat, true);
                by_inv = by_inv && same(got, want, size_t(rows) * H);
                if (rows == kMaxRows) full = got;
                if (rows == 65 && H % 32 == 0 && runs == table_runs && phase == FLYX_HC_MIX) {
                  unfused(rows, phase, runs, scat);  // d_norm: the pass's hc_norm
                  reset_wide();
                  hc_scatter_rmsnorm(scat ? d_xs : nullptr, d_inj, d_wide, nullptr, d_nw, float(offset), float(eps),
                                     nullptr, rows, streams, H, L, true, true, d_inv);
                  CK(cudaDeviceSynchronize());
                  std::vector<int8_t> q_f(size_t(rows) * W), q_b(q_f.size());
                  std::vector<float> d_f(q_f.size() / 32), d_b(d_f.size());
                  CK(cuda_copy(q_f.data(), sc.q8, q_f.size(), cudaMemcpyDeviceToHost));
                  CK(cuda_copy(d_f.data(), sc.q8_scale, d_f.size() * 4, cudaMemcpyDeviceToHost));
                  blocks_stage(d_norm, W, W, rows, L, true);
                  CK(cudaDeviceSynchronize());
                  CK(cuda_copy(q_b.data(), sc.q8, q_b.size(), cudaMemcpyDeviceToHost));
                  CK(cuda_copy(d_b.data(), sc.q8_scale, d_b.size() * 4, cudaMemcpyDeviceToHost));
                  staged = q_f == q_b && std::memcmp(d_f.data(), d_b.data(), d_f.size() * 4) == 0;
                  check_flag(staged, tag + " the norm's staged 8-bit rows == blocks_stage(hc_norm)");
                }
              }
              check_flag(takes, tag + " gemm_q8_0_tma and gemm_q8_0_tma_hc_mix take the shapes");
              if (runs == table_runs)
                check_flag(by_blocks, tag + " gemm_q8_0_tma == gemm_blocks (32, 65, 128 rows), bit for bit");
              check_flag(by_norm, tag + " fused reading hc_norm == unfused (32, 65, 128 rows), bit for bit");
              check_flag(by_inv, tag + " fused from inv_rms == unfused (32, 65, 128 rows), bit for bit");
              // Gate 4: a row's bits whatever the pass's rows.
              check_flag(same(fused(32, runs, scat, true), full, size_t(32) * H),
                         tag + " rows 0..31 of a 32-row pass == of a 128-row one, bit for bit");
              if (runs == table_runs) {  // gate 1 on the scattered wide (float32) the kernel reads
                unfused(kMaxRows, phase, runs, scat);
                const Vec wide_s = down(d_wide, size_t(kMaxRows) * W);
                Vec mix(size_t(kMaxRows) * H, 0.0), norm(H);
                for (int r = 0; r < kMaxRows; ++r)
                  for (int c = 0; c < streams; ++c) {
                    ops::rmsnorm(&wide_s[(size_t(r) * streams + c) * H], &nw[size_t(c) * H], H, eps, offset,
                                 norm.data());
                    for (int i = 0; i < H; ++i)
                      mix[size_t(r) * H + i] += norm[i] * ops::sigmoid(gain[size_t(r) * W + c * H + i]) / streams;
                  }
                expect(tag + " vs float64", Vec(full.begin(), full.end()), mix, 2e-5);
              }
            }
        for (void* p : {static_cast<void*>(sc_mem), static_cast<void*>(d_upb), static_cast<void*>(d_pay),
                        static_cast<void*>(d_usc), static_cast<void*>(d_xs), static_cast<void*>(d_inj),
                        static_cast<void*>(d_nw), static_cast<void*>(d_act), static_cast<void*>(d_wide),
                        static_cast<void*>(d_norm), static_cast<void*>(d_inv), static_cast<void*>(d_proj),
                        static_cast<void*>(d_proj_b), static_cast<void*>(d_x)})
          CK(cudaFree(p));
      }

  // Targeted edge cases: streams=1/3, even non-64-multiple H=66 (mixed fast/slow tiles), odd H=65, odd half_kt=3
  // (rank=768, runs=1..3 covering 512-thread and 256-thread variants), and 4-byte-aligned (non-8-byte) pointers on a
  // full 64x64 interior tile.
  struct EdgeCase {
    int streams, H, rank;
    float norm_off;
    bool unaligned_ptrs;
  };
  const EdgeCase edges[] = {
      {1, 66, 256, 0.f, false},
      {3, 65, 256, 1.f, false},
      {3, 65, 768, 0.f, false},
      {2, 128, 256, 0.f, true},
  };
  for (const EdgeCase& ec : edges) {
    seed("hc prefill tma mix edge", ec.streams, ec.H, ec.rank);
    const int W = ec.streams * ec.H, windows = ec.rank / 256;
    const int max_r = ec.unaligned_ptrs ? 64 : 65;
    const size_t sc_bytes = scratch_bytes(max_r, std::max(W, ec.rank), true);
    auto* sc_mem = dev<uint8_t>(sc_bytes);
    const Scratch sc = scratch_in(sc_mem, sc_bytes, max_r, std::max(W, ec.rank), true);
    Launch L = TL;
    L.scratch = &sc;
    const Vec wide0 = randv(size_t(max_r) * W), nw = randv(W, 0.2), act = randv(size_t(max_r) * ec.rank);
    Vec up_w = randv(size_t(W) * ec.rank, 0.1);
    round_bf16(up_w);
    bf16* d_upb = up_bf16(up_w);
    auto* d_pay = dev<uint8_t>(size_t(W) * ec.rank);
    auto* d_usc = dev<uint16_t>(size_t(W) * (ec.rank / 32));
    quantize_q8_0(d_upb, W, ec.rank, d_pay, d_usc, 0);
    const std::vector<float> wide0_f = as_f32(wide0), nw_f = as_f32(nw);
    const size_t pad = ec.unaligned_ptrs ? 1 : 0;
    auto* d_wide_raw = dev<float>(wide0.size() + pad);
    auto* d_norm_raw = dev<float>(wide0.size() + pad);
    auto* d_nw_raw = dev<float>(nw.size() + pad);
    auto* d_x_raw = dev<float>(size_t(max_r) * ec.H + pad);
    float* d_wide = d_wide_raw + pad;
    float* d_norm = d_norm_raw + pad;
    float* d_nw = d_nw_raw + pad;
    float* d_x = d_x_raw + pad;
    float* d_act = up(act);
    auto* d_inv = dev<float>(size_t(max_r) * ec.streams);
    auto* d_proj = dev<float>(size_t(max_r) * W);
    CK(cuda_copy(d_nw, nw_f.data(), nw_f.size() * sizeof(float), cudaMemcpyHostToDevice));
    const std::vector<int> row_list = ec.unaligned_ptrs ? std::vector<int>{64} : std::vector<int>{17, 65};
    for (int runs = 1; runs <= windows; ++runs) {
      bool takes = true, by_norm = true, by_inv = true;
      for (int rows : row_list) {
        CK(cuda_copy(d_wide, wide0_f.data(), wide0_f.size() * sizeof(float), cudaMemcpyHostToDevice));
        hc_scatter_rmsnorm(nullptr, nullptr, d_wide, nullptr, d_nw, ec.norm_off, float(eps), d_norm, rows, ec.streams,
                           ec.H, L, false, false, d_inv);
        blocks_stage(d_act, ec.rank, ec.rank, rows, L, true);
        takes = gemm_q8_0_tma(sc.q8, sc.q8_scale, d_pay, d_usc, W, ec.rank, d_proj, W, rows, false, runs, 0) && takes;
        hc_rows(FLYX_HC_MIX, d_x, d_wide, d_norm, nullptr, d_proj, rows, ec.streams, ec.H, 0);
        const std::vector<float> want = raw(d_x, size_t(rows) * ec.H);

        CK(cudaMemset(d_x, 0xFF, size_t(rows) * ec.H * sizeof(float)));
        takes = gemm_q8_0_tma_hc_mix(sc.q8, sc.q8_scale, d_pay, d_usc, d_wide, d_nw, ec.norm_off, nullptr, d_norm, d_x,
                                     rows, ec.streams, ec.H, ec.rank, runs, 0) &&
                takes;
        by_norm = by_norm && same(raw(d_x, size_t(rows) * ec.H), want, size_t(rows) * ec.H);

        CK(cudaMemset(d_x, 0xFF, size_t(rows) * ec.H * sizeof(float)));
        takes = gemm_q8_0_tma_hc_mix(sc.q8, sc.q8_scale, d_pay, d_usc, d_wide, d_nw, ec.norm_off, d_inv, nullptr, d_x,
                                     rows, ec.streams, ec.H, ec.rank, runs, 0) &&
                takes;
        by_inv = by_inv && same(raw(d_x, size_t(rows) * ec.H), want, size_t(rows) * ec.H);
      }
      const std::string tag = "hc prefill edge C=" + std::to_string(ec.streams) + " H=" + std::to_string(ec.H) +
                              " rank=" + std::to_string(ec.rank) + " runs=" + std::to_string(runs) +
                              (ec.unaligned_ptrs ? " 4B-aligned" : "");
      check_flag(takes && by_norm && by_inv, tag + " fused (hc_norm & inv_rms) == unfused, bit for bit");
    }
    for (void* p : {static_cast<void*>(sc_mem), static_cast<void*>(d_upb), static_cast<void*>(d_pay),
                    static_cast<void*>(d_usc), static_cast<void*>(d_wide_raw), static_cast<void*>(d_norm_raw),
                    static_cast<void*>(d_nw_raw), static_cast<void*>(d_x_raw), static_cast<void*>(d_act),
                    static_cast<void*>(d_inv), static_cast<void*>(d_proj)})
      CK(cudaFree(p));
  }

  // bf16 streams (hc_rows_bf16, hc_scatter_rmsnorm_bf16 vectorized k_hc_row16v + wide_copy,
  // hc_widen_bf16, gemm_q8_0_tma_hc_mix_wide16 with STAGE_Q8 both writing x and skipping dead x) vs float64.
  for (const auto& [H, rank] : {std::pair{128, 256}, {128, 512}, {2048, 256}, {2048, 512}}) {
    const int streams = 4, W = streams * H, rows = 65;
    const std::string tag = "hc wide16 H=" + std::to_string(H) + " rank=" + std::to_string(rank);
    seed("hc wide16 prefill fast", streams, H, rank, rows);
    const size_t sc_bytes = scratch_bytes(rows, std::max(W, rank), true);
    auto* sc_mem = dev<uint8_t>(sc_bytes);
    const Scratch sc = scratch_in(sc_mem, sc_bytes, rows, std::max(W, rank), true);
    Launch L = TL;
    L.scratch = &sc;
    const Vec x0 = randv(size_t(rows) * H), xs = randv(size_t(rows) * H);
    const Vec inj = randv(size_t(rows) * streams), nw = randv(W, 0.2), act = randv(size_t(rows) * rank);
    Vec up_w = randv(size_t(W) * rank, 0.1);
    round_bf16(up_w);
    bf16* d_upb = up_bf16(up_w);
    auto* d_pay = dev<uint8_t>(size_t(W) * rank);
    auto* d_usc = dev<uint16_t>(size_t(W) * (rank / 32));
    quantize_q8_0(d_upb, W, rank, d_pay, d_usc, 0);
    float *d_x0 = up(x0), *d_xs = up(xs), *d_inj = up(inj), *d_nw = up(nw), *d_act = up(act);
    auto* d_w16 = dev<bf16>(size_t(rows) * W);
    auto* d_wcopy = dev<float>(size_t(rows) * W);
    auto* d_widen = dev<float>(size_t(rows) * W);
    auto* d_inv = dev<float>(size_t(rows) * streams);
    auto* d_x = dev<float>(size_t(rows) * H);
    auto* d_q8_a = dev<int8_t>(size_t(rows) * H);
    auto* d_q8_sa = dev<float>(size_t(rows) * (H / 32));
    auto* d_q8_b = dev<int8_t>(size_t(rows) * H);
    auto* d_q8_sb = dev<float>(size_t(rows) * (H / 32));

    hc_rows_bf16(FLYX_HC_EXPAND, d_x0, d_w16, nullptr, rows, streams, H, 0);
    hc_scatter_rmsnorm_bf16(d_xs, d_inj, d_w16, d_nw, float(offset), float(eps), nullptr, rows, streams, H, L, true,
                            true, d_inv, d_wcopy);
    hc_widen_bf16(d_w16, d_widen, size_t(rows) * W, 0);
    const std::vector<float> wcopy_f = raw(d_wcopy, size_t(rows) * W);
    const std::vector<float> widen_f = raw(d_widen, size_t(rows) * W);
    check_flag(same(wcopy_f, widen_f, size_t(rows) * W),
               tag + " k_hc_row16v wide_copy == hc_widen_bf16 (bit-identical)");

    blocks_stage(d_act, rank, rank, rows, L, true);
    const bool took1 = gemm_q8_0_tma_hc_mix_wide16(sc.q8, sc.q8_scale, d_pay, d_usc, d_w16, d_nw, float(offset), d_inv,
                                                   d_x, rows, streams, H, rank, 1, 0, d_q8_a, d_q8_sa);
    const bool took2 = gemm_q8_0_tma_hc_mix_wide16(sc.q8, sc.q8_scale, d_pay, d_usc, d_w16, d_nw, float(offset), d_inv,
                                                   nullptr, rows, streams, H, rank, 1, 0, d_q8_b, d_q8_sb);
    CK(cudaDeviceSynchronize());
    std::vector<int8_t> qa(size_t(rows) * H), qb(size_t(rows) * H), qref(size_t(rows) * H);
    std::vector<float> sa(size_t(rows) * (H / 32)), sb(size_t(rows) * (H / 32)), sref(size_t(rows) * (H / 32));
    CK(cuda_copy(qa.data(), d_q8_a, qa.size(), cudaMemcpyDeviceToHost));
    CK(cuda_copy(sa.data(), d_q8_sa, sa.size() * 4, cudaMemcpyDeviceToHost));
    CK(cuda_copy(qb.data(), d_q8_b, qb.size(), cudaMemcpyDeviceToHost));
    CK(cuda_copy(sb.data(), d_q8_sb, sb.size() * 4, cudaMemcpyDeviceToHost));
    const Vec got_x = down(d_x, size_t(rows) * H);
    blocks_stage(d_x, H, H, rows, L, true);
    CK(cudaDeviceSynchronize());
    CK(cuda_copy(qref.data(), sc.q8, qref.size(), cudaMemcpyDeviceToHost));
    CK(cuda_copy(sref.data(), sc.q8_scale, sref.size() * 4, cudaMemcpyDeviceToHost));
    check_flag(took1 && took2 && qa == qb && std::memcmp(sa.data(), sb.data(), sa.size() * 4) == 0,
               tag + " STAGE_Q8 dead-x skip == writing x (bit-identical)");
    check_flag(qa == qref && std::memcmp(sa.data(), sref.data(), sa.size() * 4) == 0,
               tag + " STAGE_Q8 == blocks_stage(x) (bit-identical)");

    // Gate 2: the norm, the up projection's GEMM and hc_rows with the same sigmoid, each on its own, give x's bits at
    // every runs, x's rows staged in 8 bits beside it (one run) or not.
    {
      auto* d_norm = dev<float>(size_t(rows) * W);
      auto* d_proj = dev<float>(size_t(rows) * W);
      hc_scatter_rmsnorm_bf16(nullptr, nullptr, d_w16, d_nw, float(offset), float(eps), d_norm, rows, streams, H, L);
      blocks_stage(d_act, rank, rank, rows, L, true);
      for (int runs = 1; runs <= rank / 256; ++runs) {
        bool took = gemm_q8_0_tma(sc.q8, sc.q8_scale, d_pay, d_usc, W, rank, d_proj, W, rows, false, runs, 0);
        hc_rows(FLYX_HC_MIX, d_x, nullptr, d_norm, nullptr, d_proj, rows, streams, H, 0, nullptr, true);
        const std::vector<float> want = raw(d_x, size_t(rows) * H);
        bool equal = true;
        for (const bool stage : {false, true}) {
          if (stage && runs > 1) continue;
          CK(cudaMemset(d_x, 0xFF, size_t(rows) * H * sizeof(float)));
          took = gemm_q8_0_tma_hc_mix_wide16(sc.q8, sc.q8_scale, d_pay, d_usc, d_w16, d_nw, float(offset), d_inv, d_x,
                                             rows, streams, H, rank, runs, 0, stage ? d_q8_a : nullptr,
                                             stage ? d_q8_sa : nullptr) &&
                 took;
          equal = equal && same(raw(d_x, size_t(rows) * H), want, size_t(rows) * H);
        }
        check_flag(took && equal,
                   tag + " runs=" + std::to_string(runs) + " == gemm_q8_0_tma + hc_rows(fast_mix) (bit-identical)");
      }
      for (float* p : {d_norm, d_proj}) CK(cudaFree(p));
    }

    // Gate 1 float64 check on the rounded wide16 streams and 8-bit act/weight inputs.
    blocks_stage(d_act, rank, rank, rows, L, true);
    CK(cudaDeviceSynchronize());
    std::vector<int8_t> aq(size_t(rows) * rank), wq(size_t(W) * rank);
    std::vector<float> ad(aq.size() / 32);
    std::vector<uint16_t> wd(wq.size() / 32);
    CK(cuda_copy(aq.data(), sc.q8, aq.size(), cudaMemcpyDeviceToHost));
    CK(cuda_copy(ad.data(), sc.q8_scale, ad.size() * 4, cudaMemcpyDeviceToHost));
    CK(cuda_copy(wq.data(), d_pay, wq.size(), cudaMemcpyDeviceToHost));
    CK(cuda_copy(wd.data(), d_usc, wd.size() * 2, cudaMemcpyDeviceToHost));
    Vec wide_s(widen_f.begin(), widen_f.end()), mix(size_t(rows) * H, 0.0), norm(H);
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < streams; ++c) {
        ops::rmsnorm(&wide_s[(size_t(r) * streams + c) * H], &nw[size_t(c) * H], H, eps, offset, norm.data());
        for (int i = 0; i < H; ++i) {
          double g = 0.0;
          const size_t wn = size_t(c * H + i) * rank;
          for (int k = 0; k < rank; ++k)
            g += (double(aq[size_t(r) * rank + k]) * ad[(size_t(r) * rank + k) / 32]) *
                 (double(wq[wn + k]) * from_f16(wd[(wn + k) / 32]));
          mix[size_t(r) * H + i] += norm[i] * ops::sigmoid(g) / streams;
        }
      }
    expect(tag + " mix vs float64", got_x, mix, 2e-4);
    for (void* p : {static_cast<void*>(sc_mem), static_cast<void*>(d_upb), static_cast<void*>(d_pay),
                    static_cast<void*>(d_usc), static_cast<void*>(d_x0), static_cast<void*>(d_xs),
                    static_cast<void*>(d_inj), static_cast<void*>(d_nw), static_cast<void*>(d_act),
                    static_cast<void*>(d_w16), static_cast<void*>(d_wcopy), static_cast<void*>(d_widen),
                    static_cast<void*>(d_inv), static_cast<void*>(d_x), static_cast<void*>(d_q8_a),
                    static_cast<void*>(d_q8_sa), static_cast<void*>(d_q8_b), static_cast<void*>(d_q8_sb)})
      CK(cudaFree(p));
  }

  // Gate 1 tests for the per-row INT8 prefill kernels against float64 references.
  if (gemm_i8_row_tma_supported()) {
    // 1. A full, aligned output tile and an odd stride with partial pairs. Check overwrite
    // and accumulation on both tile sizes, bf16 output, and the quantization and repack.
    for (const int N : {256, 263}) {
      seed("i8_row_prefill");
      const int M = 131, K = 192;
      const Vec xf = randv(size_t(M) * K), wf = randv(size_t(N) * K), y0f = randv(size_t(M) * N);
      float* d_xf = up(xf);
      float* d_wf = up(wf);
      int8_t* d_a = dev<int8_t>(size_t(M) * K);
      int8_t* d_w = dev<int8_t>(size_t(N) * K);
      float* d_as = dev<float>(size_t(M));
      float* d_ws = dev<float>(size_t(N));
      check_flag(i8_row_quant_f32(d_xf, M, K, d_a, d_as, 0) && i8_row_quant_f32(d_wf, N, K, d_w, d_ws, 0),
                 "i8_row_quant_f32 takes valid shapes");
      CK(cudaDeviceSynchronize());
      std::vector<int8_t> ha(size_t(M) * K), hw(size_t(N) * K);
      std::vector<float> has(M), hws(N);
      CK(cuda_copy(ha.data(), d_a, ha.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(hw.data(), d_w, hw.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(has.data(), d_as, has.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(hws.data(), d_ws, hws.size() * 4, cudaMemcpyDeviceToHost));

      Vec ref0(size_t(M) * N, 0.0), ref1(size_t(M) * N, 0.0);
      for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
          int64_t acc = 0;
          for (int k = 0; k < K; ++k) acc += int64_t(ha[size_t(m) * K + k]) * int64_t(hw[size_t(n) * K + k]);
          const double v = double(acc) * double(has[m]) * double(hws[n]);
          ref0[size_t(m) * N + n] = v;
          ref1[size_t(m) * N + n] = y0f[size_t(m) * N + n] + v;
        }
      float* d_y128 = dev<float>(size_t(M) * N);
      float* d_y64 = dev<float>(size_t(M) * N);
      bf16* d_y16 = dev<bf16>(size_t(M) * N);
      for (bool acc : {false, true}) {
        if (acc) {
          std::vector<float> y0h(y0f.begin(), y0f.end());
          CK(cuda_copy(d_y128, y0h.data(), y0h.size() * 4, cudaMemcpyHostToDevice));
          CK(cuda_copy(d_y64, y0h.data(), y0h.size() * 4, cudaMemcpyHostToDevice));
        }
        const bool t1 = gemm_i8_row_tma(d_a, d_as, d_w, d_ws, N, K, d_y128, N, M, acc, 0, 128);
        const bool t2 = gemm_i8_row_tma(d_a, d_as, d_w, d_ws, N, K, d_y64, N, M, acc, 0, 64);
        CK(cudaDeviceSynchronize());
        std::vector<float> g128(size_t(M) * N), g64(size_t(M) * N);
        CK(cuda_copy(g128.data(), d_y128, g128.size() * 4, cudaMemcpyDeviceToHost));
        CK(cuda_copy(g64.data(), d_y64, g64.size() * 4, cudaMemcpyDeviceToHost));
        check_flag(t1 && t2 && std::memcmp(g128.data(), g64.data(), g128.size() * 4) == 0,
                   std::string("gemm_i8_row_tma tile 128 == tile 64 (acc=") + (acc ? "1)" : "0)"));
        expect(std::string("gemm_i8_row_tma vs float64 (acc=") + (acc ? "1)" : "0)"),
               Vec(g128.begin(), g128.end()), acc ? ref1 : ref0, 1e-5);
      }
      check_flag(gemm_i8_row_tma_bf16(d_a, d_as, d_w, d_ws, d_y16, N, M, N, K, 0, 128),
                 "gemm_i8_row_tma_bf16 takes valid shapes");
      CK(cudaDeviceSynchronize());
      std::vector<uint16_t> h16(size_t(M) * N);
      CK(cuda_copy(h16.data(), d_y16, h16.size() * 2, cudaMemcpyDeviceToHost));
      Vec g16(h16.size());
      for (size_t i = 0; i < h16.size(); ++i) g16[i] = from_bf16(h16[i]);
      expect("gemm_i8_row_tma_bf16 vs float64", g16, ref0, 5e-2);

      // Test Q8_0 -> per-row INT8 repack (W and A, including in-place A)
      const BlockType& bt = block_type(FLYX_DT_GGML_Q8_0);
      const BlockLayout bl = blocks_layout(bt.dtype);
      const std::vector<uint8_t> wb = random_blocks(bt, size_t(N) * K / 32);
      std::vector<uint8_t> wpay(size_t(N) * K / 32 * bl.stride);
      std::vector<uint16_t> wsc(size_t(N) * K / 32 * bl.scales);
      blocks_pack(bt.dtype, wb.data(), size_t(N) * K / 32, wpay.data(), wsc.data());
      uint8_t* d_wpay = dev<uint8_t>(wpay.size());
      uint16_t* d_wsc = dev<uint16_t>(wsc.size());
      CK(cuda_copy(d_wpay, wpay.data(), wpay.size(), cudaMemcpyHostToDevice));
      CK(cuda_copy(d_wsc, wsc.data(), wsc.size() * 2, cudaMemcpyHostToDevice));
      check_flag(i8_row_repack_w_q8_0(d_wpay, d_wsc, N, K, d_w, d_ws, 0), "i8_row_repack_w_q8_0 takes valid shapes");
      const size_t sc_b = scratch_bytes(M, K, true, false, false, false, kPlanesStaged);
      void* sc_m = dev<uint8_t>(sc_b);
      Scratch sc = scratch_in(sc_m, sc_b, M, K, true, false, kPlanesStaged);
      Launch L = TL;
      L.scratch = &sc;
      blocks_stage(d_xf, K, K, M, L, true);
      int8_t* d_a_oob = dev<int8_t>(size_t(M) * K);
      float* d_as_oob = dev<float>(size_t(M));
      check_flag(i8_row_repack_a_q8_0(sc.q8, sc.q8_scale, M, K, d_a_oob, d_as_oob, 0) &&
                     i8_row_repack_a_q8_0(sc.q8, sc.q8_scale, M, K, sc.q8, d_as, 0),
                 "i8_row_repack_a_q8_0 out-of-place and in-place take valid shapes");
      CK(cudaDeviceSynchronize());
      std::vector<int8_t> qa_in(size_t(M) * K), qa_oo(size_t(M) * K);
      std::vector<float> sa_in(M), sa_oo(M);
      CK(cuda_copy(qa_in.data(), sc.q8, qa_in.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(qa_oo.data(), d_a_oob, qa_oo.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(sa_in.data(), d_as, sa_in.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(sa_oo.data(), d_as_oob, sa_oo.size() * 4, cudaMemcpyDeviceToHost));
      check_flag(qa_in == qa_oo && std::memcmp(sa_in.data(), sa_oo.data(), sa_in.size() * 4) == 0,
                 "i8_row_repack_a_q8_0 in-place == out-of-place (bit-identical)");
      for (void* p : {static_cast<void*>(d_xf), static_cast<void*>(d_wf), static_cast<void*>(d_a),
                      static_cast<void*>(d_w), static_cast<void*>(d_as), static_cast<void*>(d_ws),
                      static_cast<void*>(d_y128), static_cast<void*>(d_y64), static_cast<void*>(d_y16),
                      static_cast<void*>(d_wpay), static_cast<void*>(d_wsc), static_cast<void*>(sc_m),
                      static_cast<void*>(d_a_oob), static_cast<void*>(d_as_oob)})
        CK(cudaFree(p));
    }

    // 2. gemm_i8_row_tma_hc_down's fused tile (rank=256, streams=4, act_f32 + act_i8 + inject)
    {
      const int M = 133, rank = 256, streams = 4, N = rank + streams, K = 256;
      const Vec xf = randv(size_t(M) * K);
      Vec wf = randv(size_t(N) * K);
      round_bf16(wf);
      float* d_xf = up(xf);
      bf16* d_wf = up_bf16(wf);
      auto* d_pay = dev<uint8_t>(size_t(N) * K);
      auto* d_sc = dev<uint16_t>(size_t(N) * (K / 32));
      quantize_q8_0(d_wf, N, K, d_pay, d_sc, 0);
      int8_t* d_a = dev<int8_t>(size_t(M) * K);
      int8_t* d_w = dev<int8_t>(size_t(N) * K);
      float* d_as = dev<float>(size_t(M));
      float* d_ws = dev<float>(size_t(N));
      i8_row_quant_f32(d_xf, M, K, d_a, d_as, 0);
      check_flag(i8_row_repack_w_q8_0(d_pay, d_sc, N, K, d_w, d_ws, 0), "hc_down: W's per-row form");
      CK(cudaDeviceSynchronize());
      std::vector<int8_t> ha(size_t(M) * K), hw(size_t(N) * K);
      std::vector<float> has(M), hws(N);
      CK(cuda_copy(ha.data(), d_a, ha.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(hw.data(), d_w, hw.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(has.data(), d_as, has.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(hws.data(), d_ws, hws.size() * 4, cudaMemcpyDeviceToHost));
      Vec ref_act(size_t(M) * rank, 0.0), ref_inj(size_t(M) * streams, 0.0);
      for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
          int64_t acc = 0;
          for (int k = 0; k < K; ++k) acc += int64_t(ha[size_t(m) * K + k]) * int64_t(hw[size_t(n) * K + k]);
          const double v = double(acc) * double(has[m]) * double(hws[n]);
          if (n < rank) {
            const double s = v / double(streams);
            ref_act[size_t(m) * rank + n] = s / (1.0 + std::exp(-s));
          } else {
            ref_inj[size_t(m) * streams + (n - rank)] = v;
          }
        }
      float* d_act = dev<float>(size_t(M) * rank);
      float* d_inj = dev<float>(size_t(M) * streams);
      int8_t* d_acti8 = dev<int8_t>(size_t(M) * rank);
      int8_t* d_acti8_ref = dev<int8_t>(size_t(M) * rank);
      float* d_actrs = dev<float>(size_t(M));
      float* d_actrs_ref = dev<float>(size_t(M));
      const bool ok1 = gemm_i8_row_tma_hc_down(d_a, d_as, d_pay, d_sc, rank, streams, K, d_w, d_ws, nullptr, {},
                                               d_act, nullptr, nullptr, d_inj, M, 0, 1);
      CK(cudaDeviceSynchronize());
      expect("hc_down (fused tile) f32 act vs float64", down(d_act, size_t(M) * rank), ref_act, 1e-5);
      expect("hc_down (fused tile) inject vs float64", down(d_inj, size_t(M) * streams), ref_inj, 1e-5);
      i8_row_quant_f32(d_act, M, rank, d_acti8_ref, d_actrs_ref, 0);
      const bool ok2 = gemm_i8_row_tma_hc_down(d_a, d_as, d_pay, d_sc, rank, streams, K, d_w, d_ws, nullptr, {},
                                               nullptr, d_acti8, d_actrs, d_inj, M, 0, 1);
      CK(cudaDeviceSynchronize());
      std::vector<int8_t> qi(size_t(M) * rank), qr(size_t(M) * rank);
      std::vector<float> si(M), sr(M);
      CK(cuda_copy(qi.data(), d_acti8, qi.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(qr.data(), d_acti8_ref, qr.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(si.data(), d_actrs, si.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(sr.data(), d_actrs_ref, sr.size() * 4, cudaMemcpyDeviceToHost));
      check_flag(ok1 && ok2 && qi == qr && std::memcmp(si.data(), sr.data(), si.size() * 4) == 0,
                 "hc_down (fused tile) direct act_i8 == i8_row_quant_f32(act_f32) (bit-identical)");
      expect("hc_down (fused tile, act_i8) inject vs float64", down(d_inj, size_t(M) * streams), ref_inj, 1e-5);
      for (void* p : {static_cast<void*>(d_xf), static_cast<void*>(d_wf), static_cast<void*>(d_pay),
                      static_cast<void*>(d_sc), static_cast<void*>(d_a),
                      static_cast<void*>(d_w), static_cast<void*>(d_as), static_cast<void*>(d_ws),
                      static_cast<void*>(d_act), static_cast<void*>(d_inj), static_cast<void*>(d_acti8),
                      static_cast<void*>(d_acti8_ref), static_cast<void*>(d_actrs), static_cast<void*>(d_actrs_ref)})
        CK(cudaFree(p));
    }

    // 3. gemm_i8_row_tma_hc_mix_wide16 (W's Q8_0 codes, a pass in two launches, STAGE_Q8 & dead-x skip)
    //    + hc_scatter_rmsnorm_bf16_row_i8
    {
      const int rows = 67, streams = 4, H = 128, W = streams * H, rank = 256;
      const double eps = 1e-6, offset = 0.0;
      const Vec x0 = randv(size_t(rows) * H), xs = randv(size_t(rows) * H), inj = randv(size_t(rows) * streams);
      const Vec nw = randv(size_t(W)), act = randv(size_t(rows) * rank);
      const BlockType& bt = block_type(FLYX_DT_GGML_Q8_0);
      const BlockLayout bl = blocks_layout(bt.dtype);
      const std::vector<uint8_t> upb = random_blocks(bt, size_t(W) * rank / 32);
      std::vector<uint8_t> uppay(size_t(W) * rank / 32 * bl.stride);
      std::vector<uint16_t> upsc(size_t(W) * rank / 32 * bl.scales);
      blocks_pack(bt.dtype, upb.data(), size_t(W) * rank / 32, uppay.data(), upsc.data());
      const size_t sc_b = scratch_bytes(rows, W, true, false, false, false, kPlanesStaged);
      void* sc_m = dev<uint8_t>(sc_b);
      Scratch sc = scratch_in(sc_m, sc_b, rows, W, true, false, kPlanesStaged);
      Launch L = TL;
      L.scratch = &sc;
      float *d_x0 = up(x0), *d_xs = up(xs), *d_inj = up(inj), *d_nw = up(nw), *d_act = up(act);
      bf16 *d_w16_a = dev<bf16>(size_t(rows) * W), *d_w16_b = dev<bf16>(size_t(rows) * W);
      float *d_norm = dev<float>(size_t(rows) * W), *d_inv_a = dev<float>(size_t(rows) * streams),
            *d_inv_b = dev<float>(size_t(rows) * streams);
      hc_rows_bf16(FLYX_HC_EXPAND, d_x0, d_w16_a, nullptr, rows, streams, H, 0);
      hc_rows_bf16(FLYX_HC_EXPAND, d_x0, d_w16_b, nullptr, rows, streams, H, 0);
      hc_scatter_rmsnorm_bf16(d_xs, d_inj, d_w16_a, d_nw, float(offset), float(eps), d_norm, rows, streams, H, L, false,
                              false, d_inv_a);
      int8_t* d_q_ref = dev<int8_t>(size_t(rows) * W);
      float* d_rs_ref = dev<float>(size_t(rows));
      i8_row_quant_f32(d_norm, rows, W, d_q_ref, d_rs_ref, 0);
      check_flag(hc_scatter_rmsnorm_bf16_row_i8_takes(d_xs, d_w16_b, d_nw, rows, streams, H, L),
                 "hc_scatter_rmsnorm_bf16_row_i8_takes holds");
      hc_scatter_rmsnorm_bf16_row_i8(d_xs, d_inj, d_w16_b, d_nw, float(offset), float(eps), rows, streams, H, L,
                                     d_inv_b);
      CK(cudaDeviceSynchronize());
      std::vector<int8_t> q_got(size_t(rows) * W), q_ref(size_t(rows) * W);
      std::vector<float> rs_got(rows), rs_ref(rows), inv_a(size_t(rows) * streams),
          inv_b(size_t(rows) * streams);
      CK(cuda_copy(q_got.data(), sc.q8, q_got.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(q_ref.data(), d_q_ref, q_ref.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(rs_got.data(), sc.row_scale, rs_got.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(rs_ref.data(), d_rs_ref, rs_ref.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(inv_a.data(), d_inv_a, inv_a.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(inv_b.data(), d_inv_b, inv_b.size() * 4, cudaMemcpyDeviceToHost));
      check_flag(q_got == q_ref && std::memcmp(rs_got.data(), rs_ref.data(), rs_got.size() * 4) == 0 &&
                     std::memcmp(inv_a.data(), inv_b.data(), inv_a.size() * 4) == 0,
                 "hc_scatter_rmsnorm_bf16_row_i8 == hc_scatter_rmsnorm_bf16 + i8_row_quant_f32 (bit-identical)");

      // gemm_i8_row_tma_hc_mix_wide16 on act's rows staged and repacked to their per-row form (regions/hc.cpp HcMix's
      // act_repacked) and W's Q8_0 codes: the rows as one launch on W converted in registers, as launches of 17 rows so
      // and 50 on W repacked, give the same bits (class K), x dead under STAGE_Q8 the same q8_out on either form of W,
      // no q8_out the same x, q8_out blocks_stage's bits on x, and x within float64's on W's per-row form
      // (i8_row_repack_w_q8_0's).
      uint8_t* d_uppay = dev<uint8_t>(uppay.size());
      uint16_t* d_upsc = dev<uint16_t>(upsc.size());
      CK(cuda_copy(d_uppay, uppay.data(), uppay.size(), cudaMemcpyHostToDevice));
      CK(cuda_copy(d_upsc, upsc.data(), upsc.size() * 2, cudaMemcpyHostToDevice));
      int8_t *d_ta = dev<int8_t>(size_t(rows) * rank), *d_tw = dev<int8_t>(size_t(W) * rank),
             *d_qo1 = dev<int8_t>(size_t(rows) * H), *d_qo2 = dev<int8_t>(size_t(rows) * H),
             *d_qo3 = dev<int8_t>(size_t(rows) * H), *d_qo4 = dev<int8_t>(size_t(rows) * H),
             *d_mw = dev<int8_t>(size_t(W) * rank);
      float *d_tas = dev<float>(size_t(rows)), *d_tws = dev<float>(size_t(W)),
            *d_qs1 = dev<float>(size_t(rows) * (H / 32)), *d_qs2 = dev<float>(size_t(rows) * (H / 32)),
            *d_qs3 = dev<float>(size_t(rows) * (H / 32)), *d_qs4 = dev<float>(size_t(rows) * (H / 32)),
            *d_mws = dev<float>(size_t(W)), *d_xa = dev<float>(size_t(rows) * H),
            *d_xb = dev<float>(size_t(rows) * H), *d_xc = dev<float>(size_t(rows) * H),
            *d_xd = dev<float>(size_t(rows) * H);
      blocks_stage(d_act, rank, rank, rows, L, true);
      check_flag(i8_row_repack_a_q8_0(sc.q8, sc.q8_scale, rows, rank, d_ta, d_tas, 0) &&
                     i8_row_repack_w_q8_0(d_uppay, d_upsc, W, rank, d_tw, d_tws, 0),
                 "i8_row_repack_a_q8_0 and i8_row_repack_w_q8_0 take the mix's shapes");
      const auto mix = [&](int r0, int n, float* x, int8_t* qo, float* qs, int route) {
        return gemm_i8_row_tma_hc_mix_wide16(d_ta + size_t(r0) * rank, d_tas + r0, d_uppay, d_upsc,
                                             d_w16_b + size_t(r0) * W, d_nw, float(offset),
                                             d_inv_b + size_t(r0) * streams, x ? x + size_t(r0) * H : nullptr, n,
                                             streams, H, rank, d_mw, d_mws, 0, qo ? qo + size_t(r0) * H : nullptr,
                                             qs ? qs + size_t(r0) * (H / 32) : nullptr, route);
      };
      const int split = 17;
      const bool m1 = mix(0, rows, d_xa, d_qo1, d_qs1, 2);
      const bool m2 = mix(0, split, d_xb, d_qo2, d_qs2, 2) && mix(split, rows - split, d_xb, d_qo2, d_qs2, 1);
      const bool m3 = mix(0, rows, nullptr, d_qo3, d_qs3, 2);
      const bool m4 = mix(0, rows, nullptr, d_qo4, d_qs4, 1);
      const bool m5 = mix(0, rows, d_xc, nullptr, nullptr, 1) && mix(0, rows, d_xd, nullptr, nullptr, 2);
      CK(cudaDeviceSynchronize());
      std::vector<float> xa(size_t(rows) * H), xb(xa.size()), xc(xa.size()), xd(xa.size());
      std::vector<int8_t> qo1(size_t(rows) * H), qo2(size_t(rows) * H), qo3(size_t(rows) * H), qo4(size_t(rows) * H);
      std::vector<float> qs1(size_t(rows) * (H / 32)), qs2(qs1.size()), qs3(qs1.size()),
          qs4(qs1.size());
      CK(cuda_copy(xa.data(), d_xa, xa.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(xb.data(), d_xb, xb.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(xc.data(), d_xc, xc.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(xd.data(), d_xd, xd.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(qo1.data(), d_qo1, qo1.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(qo2.data(), d_qo2, qo2.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(qo3.data(), d_qo3, qo3.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(qs1.data(), d_qs1, qs1.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(qs2.data(), d_qs2, qs2.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(qs3.data(), d_qs3, qs3.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(qo4.data(), d_qo4, qo4.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(qs4.data(), d_qs4, qs4.size() * 4, cudaMemcpyDeviceToHost));
      const auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
        return std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
      };
      check_flag(m1 && m2 && same(xa, xb) && qo1 == qo2 && same(qs1, qs2),
                 "gemm_i8_row_tma_hc_mix_wide16: 67 rows on W's codes == 17 so, 50 on W repacked (bit-identical)");
      check_flag(m3 && m4 && qo1 == qo3 && same(qs1, qs3) && qo1 == qo4 && same(qs1, qs4),
                 "gemm_i8_row_tma_hc_mix_wide16: dead x, the same q8_out on either form of W");
      check_flag(m5 && same(xa, xc) && same(xa, xd),
                 "gemm_i8_row_tma_hc_mix_wide16: no q8_out, the same x on either form of W");
      // Gate 2: the q8w GEMM and hc_rows with the same sigmoid, each on its own.
      float *d_proj = dev<float>(size_t(rows) * W), *d_xu = dev<float>(size_t(rows) * H);
      const bool m6 =
          gemm_i8_row_tma_q8w(d_ta, d_tas, d_uppay, d_upsc, W, rank, d_proj, nullptr, W, rows, false, {}, 0);
      hc_rows(FLYX_HC_MIX, d_xu, nullptr, d_norm, nullptr, d_proj, rows, streams, H, 0, nullptr, true);
      check_flag(m6 && same(xa, raw(d_xu, size_t(rows) * H)),
                 "gemm_i8_row_tma_hc_mix_wide16 == gemm_i8_row_tma_q8w + hc_rows(fast_mix) (bit-identical)");
      blocks_stage(d_xa, H, H, rows, L, true);
      CK(cudaDeviceSynchronize());
      std::vector<int8_t> qx(size_t(rows) * H);
      std::vector<float> sx(qs1.size());
      CK(cuda_copy(qx.data(), sc.q8, qx.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(sx.data(), sc.q8_scale, sx.size() * 4, cudaMemcpyDeviceToHost));
      check_flag(qx == qo1 && same(sx, qs1),
                 "gemm_i8_row_tma_hc_mix_wide16: q8_out == blocks_stage(x) (bit-identical)");
      std::vector<int8_t> hta(size_t(rows) * rank), htw(size_t(W) * rank);
      std::vector<float> htas(rows), htws(W), hnorm(size_t(rows) * W);
      CK(cuda_copy(hta.data(), d_ta, hta.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(htw.data(), d_tw, htw.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(htas.data(), d_tas, htas.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(htws.data(), d_tws, htws.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(hnorm.data(), d_norm, hnorm.size() * 4, cudaMemcpyDeviceToHost));
      Vec mix_ref(size_t(rows) * H, 0.0);
      for (int r = 0; r < rows; ++r)
        for (int c = 0; c < streams; ++c)
          for (int i = 0; i < H; ++i) {
            int64_t acc = 0;
            const size_t wn = size_t(c * H + i) * rank;
            for (int k = 0; k < rank; ++k) acc += int64_t(hta[size_t(r) * rank + k]) * int64_t(htw[wn + k]);
            const double g = double(acc) * double(htas[r]) * double(htws[c * H + i]);
            mix_ref[size_t(r) * H + i] += double(hnorm[size_t(r) * W + size_t(c) * H + i]) * ops::sigmoid(g) / streams;
          }
      expect("gemm_i8_row_tma_hc_mix_wide16 vs float64", Vec(xa.begin(), xa.end()), mix_ref, 2e-4);
      for (void* p : {static_cast<void*>(sc_m), static_cast<void*>(d_x0), static_cast<void*>(d_xs),
                      static_cast<void*>(d_inj), static_cast<void*>(d_nw), static_cast<void*>(d_act),
                      static_cast<void*>(d_w16_a), static_cast<void*>(d_w16_b), static_cast<void*>(d_norm),
                      static_cast<void*>(d_inv_a), static_cast<void*>(d_inv_b), static_cast<void*>(d_q_ref),
                      static_cast<void*>(d_rs_ref), static_cast<void*>(d_uppay), static_cast<void*>(d_upsc),
                      static_cast<void*>(d_ta), static_cast<void*>(d_tw), static_cast<void*>(d_qo1),
                      static_cast<void*>(d_qo2), static_cast<void*>(d_qo3), static_cast<void*>(d_tas),
                      static_cast<void*>(d_tws), static_cast<void*>(d_qs1), static_cast<void*>(d_qs2),
                      static_cast<void*>(d_qs3), static_cast<void*>(d_qo4), static_cast<void*>(d_qs4),
                      static_cast<void*>(d_mw), static_cast<void*>(d_mws), static_cast<void*>(d_xa),
                      static_cast<void*>(d_xb), static_cast<void*>(d_xc), static_cast<void*>(d_xd),
                      static_cast<void*>(d_proj), static_cast<void*>(d_xu)})
        CK(cudaFree(p));
    }

    // 4. gdn_gated_norm_split_o16_row_i8 (nv=32, dv=128, both sigmoid and silu)
    for (bool sig : {false, true}) {
      const GdnDims gd{16, 32, 128, 128, 4, 0, sig};
      const int rows = 33, vd = gd.nv * gd.dv, ld_z = vd + 64;
      const double eps = 1e-6;
      const Vec of = randv(size_t(rows) * vd), zf = randv(size_t(rows) * ld_z), wf = randv(size_t(gd.dv));
      std::vector<uint16_t> o16(of.size()), z16(zf.size());
      for (size_t i = 0; i < of.size(); ++i) o16[i] = to_bf16(of[i]);
      for (size_t i = 0; i < zf.size(); ++i) z16[i] = to_bf16(zf[i]);
      bf16* d_o16 = reinterpret_cast<bf16*>(upload_values(o16.data(), o16.size()));
      bf16* d_z16 = reinterpret_cast<bf16*>(upload_values(z16.data(), z16.size()));
      float* d_w = up(wf);
      const size_t sc_b = scratch_bytes(rows, vd, true, false, false, false, kPlanesStaged);
      void* sc_m = dev<uint8_t>(sc_b);
      Scratch sc = scratch_in(sc_m, sc_b, rows, vd, true, false, kPlanesStaged);
      Launch L = TL;
      L.scratch = &sc;
      check_flag(gdn_gated_norm_o16_row_i8_takes(gd, rows, L),
                 std::string("gdn_gated_norm_o16_row_i8_takes holds (sig=") + (sig ? "1)" : "0)"));
      gdn_gated_norm_split_o16_row_i8(d_o16, d_z16, ld_z, d_w, float(eps), rows, gd, L);
      CK(cudaDeviceSynchronize());
      std::vector<int8_t> qgot(size_t(rows) * vd);
      std::vector<float> rsgot(rows);
      CK(cuda_copy(qgot.data(), sc.q8, qgot.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(rsgot.data(), sc.row_scale, rsgot.size() * 4, cudaMemcpyDeviceToHost));
      Vec ref_y(size_t(rows) * vd, 0.0), got_y(size_t(rows) * vd, 0.0);
      for (int r = 0; r < rows; ++r) {
        double rmax = 0.0;
        for (int h = 0; h < gd.nv; ++h) {
          Vec oh(gd.dv), nh(gd.dv);
          for (int j = 0; j < gd.dv; ++j) oh[j] = from_bf16(o16[size_t(r) * vd + h * gd.dv + j]);
          ops::rmsnorm(oh.data(), wf.data(), gd.dv, eps, 0.0, nh.data());
          for (int j = 0; j < gd.dv; ++j) {
            const double zv = from_bf16(z16[size_t(r) * ld_z + h * gd.dv + j]);
            const double sz = sig ? ops::sigmoid(zv) : zv * ops::sigmoid(zv);
            const double yv = nh[j] * sz;
            ref_y[size_t(r) * vd + h * gd.dv + j] = yv;
            rmax = std::max(rmax, std::abs(yv));
          }
        }
        const float dg = float(rmax) / 127.f;
        for (int j = 0; j < vd; ++j) {
          const int q_ref = std::max(-127, std::min(127, int(std::nearbyint(ref_y[size_t(r) * vd + j] / dg))));
          ref_y[size_t(r) * vd + j] = double(q_ref) * double(dg);
          got_y[size_t(r) * vd + j] = double(qgot[size_t(r) * vd + j]) * double(rsgot[r]);
        }
      }
      expect(std::string("gdn_gated_norm_split_o16_row_i8 vs float64 (sig=") + (sig ? "1)" : "0)"), got_y, ref_y,
             2e-2);
      // fusion=0's codes and scales: gdn_gated_norm's float32 rows, then i8_row_quant_f32 (gemm's per-row INT8).
      float* d_y32 = dev<float>(size_t(rows) * vd);
      gdn_gated_norm(d_o16, d_z16, ld_z, d_w, float(eps), d_y32, rows, gd, TL.st, 0);
      check_flag(i8_row_quant_f32(d_y32, rows, vd, sc.q8, sc.row_scale, TL.st), "i8_row_quant_f32 takes the rows");
      CK(cudaDeviceSynchronize());
      std::vector<int8_t> qf32(qgot.size());
      std::vector<float> rsf32(rsgot.size());
      CK(cuda_copy(qf32.data(), sc.q8, qf32.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(rsf32.data(), sc.row_scale, rsf32.size() * 4, cudaMemcpyDeviceToHost));
      const bool same = qf32 == qgot && std::memcmp(rsf32.data(), rsgot.data(), rsgot.size() * 4) == 0;
      std::printf("  %-4s gdn_gated_norm_split_o16_row_i8 (sig=%d): i8_row_quant_f32 of gdn_gated_norm's rows\n",
                  same ? "ok" : "FAIL", int(sig));
      g_fail += !same;
      for (void* p : {static_cast<void*>(d_o16), static_cast<void*>(d_z16), static_cast<void*>(d_w),
                      static_cast<void*>(sc_m), static_cast<void*>(d_y32)})
        CK(cudaFree(p));
    }

    // 5. Gate 4: a drafter-inflated Scratch (wider k_max, glu), with the target's pass_* caps or without, takes the
    //    per-row INT8 GEMM where the target's Scratch does (by the layer's shape alone) and gives its bits, whatever
    //    room each leaves for W's per-row form.
    {
      const int M = 1024, K = 1024, N = 2048;
      // Target scratch: k_max 1024, no glu: its float32 tail (1.25 MiB) holds the per-row form of 1,024 of W's 2,048
      // rows, so W is repacked in two slices; the inflated one (k_max 4096, glu) 12 MiB, all of W without the caps.
      const int target_k = 1024, inflated_k = 4096;
      const size_t t_bytes = scratch_bytes(M, target_k, true, false, false, false, kPlanesStaged);
      const size_t i_bytes = scratch_bytes(M, inflated_k, true, false, true, false, kPlanesStaged);
      void *t_mem = dev<uint8_t>(t_bytes), *i_mem = dev<uint8_t>(i_bytes);
      Scratch t_sc = scratch_carve(t_mem, t_bytes, M, target_k, true, false, false, false, kPlanesStaged);
      CK(cudaMemset(t_sc.q8_count, 0, kQ8Tiles * sizeof(int)));
      CK(cudaMemset(t_sc.round_count, 0, t_sc.round_count_cap * sizeof(int)));
      CK(cudaMemset(t_sc.side_count, 0, t_sc.side_count_cap * sizeof(int)));
      Scratch i_sc_uncapped = scratch_carve(i_mem, i_bytes, M, inflated_k, true, false, true, false, kPlanesStaged);
      CK(cudaMemset(i_sc_uncapped.q8_count, 0, kQ8Tiles * sizeof(int)));
      CK(cudaMemset(i_sc_uncapped.round_count, 0, i_sc_uncapped.round_count_cap * sizeof(int)));
      CK(cudaMemset(i_sc_uncapped.side_count, 0, i_sc_uncapped.side_count_cap * sizeof(int)));
      Scratch i_sc_capped = i_sc_uncapped;
      auto up256 = [](uintptr_t v) { return (v + 255) & ~uintptr_t(255); };
      const uintptr_t t_reg_b_lo =
          up256(reinterpret_cast<uintptr_t>(t_sc.q8_scale) + (t_sc.abuf_cap / 32) * sizeof(float));
      const uintptr_t t_f32_lo = up256(reinterpret_cast<uintptr_t>(t_sc.q8_scale));
      uintptr_t t_hi = reinterpret_cast<uintptr_t>(t_sc.run_sums) + (t_sc.abuf_cap / 16) * sizeof(float);
      if (t_sc.glu) t_hi = std::max(t_hi, reinterpret_cast<uintptr_t>(t_sc.glu) + t_sc.glu_cap * sizeof(bf16));
      i_sc_capped.pass_abuf_cap = t_sc.abuf_cap;
      i_sc_capped.pass_reg_b_bytes = t_hi > t_reg_b_lo ? size_t(t_hi - t_reg_b_lo) : 0;
      i_sc_capped.pass_f32_tail_bytes = t_hi > t_f32_lo ? size_t(t_hi - t_f32_lo) : 0;

      const Vec xf = randv(size_t(M) * K);
      const BlockType& bt = block_type(FLYX_DT_GGML_Q8_0);
      const BlockLayout bl = blocks_layout(bt.dtype);
      const std::vector<uint8_t> wb = random_blocks(bt, size_t(N) * K / 32);
      std::vector<uint8_t> wpay(size_t(N) * K / 32 * bl.stride);
      std::vector<uint16_t> wsc(size_t(N) * K / 32 * bl.scales);
      blocks_pack(bt.dtype, wb.data(), size_t(N) * K / 32, wpay.data(), wsc.data());
      float *d_xf = up(xf), *d_yt = dev<float>(size_t(M) * N), *d_yi = dev<float>(size_t(M) * N);
      uint8_t* d_wpay = dev<uint8_t>(wpay.size());
      uint16_t* d_wsc = dev<uint16_t>(wsc.size());
      CK(cuda_copy(d_wpay, wpay.data(), wpay.size(), cudaMemcpyHostToDevice));
      CK(cuda_copy(d_wsc, wsc.data(), wsc.size() * 2, cudaMemcpyHostToDevice));
      BlockMat W{};
      W.data = d_wpay;
      W.scales = d_wsc;
      W.rows = N;
      W.dtype = FLYX_DT_GGML_Q8_0;
      W.q8 = true;
      KernelOptions ko = opts(TL);
      ko.q8_tma = true;
      ko.i8_row = 2;  // the default leaves layers under 2,048 columns or K to the Q8_0 kernels
      Launch Lt = TL, Li_uncap = TL, Li_cap = TL;
      Lt.opt = Li_uncap.opt = Li_cap.opt = &ko;
      Lt.scratch = &t_sc;
      Li_uncap.scratch = &i_sc_uncapped;
      Li_cap.scratch = &i_sc_capped;
      if (gemm_i8_row_tma_supported())
        check_flag(gemm_blocks_i8_row_f32_takes(W, K, M, Lt) && gemm_blocks_i8_row_f32_takes(W, K, M, Li_uncap) &&
                       gemm_blocks_i8_row_f32_takes(W, K, M, Li_cap),
                   "every scratch takes the per-row INT8 GEMM for N 2048, K 1024");
      for (const Launch* L : {&Li_cap, &Li_uncap}) {
        gemm_blocks(d_xf, K, W, K, d_yt, N, M, false, Lt);
        gemm_blocks(d_xf, K, W, K, d_yi, N, M, false, *L);
        CK(cudaDeviceSynchronize());
        std::vector<float> yt(size_t(M) * N), yi(size_t(M) * N);
        CK(cuda_copy(yt.data(), d_yt, yt.size() * 4, cudaMemcpyDeviceToHost));
        CK(cuda_copy(yi.data(), d_yi, yi.size() * 4, cudaMemcpyDeviceToHost));
        check_flag(std::memcmp(yt.data(), yi.data(), yt.size() * 4) == 0,
                   std::string("gemm_blocks on the inflated scratch ") + (L == &Li_cap ? "with" : "without") +
                       " the caps == on the target's (bit-identical)");
      }
      for (void* p : {static_cast<void*>(t_mem), static_cast<void*>(i_mem), static_cast<void*>(d_xf),
                      static_cast<void*>(d_yt), static_cast<void*>(d_yi), static_cast<void*>(d_wpay),
                      static_cast<void*>(d_wsc)})
        CK(cudaFree(p));
    }

    // 6. Gate 2: gemm_blocks_staged_q8_0_bf16 gives gemm_blocks_staged's sums (the shape's runs, gemm_blocks_q8_runs)
    //    rounded to bf16 at 512 rows, on a shape of more than one run the per-row INT8 GEMM does not take (N 512).
    {
      const int M = 512, N = 512, K = 512;
      const Vec xf = randv(size_t(M) * K);
      const BlockType& bt = block_type(FLYX_DT_GGML_Q8_0);
      const BlockLayout bl = blocks_layout(bt.dtype);
      const std::vector<uint8_t> wb = random_blocks(bt, size_t(N) * K / 32);
      std::vector<uint8_t> wpay(size_t(N) * K / 32 * bl.stride);
      std::vector<uint16_t> wsc(size_t(N) * K / 32 * bl.scales);
      blocks_pack(bt.dtype, wb.data(), size_t(N) * K / 32, wpay.data(), wsc.data());
      const size_t sc_b = scratch_bytes(M, K, true, false, false, false, kPlanesStaged);
      void* sc_m = dev<uint8_t>(sc_b);
      Scratch sc = scratch_in(sc_m, sc_b, M, K, true, false, kPlanesStaged);
      float *d_xf = up(xf), *d_yf = dev<float>(size_t(M) * N);
      bf16* d_y16 = dev<bf16>(size_t(M) * N);
      uint8_t* d_wpay = dev<uint8_t>(wpay.size());
      uint16_t* d_wsc = dev<uint16_t>(wsc.size());
      CK(cuda_copy(d_wpay, wpay.data(), wpay.size(), cudaMemcpyHostToDevice));
      CK(cuda_copy(d_wsc, wsc.data(), wsc.size() * 2, cudaMemcpyHostToDevice));
      BlockMat W{};
      W.data = d_wpay;
      W.scales = d_wsc;
      W.rows = N;
      W.dtype = FLYX_DT_GGML_Q8_0;
      W.q8 = true;
      KernelOptions ko = opts(TL);
      ko.q8_tma = true;
      Launch L = TL;
      L.opt = &ko;
      L.scratch = &sc;
      blocks_stage(d_xf, K, K, M, L, true);
      gemm_blocks_staged(W, K, d_yf, N, M, false, L);
      round_rows_bf16(d_yf, N, N, M, 0);
      check_flag(gemm_blocks_staged_q8_0_bf16(W, K, d_y16, N, M, L),
                 "gemm_blocks_staged_q8_0_bf16 takes rows=512 N=512 K=512");
      CK(cudaDeviceSynchronize());
      std::vector<float> yf(size_t(M) * N);
      std::vector<uint16_t> y16(size_t(M) * N);
      CK(cuda_copy(yf.data(), d_yf, yf.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(y16.data(), d_y16, y16.size() * 2, cudaMemcpyDeviceToHost));
      bool exact = true;
      for (size_t i = 0; i < yf.size(); ++i)
        if (from_bf16(y16[i]) != double(yf[i])) {
          exact = false;
          break;
        }
      check_flag(exact, "gemm_blocks_staged_q8_0_bf16 == gemm_blocks_staged + round_rows_bf16 at rows=512 (0 ULP)");
      for (void* p : {static_cast<void*>(sc_m), static_cast<void*>(d_xf), static_cast<void*>(d_yf),
                      static_cast<void*>(d_y16), static_cast<void*>(d_wpay), static_cast<void*>(d_wsc)})
        CK(cudaFree(p));
    }
  }
}

// gemm_i8_row_tma_q8w (W's Q8_0 codes converted in the GEMM's registers) gives i8_row_repack_w_q8_0 then
// gemm_i8_row_tma's bits, float32 (= and +=) and bf16, on both tiles (64 and 128 rows) and every K split (one run,
// the launcher's choice, 2, 3, 7), and leaves the split's counts zero.  The repack's codes are checked against the
// host's float32 steps first: random blocks have scales of both signs and every code, so rows whose largest |scale|
// is negative take q = -128 past 127 (the clamp).  i8_row_quant_f32 gives the host's float32 steps at every width of
// its rows (32 to 256 threads a row), and gemm_i8_row_tma_hc_down its fused tile's bits on the GEMM and the split.
void test_i8_row_q8w() {
  if (!gemm_i8_row_tma_supported()) return;
  auto check_flag = [](bool ok, const std::string& label) {
    std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", label.c_str());
    g_fail += !ok;
  };
  // i8_row_quant_f32: d = rn(max |x| / 127), q = clamp(rn(x / d)), a zero row zero codes.
  for (const int K : {64, 768, 1536, 4096, 12288}) {
    const int M = 37;
    seed("i8_row_quant_f32", M, K);
    const Vec r = randv(size_t(M) * K);
    std::vector<float> x(r.size());
    for (size_t i = 0; i < x.size(); ++i) x[i] = float(r[i]) * float(1 << (i % 7));
    std::fill(x.begin() + size_t(5) * K, x.begin() + size_t(6) * K, 0.f);
    float* d_x = dev<float>(x.size());
    int8_t* d_q = dev<int8_t>(x.size());
    float* d_s = dev<float>(size_t(M));
    CK(cuda_copy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    const bool ran = i8_row_quant_f32(d_x, M, K, d_q, d_s, 0);
    CK(cudaDeviceSynchronize());
    std::vector<int8_t> q(x.size());
    std::vector<float> sc(M);
    CK(cuda_copy(q.data(), d_q, q.size(), cudaMemcpyDeviceToHost));
    CK(cuda_copy(sc.data(), d_s, sc.size() * sizeof(float), cudaMemcpyDeviceToHost));
    size_t wrong = 0;
    for (int m = 0; m < M; ++m) {
      float mx = 0.f;
      for (int k = 0; k < K; ++k) mx = std::max(mx, std::fabs(x[size_t(m) * K + k]));
      const float d = mx / 127.f;
      wrong += std::memcmp(&d, &sc[m], sizeof(float)) != 0;
      for (int k = 0; k < K; ++k) {
        const int want = d > 0.f ? std::clamp(int(std::nearbyint(x[size_t(m) * K + k] / d)), -127, 127) : 0;
        wrong += q[size_t(m) * K + k] != int8_t(want);
      }
    }
    check_flag(ran && wrong == 0, "i8_row_quant_f32 K=" + std::to_string(K) + " == the host's float32 steps (" +
                                      std::to_string(wrong) + " wrong)");
    for (void* p : {static_cast<void*>(d_x), static_cast<void*>(d_q), static_cast<void*>(d_s)}) CK(cudaFree(p));
  }
  // rmsnorm_row_i8 and swiglu_row_i8: i8_row_quant_f32's bytes on rmsnorm's and swiglu's float32 rows, a zero row and
  // one of other magnitudes among them.
  const auto same_rows = [&](int M, int K, const float* f32, const int8_t* d_q, const float* d_s) {
    int8_t* d_wq = dev<int8_t>(size_t(M) * K);
    float* d_ws = dev<float>(size_t(M));
    bool ok = i8_row_quant_f32(f32, M, K, d_wq, d_ws, 0);
    CK(cudaDeviceSynchronize());
    std::vector<int8_t> q(size_t(M) * K), wq(q.size());
    std::vector<float> s(M), ws(M);
    CK(cuda_copy(q.data(), d_q, q.size(), cudaMemcpyDeviceToHost));
    CK(cuda_copy(wq.data(), d_wq, wq.size(), cudaMemcpyDeviceToHost));
    CK(cuda_copy(s.data(), d_s, s.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cuda_copy(ws.data(), d_ws, ws.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaFree(d_wq));
    CK(cudaFree(d_ws));
    return ok && q == wq && std::memcmp(s.data(), ws.data(), s.size() * sizeof(float)) == 0;
  };
  for (const int K : {4, 68, 1024, 2052, 4096, 6144, 8192, 12288, 16384}) {
    const int M = 37;
    seed("i8_row_producers", M, K);
    const std::string at = " K=" + std::to_string(K);
    int8_t* d_q = dev<int8_t>(size_t(M) * K);
    float* d_s = dev<float>(size_t(M));
    float* d_f = dev<float>(size_t(M) * K);
    const auto rows_of = [&](int ld) {
      Vec v = randv(size_t(M) * ld);
      std::fill(v.begin() + size_t(5) * ld, v.begin() + size_t(6) * ld, 0.0);
      for (int k = 0; k < ld; ++k) v[size_t(9) * ld + k] *= double(1 << (k % 7));
      return up(v);
    };
    if (K <= 8192) {
      const int ldx = K + 8;
      float* d_x = rows_of(ldx);
      float* d_w = up(randv(size_t(K)));
      for (const float offset : {0.f, 1.f}) {
        const bool ran = rmsnorm_row_i8(d_x, ldx, d_w, offset, 1e-6f, M, K, d_q, d_s, TL);
        rmsnorm(d_x, ldx, d_w, offset, 1e-6f, d_f, K, M, K, 0);
        check_flag(ran && same_rows(M, K, d_f, d_q, d_s),
                   "rmsnorm_row_i8" + at + " offset " + std::to_string(int(offset)) + " == rmsnorm, i8_row_quant_f32");
      }
      CK(cudaFree(d_x));
      CK(cudaFree(d_w));
    }
    const int ld = 2 * K + 4;
    float* d_gu = rows_of(ld);
    for (const int act : {FLYX_MOE_SWIGLU, FLYX_MOE_GELU_TANH}) {
      const bool ran = swiglu_row_i8(d_gu, ld, K, M, act, d_q, d_s, TL);
      swiglu(d_gu, ld, K, d_f, K, M, 0, act, false);
      check_flag(ran && same_rows(M, K, d_f, d_q, d_s),
                 "swiglu_row_i8" + at + " act " + std::to_string(act) + " == swiglu, i8_row_quant_f32");
    }
    for (void* p : {static_cast<void*>(d_q), static_cast<void*>(d_s), static_cast<void*>(d_f),
                    static_cast<void*>(d_gu)})
      CK(cudaFree(p));
  }
  {
    alignas(16) float a[8] = {};  // (refused before any launch: never read)
    int8_t q[8];
    check_flag(!rmsnorm_row_i8(a, 8196, a, 0.f, 1e-6f, 1, 8196, q, a, TL) &&
                   !rmsnorm_row_i8(a, 6, a, 0.f, 1e-6f, 1, 6, q, a, TL) &&
                   !swiglu_row_i8(a, 32776, 16388, 1, FLYX_MOE_SWIGLU, q, a, TL) &&
                   !swiglu_row_i8(a, 8, 4, 1, FLYX_MOE_RELU2, q, a, TL),
               "rmsnorm_row_i8, swiglu_row_i8 refuse rows too long, no multiple of 4, and RELU2");
  }
  const BlockType& bt = block_type(FLYX_DT_GGML_Q8_0);
  const BlockLayout bl = blocks_layout(bt.dtype);
  I8RowSplit split;
  split.parts_bytes = size_t(8) << 20;
  split.parts = dev<uint8_t>(split.parts_bytes);
  split.count_n = 4096;
  split.counts = dev<int>(size_t(split.count_n));
  CK(cudaMemset(split.counts, 0, size_t(split.count_n) * sizeof(int)));
  struct Shape {
    int M, N, K;
  };
  for (const Shape sh : {Shape{131, 263, 192}, Shape{1, 130, 64}, Shape{32, 1024, 4096}, Shape{64, 520, 1024},
                         Shape{200, 300, 1024}, Shape{300, 260, 1024}, Shape{77, 260, 256}}) {
    const int M = sh.M, N = sh.N, K = sh.K;
    const std::string tag = "M=" + std::to_string(M) + " N=" + std::to_string(N) + " K=" + std::to_string(K);
    seed("i8_row_q8w", M, N, K);
    const size_t nb = size_t(N) * (K / 32);
    const std::vector<uint8_t> raw = random_blocks(bt, nb);
    std::vector<uint8_t> codes(nb * bl.stride);
    std::vector<uint16_t> scales(nb * bl.scales);
    blocks_pack(bt.dtype, raw.data(), nb, codes.data(), scales.data());
    uint8_t* d_wq = dev<uint8_t>(codes.size());
    uint16_t* d_wsc = dev<uint16_t>(scales.size());
    CK(cuda_copy(d_wq, codes.data(), codes.size(), cudaMemcpyHostToDevice));
    CK(cuda_copy(d_wsc, scales.data(), scales.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    int8_t* d_w = dev<int8_t>(size_t(N) * K);
    float* d_ws = dev<float>(size_t(N));
    check_flag(i8_row_repack_w_q8_0(d_wq, d_wsc, N, K, d_w, d_ws, 0), tag + " i8_row_repack_w_q8_0 takes it");
    CK(cudaDeviceSynchronize());
    {
      std::vector<int8_t> got(size_t(N) * K);
      CK(cuda_copy(got.data(), d_w, got.size(), cudaMemcpyDeviceToHost));
      size_t wrong = 0, clamped = 0;
      for (int n = 0; n < N; ++n) {
        const uint16_t* sb = scales.data() + size_t(n) * (K / 32);
        float d = 0.f;
        for (int b = 0; b < K / 32; ++b) d = std::max(d, std::fabs(float(from_f16(sb[b]))));
        const float inv = d > 0.f ? 1.f / d : 0.f;
        for (int k = 0; k < K; ++k) {
          const float v = float(int8_t(codes[size_t(n) * K + k])) * (float(from_f16(sb[k / 32])) * inv);
          const int want = std::clamp(int(std::nearbyint(v)), -128, 127);
          clamped += int(std::nearbyint(v)) > 127;
          wrong += got[size_t(n) * K + k] != int8_t(want);
        }
      }
      check_flag(wrong == 0, tag + " repacked codes == the host's float32 steps (" + std::to_string(clamped) +
                                 " clamped to 127)");
    }
    const Vec xf = randv(size_t(M) * K), y0 = randv(size_t(M) * N);
    float* d_xf = up(xf);
    int8_t* d_a = dev<int8_t>(size_t(M) * K);
    float* d_as = dev<float>(size_t(M));
    check_flag(i8_row_quant_f32(d_xf, M, K, d_a, d_as, 0), tag + " i8_row_quant_f32 takes it");
    const std::vector<float> y0f(y0.begin(), y0.end());
    float* d_ref = dev<float>(size_t(M) * N);
    float* d_got = dev<float>(size_t(M) * N);
    bf16* d_ref16 = dev<bf16>(size_t(M) * N);
    bf16* d_got16 = dev<bf16>(size_t(M) * N);
    const auto host = [&](const float* d) {
      std::vector<float> h(size_t(M) * N);
      CK(cuda_copy(h.data(), d, h.size() * sizeof(float), cudaMemcpyDeviceToHost));
      return h;
    };
    const auto host16 = [&](const bf16* d) {
      std::vector<uint16_t> h(size_t(M) * N);
      CK(cuda_copy(h.data(), d, h.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
      return h;
    };
    for (const bool acc : {false, true}) {
      CK(cuda_copy(d_ref, y0f.data(), y0f.size() * sizeof(float), cudaMemcpyHostToDevice));
      check_flag(gemm_i8_row_tma(d_a, d_as, d_w, d_ws, N, K, d_ref, N, M, acc, 0), tag + " gemm_i8_row_tma takes it");
      CK(cudaDeviceSynchronize());
      const std::vector<float> want = host(d_ref);
      for (const int tile : {0, 64, 128})
        for (const int splits : {1, 0, 2, 3, 7}) {
          CK(cuda_copy(d_got, y0f.data(), y0f.size() * sizeof(float), cudaMemcpyHostToDevice));
          const bool ran =
              gemm_i8_row_tma_q8w(d_a, d_as, d_wq, d_wsc, N, K, d_got, nullptr, N, M, acc, split, 0, splits, tile);
          CK(cudaDeviceSynchronize());
          const std::vector<float> got = host(d_got);
          check_flag(ran && std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) == 0,
                     tag + " q8w == repack + gemm (acc=" + std::to_string(acc) + ", tile=" + std::to_string(tile) +
                         ", splits=" + std::to_string(splits) + ")");
        }
    }
    check_flag(gemm_i8_row_tma_bf16(d_a, d_as, d_w, d_ws, d_ref16, N, M, N, K, 0), tag + " bf16 reference takes it");
    for (const int tile : {64, 128})
      for (const int splits : {1, 0, 3}) {
        CK(cudaMemset(d_got16, 0xFF, size_t(M) * N * sizeof(bf16)));
        const bool ran = gemm_i8_row_tma_q8w(d_a, d_as, d_wq, d_wsc, N, K, nullptr, d_got16, N, M, false, split, 0,
                                             splits, tile);
        CK(cudaDeviceSynchronize());
        check_flag(ran && host16(d_got16) == host16(d_ref16),
                   tag + " q8w bf16 == gemm_i8_row_tma_bf16 (tile=" + std::to_string(tile) +
                       ", splits=" + std::to_string(splits) + ")");
      }
    if (N == 260 && K % 64 == 0) {  // a Hyper-Connection's down | inject: rank 256, 4 streams
      // The fused tile on W's repacked rows (route 1) against the q8w GEMM and the split (route 2), the launcher's
      // choice, and its choice with no room for W's per-row form (w_row null: the GEMM and the split); act in float32
      // and in per-row INT8.
      const int rank = 256, streams = 4;
      float* d_proj = dev<float>(size_t(M) * N);
      int8_t* d_wr = dev<int8_t>(size_t(N) * K);
      float* d_wrs = dev<float>(size_t(N));
      float *d_act[4], *d_inj[4], *d_ars[4];
      int8_t* d_ai8[4];
      for (int r = 0; r < 4; ++r) {
        d_act[r] = dev<float>(size_t(M) * rank), d_inj[r] = dev<float>(size_t(M) * streams);
        d_ars[r] = dev<float>(size_t(M)), d_ai8[r] = dev<int8_t>(size_t(M) * rank);
      }
      for (const bool i8 : {false, true}) {
        bool ran = true;
        for (int r = 0; r < 4; ++r)
          ran = ran && gemm_i8_row_tma_hc_down(d_a, d_as, d_wq, d_wsc, rank, streams, K, r < 3 ? d_wr : nullptr,
                                               r < 3 ? d_wrs : nullptr, d_proj, split, i8 ? nullptr : d_act[r],
                                               i8 ? d_ai8[r] : nullptr, i8 ? d_ars[r] : nullptr, d_inj[r], M, 0,
                                               r == 0 ? 1 : r == 1 ? 2 : 0);
        CK(cudaDeviceSynchronize());
        const auto bytes = [&](const void* d, size_t n) {
          std::vector<uint8_t> h(n);
          CK(cuda_copy(h.data(), d, n, cudaMemcpyDeviceToHost));
          return h;
        };
        bool same = true;
        for (int r = 1; r < 4; ++r) {
          same = same && bytes(d_inj[r], size_t(M) * streams * 4) == bytes(d_inj[0], size_t(M) * streams * 4);
          same = same && (i8 ? bytes(d_ai8[r], size_t(M) * rank) == bytes(d_ai8[0], size_t(M) * rank) &&
                                   bytes(d_ars[r], size_t(M) * 4) == bytes(d_ars[0], size_t(M) * 4)
                             : bytes(d_act[r], size_t(M) * rank * 4) == bytes(d_act[0], size_t(M) * rank * 4));
        }
        check_flag(ran && same, tag + " hc_down: q8w + split == the fused tile, and the launcher's choice with and "
                                    "without w_row (act " + (i8 ? "per-row INT8" : "float32") + ", inject)");
      }
      check_flag(!gemm_i8_row_tma_hc_down(d_a, d_as, d_wq, d_wsc, rank, streams, K, nullptr, nullptr, d_proj, split,
                                          d_act[0], nullptr, nullptr, d_inj[0], M, 0, 1),
                 tag + " hc_down: the fused tile refused with no w_row");
      for (int r = 0; r < 4; ++r)
        for (void* p : {static_cast<void*>(d_act[r]), static_cast<void*>(d_inj[r]), static_cast<void*>(d_ars[r]),
                        static_cast<void*>(d_ai8[r])})
          CK(cudaFree(p));
      for (void* p : {static_cast<void*>(d_proj), static_cast<void*>(d_wr), static_cast<void*>(d_wrs)}) CK(cudaFree(p));
    }
    std::vector<int> counts(size_t(split.count_n));
    CK(cuda_copy(counts.data(), split.counts, counts.size() * sizeof(int), cudaMemcpyDeviceToHost));
    check_flag(std::all_of(counts.begin(), counts.end(), [](int c) { return c == 0; }),
               tag + " every split's counts back at zero");
    for (void* p : {static_cast<void*>(d_wq), static_cast<void*>(d_wsc), static_cast<void*>(d_w),
                    static_cast<void*>(d_ws), static_cast<void*>(d_xf), static_cast<void*>(d_a),
                    static_cast<void*>(d_as), static_cast<void*>(d_ref), static_cast<void*>(d_got),
                    static_cast<void*>(d_ref16), static_cast<void*>(d_got16)})
      CK(cudaFree(p));
  }
  CK(cudaFree(split.parts));
  CK(cudaFree(split.counts));
}

}  // namespace flyx::optest
