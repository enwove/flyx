// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Kernel tests: gated delta nets: the round kernel, the chunked prefill recurrence, the grouped conv.
#include "tests/backends/cuda/op_test.cuh"
#include "ops/attention/ref.h"
#include "ops/ple/ref.h"
#include "ops/qsa/ref.h"
#include "ops/qsa/store.h"

namespace flyx::optest {

template <class T>
static T* upload_values(const T* values, size_t n) {
  T* result = dev<T>(n);
  CK(cudaMemcpy(result, values, n * sizeof(T), cudaMemcpyHostToDevice));
  return result;
}

static IndexCache make_index_cache(int max_groups, int raw_ring, int dim, int prec = kIndexFp32) {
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
    CK(cudaMemcpy(d_packed, packed.data(), size_t(take) * (ix.heads + 1) * ix.dim * sizeof(float),
                  cudaMemcpyHostToDevice));
    SparseIndex part = ix;
    part.rope.pos_3d = coords ? coords + size_t(off) * 3 : nullptr;
    index_keys(part, d_packed, cache, take, params(off), 0);
  }
  CK(cudaDeviceSynchronize());
}

struct TestKv {
  KvRef ref{};
  Vec kvals, vvals;
  std::vector<uint8_t> kc, vc;
  std::vector<float> ks, vs;
  std::vector<uint16_t> kh, vh;
  bool fp8 = false;
};

static TestKv make_test_kv(int positions, int nkv, int hd, bool fp8) {
  TestKv out;
  out.fp8 = fp8;
  const size_t n = size_t(positions) * nkv * hd;
  out.kvals = randv(n);
  out.vvals = randv(n);
  if (fp8) {
    out.kc.resize(n);
    out.vc.resize(n);
    out.ks.resize(size_t(positions) * nkv);
    out.vs.resize(size_t(positions) * nkv);
    std::uniform_int_distribution<int> code(0, 0x7e);
    std::uniform_real_distribution<double> scale(0.01, 0.02);
    for (size_t i = 0; i < out.ks.size(); ++i) out.ks[i] = float(scale(rng)), out.vs[i] = float(scale(rng));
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
  const size_t bytes = size_t(nkv) * hd * (tkv.fp8 ? 1 : 2);
  auto nan_cells = [&](int n) {  // e4m3 0x7f, binary16 0x7e00
    std::vector<uint8_t> b(size_t(n) * bytes);
    for (size_t i = 0; i < b.size(); ++i) b[i] = tkv.fp8 ? 0x7f : (i % 2 ? 0x7e : 0x00);
    return b;
  };
  std::vector<uint8_t> k = nan_cells(cells), v = k, fk = nan_cells(far_cells), fv = fk;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> ks(size_t(cells) * nkv, nan), vs = ks, fks(size_t(far_cells) * nkv, nan), fvs = fks;
  const uint8_t* kp = tkv.fp8 ? tkv.kc.data() : reinterpret_cast<const uint8_t*>(tkv.kh.data());
  const uint8_t* vp = tkv.fp8 ? tkv.vc.data() : reinterpret_cast<const uint8_t*>(tkv.vh.data());
  auto put = [&](int p, int cell, bool in_far) {
    std::memcpy((in_far ? fk : k).data() + size_t(cell) * bytes, kp + size_t(p) * bytes, bytes);
    std::memcpy((in_far ? fv : v).data() + size_t(cell) * bytes, vp + size_t(p) * bytes, bytes);
    if (tkv.fp8) {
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
  if (tkv.fp8) {
    out.kv.ks = upload_values(ks.data(), ks.size());
    out.kv.vs = upload_values(vs.data(), vs.size());
    out.far.ks = upload_values(fks.data(), fks.size());
    out.far.vs = upload_values(fvs.data(), fvs.size());
  }
  out.map = upload_values(map.data(), map.size());
  return out;
}

void test_sparse_index() {
  std::printf("sparse index\n");
  constexpr int R = 13, D = 32, G = 4, Q = 2;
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

// Full Qwen4 shape (indexer heads 4 x 128, attention 16 x 256 over 2 K/V heads, groups of 4), 16 groups kept, at
// 20000 positions (5000 groups, 1-stage select) or, rotary, with Qwen4's rotary (64 of the 128 dims, interleaved
// sections [11, 11, 10]) at 66000 positions (16500 groups > 8192 and > kQsaSelectSplitMin = 16384, exercising both
// multi-pass scoring and 2-stage chunked select). Ten groups' keys point along the queries and three nearly so (scores
// above zero), the rest against them (ReLU: exactly zero), so the kept set is the thirteen and the three earliest of
// the zeros, tied: the groups each row keeps (in order), its scores, its outputs against float64 ops/qsa/ref.h, and
// bit-exact group_to_slot indirection. Binary16 or FP8 KV.
void test_sparse_index_wide(bool fp8, bool rotary, bool yarn) {
  constexpr int R = 3, D = 128, G = 4, Q = 4, keep = 16, nh = 16, nkv = 2, hd = 256;
  const int base = rotary ? 66000 : 20000, positions = base + R, groups = positions / G;
  const int rot = rotary ? 64 : 0, sec[3] = {11, 11, 10};
  const double theta = yarn ? 10000.0 : 10000000.0;
  seed("sparse index wide", fp8, rotary, yarn);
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
  const TestKv tkv = make_test_kv(positions, nkv, hd, fp8);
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
  IndexCache cache = make_index_cache(groups + 2, 4096, D, kIndexFp32);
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
      std::to_string(groups) + " groups, " + (fp8 ? "FP8" : "binary16");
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
    const std::string f = std::string(fp8 ? "FP8" : "binary16") + ", " + std::to_string(cells.slotted) + " slots " +
                          std::to_string(cells.spilled) + " spill " + std::to_string(cells.ringed) + " ring";
    expect("QSA cache cells, 16500 groups, split-K (" + f + ")", down(out_cells, n), got_out, 0);
    expect("QSA cache cells, 16500 groups, tensor cores (" + f + ")", down(out_tc_cells, n), down(out_tc, n), 0);
  }
}

// A QSA layer's K/V in host memory as its attention reads it (qsa_cells: group_to_slot >= 0 in the cache's slots,
// <= -2 in the session's spill cells `far`, -1 and the rows' own positions in the ring, below sink in place): bit for
// bit as every position in place (no group_to_slot), cached and spilled groups in the same rows, binary16 and FP8 K/V,
// the split-K kernel (R = 1, 3; 20 in two launches) and the wide pass's tensor cores (R = 3, 20), G = 8 (16 / 2 x 256)
// and G = 12 (12 / 1 x 256).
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
  };
  for (const Case& c : cases)
    for (bool fp8 : {false, true}) {
      seed("sparse index indirection", c.nh, c.nkv, c.hd, c.base, c.R, c.prefill_tc, fp8);
      const int positions = c.base + c.R, max_groups = positions / G + 2;
      const std::vector<float> raw_keys = as_f32(randv(size_t(c.base) * D));
      const Vec packed = randv(size_t(c.R) * (Q + 1) * D);
      IndexCache cache = make_index_cache(max_groups, 256, D, kIndexFp32);
      upload_index_prefix(ix, cache, raw_keys, c.base);
      float* d_proj = up(packed);
      DevParams* p = params(c.base);
      qsa_write_index(ix, d_proj, cache, c.R, p, nullptr, 0);
      float* scores = dev<float>(size_t(c.R) * max_groups);
      int* selected = dev<int>(size_t(c.R) * keep);
      qsa_score_and_select(ix, d_proj, cache, 0, c.R, scores, max_groups, selected, p, nullptr, 0, c.prefill_tc);
      const TestKv tkv = make_test_kv(positions, c.nkv, c.hd, fp8);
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
      const std::string tag = std::to_string(c.nh) + "/" + std::to_string(c.nkv) + " R=" + std::to_string(c.R) +
                              (fp8 ? " FP8" : " FP16") + (c.prefill_tc ? " TC" : " split-K") + ": " +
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

// Wide prefill TC (k_score_groups_tc + k_qsa_attend_prefill_tc) against float64 ref, Contract K chunk invariance, and
// Gate 4 decode row-count invariance (R=8 vs R=1 bit-identical).
void test_sparse_index_prefill_tc() {
  std::printf("sparse index prefill TC & Gate 4\n");
  constexpr int D = 128, Q = 4, G = 4, keep = 16, rot = 64, base = 512 + 2, R = 48;
  const int sec[3] = {11, 11, 10};
  const double theta = 10000000.0;
  auto* ones = up(Vec(D, 1));
  SparseIndex ix{D, Q, G, keep, rot, theta, MRoPE{{sec[0], sec[1], sec[2]}, 1, nullptr}, ones, ones, 1e-6f, 0.f};
  struct Shape {
    int nh, nkv, hd;
    bool fp8;
  };
  const Shape shapes[] = {
      {16, 2, 256, false},
      {16, 2, 256, true},
      {16, 2, 128, false},
      {12, 1, 256, true},
  };
  for (const Shape& s : shapes) {
    seed("sparse index prefill tc", s.nh, s.nkv, s.hd, s.fp8);
    const int positions = base + R, max_groups = positions / G + 2;
    std::vector<float> raw_keys = as_f32(randv(size_t(base) * D));
    Vec packed = randv(size_t(R) * (Q + 1) * D);
    for (double& x : packed) x = double(float(x));
    const Vec q = randv(size_t(R) * s.nh * s.hd), gate = randv(size_t(R) * s.nh * s.hd);
    const TestKv tkv = make_test_kv(positions, s.nkv, s.hd, s.fp8);
    IndexCache cache = make_index_cache(max_groups, 512, D, kIndexFp32);
    upload_index_prefix(ix, cache, raw_keys, base);

    float* out_tc = dev<float>(size_t(R) * s.nh * s.hd);
    float* scores = dev<float>(size_t(kIndexTile) * max_groups);
    int* selected = dev<int>(size_t(kIndexTile) * keep);
    float* part = dev<float>(size_t(kIndexTile) * s.nh * kQsaDecodeSplits * (s.hd + 2));
    indexed_attention(ix, up(packed), cache, scores, max_groups, selected, up(q), tkv.ref, s.nh, s.nkv, s.hd, up(gate),
                      s.nh * s.hd, out_tc, R, params(base), nullptr, 0, kIndexTile, part, kQsaDecodeSplits, true);
    const Vec got_tc = down(out_tc, size_t(R) * s.nh * s.hd);

    // Contract K: split R=48 into 16 + 32 on a fresh cache -> bit-identical output.
    IndexCache cache_split = make_index_cache(max_groups, 512, D, kIndexFp32);
    upload_index_prefix(ix, cache_split, raw_keys, base);
    float* out_split = dev<float>(size_t(R) * s.nh * s.hd);
    float* d_packed2 = up(packed);
    float *dq2 = up(q), *dg2 = up(gate);
    indexed_attention(ix, d_packed2, cache_split, scores, max_groups, selected, dq2, tkv.ref, s.nh, s.nkv, s.hd, dg2,
                      s.nh * s.hd, out_split, 16, params(base), nullptr, 0, kIndexTile, part, kQsaDecodeSplits, true);
    indexed_attention(ix, d_packed2 + size_t(16) * (Q + 1) * D, cache_split, scores, max_groups, selected,
                      dq2 + size_t(16) * s.nh * s.hd, tkv.ref, s.nh, s.nkv, s.hd, dg2 + size_t(16) * s.nh * s.hd,
                      s.nh * s.hd, out_split + size_t(16) * s.nh * s.hd, R - 16, params(base + 16), nullptr, 0,
                      kIndexTile, part, kQsaDecodeSplits, true);
    const std::string tag = std::to_string(s.nh) + "/" + std::to_string(s.nkv) + " hd=" + std::to_string(s.hd) +
                            (s.fp8 ? " FP8" : " FP16");
    expect("prefill TC chunk split 16+32 (" + tag + ")", down(out_split, size_t(R) * s.nh * s.hd), got_tc, 0);

    // Float64 reference on exact FP32 path for first 4 and last 4 rows (full R=48 checked against FP32 decode path too).
    IndexCache cache_f32 = make_index_cache(max_groups, 512, D, kIndexFp32);
    upload_index_prefix(ix, cache_f32, raw_keys, base);
    float* out_f32 = dev<float>(size_t(R) * s.nh * s.hd);
    indexed_attention(ix, up(packed), cache_f32, scores, max_groups, selected, up(q), tkv.ref, s.nh, s.nkv, s.hd,
                      up(gate), s.nh * s.hd, out_f32, R, params(base), nullptr, 0, kIndexTile, part, kQsaDecodeSplits,
                      false);
    expect("prefill TC vs exact FP32 (" + tag + ")", got_tc, down(out_f32, size_t(R) * s.nh * s.hd), 3e-3);

    // Gate 4: decode path (prefill_tc=false) R=8 at once vs R=1 one by one -> bit-identical.
    constexpr int RD = 8;
    IndexCache c_batch = make_index_cache(max_groups, 512, D, kIndexFp32);
    IndexCache c_one = make_index_cache(max_groups, 512, D, kIndexFp32);
    upload_index_prefix(ix, c_batch, raw_keys, base);
    upload_index_prefix(ix, c_one, raw_keys, base);
    float *out_b = dev<float>(size_t(RD) * s.nh * s.hd), *out_1 = dev<float>(size_t(RD) * s.nh * s.hd);
    indexed_attention(ix, up(packed), c_batch, scores, max_groups, selected, dq2, tkv.ref, s.nh, s.nkv, s.hd, dg2,
                      s.nh * s.hd, out_b, RD, params(base), nullptr, 0, kIndexTile, part, kQsaDecodeSplits, false);
    float* dp1 = up(packed);
    for (int r = 0; r < RD; ++r) {
      indexed_attention(ix, dp1 + size_t(r) * (Q + 1) * D, c_one, scores, max_groups, selected,
                        dq2 + size_t(r) * s.nh * s.hd, tkv.ref, s.nh, s.nkv, s.hd, dg2 + size_t(r) * s.nh * s.hd,
                        s.nh * s.hd, out_1 + size_t(r) * s.nh * s.hd, 1, params(base + r), nullptr, 0, kIndexTile, part,
                        kQsaDecodeSplits, false);
    }
    expect("Gate 4 decode R=8 vs R=1 (" + tag + ")", down(out_b, size_t(RD) * s.nh * s.hd),
           down(out_1, size_t(RD) * s.nh * s.hd), 0);
  }
}

// Partial-group rollback/re-materialization across FP32, FP16, and FP8 group_keys + 2-stage chunked select (n > 16384
// with cutoff ties) bit-identical to 1-stage select.
void test_sparse_index_rollback_and_prec() {
  std::printf("sparse index rollback, precision & 2-stage select\n");
  constexpr int D = 128, Q = 4, G = 4, keep = 6, rot = 64, total = 51, ckp = 34, nh = 8, nkv = 2, hd = 128;
  seed("sparse index rollback", total, ckp);
  auto* ones = up(Vec(D, 1));
  SparseIndex ix{D, Q, G, keep, rot, 10000000.0, MRoPE{{11, 11, 10}, 1, nullptr}, ones, ones, 1e-6f, 0.f};
  Vec packed = randv(size_t(total) * (Q + 1) * D);
  Vec junk = randv(size_t(total - ckp) * (Q + 1) * D, 5.0);
  Vec q = randv(size_t(total) * nh * hd), gate = randv(size_t(total) * nh * hd);
  const TestKv tkv = make_test_kv(total, nkv, hd, false);
  const char* pnames[3] = {"fp32", "fp16", "fp8"};
  for (int prec = 0; prec < 3; ++prec) {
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
      CK(cudaMemcpy(&saved_tail[size_t(t) * (D + 3)], c_rb.raw + size_t(slot) * (D + 3), (D + 3) * sizeof(float),
                    cudaMemcpyDeviceToHost));
    }
    index_keys(ix, up(junk), c_rb, total - ckp, params(ckp), 0);
    CK(cudaDeviceSynchronize());
    for (int t = 0; t < rem; ++t) {
      const int slot = (gstart + t) % raw_ring;
      CK(cudaMemcpy(c_rb.raw + size_t(slot) * (D + 3), &saved_tail[size_t(t) * (D + 3)], (D + 3) * sizeof(float),
                    cudaMemcpyHostToDevice));
    }
    float* d_replay = up(Vec(packed.begin() + size_t(ckp) * (Q + 1) * D, packed.end()));
    indexed_attention(ix, d_replay, c_rb, scores, max_groups, sel_rb, dq + size_t(ckp) * nh * hd, tkv.ref, nh, nkv, hd,
                      dg + size_t(ckp) * nh * hd, nh * hd, out_rb + size_t(ckp) * nh * hd, total - ckp, params(ckp),
                      nullptr, 0, kIndexTile, part, kQsaDecodeSplits, false);
    expect(std::string("rollback exact (") + pnames[prec] + ")", down(out_rb, size_t(total) * nh * hd),
           down(out_clean, size_t(total) * nh * hd), 0);
  }

  // 2-stage chunked select (20000 groups > kQsaSelectSplitMin = 16384) vs 1-stage select with intentional cutoff ties.
  {
    constexpr int ng = 20000, k2 = 64, R2 = 3;
    SparseIndex ix2{D, Q, G, k2, 0, 10000.0, {}, ones, ones, 1e-6f, 0.f};
    IndexCache c2 = make_index_cache(ng + 2, 64, D, kIndexFp32);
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
    CK(cudaMemcpy(c2.groups, gkeys.data(), gkeys.size() * sizeof(float), cudaMemcpyHostToDevice));
    Vec p2(size_t(R2) * (Q + 1) * D, 1.f);
    float* dp2 = up(p2);
    qsa_write_index(ix2, dp2, c2, R2, params(ng * G), nullptr, 0);
    float* scores = dev<float>(size_t(R2) * (ng + 1));
    int *sel1 = dev<int>(size_t(R2) * k2), *sel2 = dev<int>(size_t(R2) * k2);
    void* scratch = dev<uint8_t>(qsa_select_scratch_bytes(R2, k2));
    qsa_score_and_select(ix2, dp2, c2, 0, R2, scores, ng + 1, sel1, params(ng * G), nullptr, 0, false, nullptr);
    qsa_score_and_select(ix2, dp2, c2, 0, R2, scores, ng + 1, sel2, params(ng * G), nullptr, 0, false, scratch);
    const bool exact = down_i(sel1, size_t(R2) * k2) == down_i(sel2, size_t(R2) * k2);
    std::printf("  %-4s 2-stage chunked select == 1-stage (20000 groups, cutoff ties)\n", exact ? "ok" : "FAIL");
    if (!exact) ++g_fail;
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
void test_qsa_cache(bool fp8, bool overflow) {
  constexpr int D = 128, G = 4, Q = 4, keep = 16, nh = 4, nkv = 2, hd = 256, steps = 24, base0 = 3000;
  const int R = overflow ? 2 * kQsaCacheTile + 4 : 3;
  const int positions = base0 + (steps + 1) * R + 16, groups = positions / G;  // the steps, then a pass flushed
  const size_t elem = fp8 ? 1 : 2, row = size_t(nkv) * hd * elem;
  seed("qsa cache", fp8, overflow);
  // Every position's K and V (and FP8 scales), in place on the device and in host memory.
  std::vector<uint8_t> kbytes(size_t(positions) * row), vbytes(kbytes.size());
  std::vector<float> kscale(size_t(positions) * nkv), vscale(kscale.size());
  if (fp8) {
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
  full.k = upload_values(kbytes.data(), kbytes.size());
  full.v = upload_values(vbytes.data(), vbytes.size());
  if (fp8) full.ks = upload_values(kscale.data(), kscale.size()), full.vs = upload_values(vscale.data(), vscale.size());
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
  if (fp8) {
    c.host_ks = static_cast<float*>(pinned(kscale.data(), kscale.size() * 4));
    c.host_vs = static_cast<float*>(pinned(vscale.data(), vscale.size() * 4));
  }
  const int cells = c.sink + c.slots * G + c.tail;
  KvRef cached{};
  cached.k = dev<uint8_t>(size_t(cells) * row);
  cached.v = dev<uint8_t>(size_t(cells) * row);
  if (fp8) cached.ks = dev<float>(size_t(cells) * nkv), cached.vs = dev<float>(size_t(cells) * nkv);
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
  c.spill.k = dev<uint8_t>(spill * row);
  c.spill.v = dev<uint8_t>(spill * row);
  if (fp8) c.spill.ks = dev<float>(spill * nkv), c.spill.vs = dev<float>(spill * nkv);
  qsa_init(c, groups + 1, 0);
  // Position p's bytes to its cell (as a pass writes it).
  auto place = [&](int p) {
    const int cell = cached.slot_of(p);
    CK(cudaMemcpy(static_cast<uint8_t*>(cached.k) + size_t(cell) * row, kbytes.data() + size_t(p) * row, row,
                  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(static_cast<uint8_t*>(cached.v) + size_t(cell) * row, vbytes.data() + size_t(p) * row, row,
                  cudaMemcpyHostToDevice));
    if (fp8) {
      CK(cudaMemcpy(cached.ks + size_t(cell) * nkv, kscale.data() + size_t(p) * nkv, nkv * 4, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(cached.vs + size_t(cell) * nkv, vscale.data() + size_t(p) * nkv, nkv * 4, cudaMemcpyHostToDevice));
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
  bool same = true, same_groups = true;
  for (int i = 0; i < steps; ++i) {
    const int base = base0 + i * R;
    const bool tc = i % 2 == 1;
    for (int p = base - c.window; p < base + R; ++p) place(p);
    const Vec packed = randv(size_t(R) * (Q + 1) * D), q = randv(size_t(R) * nh * hd), gate = randv(R * nh * hd);
    float *packed_up = up(packed), *q_up = up(q), *gate_up = up(gate);
    DevParams* P = params(base);
    for (int k = 0; k < 2; ++k) {
      float* proj = dev<float>(packed.size());
      CK(cudaMemcpy(proj, packed_up, packed.size() * 4, cudaMemcpyDeviceToDevice));
      indexed_attention(ix, proj, keys[k], scores, groups + 1, selected[k], q_up, k ? cached : full, nh, nkv, hd,
                        gate_up, nh * hd, out[k], R, P, nullptr, 0, kIndexTile, part, tc ? 1 : kQsaDecodeSplits, tc,
                        nullptr, k ? &c : nullptr);
    }
    const auto a = down(out[0], R * nh * hd), b = down(out[1], R * nh * hd);
    same = same && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
    same_groups = same_groups && down_i(selected[0], R * keep) == down_i(selected[1], R * keep);
  }
  QsaCtl ctl{};
  CK(cudaMemcpy(&ctl, c.ctl, sizeof ctl, cudaMemcpyDeviceToHost));
  const int prepared = steps * ((R + kQsaCacheTile - 1) / kQsaCacheTile);
  const bool counted = ctl.hits > 0 && ctl.missed > uint64_t(c.slots) && ctl.now == prepared &&
                       (overflow ? ctl.overflow > 0 : ctl.overflow == 0);
  // A pass's rows from the ring to host memory: from host_hi (set) to the pass's end.
  const int at = base0 + steps * R;
  for (int p = at; p < at + R; ++p) place(p);
  std::memset(static_cast<uint8_t*>(c.host_k) + size_t(at) * row, 0, R * row);
  std::memset(static_cast<uint8_t*>(c.host_v) + size_t(at) * row, 0, R * row);
  if (fp8) std::memset(c.host_ks + size_t(at) * nkv, 0, R * nkv * 4);
  CK(cudaMemcpy(&c.ctl->host_hi, &at, sizeof at, cudaMemcpyHostToDevice));
  qsa_flush(c, cached, params(at), R, 0, 0);
  CK(cudaDeviceSynchronize());
  bool flushed = std::memcmp(static_cast<uint8_t*>(c.host_k) + size_t(at) * row, kbytes.data() + size_t(at) * row,
                             R * row) == 0 &&
                 std::memcmp(static_cast<uint8_t*>(c.host_v) + size_t(at) * row, vbytes.data() + size_t(at) * row,
                             R * row) == 0;
  if (fp8) flushed = flushed && std::memcmp(c.host_ks + size_t(at) * nkv, kscale.data() + size_t(at) * nkv, R * nkv * 4) == 0;
  CK(cudaMemcpy(&ctl, c.ctl, sizeof ctl, cudaMemcpyDeviceToHost));
  flushed = flushed && ctl.host_hi == at + R;
  // `coming`: host_hi past the rows the caller copies itself (a prompt pass's, on the copy stream), none of them
  // written by the flush; then the rows again as they were.
  std::memset(static_cast<uint8_t*>(c.host_k) + size_t(at) * row, 0xab, R * row);
  CK(cudaMemcpy(&c.ctl->host_hi, &at, sizeof at, cudaMemcpyHostToDevice));
  qsa_flush(c, cached, params(at), 0, R, 0);
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(&ctl, c.ctl, sizeof ctl, cudaMemcpyDeviceToHost));
  const std::vector<uint8_t> marked(R * row, 0xab);
  flushed = flushed && ctl.host_hi == at + R &&
            std::memcmp(static_cast<uint8_t*>(c.host_k) + size_t(at) * row, marked.data(), R * row) == 0;
  CK(cudaMemcpy(&c.ctl->host_hi, &at, sizeof at, cudaMemcpyHostToDevice));
  qsa_flush(c, cached, params(at), R, 0, 0);
  CK(cudaDeviceSynchronize());
  // qsa_host_store (query-relative exact window: p < sink || p >= q - W exact, sink <= p < q - W store-rounded):
  // 1) Fetch rounding error bounds across sym4, q4_0, k8v4, nvfp4 while leaving exact ring and host_k/v untouched.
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
  const char* store_names[] = {"exact", "sym4", "q4_0", "k8v4", "nvfp4"};
  auto read_slot_bytes = [&](const KvRef& ref, int slot, std::vector<uint8_t>& kb, std::vector<uint8_t>& vb,
                             std::vector<float>& ks, std::vector<float>& vs) {
    CK(cudaMemcpy(kb.data(), static_cast<const uint8_t*>(ref.k) + size_t(slot) * row, row, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(vb.data(), static_cast<const uint8_t*>(ref.v) + size_t(slot) * row, row, cudaMemcpyDeviceToHost));
    if (fp8) {
      CK(cudaMemcpy(ks.data(), ref.ks + size_t(slot) * nkv, nkv * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(vs.data(), ref.vs + size_t(slot) * nkv, nkv * 4, cudaMemcpyDeviceToHost));
    }
  };
  void* const host_k_exact = c.host_k;
  void* const host_v_exact = c.host_v;
  auto make_packed_host = [&](int mode, void** out_k, void** out_v) {
    const int kr = qsa_host_k_row(mode, nkv, hd, fp8);
    const int vr = qsa_host_v_row(mode, nkv, hd, fp8);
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
      CK(cudaMemcpy(static_cast<uint8_t*>(pk) + size_t(c.sink) * size_t(kr), enc_k, size_t(cnt) * size_t(kr),
                    cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(static_cast<uint8_t*>(pv) + size_t(c.sink) * size_t(vr), enc_v, size_t(cnt) * size_t(vr),
                  cudaMemcpyDeviceToHost));
    CK(cudaDeviceSynchronize());
    *out_k = pk;
    *out_v = pv;
  };
  for (int mode : {kQsaStoreSym4, kQsaStoreQ4_0, kQsaStoreK8V4, kQsaStoreNvfp4}) {
    constexpr int W_f = 12;
    const int base_f = base0 + 20;  // 3020 (group 755); test groups before base_f (host) and >= base_f (ring)
    const int R_f = 20;             // base_f + R_f = 3040; last q = 3039, win_lo = 3027 -> group 755 [3020..3023] < win_lo
    for (int p = base_f - W_f; p < base_f + R_f; ++p) place(p);
    qsa_init(c, groups + 1, 0);
    const int hi_f = base_f + R_f;
    CK(cudaMemcpy(&c.ctl->host_hi, &hi_f, sizeof hi_f, cudaMemcpyHostToDevice));
    c.host_store = mode;
    c.host_k_row = qsa_host_k_row(mode, nkv, hd, fp8);
    c.host_v_row = qsa_host_v_row(mode, nkv, hd, fp8);
    c.exact_window = W_f;
    void *pk_k = nullptr, *pk_v = nullptr;
    bool pack_ok = true;
    if (c.packed_host()) {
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
      CK(cudaMemcpy(&c.ctl->host_hi, &base_f, sizeof base_f, cudaMemcpyHostToDevice));
      qsa_flush(c, cached, params(base_f), R_f, 0, 0);
      CK(cudaDeviceSynchronize());
      pack_ok = pack_ok &&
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
        CK(cudaMemcpy(stg_a.ks + size_t(base_f - c.sink) * nkv, kscale.data() + size_t(base_f) * nkv,
                      size_t(R_f) * nkv * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(stg_a.vs + size_t(base_f - c.sink) * nkv, vscale.data() + size_t(base_f) * nkv,
                      size_t(R_f) * nkv * 4, cudaMemcpyHostToDevice));
      }
      const bool native_k = mode == kQsaStoreK8V4 && fp8;
      void* enc_k = native_k ? nullptr : dev<uint8_t>(size_t(R_f) * size_t(c.host_k_row));
      void* enc_v = dev<uint8_t>(size_t(R_f) * size_t(c.host_v_row));
      if (native_k)
        CK(cudaMemcpy(static_cast<uint8_t*>(stg_a.k) + size_t(base_f - c.sink) * row,
                      static_cast<uint8_t*>(pk_k) + size_t(base_f) * size_t(c.host_k_row), size_t(R_f) * row,
                      cudaMemcpyHostToDevice));
      qsa_encode(c, cached, enc_k, enc_v, base_f, base_f + R_f, 0);
      qsa_stage_decode(c, stg_a, enc_k, enc_v, base_f - c.sink, R_f, native_k, 0);
      qsa_stage_round(c, stg_b, cached, base_f, base_f + R_f, true, 0);
      CK(cudaDeviceSynchronize());
      std::vector<uint8_t> ak(size_t(R_f) * row), av(size_t(R_f) * row), bk(size_t(R_f) * row), bv(size_t(R_f) * row);
      CK(cudaMemcpy(ak.data(), static_cast<uint8_t*>(stg_a.k) + size_t(base_f - c.sink) * row, ak.size(),
                    cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(av.data(), static_cast<uint8_t*>(stg_a.v) + size_t(base_f - c.sink) * row, av.size(),
                    cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(bk.data(), static_cast<uint8_t*>(stg_b.k) + size_t(base_f - c.sink) * row, bk.size(),
                    cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(bv.data(), static_cast<uint8_t*>(stg_b.v) + size_t(base_f - c.sink) * row, bv.size(),
                    cudaMemcpyDeviceToHost));
      pack_ok = pack_ok && ak == bk && av == bv;
    }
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
        // Exact ring (and exact host_k/v when emulated) must remain bit-exact untouched.
        read_slot_bytes(cached, cached.slot_of(p), ring_k, ring_v, ring_ks, ring_vs);
        rounded = rounded &&
                  std::memcmp(ring_k.data(), kbytes.data() + size_t(p) * row, row) == 0 &&
                  std::memcmp(ring_v.data(), vbytes.data() + size_t(p) * row, row) == 0;
        if (!c.packed_host()) {
          rounded = rounded &&
                    std::memcmp(static_cast<const uint8_t*>(c.host_k) + size_t(p) * row,
                                kbytes.data() + size_t(p) * row, row) == 0 &&
                    std::memcmp(static_cast<const uint8_t*>(c.host_v) + size_t(p) * row,
                                vbytes.data() + size_t(p) * row, row) == 0;
        }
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
            if (mode == kQsaStoreSym4) {
              for (int b = 0; b < hd / 32; ++b) {
                double amax = 0;
                for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b * 32 + j]));
                const double q_step = amax / 7;
                for (int j = 0; j < 32; ++j) {
                  const double d = std::fabs(x[b * 32 + j] - y[b * 32 + j]);
                  const double own_j = fp8 ? std::fabs(y[b * 32 + j]) / 16 + scale / 512
                                           : std::fabs(y[b * 32 + j]) * std::ldexp(1.0, -10);
                  rounded = rounded && d <= q_step * 0.501 + own_j;
                }
              }
              continue;
            }
            const bool q4 = mode == kQsaStoreQ4_0 || (mode == kQsaStoreK8V4 && part_i);
            const bool turn = q4 || (mode == kQsaStoreNvfp4 && !part_i);
            const std::vector<double> tx = turn ? hadamard(x) : x;
            const int block = q4 ? 32 : mode == kQsaStoreK8V4 ? 64 : 16;
            for (int b = 0; b < hd / block; ++b) {
              double amax = 0;
              for (int j = 0; j < block; ++j) amax = std::max(amax, std::fabs(tx[size_t(b * block + j)]));
              const double most = q4 ? amax / 16 * 1.002 : mode == kQsaStoreK8V4 ? amax / 254 * 1.002
                                                           : std::max(amax, 6.0 / 512) / 6 * 1.07 + amax / 16;
              bound += block * most * most;
            }
            rounded = rounded && std::sqrt(err) <= std::sqrt(bound) + std::sqrt(own) + 1e-9;
          }
      }
    }
    if (pk_k) {
      CK(cudaFreeHost(pk_k));
      CK(cudaFreeHost(pk_v));
      c.host_k = host_k_exact;
      c.host_v = host_v_exact;
    }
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
    c.host_k_row = qsa_host_k_row(mode, nkv, hd, fp8);
    c.host_v_row = qsa_host_v_row(mode, nkv, hd, fp8);
    std::vector<uint8_t> pk_k_orig(size_t(positions) * size_t(c.host_k_row)),
        pk_v_orig(size_t(positions) * size_t(c.host_v_row));
    std::memcpy(pk_k_orig.data(), pk_k, pk_k_orig.size());
    std::memcpy(pk_v_orig.data(), pk_v, pk_v_orig.size());
    // Helper: capture store-rounded bytes for a set of groups into a host buffer by fetching them via qsa_prepare.
    std::vector<uint8_t> r_kbytes = kbytes, r_vbytes = vbytes;
    auto round_groups_host = [&](const std::vector<int>& gs) {
      qsa_init(c, groups + 1, 0);
      const int hi_all = positions;
      CK(cudaMemcpy(&c.ctl->host_hi, &hi_all, sizeof hi_all, cudaMemcpyHostToDevice));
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
              CK(cudaMemcpy(r_kbytes.data() + size_t(p) * row,
                            static_cast<const uint8_t*>(ref.k) + size_t(cell) * row, row, cudaMemcpyDeviceToHost));
              CK(cudaMemcpy(r_vbytes.data() + size_t(p) * row,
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
      CK(cudaMemcpy(&c.ctl->host_hi, &q_pos, sizeof q_pos, cudaMemcpyHostToDevice));
      c.host_store = mode;
      c.exact_window = W_win;
      qsa_prepare(c, d_sel_b, 0, 1, 1, cached, params(q_pos), nullptr, 0);
      const QsaExactWindow ew_fast{c.sink, W_win, mode, false};
      const QsaExactWindow ew_fb{c.sink, W_win, mode, true};
      for (bool tc : {false, true}) {
        const int sp = tc ? 1 : kQsaDecodeSplits;
        // Oracle on hybrid linear KvRef (host_store=0)
        qsa_selected_attention(ix, d_sel_b, d_q1, hyb, nh, nkv, hd, d_g1, nh * hd, out_a, 0, 1, params(q_pos), nullptr,
                               0, part, sp, tc);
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
      CK(cudaMemcpy(&c.ctl->host_hi, &hi_m, sizeof hi_m, cudaMemcpyHostToDevice));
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
        CK(cudaMemcpy(&c.ctl->host_hi, &q_pos, sizeof q_pos, cudaMemcpyHostToDevice));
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
      CK(cudaMemcpy(d_tr, &tr, sizeof tr, cudaMemcpyHostToDevice));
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
      CK(cudaMemcpy(&c.ctl->host_hi, &base_t, sizeof base_t, cudaMemcpyHostToDevice));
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
          CK(cudaMemcpy(static_cast<uint8_t*>(cached.k) + size_t(cell) * row, kbytes.data() + size_t(src_p) * row, row,
                        cudaMemcpyHostToDevice));
          CK(cudaMemcpy(static_cast<uint8_t*>(cached.v) + size_t(cell) * row, vbytes.data() + size_t(src_p) * row, row,
                        cudaMemcpyHostToDevice));
          std::memcpy(static_cast<uint8_t*>(c.host_k) + size_t(dst_p) * size_t(c.host_k_row),
                      pk_k_orig.data() + size_t(src_p) * size_t(c.host_k_row), size_t(c.host_k_row));
          std::memcpy(static_cast<uint8_t*>(c.host_v) + size_t(dst_p) * size_t(c.host_v_row),
                      pk_v_orig.data() + size_t(src_p) * size_t(c.host_v_row), size_t(c.host_v_row));
          if (fp8) {
            CK(cudaMemcpy(cached.ks + size_t(cell) * nkv, kscale.data() + size_t(src_p) * nkv, nkv * 4,
                          cudaMemcpyHostToDevice));
            CK(cudaMemcpy(cached.vs + size_t(cell) * nkv, vscale.data() + size_t(src_p) * nkv, nkv * 4,
                          cudaMemcpyHostToDevice));
            std::memcpy(c.host_ks + size_t(dst_p) * nkv, kscale.data() + size_t(src_p) * nkv, nkv * 4);
            std::memcpy(c.host_vs + size_t(dst_p) * nkv, vscale.data() + size_t(src_p) * nkv, nkv * 4);
          }
        }
        qsa_init(c, groups + 1, 0);
        CK(cudaMemcpy(&c.ctl->host_hi, &q_pos, sizeof q_pos, cudaMemcpyHostToDevice));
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
        c.host_k_row = qsa_host_k_row(mode, nkv, hd, fp8);
        c.host_v_row = qsa_host_v_row(mode, nkv, hd, fp8);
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
          CK(cudaMemcpy(dec.ks, ks.data(), cells * 4, cudaMemcpyHostToDevice));
          CK(cudaMemcpy(dec.vs, vs.data(), cells * 4, cudaMemcpyHostToDevice));
        }
        if (native_k) CK(cudaMemcpy(dec.k, kv.k, kb.size(), cudaMemcpyDeviceToDevice));  // K DMA'd as it is
        qsa_stage_decode(c, dec, enc_k, enc_v, 0, N, native_k, 0);
        qsa_stage_round(c, rnd, kv, 0, N, true, 0);
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> got_k(native_k ? 0 : size_t(N) * c.host_k_row), got_v(size_t(N) * c.host_v_row);
        if (!native_k) CK(cudaMemcpy(got_k.data(), enc_k, got_k.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_v.data(), enc_v, got_v.size(), cudaMemcpyDeviceToHost));
        std::vector<uint8_t> dk(kb.size()), dv(vb.size()), rk(kb.size()), rv(vb.size());
        CK(cudaMemcpy(dk.data(), dec.k, dk.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(dv.data(), dec.v, dv.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rk.data(), rnd.k, rk.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rv.data(), rnd.v, rv.size(), cudaMemcpyDeviceToHost));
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

// The unstaged QSA fetch's probe (qsa_fetch_rate's measurement) reads what it is told: rows of mapped host memory in
// the order given, 2 bytes a lane (binary16) and 1 (FP8, packed), row lengths that are no multiple of 32 lanes.
void test_qsa_fetch_probe() {
  seed("qsa fetch probe");
  bool ok = true;
  for (const auto [row_bytes, lane_bytes] : {std::pair{512, 2}, std::pair{144, 1}, std::pair{258, 1}, std::pair{66, 2}}) {
    constexpr int cap = 300, n = 97;
    void* host = nullptr;
    CK(cudaHostAlloc(&host, size_t(cap) * row_bytes, cudaHostAllocMapped));
    for (size_t i = 0; i < size_t(cap) * row_bytes; ++i) static_cast<uint8_t*>(host)[i] = uint8_t(rng());
    void* mapped = nullptr;
    CK(cudaHostGetDevicePointer(&mapped, host, 0));
    std::vector<int> rows(n);
    for (int& r : rows) r = int(rng() % cap);
    const int* rows_dev = upload_values(rows.data(), rows.size());
    uint8_t* out = dev<uint8_t>(size_t(n) * row_bytes);
    qsa_fetch_probe(mapped, out, rows_dev, n, row_bytes, lane_bytes, 0);
    CK(cudaDeviceSynchronize());
    std::vector<uint8_t> got(size_t(n) * row_bytes);
    CK(cudaMemcpy(got.data(), out, got.size(), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i)
      ok = ok && std::memcmp(got.data() + size_t(i) * row_bytes,
                             static_cast<uint8_t*>(host) + size_t(rows[size_t(i)]) * row_bytes, row_bytes) == 0;
    CK(cudaFreeHost(host));
  }
  std::printf("  %-4s qsa fetch probe: the rows asked for, byte for byte\n", ok ? "ok" : "FAIL");
  g_fail += !ok;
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
  CK(cudaMemcpy(hits, keys, sizeof hits, cudaMemcpyDeviceToHost));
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
      CK(cudaMemcpy(r.q.data(), sc.q8, r.q.size(), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(r.d.data(), sc.q8_scale, r.d.size() * 4, cudaMemcpyDeviceToHost));
      if (rows <= 16) {
        r.sums.resize(size_t(rows) * K / 16);
        CK(cudaMemcpy(r.sums.data(), sc.q8_sums, r.sums.size() * 4, cudaMemcpyDeviceToHost));
      }
      return r;
    };
    auto same_f32_bits = [](const float* a, const float* b, size_t n) {
      CK(cudaDeviceSynchronize());
      std::vector<float> ha(n), hb(n);
      CK(cudaMemcpy(ha.data(), a, n * sizeof(float), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(hb.data(), b, n * sizeof(float), cudaMemcpyDeviceToHost));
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

    auto run_hc_shape = [&](int r_rows, int streams, int hidden, int rank, bool check_f64_up, const std::string& tag) {
      const int wide = streams * hidden;
      const size_t sc_bytes = scratch_bytes(16, wide, true);
      auto* sc_mem = dev<uint8_t>(sc_bytes);
      const Scratch sc = scratch_in(sc_mem, sc_bytes, 16, wide, true);
      const Launch L{0, &sc};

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
          Launch parts3 = L;  // the bf16 GEMMs of a pass that takes the BF16 inject: three bf16 parts
          parts3.parts3 = true;
          gemm(d_srms, wide, d_inj_bf16, streams, wide, d_inj_bf_u, streams, r_rows, false, parts3);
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
            CK(cudaMemcpy(h_pay.data(), d_di_pay, h_pay.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_sc.data(), d_di_sc, h_sc.size() * 2, cudaMemcpyDeviceToHost));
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
          CK(cudaMemcpy(ref_a.data(), msc.q8_a, ref_a.size(), cudaMemcpyDeviceToHost));
          CK(cudaMemcpy(ref_d.data(), msc.q8_d, ref_d.size() * 4, cudaMemcpyDeviceToHost));
          bool ok = got_a == ref_a && std::memcmp(got_d.data(), ref_d.data(), ref_d.size() * 4) == 0;
          if (!mins) {
            ok = ok && all_bytes(got_s_bytes, 0x5a);
          } else if (use_gpu_mins) {
            CK(cudaMemcpy(ref_s.data(), msc.q8_s, ref_s.size() * 4, cudaMemcpyDeviceToHost));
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
          CK(cudaMemcpy(got_ma.data(), msc.q8_a, got_ma.size(), cudaMemcpyDeviceToHost));
          CK(cudaMemcpy(got_md.data(), msc.q8_d, got_md.size() * 4, cudaMemcpyDeviceToHost));
          CK(cudaMemcpy(got_ms_bytes.data(), msc.q8_s, got_ms_bytes.size(), cudaMemcpyDeviceToHost));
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
            Launch parts3 = L;  // the bf16 GEMMs of a pass that takes hc_up_mix: three bf16 parts
            parts3.parts3 = true;
            gemm(d_sact, rank, d_upw, wide, rank, d_alpha_u, wide, r_rows, false, parts3);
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
          CK(cudaMemcpy(got_ma.data(), msc.q8_a, got_ma.size(), cudaMemcpyDeviceToHost));
          CK(cudaMemcpy(got_md.data(), msc.q8_d, got_md.size() * 4, cudaMemcpyDeviceToHost));
          CK(cudaMemcpy(got_ms_bytes.data(), msc.q8_s, got_ms_bytes.size(), cudaMemcpyDeviceToHost));
          if (!mins) {
            const Vec got_q8_out = down(d_mix_q8, size_t(r_rows) * hidden);
            if (check_f64_up) {
              std::vector<int8_t> h_pay(size_t(wide) * rank);
              std::vector<uint16_t> h_sc(size_t(wide) * (rank / 32));
              CK(cudaMemcpy(h_pay.data(), d_up_pay, h_pay.size(), cudaMemcpyDeviceToHost));
              CK(cudaMemcpy(h_sc.data(), d_up_sc, h_sc.size() * 2, cudaMemcpyDeviceToHost));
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
          hc_up_mix_q8(d_sact, up_q8, d_srms, d_mix_r1, 1, streams, hidden, rank, L, false, false, nullptr, false);
          check_flag(same_f32_bits(d_mix_r1, d_mix_q8, size_t(hidden)),
                     tag + " hc_up_mix_q8 Gate 4 R=1 == R=" + std::to_string(r_rows) + " bit-exact");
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

    // Tiny (H=32, C=4, rank=32, R=3) + multi-CTA-Y (R=5 & R=16, exercising blockIdx.y > 0) + real Flash-Next
    // (H=2560, C=4, rank=320, R=1 & R=4) + real qwen4exp (H=2048, C=4, rank=512, R=1 & R=4) + multi-pass streams
    // (C=8) + H > 5120 tail (H=5632).
    run_hc_shape(R, C, H, 32, true, "hc tiny(R=3,H=32)");
    run_hc_shape(5, 4, 256, 64, true, "hc multi-y(R=5,H=256)");
    run_hc_shape(16, 4, 256, 64, true, "hc multi-y(R=16,H=256)");
    run_hc_shape(1, 4, 2560, 320, true, "hc flash-next(R=1,H=2560)");
    run_hc_shape(4, 4, 2560, 320, true, "hc flash-next(R=4,H=2560)");
    run_hc_shape(1, 4, 2048, 512, true, "hc qwen4(R=1,H=2048)");
    run_hc_shape(4, 4, 2048, 512, true, "hc qwen4(R=4,H=2048)");
    run_hc_shape(2, 8, 64, 96, true, "hc streams8(R=2,C=8,H=64)");
    run_hc_shape(2, 2, 5632, 0, false, "hc wide(R=2,H=5632)");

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

      // R=16 (k_hc_rmsnorm_spread) vs R=17 (k_hc_scatter_rmsnorm) with x_scat == nullptr: bit-identical rows 0..15.
      hc_scatter_rmsnorm(nullptr, nullptr, d_win, nullptr, d_wrmsw, 1.f, 1e-6f, d_wnorm16, 16, ws, wh, WL, true, true);
      std::vector<float> sc16(size_t(16) * (wwide / 32));
      CK(cudaMemcpy(sc16.data(), wsc.q8_scale, sc16.size() * 4, cudaMemcpyDeviceToHost));
      hc_scatter_rmsnorm(nullptr, nullptr, d_win, nullptr, d_wrmsw, 1.f, 1e-6f, d_wnorm17, 17, ws, wh, WL, true, true);
      std::vector<float> sc17(size_t(16) * (wwide / 32));
      CK(cudaMemcpy(sc17.data(), wsc.q8_scale, sc17.size() * 4, cudaMemcpyDeviceToHost));
      check_flag(same_f32_bits(d_wnorm16, d_wnorm17, size_t(16) * wwide) &&
                     std::memcmp(sc16.data(), sc17.data(), sc16.size() * 4) == 0,
                 "hc_scatter_rmsnorm R=16 spread == R=17 non-spread bit-exact");

      CK(cudaFree(d_wrmsw));
      CK(cudaFree(d_win));
      CK(cudaFree(d_wnorm16));
      CK(cudaFree(d_wnorm17));
      CK(cudaFree(wsc_mem));
    }

    // Non-multiple-of-32 hidden (H=48) without Q8 staging: ensures warp shuffles never diverge on tail lanes.
    {
      const int th = 48, tc = 4, trk = 64, tr = 2, tw = tc * th;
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
      hc_up_mix_q8(d_ta, t_up_q8, d_tn, d_tout, tr, tc, th, trk, TL, false, false, nullptr, false);
      std::vector<int8_t> h_pay(size_t(tw) * trk);
      std::vector<uint16_t> h_sc(size_t(tw) * (trk / 32));
      CK(cudaMemcpy(h_pay.data(), d_tpay, h_pay.size(), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(h_sc.data(), d_tsc, h_sc.size() * 2, cudaMemcpyDeviceToHost));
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
      expect("hc_up_mix_q8 tail(H=48) vs float64", down(d_tout, ref_tail.size()), ref_tail, 1e-5);
      CK(cudaFree(d_ta));
      CK(cudaFree(d_tn));
      CK(cudaFree(d_tu));
      CK(cudaFree(d_tpay));
      CK(cudaFree(d_tsc));
      CK(cudaFree(d_tout));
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
  }
}

// gdn_round_seqs: several sequences' rounds of one layer in one launch against gdn_round launched for each, byte for
// byte: every output row (float32 rows; within 16 rows the split in bf16 rows and in 8 bits; past 16, a round's, the
// bf16 rows a wide batch's GEMM reads, Launch::round_rows) and each sequence's windows, states and replay buffers in
// every slot.  The output rows are poisoned before each of the two (NaN; in 8 bits integers of -128, which no rounding
// gives, and NaN scales and sums), every float32 row is written, and the split holds each sequence's rows where the
// float32 rows of the same launches have them: rows_to_bf16's of those, in 8 bits blocks_stage's.  The sequences take
// 1 to 8 rows (the 4-row and the 8-row kernel's rows in one launch), their own slots; one decodes plainly (its next
// window and state written), one has stopped (no buffer written); and more sequences than a launch takes.
void test_gdn_seqs(const GdnDims d) {
  std::printf("gated delta net, several sequences in one launch (dk %d, dv %d)\n", d.dk, d.dv);
  seed("gated delta net seqs", d.nk, d.nv, d.dk, d.dv);
  const int C = d.C(), vd = d.nv * d.dv, ld = C + vd + 2 * d.nv;
  const size_t s_stride = size_t(d.nv) * d.dv * d.dk, w_stride = size_t(d.ck - 1) * C;
  const GdnBufs bf = GdnBufs::round(16, d);
  const size_t s_floats = FLYX_ROUND_SLOTS * s_stride, w_floats = FLYX_ROUND_SLOTS * w_stride;
  const size_t b_floats = kGdnReplaySlots * bf.slot_stride;
  Vec gw = randv(d.dv, 0.3);
  for (auto& g : gw) g += 1.0;
  float *dcw = up(randv(size_t(C) * d.ck, 0.5)), *dal = up(randv(d.nv, 0.5)), *ddt = up(randv(d.nv, 0.5));
  float* dgw = up(gw);
  struct Seq {
    int rows, round, next;
    bool stopped;
  };
  struct Bufs {
    float *S, *W, *B;
    DevParams* P;
  };
  // mode 0: float32 rows; 1: the split (bf16 rows); 2: the split in 8 bits; 3: a round's split past 16 rows (bf16 rows
  // in abuf, a scratch of its own that holds them)
  auto run = [&](const std::vector<Seq>& specs, int mode, const std::string& what) {
    if (mode == 2 && d.dv % 32 != 0) return;
    const int n = int(specs.size());
    std::vector<int> first(specs.size());
    int R = 0;
    for (int i = 0; i < n; ++i) first[size_t(i)] = R, R += specs[size_t(i)].rows;
    float* dproj = up(randv(size_t(R) * ld));
    // one: a launch a sequence; all: gdn_round_seqs; f32: a launch a sequence into float32 rows (the split's modes)
    std::vector<Bufs> one(specs.size()), all(specs.size()), f32(specs.size());
    std::vector<GdnSeq> seqs;
    for (int i = 0; i < n; ++i) {
      const Seq& q = specs[size_t(i)];
      const Vec S = randv(s_floats, 0.2), W = randv(w_floats), B = randv(b_floats);
      DevParams p{};
      p.round = q.round;
      p.stopped = q.stopped;
      for (Bufs* x : {&one[size_t(i)], &all[size_t(i)], &f32[size_t(i)]}) {
        x->S = up(S);
        x->W = up(W);
        x->B = up(B);
        x->P = dev<DevParams>(1);
        CK(cudaMemcpy(x->P, &p, sizeof p, cudaMemcpyHostToDevice));
      }
      const Bufs& x = all[size_t(i)];
      seqs.push_back({x.W, x.S, x.B, x.P, first[size_t(i)], q.rows, q.next});
    }
    const bool q8 = mode == 2;
    float *y1 = dev<float>(size_t(R) * vd), *y2 = dev<float>(size_t(R) * vd);
    CK(cudaMemset(y1, 0xff, size_t(R) * vd * 4));  // NaN until a launch writes the row
    CK(cudaMemset(y2, 0xff, size_t(R) * vd * 4));
    Launch L = TL;
    Scratch wide{};
    void* wide_mem = nullptr;
    if (mode == 3) {
      const size_t bytes = scratch_bytes(R, vd);
      wide_mem = dev<unsigned char>(bytes);
      wide = scratch_in(wide_mem, bytes, R, vd);
      L.scratch = &wide;
      L.round_rows = true;
    }
    // the split as the launches each left it, then as the one launch leaves it, poisoned before each
    const Scratch& sc = *L.scratch;
    bf16* const split = mode == 3 ? sc.abuf : mode == 1 ? sc.plane(0, R, vd, "the test") : nullptr;
    auto poison = [&] {
      if (mode == 1 || mode == 3) CK(cudaMemset(split, 0xff, size_t(R) * vd * sizeof(bf16)));
      if (mode == 2) {
        CK(cudaMemset(sc.q8, 0x80, size_t(R) * vd));
        CK(cudaMemset(sc.q8_scale, 0xff, size_t(R) * vd / 32 * sizeof(float)));
        CK(cudaMemset(sc.q8_sums, 0xff, size_t(R) * vd / 16 * sizeof(float)));
      }
    };
    std::vector<bf16> split1(size_t(R) * vd);
    Q8Rows rows1;
    // Sequence i's own launch on buffers x: into float32 rows (y1) or into the split.  Mode 0 the first on `one`;
    // the split's modes the second on `one` and the first on `f32`, copies of the same buffers: the rows the split's
    // are of.
    auto launch = [&](int i, const Bufs& x, bool into_f32) {
      const Seq& q = specs[size_t(i)];
      GdnBufs b = bf;
      b.base = x.B;
      const float* proj = dproj + size_t(first[size_t(i)]) * ld;
      return into_f32 ? gdn_round(proj, ld, dcw, x.W, w_stride, x.S, s_stride, q.next, dal, ddt, dgw, 1e-6f, b, x.P,
                                  q.rows, y1 + size_t(first[size_t(i)]) * vd, TL)
                      : gdn_round(proj, ld, dcw, x.W, w_stride, x.S, s_stride, q.next, dal, ddt, dgw, 1e-6f, b, x.P,
                                  q.rows, nullptr, L, q8, R, first[size_t(i)]);
    };
    poison();
    for (int i = 0; i < n; ++i)
      if (!launch(i, one[size_t(i)], mode == 0) || (mode != 0 && !launch(i, f32[size_t(i)], true))) {
        std::printf("  (gdn_round: not for these shapes)\n");
        return;
      }
    const Vec rows_f32 = down(y1, size_t(R) * vd);
    expect_same(what + ": every float32 row written",
                std::none_of(rows_f32.begin(), rows_f32.end(), [](double v) { return std::isnan(v); }));
    if (mode == 1 || mode == 3) CK(cudaMemcpy(split1.data(), split, size_t(R) * vd * 2, cudaMemcpyDeviceToHost));
    if (mode == 2) rows1 = q8_rows(R, vd);
    poison();
    const bool ran = gdn_round_seqs(seqs.data(), n, dproj, ld, dcw, w_stride, s_stride, dal, ddt, dgw, 1e-6f, bf,
                                    mode == 0 ? y2 : nullptr, L, q8, R);
    expect_same(what + ": launched", ran);
    if (!ran) return;
    bool same = true;
    if (mode == 0) {
      same = same_bytes(y1, y2, size_t(R) * vd * 4);
    } else if (mode == 1 || mode == 3) {
      std::vector<bf16> split2(split1.size());
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(split2.data(), split, size_t(R) * vd * 2, cudaMemcpyDeviceToHost));
      same = std::memcmp(split1.data(), split2.data(), split1.size() * 2) == 0;
      expect_same(what + ": the split's rows rows_to_bf16's of the float32 rows", bf16_rows_of(split, y1, vd, R, vd));
    } else {
      const Q8Rows rows2 = q8_rows(R, vd);
      same = rows2 == rows1;
      blocks_stage(y1, vd, vd, R, TL, true);
      expect_same(what + ": the split's rows blocks_stage's of the float32 rows", q8_rows(R, vd) == rows2);
    }
    expect_same(what + ": output rows", same);
    bool state = true, window = true, replay = true;
    for (int i = 0; i < n; ++i) {
      state = same_bytes(one[size_t(i)].S, all[size_t(i)].S, s_floats * 4) && state;
      window = same_bytes(one[size_t(i)].W, all[size_t(i)].W, w_floats * 4) && window;
      replay = same_bytes(one[size_t(i)].B, all[size_t(i)].B, b_floats * 4) && replay;
    }
    expect_same(what + ": every state slot", state);
    expect_same(what + ": every window slot", window);
    expect_same(what + ": every replay slot", replay);
    for (std::vector<Bufs>* v : {&one, &all, &f32})
      for (const Bufs& x : *v) {
        cudaFree(x.S);
        cudaFree(x.W);
        cudaFree(x.B);
        cudaFree(x.P);
      }
    cudaFree(dproj);
    cudaFree(y1);
    cudaFree(y2);
    if (wide_mem) cudaFree(wide_mem);
  };
  // 1 to 8 rows at their own slots; plain decoding (one row, the next slot); a stopped sequence
  const std::vector<Seq> mixed = {{3, 1, -1, false}, {1, 2, kSlotNext, false}, {8, 0, -1, false}, {5, 4, -1, false},
                                  {2, 1, -1, true},  {4, 3, -1, false},        {7, 5, -1, false}, {1, 0, -1, false}};
  run(mixed, 0, "1 to 8 rows, float32 rows");
  run(mixed, 3, "1 to 8 rows, 31 in all: a round's split past 16 rows");
  const std::vector<Seq> few = {{3, 1, -1, false}, {1, 2, kSlotNext, false}, {4, 0, -1, false}, {2, 1, -1, true},
                                {4, 5, -1, false}};
  run(few, 0, "1 to 4 rows (the 4-row kernel)");
  const std::vector<Seq> split = {{3, 1, -1, false}, {1, 2, kSlotNext, false}, {6, 0, -1, false}, {2, 1, -1, true},
                                  {4, 3, -1, false}};
  run(split, 1, "16 rows, into the split");
  run(split, 2, "16 rows, into the split in 8 bits");
  std::vector<Seq> many;
  for (int i = 0; i < kGdnSeqs + 3; ++i) many.push_back({1 + i % 2, i % 5, i % 7 == 3 ? kSlotNext : -1, i % 6 == 5});
  for (Seq& q : many)
    if (q.next >= 0) q.rows = 1;
  run(many, 0, std::to_string(many.size()) + " sequences (more than a launch takes)");
}

// The last round's pending fold (P->fold) folded first by the kernels of the round after it (kSlotFolded: gdn_round,
// gdn_round_seqs, the four kernels, a tree's, the generic recurrence), against the commit's fold done apart (gdn_recur
// and gdn_conv_fold under kSkipUnlessFold; gdn_fold_layers, where the lanes kernels take the shapes, the same bytes)
// and then the same kernels with no fold pending, byte for byte: the outputs, every state, window and replay slot.
// The last round's accepted rows 1 to 16 (last_n 0 to 15), and a wide round's 40 and 64 (replay slots of 64 rows),
// read from its own slots (this round r + 1 after round r: its state from slot r % 3, its rows from replay slot
// r % 2); this round's 1 (plain decoding: its next window and state), 3 and 8 rows on the one kernel, sequences with a
// fold pending, without and stopped in one gdn_round_seqs launch, 1, 5, 16 and 40 rows on the four kernels, trees of
// 5 and 16 rows; a no-op round (P->stopped) folds and writes nothing else.  With none pending (P->fold 0): kSlotFolded
// reads kSlotCur's bytes, and the folds under kSkipUnlessFold leave every buffer as it was.
void test_gdn_fold_first(const GdnDims d) {
  std::printf("gated delta net, the last round's fold first (dk %d, dv %d, ck %d%s)\n", d.dk, d.dv, d.ck,
              d.sigmoid_output ? ", sigmoid output" : "");
  seed("gated delta net fold first", d.nk, d.nv, d.dk, d.dv, d.ck, d.sigmoid_output);
  const int C = d.C(), vd = d.nv * d.dv, ld = C + vd + 2 * d.nv, cap = 64;
  const size_t s_stride = size_t(d.nv) * d.dv * d.dk, w_stride = size_t(d.ck - 1) * C;
  GdnBufs bf = GdnBufs::round(cap, d);
  bf.qn = dev<float>(size_t(cap) * d.nk * d.dk);  // a round's normalised q, apart from its replay slots (alloc_state)
  const size_t s_floats = FLYX_ROUND_SLOTS * s_stride, w_floats = FLYX_ROUND_SLOTS * w_stride;
  const size_t b_floats = kGdnReplaySlots * bf.slot_stride;
  Vec gw = randv(d.dv, 0.3);
  for (auto& g : gw) g += 1.0;
  float *dcw = up(randv(size_t(C) * d.ck, 0.5)), *dal = up(randv(d.nv, 0.5)), *ddt = up(randv(d.nv, 0.5));
  float* dgw = up(gw);
  // A sequence's buffers (every state, window and replay slot) and what they start from; its parameters with the
  // last round's fold pending (Pf) and without (P0).
  struct Start {
    std::vector<float> S, W, B;
  };
  struct Seq {
    float *S, *W, *B;
    DevParams *Pf, *P0;
  };
  auto start = [&] {
    return Start{as_f32(randv(s_floats, 0.2)), as_f32(randv(w_floats)), as_f32(randv(b_floats, 0.3))};
  };
  auto make = [&](const Start& from, int round, int last_n, bool stopped) {
    Seq x{dev<float>(s_floats), dev<float>(w_floats), dev<float>(b_floats), dev<DevParams>(1), dev<DevParams>(1)};
    CK(cudaMemcpy(x.S, from.S.data(), s_floats * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x.W, from.W.data(), w_floats * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x.B, from.B.data(), b_floats * 4, cudaMemcpyHostToDevice));
    DevParams p{};
    p.round = round + 1;  // after round `round`, whose fold is pending
    p.last_round = round;
    p.last_slot = round % FLYX_ROUND_SLOTS;
    p.last_n = last_n;
    p.stopped = stopped;
    p.fold = 1;
    CK(cudaMemcpy(x.Pf, &p, sizeof p, cudaMemcpyHostToDevice));
    p.fold = 0;
    CK(cudaMemcpy(x.P0, &p, sizeof p, cudaMemcpyHostToDevice));
    return x;
  };
  auto release = [](Seq& x) {
    for (void* q : {static_cast<void*>(x.S), static_cast<void*>(x.W), static_cast<void*>(x.B),
                    static_cast<void*>(x.Pf), static_cast<void*>(x.P0)})
      cudaFree(q);
  };
  auto bufs = [&](const Seq& x) {
    GdnBufs b = bf;
    b.base = x.B;
    return b;
  };
  auto same = [&](const Seq& a, const Seq& b) {
    return same_bytes(a.S, b.S, s_floats * 4) && same_bytes(a.W, b.W, w_floats * 4) &&
           same_bytes(a.B, b.B, b_floats * 4);
  };
  auto holds = [](const float* p, const std::vector<float>& v) {  // the device's bytes are v's
    std::vector<float> got(v.size());
    CK(cudaMemcpy(got.data(), p, v.size() * 4, cudaMemcpyDeviceToHost));
    return std::memcmp(got.data(), v.data(), v.size() * 4) == 0;
  };
  // The commit's fold of the last round apart, under kSkipUnlessFold: the per-layer kernels, or gdn_fold_layers;
  // finished before what follows (gdn_round, a dependent launch, reads the window before its wait).
  auto fold_apart = [&](const Seq& x, const DevParams* P, bool layers) {
    if (!layers) {
      gdn_recur(x.S, s_stride, kSlotLast, kSlotAfterLast, bufs(x), kSlotLast, P, nullptr, 0, &P->last_n,
                kSkipUnlessFold, 0);
      gdn_conv_fold(x.W, w_stride, kSlotLast, kSlotAfterLast, bufs(x), kSlotLast, P, 0, &P->last_n, kSkipUnlessFold,
                    0);
      CK(cudaDeviceSynchronize());
      return;
    }
    const GdnLayer one{x.S, x.W, x.B};
    GdnLayer* table = dev<GdnLayer>(1);
    CK(cudaMemcpy(table, &one, sizeof one, cudaMemcpyHostToDevice));
    if (!gdn_fold_layers(table, 1, s_stride, w_stride, bufs(x), kSlotLast, kSlotAfterLast, kSlotLast, P, &P->last_n,
                         kSkipUnlessFold, 0))
      ++g_fail;
    CK(cudaDeviceSynchronize());
    cudaFree(table);
  };
  float *y1 = dev<float>(size_t(cap) * vd), *y2 = dev<float>(size_t(cap) * vd), *o = dev<float>(size_t(cap) * vd);
  float* dproj = up(randv(size_t(cap) * ld));
  // The layer's round on x's buffers, the window and state of `sel`: the one kernel, the four kernels or a tree's.
  enum Path { kOne, kFour, kTree };
  TreeRows* dtree = dev<TreeRows>(1);
  auto round = [&](Path path, const Seq& x, const DevParams* P, int sel, int rows, int next, float* y) {
    CK(cudaMemset(y, 0xff, size_t(cap) * vd * 4));  // NaN where nothing is written
    if (path == kOne)
      return gdn_round(dproj, ld, dcw, x.W, w_stride, x.S, s_stride, next, dal, ddt, dgw, 1e-6f, bufs(x), P, rows, y,
                       TL);
    const bool tree = path == kTree;
    gdn_conv(dproj, ld, dcw, x.W, w_stride, sel, next, kSkipIfStopped, bufs(x), kSlotCur, P, rows, 0, -1, -1,
             tree ? dtree : nullptr);
    gdn_prep(bufs(x), kSlotCur, dproj + C + vd, dproj + C + vd + d.nv, ld, dal, ddt, P, rows, 0);
    if (!tree)
      gdn_recur(x.S, s_stride, sel, next, bufs(x), kSlotCur, P, o, rows, nullptr,
                next >= 0 ? kSkipIfStopped : kSkipNever, 0);
    else if (!gdn_recur_tree(x.S, s_stride, sel, bufs(x), kSlotCur, P, o, rows, dtree, 0))
      return false;
    gdn_gated_norm(o, dproj + C, ld, dgw, 1e-6f, y, rows, d, 0);
    return true;
  };
  const bool lanes = (d.dk == 16 || d.dk == 32 || d.dk == 64 || d.dk == 128) && s_stride % 4 == 0;
  bool all = true, layers = true, untouched = true, cur = true;
  int runs = 0;
  // rows: this round's; folds: the last round's accepted rows; next: plain decoding's next slot
  auto check_path = [&](Path path, int rows, int next, const std::vector<int>& folds) {
    const Start from = start();
    for (const int F : folds)
      for (const bool stopped : {false, true}) {
        Seq a = make(from, F % 5, F - 1, stopped), b = make(from, F % 5, F - 1, stopped);
        if (round(path, a, a.Pf, kSlotFolded, rows, next, y1)) {
          ++runs;
          fold_apart(b, b.Pf, false);
          round(path, b, b.P0, kSlotFolded, rows, next, y2);
          all = all && same(a, b) && same_bytes(y1, y2, size_t(rows) * vd * 4);
          if (lanes) {  // gdn_fold_layers: the per-layer kernels' bytes
            Seq c = make(from, F % 5, F - 1, stopped), e = make(from, F % 5, F - 1, stopped);
            fold_apart(c, c.Pf, true);
            fold_apart(e, e.Pf, false);
            layers = layers && same(c, e);
            release(c), release(e);
          }
          // None pending: the folds under kSkipUnlessFold touch nothing, kSlotFolded reads kSlotCur's bytes
          Seq c = make(from, F % 5, F - 1, stopped), e = make(from, F % 5, F - 1, stopped);
          fold_apart(c, c.P0, false);
          if (lanes) fold_apart(c, c.P0, true);
          untouched = untouched && holds(c.S, from.S) && holds(c.W, from.W) && holds(c.B, from.B);
          round(path, c, c.P0, kSlotFolded, rows, next, y1);
          round(path, e, e.P0, kSlotCur, rows, next, y2);
          cur = cur && same(c, e) && same_bytes(y1, y2, size_t(rows) * vd * 4);
          release(c), release(e);
        }
        release(a), release(b);
      }
  };
  std::vector<int> fold_rows;
  for (int f = 1; f <= 16; ++f) fold_rows.push_back(f);
  for (const int rows : {1, 3, 8})
    if (gdn_round_fits(d, rows, nullptr, s_stride, TL)) check_path(kOne, rows, rows == 1 ? kSlotNext : -1, fold_rows);
  for (const int rows : {1, 5, 16, 40}) check_path(kFour, rows, rows == 1 ? kSlotNext : -1, {1, 7, 16, 40, 64});
  uint32_t lcg = 2463534242u;
  for (const int rows : {5, 16}) {  // a tree: each row's parent one of the rows before it
    TreeRows t{};
    t.n = rows;
    for (int r = 1; r < rows; ++r) {
      lcg = lcg * 1664525u + 1013904223u;
      const int parent = int((lcg >> 8) % uint32_t(r));
      t.depth[r] = t.depth[parent] + 1;
      for (int e = 0; e < t.depth[parent] + 1; ++e) t.path[r][e] = t.path[parent][e];
      t.path[r][t.depth[r]] = static_cast<unsigned char>(r);
    }
    CK(cudaMemcpy(dtree, &t, sizeof t, cudaMemcpyHostToDevice));
    if (lanes) check_path(kTree, rows, -1, {1, 6, 16, 40});
  }
  expect_same("the fold first: the commit's fold apart then the round's bytes (" + std::to_string(runs) +
                  " rounds: outputs, every state, window and replay slot)", all);
  if (lanes) expect_same("gdn_fold_layers' fold: the per-layer kernels' bytes", layers);
  expect_same("none pending: the folds under kSkipUnlessFold leave every buffer as it was", untouched);
  expect_same("none pending: kSlotFolded reads kSlotCur's bytes", cur);
  // Several sequences in one launch (gdn_round_seqs): a fold pending or not, stopped or not, plain decoding, a wide
  // round's rows; each sequence's bytes those of its fold apart then its own gdn_round with none pending.
  if (gdn_round_fits(d, 8, nullptr, s_stride, TL)) {
    struct Spec {
      int rows, folds;  // folds 0: none pending
      bool stopped;
    };
    const std::vector<Spec> specs = {{3, 2, false}, {1, 5, false}, {8, 16, false}, {5, 0, false},
                                     {2, 1, true},  {4, 9, false}, {7, 3, false},  {6, 0, true},
                                     {1, 0, false}, {8, 40, false}, {4, 64, true}};
    std::vector<Seq> fused, apart;
    std::vector<GdnSeq> seqs;
    std::vector<int> first;
    int R = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
      const Spec& q = specs[i];
      const Start from = start();
      fused.push_back(make(from, int(i), std::max(q.folds, 1) - 1, q.stopped));
      apart.push_back(make(from, int(i), std::max(q.folds, 1) - 1, q.stopped));
      const Seq& x = fused.back();
      seqs.push_back({x.W, x.S, x.B, q.folds ? x.Pf : x.P0, R, q.rows, q.rows == 1 ? kSlotNext : -1});
      first.push_back(R);
      R += q.rows;
    }
    float *z1 = dev<float>(size_t(R) * vd), *z2 = dev<float>(size_t(R) * vd), *projR = up(randv(size_t(R) * ld));
    CK(cudaMemset(z1, 0xff, size_t(R) * vd * 4));
    CK(cudaMemset(z2, 0xff, size_t(R) * vd * 4));
    bool seqs_same = gdn_round_seqs(seqs.data(), int(seqs.size()), projR, ld, dcw, w_stride, s_stride, dal, ddt, dgw,
                                    1e-6f, bf, z1, TL);
    for (size_t i = 0; i < specs.size(); ++i) {
      const Seq& x = apart[i];
      if (specs[i].folds) fold_apart(x, x.Pf, false);
      gdn_round(projR + size_t(first[i]) * ld, ld, dcw, x.W, w_stride, x.S, s_stride,
                specs[i].rows == 1 ? kSlotNext : -1, dal, ddt, dgw, 1e-6f, bufs(x), x.P0, specs[i].rows,
                z2 + size_t(first[i]) * vd, TL);
    }
    for (size_t i = 0; i < specs.size(); ++i) seqs_same = seqs_same && same(fused[i], apart[i]);
    seqs_same = seqs_same && same_bytes(z1, z2, size_t(R) * vd * 4);
    expect_same("gdn_round_seqs, " + std::to_string(specs.size()) + " sequences, folds pending or not, stopped or "
                "not: each one's fold apart then its own gdn_round's bytes", seqs_same);
    for (Seq& x : fused) release(x);
    for (Seq& x : apart) release(x);
    for (float* q : {z1, z2, projR}) cudaFree(q);
  }
  for (float* q : {y1, y2, o, dproj, dcw, dal, ddt, dgw}) cudaFree(q);
  cudaFree(dtree);
}

void test_gdn(const GdnDims d, const int rows, const double tol) {
  std::printf("gated delta net (dk %d, dv %d, %d rows)\n", d.dk, d.dv, rows);
  seed("gated delta net", d.nk, d.nv, d.dk, d.dv, rows);
  const int C = d.C(), vd = d.nv * d.dv, ld = C + vd + 2 * d.nv;
  // proj rows: [mixed (C) | z (vd) | b (nv) | a (nv)]
  Vec proj = randv(size_t(rows) * ld), convw = randv(size_t(C) * d.ck, 0.5), alog = randv(d.nv, 0.5),
      dtb = randv(d.nv, 0.5), gw = randv(d.dv, 0.3), S0 = randv(size_t(d.nv) * d.dv * d.dk, 0.2),
      W0 = randv(size_t(d.ck - 1) * C);
  for (auto& g : gw) g += 1.0;
  // reference: rows in order from (S0, W0)
  Vec S = S0, win = W0, y(size_t(rows) * vd);
  const int kd = d.nk * d.dk, rep = d.nv / d.nk;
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
    CK(cudaMemset(bf.base + bf.slot_stride, 0, bf.floats() * 4));
    if (gdn_round(dproj, ld, dcw, dW, w_stride, dS, s_stride, -1, dal, ddt, dgw, 1e-6f, bf, P, rows, dy1, TL)) {
      expect("one kernel: same output bits", down(dy1, y.size()), y4, 0);
      expect("one kernel: same replay buffer bits", down(bf.base + bf.slot_stride, bf.floats()), bufs4, 0);
      expect("one kernel: state alone", down(dS, 4 * s_stride), S4dev, 0);
      if (d.dv % 32 == 0) {  // its output in 8 bits (block weights that take them): the rows blocks_stage leaves
        blocks_stage(dy1, vd, vd, rows, TL, true);
        const Q8Rows staged = q8_rows(rows, vd);
        gdn_round(dproj, ld, dcw, dW, w_stride, dS, s_stride, -1, dal, ddt, dgw, 1e-6f, bf, P, rows, nullptr, TL, true);
        const bool same8 = q8_rows(rows, vd) == staged;
        std::printf("  %-4s %-48s\n", same8 ? "ok" : "FAIL", "one kernel in 8 bits: blocks_stage's rows");
        g_fail += !same8;
      }
      // Into the split (y null), `also` takes the output in float32 beside it, the rows a GDN block's out adapter
      // reads: the bits of y, whether the split holds bf16 rows or 8 bits; for a batch's slice (row_offset) at the
      // slice's rows, those before it untouched.
      const int off = 3, total = rows + off;
      float* dalso = dev<float>(size_t(total) * vd);
      for (const bool q8 : {false, true}) {
        if (q8 && d.dv % 32 != 0) continue;
        for (const int at : {0, off}) {
          CK(cudaMemset(dalso, 0xff, size_t(total) * vd * 4));  // NaN: what is not written stays so
          gdn_round(dproj, ld, dcw, dW, w_stride, dS, s_stride, -1, dal, ddt, dgw, 1e-6f, bf, P, rows, nullptr, TL, q8,
                    rows + at, at, dalso + size_t(at) * vd);
          const std::string how = std::string(q8 ? "8 bits" : "bf16 rows") + (at ? ", a slice" : "");
          expect("one kernel, also beside the split (" + how + "): the output's bits",
                 down(dalso + size_t(at) * vd, y.size()), y4, 0);
          const Vec before = down(dalso, size_t(at) * vd);
          const bool untouched = std::all_of(before.begin(), before.end(), [](double v) { return std::isnan(v); });
          std::printf("  %-4s %-48s\n", untouched ? "ok" : "FAIL", ("also (" + how + "): no row outside it").c_str());
          g_fail += !untouched;
        }
      }
      float *dSa = up(S4), *dWa = up(W4), *dSb = up(S4), *dWb = up(W4);
      float *dya = dev<float>(vd), *dyb = dev<float>(vd);
      gdn_round(dproj, ld, dcw, dWa, w_stride, dSa, s_stride, kSlotNext, dal, ddt, dgw, 1e-6f, bf, P, 1, dya, TL);
      gdn_conv(dproj, ld, dcw, dWb, w_stride, kSlotCur, kSlotNext, kSkipIfStopped, bf, kSlotCur, P, 1, 0);
      gdn_prep(bf, kSlotCur, dproj + C + vd, dproj + C + vd + d.nv, ld, dal, ddt, P, 1, 0);
      gdn_recur(dSb, s_stride, kSlotCur, kSlotNext, bf, kSlotCur, P, dout, 1, nullptr, kSkipIfStopped, 0);
      gdn_gated_norm(dout, dproj + C, ld, dgw, 1e-6f, dyb, 1, d, 0);
      expect("one kernel, plain decoding: same output bits", down(dya, vd), down(dyb, vd), 0);
      expect("one kernel, plain decoding: same next state bits", down(dSa, 4 * s_stride), down(dSb, 4 * s_stride), 0);
      expect("one kernel, plain decoding: same next window bits", down(dWa, 4 * w_stride), down(dWb, 4 * w_stride), 0);
    } else {
      std::printf("  (one-kernel round path: not for these shapes)\n");
      const std::vector<float> f(bufs4.begin(), bufs4.end());
      CK(cudaMemcpy(bf.base + bf.slot_stride, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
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
  auto pass = [&](int r0, int r1, float* dS) {
    const int n = r1 - r0;
    GdnBufs bf = GdnBufs::prefill(std::max(n, gdn_chunk_rows()), d);  // a prefill set is never smaller
    std::vector<float> host(bf.floats(), 0.f);
    for (int r = 0; r < n; ++r) {
      for (int i = 0; i < kd; ++i) {
        host[bf.o_qn() + size_t(r) * kd + i] = float(q[size_t(r0 + r) * kd + i]);
        host[bf.o_kn() + size_t(r) * kd + i] = float(k[size_t(r0 + r) * kd + i]);
      }
      for (int i = 0; i < vd; ++i) host[bf.o_v() + size_t(r) * vd + i] = float(v[size_t(r0 + r) * vd + i]);
      for (int h = 0; h < d.nv; ++h) {
        host[bf.o_beta() + size_t(r) * d.nv + h] = float(beta[size_t(r0 + r) * d.nv + h]);
        host[bf.o_g() + size_t(r) * d.nv + h] = float(g[size_t(r0 + r) * d.nv + h]);
      }
    }
    bf.base = dev<float>(host.size());
    CK(cudaMemcpy(bf.base, host.data(), host.size() * 4, cudaMemcpyHostToDevice));
    float* dout = dev<float>(size_t(n) * vd);
    if (!gdn_chunk(dS, s_stride, kSlotCur, bf, params(pos0 + r0, 1), pos0 + r0, dout, n, 0)) {
      std::printf("  FAIL gdn_chunk does not take these shapes\n");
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
}

}  // namespace flyx::optest
