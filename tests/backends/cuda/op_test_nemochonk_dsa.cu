// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NemoChonk's attention (a DSA indexer, one K/V head of 256) against ops/qsa/ref.h and ops/attention: the dense
// MQA at head dim 256, the DSA key write and scores, the token selection, the selected attention, and an MTP layer's
// context keys.
#include "tests/backends/cuda/op_test.cuh"
#include "ops/attention/ref.h"
#include "ops/qsa/ref.h"

namespace flyx::optest {

template <class T>
static T* dsa_upload(const std::vector<T>& values) {
  T* d = dev<T>(values.size());
  CK(cuda_copy(d, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}

// `bytes` of device memory as the host sees them.
static std::vector<uint8_t> dsa_bytes(const void* p, size_t bytes) {
  CK(cudaDeviceSynchronize());
  std::vector<uint8_t> b(bytes);
  CK(cuda_copy(b.data(), p, bytes, cudaMemcpyDeviceToHost));
  return b;
}

static float dsa_float_at(const std::vector<uint8_t>& bytes, size_t i) {
  float f;
  std::memcpy(&f, &bytes[i * 4], 4);
  return f;
}

static bool dsa_same_float(float a, float b) { return std::memcmp(&a, &b, 4) == 0; }

static void dsa_sentinel(float* p, size_t n) {
  const std::vector<uint32_t> nan(n, 0x7fc0abcdu);  // a NaN no score is: a cell no row scores stays it
  CK(cuda_copy(p, nan.data(), n * sizeof(float), cudaMemcpyHostToDevice));
}

static bool dsa_is_sentinel(const std::vector<uint8_t>& bytes, size_t i) {
  uint32_t u;
  std::memcpy(&u, &bytes[i * 4], 4);
  return u == 0x7fc0abcdu;
}

static void dsa_check(bool ok, const std::string& what) {
  std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}

static Launch dsa_pdl_launch(KernelOptions* ko) {
  *ko = opts(TL);
  ko->pdl = true;
  Launch l = TL;
  l.opt = ko;
  return l;
}

// A DSA index of `heads` x `dim` (kw, kb: the key LayerNorm's weight and bias on the device), keeping `keep`.
static SparseIndex dsa_index(int dim, int heads, int keep, const float* kw, const float* kb, int key_bits) {
  SparseIndex ix{};
  ix.dim = dim;
  ix.heads = heads;
  ix.group = 1;
  ix.keep = keep;
  ix.kn = kw;
  ix.mode = FLYX_INDEX_DSA;
  ix.kb = kb;
  ix.k_eps = 1e-5f;
  ix.key_bits = key_bits;
  ix.w_scale = float(1.0 / std::sqrt(double(dim) * heads));
  return ix;
}

static IndexCache dsa_cache(int positions, int raw_ring, int dim, int prec) {
  IndexCache c{};
  c.max_groups = positions;
  c.raw_ring = raw_ring;
  c.prec = prec;
  const size_t n = size_t(positions) * dim;
  if (prec == kIndexFp32) c.groups = dev<float>(n);
  else c.groups = dev<uint16_t>(n);
  c.raw = dev<float>(size_t(raw_ring) * (dim + 3));
  return c;
}

static size_t dsa_key_bytes(int prec) { return prec == kIndexFp32 ? 4 : 2; }

static void dsa_free(IndexCache& c) {
  CK(cudaFree(c.groups));
  CK(cudaFree(c.raw));
}

// Key value d of position s in a cache's bytes (binary16 or float32, as the cache's precision holds it).
static double dsa_cached(const std::vector<uint8_t>& groups, int prec, int dim, int s, int d) {
  const size_t at = size_t(s) * dim + d;
  if (prec == kIndexFp32) return dsa_float_at(groups, at);
  uint16_t h;
  std::memcpy(&h, &groups[at * 2], 2);
  return from_f16(h);
}

// Random keys of the first `positions` positions straight into a cache, and their values as it holds them.
static Vec dsa_random_keys(const IndexCache& c, int positions, int dim) {
  Vec keys = randv(size_t(positions) * dim);
  if (c.prec == kIndexFp32) {
    const std::vector<float> f = as_f32(keys);
    CK(cuda_copy(c.groups, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
    for (size_t i = 0; i < keys.size(); ++i) keys[i] = f[i];
  } else {
    std::vector<uint16_t> h(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
      h[i] = to_f16(keys[i]);
      keys[i] = from_f16(h[i]);
    }
    CK(cuda_copy(c.groups, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
  }
  return keys;
}

// Values rounded to float32, as the device holds them.
static Vec dsa_f32(Vec v) {
  for (double& x : v) x = double(float(x));
  return v;
}

// The query input's LayerNorm (index_q_in: the layernorm launcher) at NemoChonk's widths against float64, and a row
// alone the same bits as among 37.
static void dsa_query_layernorm() {
  for (int n : {3072, 5632}) {
    seed("dsa_index layernorm", n);
    const int rows = 37, alone = 23;
    const Vec x = dsa_f32(randv(size_t(rows) * n)), w = dsa_f32(randv(size_t(n))), b = dsa_f32(randv(size_t(n)));
    const double eps = 1e-5;
    Vec want(x.size());
    for (int r = 0; r < rows; ++r)
      ops::layernorm(x.data() + size_t(r) * n, w.data(), b.data(), n, eps, want.data() + size_t(r) * n);
    float *dx = up(x), *dw = up(w), *db = up(b), *dy = dev<float>(x.size()), *dy1 = dev<float>(n);
    layernorm(dx, n, dw, db, float(eps), dy, n, rows, n, 0);
    expect("query input layernorm n=" + std::to_string(n), down(dy, x.size()), want, 1e-5);
    layernorm(dx + size_t(alone) * n, n, dw, db, float(eps), dy1, n, 1, n, 0);
    dsa_check(dsa_bytes(dy1, size_t(n) * 4) == dsa_bytes(dy + size_t(alone) * n, size_t(n) * 4),
              "query input layernorm n=" + std::to_string(n) + ": a row alone == among 37, bit for bit");
    for (float* ptr : {dx, dw, db, dy, dy1}) CK(cudaFree(ptr));
  }
  // rows and weights aligned in fours (up to 4096 values: four a thread) and one value off: the same bits
  for (int n : {128, 1152, 3072, 4096}) {
    seed("layernorm in fours", n);
    const int rows = 5;
    const Vec x = dsa_f32(randv(size_t(rows) * n)), w = dsa_f32(randv(size_t(n))), b = dsa_f32(randv(size_t(n)));
    Vec want(x.size());
    for (int r = 0; r < rows; ++r)
      ops::layernorm(x.data() + size_t(r) * n, w.data(), b.data(), n, 1e-5, want.data() + size_t(r) * n);
    float *dx = up(x), *dw = up(w), *db = up(b), *dy = dev<float>(x.size() + 1), *off = dev<float>(x.size() + 1);
    CK(cuda_copy(off + 1, dx, x.size() * sizeof(float), cudaMemcpyDeviceToDevice));
    layernorm(dx, n, dw, db, 1e-5f, dy, n, rows, n, 0, &TL);
    expect("layernorm in fours n=" + std::to_string(n), down(dy, x.size()), want, 1e-5);
    const auto fours = dsa_bytes(dy, x.size() * 4);
    layernorm(off + 1, n, dw, db, 1e-5f, dy + 1, n, rows, n, 0, &TL);
    dsa_check(dsa_bytes(dy + 1, x.size() * 4) == fours,
              "layernorm n=" + std::to_string(n) + ": rows off 16 bytes, the same bits");
    for (float* ptr : {dx, dw, db, dy, off}) CK(cudaFree(ptr));
  }
}

// The DSA key write of rows of Q query heads and a key of D (proj's layout), at key_bits 16 (a binary16 cache) or 32
// (float32): against ops::dsa_key (16 bits: each key the binary16 rounding of a value within 1e-5 of the row's largest
// key of float64's; 32 bits: 1e-5); 4, 16, 37 and 300 rows at once (by qsa_write_index, with programmatic launches,
// and by index_keys) the bytes of the rows written one at a time, cache and raw ring (64 slots: a pass's last 64
// rows); the ring holding each key as the cache does and its coordinates 0; the queries as projected.  A draft tree's
// rows: their keys in the ring at their rows' slots, nothing cached; compact_index of a path moves them to the path's
// positions and caches them, the bytes of the rows written as a chain.  `saturate`: key norm weights that take keys
// past binary16's range (ops::round_kv16's 65504).
static void dsa_key_write(int D, int Q, int key_bits, bool saturate) {
  const int prec = key_bits == 16 ? kIndexFp16 : kIndexFp32;
  constexpr int kBase = 41, kRing = 64, kMaxRows = 300;
  const int positions = kBase + kMaxRows + 3;
  const std::string tag = std::to_string(Q) + " x " + std::to_string(D) + ", " + std::to_string(key_bits) +
                          "-bit keys" + (saturate ? ", past binary16's range" : "");
  seed("dsa_index keys", D, Q, key_bits, int(saturate));
  Vec kw = randv(size_t(D), 0.5), kb = dsa_f32(randv(size_t(D), 0.25));
  for (double& v : kw) v = double(float(saturate ? 1e5 * v : 1.0 + v));
  const size_t row = size_t(Q + 1) * D;
  Vec rows = randv(size_t(kMaxRows) * row);
  std::uniform_real_distribution<double> offset(-2.0, 2.0), spread(0.05, 4.0);
  for (int r = 0; r < kMaxRows; ++r) {
    const double off = offset(rng), sc = spread(rng);
    double* key = &rows[size_t(r) * row + size_t(Q) * D];
    for (int d = 0; d < D; ++d) key[d] = off + sc * key[d];
  }
  const std::vector<float> rows_f = as_f32(rows);
  float *d_kw = up(kw), *d_kb = up(kb), *d_rows = dsa_upload(rows_f);
  const SparseIndex ix = dsa_index(D, Q, 16, d_kw, d_kb, key_bits);
  KernelOptions ko;
  const Launch Lp = dsa_pdl_launch(&ko);

  // A row at a time: the reference bytes after 1, 4, 16, 37 and 300 rows.
  const int counts[5] = {1, 4, 16, 37, kMaxRows};
  IndexCache one = dsa_cache(positions, kRing, D, prec);
  const size_t gbytes = size_t(positions) * D * dsa_key_bytes(prec), rbytes = size_t(kRing) * (D + 3) * 4;
  std::vector<std::vector<uint8_t>> groups_at(5), ring_at(5);
  DevParams* p = dev<DevParams>(1);
  for (int r = 0, c = 0; r < kMaxRows; ++r) {
    DevParams h{};
    h.position = kBase + r;
    CK(cuda_copy(p, &h, sizeof(h), cudaMemcpyHostToDevice));
    qsa_write_index(ix, d_rows + size_t(r) * row, one, 1, p, nullptr, 0);
    if (r + 1 == counts[c]) {
      groups_at[c] = dsa_bytes(one.groups, gbytes);
      ring_at[c] = dsa_bytes(one.raw, rbytes);
      ++c;
    }
  }

  // Every count at once: plain, programmatic, index_keys.
  IndexCache many = dsa_cache(positions, kRing, D, prec);
  DevParams* p0 = params(kBase);
  std::string differ;
  for (int c = 1; c < 5; ++c)
    for (int how = 0; how < 3; ++how) {
      CK(cudaMemset(many.groups, 0, gbytes));
      CK(cudaMemset(many.raw, 0, rbytes));
      if (how == 2) index_keys(ix, d_rows, many, counts[c], p0, 0);
      else qsa_write_index(ix, d_rows, many, counts[c], p0, nullptr, 0, how ? &Lp : nullptr);
      const bool same = dsa_bytes(many.groups, gbytes) == groups_at[c] && dsa_bytes(many.raw, rbytes) == ring_at[c];
      if (!same && differ.empty())
        differ = ": first at " + std::to_string(counts[c]) + " rows" +
                 (how == 2 ? ", index_keys" : how ? ", programmatic" : "");
    }
  dsa_check(differ.empty(), tag + ": 4 to 300 rows at once (programmatic, index_keys) == a row at a time" + differ);

  // The keys against float64.
  const std::vector<uint8_t>& g = groups_at[4];
  Vec got, want;
  size_t outside = 0, steps = 0, saturated = 0;
  for (int r = 0; r < kMaxRows; ++r) {
    Vec kp(D), y(D);
    for (int d = 0; d < D; ++d) kp[d] = rows_f[size_t(r) * row + size_t(Q) * D + d];
    ops::dsa_key(kp.data(), kw.data(), kb.data(), double(ix.k_eps), D, 32, y.data());
    double top = 0;
    for (const double v : y) top = std::max(top, std::fabs(v));
    const double slack = 1e-5 * top;
    for (int d = 0; d < D; ++d) {
      const double k = dsa_cached(g, prec, D, kBase + r, d);
      if (key_bits == 16) {
        if (k < ops::round_kv16(y[d] - slack) || k > ops::round_kv16(y[d] + slack)) ++outside;
        if (k != ops::round_kv16(y[d])) ++steps;
        if (std::fabs(k) == 65504.0) ++saturated;
      } else {
        got.push_back(k);
        want.push_back(y[d]);
      }
    }
  }
  if (key_bits == 16) {
    char msg[200];
    std::snprintf(msg, sizeof(msg), "%s: keys within one binary16 rounding of ops::dsa_key's (%zu of %zu outside; "
                  "%zu a step from the nearest)", tag.c_str(), outside, size_t(kMaxRows) * D, steps);
    dsa_check(outside == 0, msg);
    if (saturate) dsa_check(saturated > 0, tag + ": " + std::to_string(saturated) + " keys at +-65504");
  } else {
    expect(tag + ": keys vs ops::dsa_key", got, want, 1e-5);
  }

  // The ring: the last 64 rows' keys as the cache holds them, coordinates 0.
  bool ring_ok = true;
  for (int r = kMaxRows - kRing; r < kMaxRows; ++r)
    for (int d = 0; d < D + 3; ++d) {
      const float k = d < D ? float(dsa_cached(g, prec, D, kBase + r, d)) : 0.f;
      if (!dsa_same_float(dsa_float_at(ring_at[4], size_t((kBase + r) % kRing) * (D + 3) + d), k)) ring_ok = false;
    }
  dsa_check(ring_ok, tag + ": the raw ring holds the cached keys, coordinates 0");
  const std::vector<uint8_t> rows_now = dsa_bytes(d_rows, rows_f.size() * 4);
  dsa_check(std::memcmp(rows_now.data(), rows_f.data(), rows_now.size()) == 0, tag + ": the queries as projected");

  // A draft tree of six rows (parents -, 0, 0, 2, 3, 1), then compact_index of the path 0, 2, 3.
  TreeRows tree{};
  tree.n = 6;
  const int parent[6] = {-1, 0, 0, 2, 3, 1};
  for (int r = 0; r < 6; ++r) {
    tree.depth[r] = parent[r] < 0 ? 0 : tree.depth[parent[r]] + 1;
    for (int d = 0; d < tree.depth[r]; ++d) tree.path[r][d] = tree.path[parent[r]][d];
    tree.path[r][tree.depth[r]] = (unsigned char)r;
  }
  tree.n_taken = 2;
  tree.taken[0] = 0;
  tree.taken[1] = 2;
  tree.taken[2] = 3;
  TreeRows* d_tree = dsa_upload(std::vector<TreeRows>{tree});
  DevParams hp{};
  hp.position = kBase;
  hp.start = kBase;
  DevParams* pt = dsa_upload(std::vector<DevParams>{hp});
  IndexCache tc = dsa_cache(positions, kRing, D, prec);
  const size_t key_bytes = size_t(D) * dsa_key_bytes(prec);
  auto ring_holds = [&](const std::vector<uint8_t>& ring, int slot, int r) {  // row r's key, coordinates 0
    for (int d = 0; d < D + 3; ++d) {
      const float k = d < D ? float(dsa_cached(g, prec, D, kBase + r, d)) : 0.f;
      if (!dsa_same_float(dsa_float_at(ring, size_t(slot % kRing) * (D + 3) + d), k)) return false;
    }
    return true;
  };
  qsa_write_index(ix, d_rows, tc, 6, pt, d_tree, 0);
  const std::vector<uint8_t> tree_groups = dsa_bytes(tc.groups, gbytes), tree_ring = dsa_bytes(tc.raw, rbytes);
  bool tree_ok = std::all_of(tree_groups.begin(), tree_groups.end(), [](uint8_t b) { return b == 0; });
  for (int r = 0; r < 6; ++r) tree_ok = tree_ok && ring_holds(tree_ring, kBase + r, r);
  dsa_check(tree_ok, tag + ": a tree's rows in the ring at their slots, none cached");
  compact_index(ix, tc, pt, d_tree, 0);
  const std::vector<uint8_t> path_groups = dsa_bytes(tc.groups, gbytes), path_ring = dsa_bytes(tc.raw, rbytes);
  bool path_ok = true;
  for (int s = 0; s < positions; ++s) {
    const int i = s - kBase;
    const uint8_t* at = &path_groups[size_t(s) * key_bytes];
    if (i >= 0 && i <= tree.n_taken) {
      path_ok = path_ok && std::memcmp(at, &g[size_t(kBase + tree.taken[i]) * key_bytes], key_bytes) == 0 &&
                ring_holds(path_ring, kBase + i, tree.taken[i]);
    } else {
      path_ok = path_ok && std::all_of(at, at + key_bytes, [](uint8_t b) { return b == 0; });
    }
  }
  dsa_check(path_ok, tag + ": compact_index caches the path's keys at its positions, as a chain writes them");

  dsa_free(one);
  dsa_free(many);
  dsa_free(tc);
  for (void* ptr : std::initializer_list<void*>{d_kw, d_kb, d_rows, p, p0, d_tree, pt}) CK(cudaFree(ptr));
}

// qsa_score_groups in DSA mode over 3000 cached positions (random binary16 or float32 keys) against ops::dsa_score
// (signed head weights, ldw past the heads): 1, 4, 16 and 37 rows, a score stride
// far past the positions, rows that see no more positions than kept (none scored: their cells untouched); and the
// same bits with prefill_tc asked, with programmatic launches, with a chain's TreeRows (n = 0: the vector kernel)
// and with each row alone.
static void dsa_scores(int D, int Q, int prec) {
  constexpr int kPositions = 3000;
  const std::string tag = std::string(prec == kIndexFp32 ? "fp32" : "fp16") + " keys, " + std::to_string(Q) + " x " +
                          std::to_string(D);
  seed("dsa_index scores", D, Q, prec);
  IndexCache cache = dsa_cache(kPositions + 2, 64, D, prec);
  const Vec keys = dsa_random_keys(cache, kPositions, D);
  KernelOptions ko;
  const Launch Lp = dsa_pdl_launch(&ko);
  TreeRows* d_chain = dsa_upload(std::vector<TreeRows>(1));
  Vec got_all, want_all;
  size_t stray = 0;
  std::string differ;
  for (const int R : {1, 4, 16, 37}) {
    const int position = kPositions - R, ldw = Q + 3;
    const bool wide_stride = R == 16, within = R == 4 || R == 37;
    const int stride = wide_stride ? 2 * kPositions + 5 : kPositions + 1;
    const int keep = within ? position + R / 2 : 2048;
    const Vec proj = dsa_f32(randv(size_t(R) * (Q + 1) * D)), w = dsa_f32(randv(size_t(R) * ldw));
    float *d_proj = up(proj), *d_w = up(w);
    SparseIndex ix = dsa_index(D, Q, keep, nullptr, nullptr, 16);
    ix.w = d_w;
    ix.ldw = ldw;
    const size_t cells = size_t(R) * stride;
    float *d_got = dev<float>(cells), *d_alt = dev<float>(cells);
    DevParams* p = params(position);
    dsa_sentinel(d_got, cells);
    qsa_score_groups(ix, d_proj, cache, 0, R, d_got, stride, p, nullptr, 0, false);
    const std::vector<uint8_t> got = dsa_bytes(d_got, cells * 4);
    for (int r = 0; r < R; ++r) {
      const int n = position + r + 1;
      Vec wr(Q);
      for (int h = 0; h < Q; ++h) wr[h] = w[size_t(r) * ldw + h] / std::sqrt(double(D) * Q);
      for (int s = 0; s < stride; ++s) {
        const size_t i = size_t(r) * stride + s;
        if (n > keep && s < n) {
          got_all.push_back(dsa_float_at(got, i));
          want_all.push_back(ops::dsa_score(&proj[size_t(r) * (Q + 1) * D], wr.data(), &keys[size_t(s) * D], Q, D));
        } else if (!dsa_is_sentinel(got, i)) {
          ++stray;
        }
      }
    }
    auto same = [&](const char* how) {
      if (dsa_bytes(d_alt, cells * 4) != got && differ.empty())
        differ = ": first at " + std::to_string(R) + " rows, " + how;
    };
    dsa_sentinel(d_alt, cells);
    qsa_score_groups(ix, d_proj, cache, 0, R, d_alt, stride, p, nullptr, 0, true);
    same("prefill_tc");
    dsa_sentinel(d_alt, cells);
    qsa_score_groups(ix, d_proj, cache, 0, R, d_alt, stride, p, nullptr, 0, false, &Lp);
    same("programmatic");
    dsa_sentinel(d_alt, cells);
    qsa_score_groups(ix, d_proj, cache, 0, R, d_alt, stride, p, d_chain, 0, false);
    same("chain TreeRows");
    if (R > 1) {
      dsa_sentinel(d_alt, cells);
      for (int r = 0; r < R; ++r)
        qsa_score_groups(ix, d_proj, cache, r, 1, d_alt + size_t(r) * stride, stride, p, nullptr, 0, false);
      same("a row alone");
    }
    for (void* ptr : std::initializer_list<void*>{d_proj, d_w, d_got, d_alt, p}) CK(cudaFree(ptr));
  }
  expect(tag + ": scores vs ops::dsa_score", got_all, want_all, 2e-6);
  dsa_check(stray == 0, tag + ": cells of no score untouched (" + std::to_string(stray) + " written)");
  dsa_check(differ.empty(), tag + ": prefill_tc, programmatic, chain TreeRows, a row alone: the same bits" + differ);
  dsa_free(cache);
  CK(cudaFree(d_chain));
}

// A chain over 70003 positions, k_score_groups_oct's DSA instance striding over the positions more than once.
// A chain's TreeRows forces the vector kernel as the reference.  Compare the lane octets in prefill, programmatic
// launches and one decode row at a time, and a sample of the cells against ops::dsa_score.
static void dsa_scores_long(int Q, int prec) {
  constexpr int D = 128, kPositions = 70003;
  const std::string tag = std::string(prec == kIndexFp32 ? "fp32" : "fp16") + " keys, " + std::to_string(Q) + " x " +
                          std::to_string(D) + ", " + std::to_string(kPositions) + " positions";
  seed("dsa_index long scores", D, Q, prec);
  IndexCache cache = dsa_cache(kPositions + 2, 64, D, prec);
  const Vec keys = dsa_random_keys(cache, kPositions, D);
  KernelOptions ko;
  const Launch Lp = dsa_pdl_launch(&ko);
  TreeRows* d_chain = dsa_upload(std::vector<TreeRows>(1));
  Vec got_all, want_all;
  std::string differ;
  for (const int R : {40, 7}) {
    for (const bool within : {false, true}) {
      const int position = kPositions - R, ldw = Q + 1, stride = kPositions + 1;
      const int keep = within ? position + R / 2 : 2048;
      const Vec proj = dsa_f32(randv(size_t(R) * (Q + 1) * D)), w = dsa_f32(randv(size_t(R) * ldw));
      float *d_proj = up(proj), *d_w = up(w);
      SparseIndex ix = dsa_index(D, Q, keep, nullptr, nullptr, 16);
      ix.w = d_w;
      ix.ldw = ldw;
      const size_t cells = size_t(R) * stride;
      float *d_vec = dev<float>(cells), *d_alt = dev<float>(cells);
      DevParams* p = params(position);
      dsa_sentinel(d_vec, cells);
      qsa_score_groups(ix, d_proj, cache, 0, R, d_vec, stride, p, d_chain, 0, false);
      const std::vector<uint8_t> want = dsa_bytes(d_vec, cells * 4);
      auto same = [&](const char* how) {
        if (dsa_bytes(d_alt, cells * 4) != want && differ.empty())
          differ = ": first at " + std::to_string(R) + " rows" + (within ? " within keep, " : ", ") + how;
      };
      dsa_sentinel(d_alt, cells);
      qsa_score_groups(ix, d_proj, cache, 0, R, d_alt, stride, p, nullptr, 0, true);
      same("prefill_tc");
      const std::vector<uint8_t> got = dsa_bytes(d_alt, cells * 4);
      dsa_sentinel(d_alt, cells);
      qsa_score_groups(ix, d_proj, cache, 0, R, d_alt, stride, p, nullptr, 0, true, &Lp);
      same("prefill_tc, programmatic");
      dsa_sentinel(d_alt, cells);
      for (int r = 0; r < R; ++r)
        qsa_score_groups(ix, d_proj, cache, r, 1, d_alt + size_t(r) * stride, stride, p, nullptr, 0, false);
      same("a decode row alone");
      for (int r = 0; r < R; ++r) {
        const int n = position + r + 1;
        if (n <= keep) continue;
        Vec wr(Q);
        for (int h = 0; h < Q; ++h) wr[h] = w[size_t(r) * ldw + h] / std::sqrt(double(D) * Q);
        for (int s = r; s < n; s += 997) {
          got_all.push_back(dsa_float_at(got, size_t(r) * stride + s));
          want_all.push_back(ops::dsa_score(&proj[size_t(r) * (Q + 1) * D], wr.data(), &keys[size_t(s) * D], Q, D));
        }
      }
      for (void* ptr : std::initializer_list<void*>{d_proj, d_w, d_vec, d_alt, p}) CK(cudaFree(ptr));
    }
  }
  expect(tag + ": scores vs ops::dsa_score", got_all, want_all, 2e-6);
  dsa_check(differ.empty(), tag + ": prefill_tc (lane octets) = the vector kernel, programmatic and a row alone" +
                                differ);
  CK(cudaFree(d_chain));
  dsa_free(cache);
}

// A draft tree's 16 rows from anchor 202 (each row's parent one of the three rows before it): their keys written to
// the ring (qsa_write_index on the tree) and scored from it on their paths, bit for bit as each path's rows written
// and scored as a chain (the keys cached).
static void dsa_tree_scores(int D, int Q, int prec) {
  const int key_bits = prec == kIndexFp32 ? 32 : 16;
  constexpr int kBase = 202, R = 16, kKeep = 8, kRing = 512;
  const int positions = kBase + R + 2, stride = positions + 1, ldw = Q + 1;
  seed("dsa_index tree", D, Q, prec);
  Vec kw = randv(size_t(D), 0.5);
  for (double& v : kw) v += 1.0;
  float *d_kw = up(kw), *d_kb = up(randv(size_t(D), 0.25));
  TreeRows tree{};
  tree.n = R;
  for (int r = 1; r < R; ++r) {
    std::uniform_int_distribution<int> parent_of(std::max(0, r - 3), r - 1);
    const int parent = parent_of(rng);
    tree.depth[r] = tree.depth[parent] + 1;
    for (int d = 0; d < tree.depth[r]; ++d) tree.path[r][d] = tree.path[parent][d];
    tree.path[r][tree.depth[r]] = (unsigned char)r;
  }
  TreeRows* d_tree = dsa_upload(std::vector<TreeRows>{tree});
  const Vec rows = randv(size_t(R) * (Q + 1) * D), w = randv(size_t(R) * ldw);
  IndexCache tc = dsa_cache(positions, kRing, D, prec);
  dsa_random_keys(tc, kBase, D);
  SparseIndex ix = dsa_index(D, Q, kKeep, d_kw, d_kb, key_bits);
  float* d_w = up(w);
  ix.w = d_w;
  ix.ldw = ldw;
  float* tproj = up(rows);
  DevParams* p = params(kBase);
  qsa_write_index(ix, tproj, tc, R, p, d_tree, 0);
  float* tscores = dev<float>(size_t(R) * stride);
  dsa_sentinel(tscores, size_t(R) * stride);
  qsa_score_groups(ix, tproj, tc, 0, R, tscores, stride, p, d_tree, 0, false);
  const std::vector<uint8_t> tree_bits = dsa_bytes(tscores, size_t(R) * stride * 4);
  size_t bad = 0;
  int deepest = 0;
  for (int r = 0; r < R; ++r) {
    const int depth = tree.depth[r];
    deepest = std::max(deepest, depth);
    IndexCache lc = dsa_cache(positions, kRing, D, prec);
    CK(cuda_copy(lc.groups, tc.groups, size_t(kBase) * D * dsa_key_bytes(prec), cudaMemcpyDeviceToDevice));
    Vec path_rows(size_t(depth + 1) * (Q + 1) * D), path_w(size_t(depth + 1) * ldw);
    for (int d = 0; d <= depth; ++d) {
      std::copy_n(&rows[size_t(tree.path[r][d]) * (Q + 1) * D], (Q + 1) * D, &path_rows[size_t(d) * (Q + 1) * D]);
      std::copy_n(&w[size_t(tree.path[r][d]) * ldw], ldw, &path_w[size_t(d) * ldw]);
    }
    float *lproj = up(path_rows), *lw = up(path_w), *lscores = dev<float>(stride);
    SparseIndex lx = ix;
    lx.w = lw;
    qsa_write_index(lx, lproj, lc, depth + 1, p, nullptr, 0);
    dsa_sentinel(lscores, stride);
    qsa_score_groups(lx, lproj, lc, depth, 1, lscores, stride, p, nullptr, 0, false);
    const std::vector<uint8_t> chain_bits = dsa_bytes(lscores, size_t(stride) * 4);
    for (int s = 0; s < stride; ++s)
      if (std::memcmp(&tree_bits[(size_t(r) * stride + s) * 4], &chain_bits[size_t(s) * 4], 4) != 0) ++bad;
    dsa_free(lc);
    for (float* ptr : {lproj, lw, lscores}) CK(cudaFree(ptr));
  }
  dsa_check(bad == 0, std::string(prec == kIndexFp32 ? "fp32" : "fp16") + " keys, " + std::to_string(Q) + " x " +
                          std::to_string(D) + ": tree rows == their paths as chains, 16 rows to depth " +
                          std::to_string(deepest) + (bad ? " (" + std::to_string(bad) + " cells differ)" : ""));
  dsa_free(tc);
  for (void* ptr : std::initializer_list<void*>{d_kw, d_kb, d_tree, d_w, tproj, p, tscores}) CK(cudaFree(ptr));
}

// DSA's index (index_mode DSA): the query input's LayerNorm, the key write and the scores (above), at
// NemoChonk's indexer widths (4 and 8 heads of 128) and others of every lane layout (96: not contiguous, 32 and 256);
// a prompt pass's long chain at 1, 2, 4 and 8 heads of 128, every head count the lane octets take.
void test_dsa_index() {
  std::printf("dsa_index\n");
  dsa_query_layernorm();
  struct Shape {
    int dim, heads;
  };
  const auto fits = [](Shape s, int prec) {
    return kernels_fit(index_fits(s.heads, s.dim) && index_prec_fits(prec, true),
                       "DSA index, " + std::to_string(s.heads) + " x " + std::to_string(s.dim) + ", " +
                           std::to_string(8 * dsa_key_bytes(prec)) + "-bit keys");
  };
  const Shape shapes[] = {{128, 4}, {128, 8}, {96, 2}, {32, 3}, {256, 2}};
  for (const Shape s : shapes)
    for (const int prec : {kIndexFp16, kIndexFp32})
      if (fits(s, prec)) dsa_key_write(s.dim, s.heads, int(8 * dsa_key_bytes(prec)), false);
  dsa_key_write(128, 4, 16, true);
  for (const Shape s : shapes)
    for (const int prec : {kIndexFp16, kIndexFp32})
      if (fits(s, prec)) dsa_scores(s.dim, s.heads, prec);
  for (const int heads : {1, 2, 4, 8})
    for (const int prec : {kIndexFp16, kIndexFp32})
      if (fits({128, heads}, prec)) dsa_scores_long(heads, prec);
  for (const Shape s : shapes)
    for (const int prec : {kIndexFp16, kIndexFp32})
      if (fits(s, prec)) dsa_tree_scores(s.dim, s.heads, prec);
}

static float dsa_nan(uint32_t bits) {
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

// The positions qsa_positions keeps of each row's first n = position + r + 1 scores (every one where n <= keep), -1
// past them.
static std::vector<int> dsa_want(const std::vector<float>& scores, int rows, int stride, int position, int keep) {
  std::vector<int> want(size_t(rows) * keep, -1);
  for (int r = 0; r < rows; ++r) {
    const int n = position + r + 1;
    const std::vector<double> s(scores.begin() + size_t(r) * stride, scores.begin() + size_t(r) * stride + n);
    const std::vector<int> kept = ops::qsa_positions(s, n, 1, keep);
    std::copy(kept.begin(), kept.end(), want.begin() + size_t(r) * keep);
  }
  return want;
}

// qsa_select_groups with DSA's key (group 1: row r of a pass at `position` sees position + r + 1 scores) against
// ops::qsa_positions: signed scores, every score negative, -0 beside +0, all equal, NaNs (of several payloads) here and
// there and past the numbers, denormals of both signs, infinities, a bin kept whole at the first and second pass,
// negatives apart in their last bits, the keep largest off or on k_select_long's sample; rows that see no more
// positions than kept; 600 to 262150 positions, the 2-stage select past kQsaSelectSplitMin (and without scratch the
// same rows' k_select_long, its bracket or, where that misses or overflows, the radix select, and programmatic
// launches: the same positions).  Then qsa_score_and_select in DSA mode keeps what qsa_positions keeps of the scores
// it computed.
void test_dsa_select() {
  std::printf("dsa_select\n");
  struct Config {
    int n_max, keep, rows;
    bool scratch;
    int stride = 0;  // 0: n_max + 1
  };
  // Past a stride of 16385 a launch without scratch runs k_select_long whatever its rows' lengths: rows far shorter
  // than the stride (600 keeping 300 with warps of no keys, 2100 and 3000 keeping 2048 sampled whole, 2100 with no
  // lower bracket, 5000 and 16384 sampled in part; NaNs past the numbers making a NaN the kth key), a bracket with no
  // upper end (70000 keeping 16), and at 20000 and 262150 positions the keep largest off or on the sample (its bracket
  // missing them either way).
  const Config configs[] = {
      {8192, 2048, 4, false},        {3000, 64, 3, false},           {3000, 1, 2, false},
      {2050, 2048, 4, false},        {16384, 2048, 2, false},        {20000, 300, 2, false},
      {20000, 300, 3, true},         {20000, 2048, 3, true},         {70000, 2048, 2, true},
      {262150, 2048, 2, false},      {20000, 2048, 2, false},        {70000, 16, 2, false},
      {262145, 2048, 3, true, 262401},
      {600, 300, 2, false, 20001},   {2100, 2048, 2, false, 20001},  {3000, 2048, 2, false, 20001},
      {5000, 2048, 2, false, 20001}, {16384, 2048, 2, false, 20001},
  };
  enum Pattern {
    kSigned, kNegative, kNegativeTies, kSignedZeros, kAllEqual, kNanSome, kNanMost, kDenormals, kInfinities,
    kBinWhole0, kBinWhole1, kNegativeLowBits, kOffSample, kOnSample, kPatterns
  };
  const char* names[kPatterns] = {"signed",
                                  "every score negative",
                                  "negative ties at the cut",
                                  "-0 beside +0 at the cut",
                                  "all equal",
                                  "NaN here and there",
                                  "NaN past the numbers",
                                  "denormals of both signs at the cut",
                                  "infinities",
                                  "bin whole at pass 0",
                                  "bin whole at pass 1",
                                  "negatives apart in the last bits",
                                  "the keep largest off the sample",
                                  "the keep largest on the sample"};
  const uint32_t nans[6] = {0x7fc00000u, 0xffc00000u, 0x7f800001u, 0xff800001u, 0x7fffffffu, 0xffffffffu};
  KernelOptions ko;
  const Launch Lp = dsa_pdl_launch(&ko);
  for (const Config& c : configs) {
    const int stride = c.stride ? c.stride : c.n_max + 1, position = c.n_max - c.rows;
    float* d_scores = dev<float>(size_t(c.rows) * stride);
    int* d_selected = dev<int>(size_t(c.rows) * c.keep);
    void* scratch = c.scratch ? dev<uint8_t>(qsa_select_scratch_bytes(c.rows, c.keep)) : nullptr;
    SparseIndex ix{};
    ix.group = 1;
    ix.keep = c.keep;
    ix.mode = FLYX_INDEX_DSA;
    DevParams* p = params(position);
    auto run_select = [&](void* with_scratch, const Launch* L) {
      CK(cudaMemset(d_selected, 0xff, size_t(c.rows) * c.keep * sizeof(int)));
      qsa_select_groups(ix, d_scores, stride, d_selected, 0, c.rows, p, nullptr, 0, with_scratch, L);
      return down_i(d_selected, size_t(c.rows) * c.keep);
    };
    for (int pattern = 0; pattern < kPatterns; ++pattern) {
      seed("dsa select", c.n_max, c.keep, c.rows, int(c.scratch), pattern);
      std::uniform_real_distribution<float> u01(0.f, 1.f);
      std::uniform_int_distribution<int> pick(0, 1 << 20);
      std::vector<float> scores(size_t(c.rows) * stride, 3e38f);  // past a row's n: never read, never kept
      for (int r = 0; r < c.rows; ++r) {
        float* s = &scores[size_t(r) * stride];
        const int n = position + r + 1;
        // Set `count` distinct positions of the row's first n to value(k), k = 0 .. count - 1.
        auto scatter = [&](int count, auto value) {
          std::vector<int> ids(n);
          std::iota(ids.begin(), ids.end(), 0);
          std::shuffle(ids.begin(), ids.end(), rng);
          for (int k = 0; k < std::min(count, n); ++k) s[ids[k]] = value(k);
        };
        auto sign = [&] { return pick(rng) & 1 ? -1.f : 1.f; };
        switch (pattern) {
          case kSigned:  // over 40 octaves, either sign
            for (int i = 0; i < n; ++i) s[i] = sign() * std::exp2(40.f * u01(rng) - 20.f);
            break;
          case kNegative:
            for (int i = 0; i < n; ++i) s[i] = -std::exp2(20.f * u01(rng) - 10.f);
            break;
          case kNegativeTies:  // five values, all below zero
            for (int i = 0; i < n; ++i) s[i] = -0.5f * float(1 + pick(rng) % 5);
            break;
          case kSignedZeros:  // zeros of either sign, an eighth negative, keep / 2 positive
            for (int i = 0; i < n; ++i) s[i] = pick(rng) % 8 ? sign() * 0.f : -u01(rng) - 0.5f;
            scatter(c.keep / 2, [&](int) { return 0.25f + u01(rng); });
            break;
          case kAllEqual:
            for (int i = 0; i < n; ++i) s[i] = -1.5f;
            break;
          case kNanSome:
            for (int i = 0; i < n; ++i) s[i] = pick(rng) % 8 ? sign() * u01(rng) : dsa_nan(nans[pick(rng) % 6]);
            break;
          case kNanMost:  // keep / 2 numbers, then NaNs
            for (int i = 0; i < n; ++i) s[i] = dsa_nan(nans[pick(rng) % 6]);
            scatter(c.keep / 2, [&](int) { return sign() * u01(rng); });
            break;
          case kDenormals:  // keep / 2 above 1, denormals of either sign, zeros of either sign
            for (int i = 0; i < n; ++i) s[i] = sign() * 0.f;
            scatter(c.keep, [&](int k) {
              return k < c.keep / 2 ? 1.f + u01(rng) : sign() * std::ldexp(float(1 + k % 7), -140);
            });
            break;
          case kInfinities:  // a quarter -inf, keep / 4 +inf, the rest finite and negative
            for (int i = 0; i < n; ++i)
              s[i] = pick(rng) % 4 ? -1.f - u01(rng) : -std::numeric_limits<float>::infinity();
            scatter(c.keep / 4, [&](int) { return std::numeric_limits<float>::infinity(); });
            break;
          case kBinWhole0:  // keep - 3 large, then three in one first-pass bin (1 + 2^-7, 2^-6, 2^-5), the rest below 0
            for (int i = 0; i < n; ++i) s[i] = -0.01f * u01(rng);
            scatter(c.keep, [&](int k) {
              return k < c.keep - 3 ? 1000.f + float(k) : 1.f + std::ldexp(1.f, -(4 + c.keep - k));
            });
            break;
          case kBinWhole1:  // keep - 3 large, then five in one first-pass bin apart in the second pass's bits
            for (int i = 0; i < n; ++i) s[i] = -0.01f * u01(rng);
            scatter(c.keep + 2, [&](int k) {
              return k < c.keep - 3 ? 1000.f + float(k) : 1.f + std::ldexp(float(k - c.keep + 4), -8);
            });
            break;
          case kNegativeLowBits:  // -1 - j 2^-23, j < 4096: the third pass's bits, with ties
            for (int i = 0; i < n; ++i) s[i] = -(1.f + std::ldexp(float(pick(rng) % 4096), -23));
            break;
          case kOffSample:  // the keep largest off the sample: the bracket below them, more than keep above it
          case kOnSample: {  // the keep largest on it: the bracket among them, fewer than keep at or above it
            const std::vector<char> sampled = select_long_sampled(n);
            std::vector<int> ids;
            for (int i = 0; i < n; ++i)
              if ((sampled[i] != 0) == (pattern == kOnSample)) ids.push_back(i);
            std::shuffle(ids.begin(), ids.end(), rng);
            for (int i = 0; i < n; ++i) s[i] = sign() * u01(rng);
            for (int k = 0; k < std::min(c.keep, int(ids.size())); ++k) s[ids[k]] = 10.f + float(k);
            break;
          }
        }
      }
      CK(cuda_copy(d_scores, scores.data(), scores.size() * sizeof(float), cudaMemcpyHostToDevice));
      const std::vector<int> got = run_select(scratch, nullptr);
      bool ok = got == dsa_want(scores, c.rows, stride, position, c.keep);
      ok = ok && run_select(scratch, &Lp) == got;
      if (c.scratch) ok = ok && run_select(nullptr, nullptr) == got && run_select(nullptr, &Lp) == got;
      const std::string how = (c.stride ? " at stride " + std::to_string(stride) : std::string()) +
                              (c.scratch ? " (2-stage, == k_select_long)" : stride > 16385 ? " (k_select_long)" : "");
      std::printf("  %-4s select %6d positions keep %4d%s: %s\n", ok ? "ok" : "FAIL", c.n_max, c.keep, how.c_str(),
                  names[pattern]);
      if (!ok) ++g_fail;
    }
    CK(cudaFree(d_scores));
    CK(cudaFree(d_selected));
    CK(cudaFree(p));
    if (scratch) CK(cudaFree(scratch));
  }

  // Scored, then selected: 4 x 128 over 3000 positions keeping 256; 8 x 128 over 20000 keeping 2048, 2-stage.
  struct Scored {
    int dim, heads, positions, keep, rows;
    bool scratch;
  };
  for (const Scored c : {Scored{128, 4, 3000, 256, 4, false}, Scored{128, 8, 20000, 2048, 2, true}}) {
    seed("dsa select scored", c.dim, c.heads, c.positions, c.keep, c.rows);
    const int stride = c.positions + 1, position = c.positions - c.rows, ldw = c.heads;
    IndexCache cache = dsa_cache(c.positions, 64, c.dim, kIndexFp16);
    dsa_random_keys(cache, c.positions, c.dim);
    float* d_proj = up(randv(size_t(c.rows) * (c.heads + 1) * c.dim));
    float* d_w = up(randv(size_t(c.rows) * ldw));
    SparseIndex ix = dsa_index(c.dim, c.heads, c.keep, nullptr, nullptr, 16);
    ix.w = d_w;
    ix.ldw = ldw;
    float* d_scores = dev<float>(size_t(c.rows) * stride);
    int* d_selected = dev<int>(size_t(c.rows) * c.keep);
    void* scratch = c.scratch ? dev<uint8_t>(qsa_select_scratch_bytes(c.rows, c.keep)) : nullptr;
    DevParams* p = params(position);
    qsa_score_and_select(ix, d_proj, cache, 0, c.rows, d_scores, stride, d_selected, p, nullptr, 0, false, scratch);
    const std::vector<int> got = down_i(d_selected, size_t(c.rows) * c.keep);
    const std::vector<uint8_t> bytes = dsa_bytes(d_scores, size_t(c.rows) * stride * 4);
    std::vector<float> scores(size_t(c.rows) * stride);
    std::memcpy(scores.data(), bytes.data(), bytes.size());
    dsa_check(got == dsa_want(scores, c.rows, stride, position, c.keep),
              "score and select " + std::to_string(c.heads) + " x " + std::to_string(c.dim) + ", " +
                  std::to_string(c.positions) + " positions keep " + std::to_string(c.keep) +
                  (c.scratch ? " (2-stage)" : "") + ": qsa_positions of the scores");
    dsa_free(cache);
    for (void* ptr : std::initializer_list<void*>{d_proj, d_w, d_scores, d_selected, p, scratch})
      if (ptr) CK(cudaFree(ptr));
  }
}

// ---- The indexer's prompt passes on FP8 tensor cores (KernelOptions::flash_fp8) ----

// v as k_dsa_fp8 rounds it: to e4m3 (nearest, saturated to 448).
static double dsa_e4m3(double v) {
  return ops::e4m3_to_double(__nv_cvt_float_to_fp8(float(v), __NV_SATFINITE, __NV_E4M3));
}

// A query head as the kernel rounds it: times 2^k, k = 3 - floor((e + 2) / 2) for |q|^2 in [2^e, 2^(e + 1)), to the
// nearest e4m3, and back.
static void dsa_round_query(const double* q, int dim, double* out) {
  double n2 = 0;
  for (int d = 0; d < dim; ++d) n2 += q[d] * q[d];
  int ex = 0;
  std::frexp(n2, &ex);  // |q|^2 in [2^(ex - 1), 2^ex)
  const int k = 3 - int(std::floor((ex + 1) / 2.0));
  for (int d = 0; d < dim; ++d) out[d] = std::ldexp(dsa_e4m3(std::ldexp(q[d], k)), -k);
}

// A binary16 key as the kernel rounds it: times the power of two (at most 2^15) that takes its largest magnitude into
// [64, 128), in binary16, to the nearest e4m3, and back.
static void dsa_round_key(const double* key, int dim, double* out) {
  double most = 0;
  for (int d = 0; d < dim; ++d) most = std::max(most, std::fabs(key[d]));
  int ex = -100;
  if (most > 0) std::frexp(most, &ex);
  const int k = std::min(7 - ex, 15);
  for (int d = 0; d < dim; ++d) out[d] = std::ldexp(dsa_e4m3(from_f16(to_f16(std::ldexp(key[d], k)))), -k);
}

enum class DsaKeys { kRandom, kPeaked, kEqual, kSampledHigh, kSampledLow };

static const char* dsa_keys_name(DsaKeys k) {
  switch (k) {
    case DsaKeys::kRandom: return "random";
    case DsaKeys::kPeaked: return "peaked";
    case DsaKeys::kEqual: return "equal";
    case DsaKeys::kSampledHigh: return "sampled keys high";
    default: return "sampled keys low";
  }
}

// Queries [rows][heads + 1][128], head weights [rows][heads] and keys [positions][128] of one kind.  kPeaked: eight
// directions, a row's heads along one, runs of 1 to 200 keys along each here and there; kEqual: one key at every
// position; kSampledHigh / Low: the keys the selection samples, positions >> 12 apart, along or against the
// direction every head of every row has.
struct DsaCase {
  Vec proj, w, keys;
};
static DsaCase dsa_case(DsaKeys kind, int rows, int heads, int positions) {
  constexpr int D = 128;
  DsaCase c{randv(size_t(rows) * (heads + 1) * D), randv(size_t(rows) * heads), randv(size_t(positions) * D)};
  if (kind == DsaKeys::kRandom) {  // keys and queries of every size: 2^-6 to 2^6 of a key, 2^-3 to 2^3 of a head
    std::uniform_real_distribution<double> key(-6.0, 6.0), query(-3.0, 3.0);
    for (int s = 0; s < positions; ++s) {
      const double by = s % 97 == 5 ? 0.0 : std::exp2(key(rng));
      for (int d = 0; d < D; ++d) c.keys[size_t(s) * D + d] *= by;
    }
    for (int q = 0; q < rows * (heads + 1); ++q) {
      const double by = std::exp2(query(rng));
      for (int d = 0; d < D; ++d) c.proj[size_t(q) * D + d] *= by;
    }
  } else {
    for (double& w : c.w) w = std::fabs(w) + 0.25;
    const Vec dirs = randv(size_t(8) * D);
    auto add = [&](double* to, int dir, double by) {
      for (int d = 0; d < D; ++d) to[d] += by * dirs[size_t(dir) * D + d];
    };
    const bool peaked = kind == DsaKeys::kPeaked;
    for (int r = 0; r < rows; ++r)
      for (int h = 0; h < heads; ++h) add(&c.proj[(size_t(r) * (heads + 1) + h) * D], peaked ? r % 8 : 0, 2.0);
    if (peaked) {
      std::uniform_int_distribution<int> run(1, 200), gap(1, 3000), dir(0, 7);
      for (int s = gap(rng); s < positions; s += gap(rng)) {
        const int along = dir(rng);
        for (const int end = std::min(positions, s + run(rng)); s < end; ++s) add(&c.keys[size_t(s) * D], along, 1.0);
      }
    } else if (kind == DsaKeys::kEqual) {
      for (int s = 1; s < positions; ++s) std::copy_n(&c.keys[0], D, &c.keys[size_t(s) * D]);
    } else {
      for (int s = 0; s < positions; s += positions >> 12)
        add(&c.keys[size_t(s) * D], 0, kind == DsaKeys::kSampledHigh ? 2.0 : -2.0);
    }
  }
  c.proj = dsa_f32(c.proj), c.w = dsa_f32(c.w);
  for (double& k : c.keys) k = from_f16(to_f16(k));
  return c;
}

// A pass's scores under flash_fp8 against ops::dsa_score of the rounded queries and keys, within 2^-8 of the sum of
// |w_h| |q_h| |key| (`check`: what the binary16 sums may lose), cells of no score untouched, and the bits of the same
// rows in passes split at rows 17 and 50 (each its own position), in launches of 23 rows and alone.  What
// qsa_score_and_select keeps, with room for every row's scores (and the converted keys), for 7 rows and for one,
// is what qsa_positions keeps of those scores (past a stride of 16385 without storing them).
// `overlap`: the least share of each row's keys, on average, that the float32 scorer keeps too.
static void dsa_fp8(DsaKeys kind, int Q, int positions, int keep, bool check, double overlap, int stride = 0) {
  constexpr int D = 128, R = 83;
  const std::string tag = "fp8 tensor cores, " + std::to_string(Q) + " x 128, " + dsa_keys_name(kind) + ", " +
                          std::to_string(positions) + " positions keep " + std::to_string(keep) +
                          (stride ? " at a stride of " + std::to_string(stride) : "");
  seed("dsa fp8", int(kind), Q, positions, keep);
  const DsaCase c = dsa_case(kind, R, Q, positions);
  IndexCache cache = dsa_cache(positions + 2, 64, D, kIndexFp16);
  std::vector<uint16_t> h(c.keys.size());
  for (size_t i = 0; i < h.size(); ++i) h[i] = to_f16(c.keys[i]);
  CK(cuda_copy(cache.groups, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
  float *d_proj = up(c.proj), *d_w = up(c.w);
  SparseIndex ix = dsa_index(D, Q, keep, nullptr, nullptr, 16);
  ix.w = d_w;
  ix.ldw = Q;
  KernelOptions ko = opts(TL);
  ko.flash_fp8 = true;
  Launch L = TL;
  L.opt = &ko;
  const int position = positions - R;
  if (!stride) stride = positions + 1;
  const size_t cells = size_t(R) * stride;
  float *d_got = dev<float>(cells), *d_alt = dev<float>(cells);
  DevParams* p = params(position);
  dsa_sentinel(d_got, cells);
  qsa_score_groups(ix, d_proj, cache, 0, R, d_got, stride, p, nullptr, 0, true, &L);
  const std::vector<uint8_t> got = dsa_bytes(d_got, cells * 4);

  bool cells_ok = true;
  for (int r = 0; r < R; ++r)
    for (int s = 0; s < stride; ++s) {
      const int n = position + r + 1;
      cells_ok = cells_ok && dsa_is_sentinel(got, size_t(r) * stride + s) == (n <= keep || s >= n);
    }
  dsa_check(cells_ok, tag + ": every score written, no other cell");
  if (check) {
    Vec keys8(c.keys.size()), key_norm(positions);
    for (int s = 0; s < positions; ++s) {
      dsa_round_key(&c.keys[size_t(s) * D], D, &keys8[size_t(s) * D]);
      for (int d = 0; d < D; ++d) key_norm[s] += keys8[size_t(s) * D + d] * keys8[size_t(s) * D + d];
      key_norm[s] = std::sqrt(key_norm[s]);
    }
    double worst = 0;
    for (int r = 0; r < R; ++r) {
      const int n = position + r + 1;
      if (n <= keep) continue;
      Vec q8(size_t(Q) * D), wr(Q);
      double weighed = 0;
      for (int q = 0; q < Q; ++q) {
        dsa_round_query(&c.proj[(size_t(r) * (Q + 1) + q) * D], D, &q8[size_t(q) * D]);
        wr[q] = c.w[size_t(r) * Q + q] * ix.w_scale;
        double n2 = 0;
        for (int d = 0; d < D; ++d) n2 += q8[size_t(q) * D + d] * q8[size_t(q) * D + d];
        weighed += std::fabs(wr[q]) * std::sqrt(n2);
      }
      for (int s = 0; s < n; ++s) {
        const double want = ops::dsa_score(q8.data(), wr.data(), &keys8[size_t(s) * D], Q, D);
        const double g = dsa_float_at(got, size_t(r) * stride + s);
        worst = std::max(worst, std::isfinite(g) ? std::fabs(g - want) / (weighed * key_norm[s] / 256 + 1e-30)
                                                 : INFINITY);
      }
    }
    char what[64];
    std::snprintf(what, sizeof(what), ": vs ops::dsa_score, %.3f (limit 1)", worst);
    dsa_check(worst <= 1.0, tag + what);
  }

  std::string differ;
  auto same = [&](const char* how) {
    if (dsa_bytes(d_alt, cells * 4) != got && differ.empty()) differ = std::string(": first ") + how;
  };
  dsa_sentinel(d_alt, cells);
  const int cuts[] = {0, 17, 50, R};
  for (int i = 0; i < 3; ++i) {  // a pass of its own: its rows, their weights and its position
    DevParams* at = params(position + cuts[i]);
    SparseIndex part = ix;
    part.w = d_w + size_t(cuts[i]) * Q;
    qsa_score_groups(part, d_proj + size_t(cuts[i]) * (Q + 1) * D, cache, 0, cuts[i + 1] - cuts[i],
                     d_alt + size_t(cuts[i]) * stride, stride, at, nullptr, 0, true, &L);
    CK(cudaDeviceSynchronize());
    CK(cudaFree(at));
  }
  same("in passes split at 17 and 50");
  for (const int tile : {23, 1}) {
    dsa_sentinel(d_alt, cells);
    for (int r = 0; r < R; r += tile)
      qsa_score_groups(ix, d_proj, cache, r, std::min(tile, R - r), d_alt + size_t(r) * stride, stride, p, nullptr, 0,
                       true, &L);
    same(tile == 1 ? "a row alone" : "23 rows at a time");
  }
  dsa_check(differ.empty(), tag + ": split passes, launches of 23 rows, a row alone: the same bits" + differ);

  std::vector<float> scores(cells);
  std::memcpy(scores.data(), got.data(), got.size());
  const std::vector<int> want = dsa_want(scores, R, stride, position, keep);
  int* d_selected = dev<int>(size_t(R) * keep);
  auto selected = [&](bool fp8, int tile) {
    const std::vector<int> none(size_t(R) * keep, -1);
    CK(cuda_copy(d_selected, none.data(), none.size() * sizeof(int), cudaMemcpyHostToDevice));
    // Lend the old scores, enough to convert all keys at R, too little at 7. A nonzero first row for the
    // converted run: the last tile is padded at position + first + n, even when stride is longer.
    const int split = fp8 && tile == R ? 17 : R;
    for (int first = 0; first < R;) {
      const int n = first ? R - first : split;
      qsa_score_and_select(ix, d_proj, cache, first, n, d_alt, stride, d_selected + size_t(first) * keep, p, nullptr, 0,
                           true, nullptr, fp8 ? &L : &TL, tile, tile == 1 ? nullptr : d_got,
                           size_t(tile) * stride * sizeof(float));
      first += n;
    }
    return down_i(d_selected, size_t(R) * keep);
  };
  for (const int tile : {R, 7, 1})
    dsa_check(selected(true, tile) == want,
              tag + ": selected with " + std::to_string(tile) + " rows of scores = qsa_positions of the scores");
  if (overlap > 0) {
    const std::vector<int> exact = selected(false, R);
    size_t both = 0, all = 0;
    for (int r = 0; r < R; ++r) {
      if (position + r + 1 <= keep) continue;
      std::vector<int> common;
      const auto a = want.begin() + size_t(r) * keep, b = exact.begin() + size_t(r) * keep;
      std::set_intersection(a, a + keep, b, b + keep, std::back_inserter(common));
      both += common.size(), all += size_t(keep);
    }
    char what[96];
    std::snprintf(what, sizeof(what), ": %.2f%% of the float32 scorer's keys (at least %.0f%%)",
                  100.0 * double(both) / double(all), 100.0 * overlap);
    dsa_check(double(both) >= overlap * double(all), tag + what);
  }
  dsa_free(cache);
  for (void* ptr : std::initializer_list<void*>{d_proj, d_w, d_got, d_alt, d_selected, p}) CK(cudaFree(ptr));
}

// Under flash_fp8: random and peaked keys at both head counts, rows on either side of `keep` positions, the bitmap's
// second window (past 131,072 positions), and the selections whose sample misleads: every score equal, and every
// sampled key above or below the others (the lists too short and too long: k_dsa_fp8_rescan's rows).
void test_dsa_fp8() {
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, 0));
  if (prop.major * 10 + prop.minor < 89 || compiled_arch() < 89) return;
  std::printf("dsa_fp8\n");
  const bool eight = kernels_fit(kEveryKernel, "dsa_fp8, 8 heads");
  for (const int heads : {4, 8}) {
    if (heads == 8 && !eight) continue;
    dsa_fp8(DsaKeys::kRandom, heads, 3000, 256, true, 0.93);
    dsa_fp8(DsaKeys::kRandom, heads, 2100, 2048, true, 0.93);
    dsa_fp8(DsaKeys::kRandom, heads, 2100, 2048, false, 0.93, 20001);
    dsa_fp8(DsaKeys::kPeaked, heads, 70003, 2048, false, 0.93);
  }
  dsa_fp8(DsaKeys::kRandom, 4, 140001, 2048, false, 0.93);
  dsa_fp8(DsaKeys::kEqual, 4, 70003, 2048, false, 0);
  dsa_fp8(DsaKeys::kSampledHigh, 4, 70003, 2048, false, 0);
  dsa_fp8(DsaKeys::kSampledLow, 4, 140001, 2048, false, 0);
  if (eight) dsa_fp8(DsaKeys::kSampledLow, 8, 140001, 2048, false, 0);
}

// q's rows [rows][nh][hd] over one K/V head as float64 attends: row r at position `first` + r over the positions
// `at(r)` gives it (ascending), K and V [positions][hd] as the cache holds them.
template <class At>
static Vec dsa_attend(const Vec& q, const Vec& K, const Vec& V, int rows, int nh, int hd, double scale, At at) {
  Vec out(q.size(), 0.0);
  for (int r = 0; r < rows; ++r) {
    const std::vector<int> pos = at(r);
    Vec k(pos.size() * size_t(hd)), v(pos.size() * size_t(hd));
    for (size_t i = 0; i < pos.size(); ++i) {
      std::copy_n(&K[size_t(pos[i]) * hd], hd, &k[i * hd]);
      std::copy_n(&V[size_t(pos[i]) * hd], hd, &v[i * hd]);
    }
    for (int h = 0; h < nh; ++h)
      ops::attend(&q[(size_t(r) * nh + h) * hd], k.data(), v.data(), int(pos.size()), 1, hd, 0, scale,
                  &out[(size_t(r) * nh + h) * hd]);
  }
  return out;
}

static std::vector<int> dsa_upto(int p) {
  std::vector<int> all(size_t(p) + 1);
  for (int i = 0; i <= p; ++i) all[size_t(i)] = i;
  return all;
}

// NemoChonk's attention without its indexer: 16 and 32 query heads over one K/V head of 256, no rotary, scale 1/16,
// binary16 K/V, through attention() as attn_layer runs it (a round: one binary16 part at G > 4; a pass of more rows
// than a round's: the tensor-core flash kernels), rows 1, 4, 16, 37 and 300 after 240 positions against ops::attend.  A
// round's rows each alone give the same bits (R); a pass split in two passes the same bits (K).
void test_attention_mqa256() {
  std::printf("attention_mqa256\n");
  constexpr int hd = 256, nkv = 1, ctx = 240, kMaxRows = 300;
  const float scale = 1.f / 16.f;
  for (const int nh : {16, 32}) {
    seed("attention_mqa256", nh);
    const int cap = ctx + kMaxRows + 16;
    Vec K = randv(size_t(cap) * hd), V = randv(size_t(cap) * hd);
    round_f16(K);
    round_f16(V);
    kv16 *dK = up_f16(K), *dV = up_f16(V);
    const KvRef kv{dK, dV, nullptr, nullptr};
    const int splits = round_splits(opts(TL), nh, nkv, hd);
    float* part = dev<float>(attention_partial_floats(FLYX_MAX_ROWS, nh, hd, splits));
    for (const int rows : {1, 4, 16, 37, 300}) {
      const bool pass = rows > FLYX_MAX_ROWS;
      const size_t row = size_t(nh) * hd;
      const Vec q = dsa_f32(randv(size_t(rows) * row));
      float *dq = up(q), *out = dev<float>(q.size());
      attention(dq, kv, nh, nkv, hd, rows, true, 0, scale, params(ctx), nullptr, 0, out, nh * hd, part, splits, TL);
      const Vec got = down(out, q.size());
      const Vec want = dsa_attend(q, K, V, rows, nh, hd, 1.0 / 16, [&](int r) { return dsa_upto(ctx + r); });
      const std::string tag =
          std::to_string(nh) + " / 1 x 256, " + std::to_string(rows) + (rows > 1 ? " rows" : " row");
      expect("MQA " + tag + (pass ? " (a pass)" : " (a round)"), got, want, 3e-3);
      Vec again(q.size());
      if (!pass && rows > 1) {
        float* one = dev<float>(row);
        for (int r = 0; r < rows; ++r) {
          attention(dq + r * row, kv, nh, nkv, hd, 1, true, 0, scale, params(ctx + r), nullptr, 0, one, nh * hd, part,
                    splits, TL);
          const Vec v = down(one, row);
          std::copy(v.begin(), v.end(), again.begin() + std::ptrdiff_t(r * row));
        }
        expect("MQA " + tag + ": each row alone, the same bits", again, got, 0);
        CK(cudaFree(one));
      } else if (pass) {
        const int cut = rows == 37 ? 17 : 100;  // both parts passes (more rows than a round's)
        float* split = dev<float>(q.size());
        attention(dq, kv, nh, nkv, hd, cut, true, 0, scale, params(ctx), nullptr, 0, split, nh * hd, part, splits, TL);
        attention(dq + cut * row, kv, nh, nkv, hd, rows - cut, true, 0, scale, params(ctx + cut), nullptr, 0,
                  split + cut * row, nh * hd, part, splits, TL);
        expect("MQA " + tag + ": passes of " + std::to_string(cut) + " and " + std::to_string(rows - cut) +
                   " rows, the same bits",
               down(split, q.size()), got, 0);
        CK(cudaFree(split));
      }
      CK(cudaFree(dq));
      CK(cudaFree(out));
    }
    for (void* ptr : std::initializer_list<void*>{dK, dV, part}) CK(cudaFree(ptr));
  }
}

// A DSA layer's rows at NemoChonk's attention: nh query heads over one K/V head of 256 (binary16, every position), an
// indexer of Q heads of 128 keeping `keep`, the prefix's index keys (binary16) straight into the cache; the rows'
// indexer queries ([rows][(Q + 1) 128], their key part NaN: a DSA row's key is read apart), head weights [rows][ldw],
// projected keys [rows][ldk] (index_k's rows in w_in, as attn_layer reads them) and attention queries.
struct DsaLayer {
  static constexpr int kHd = 256, kDim = 128, kRing = 1024;
  int nh = 0, Q = 0, keep = 0, base = 0, rows = 0, cap = 0, ldw = 0, ldk = 0;
  Vec K, V, queries, w, keys, q;
  kv16 *dK = nullptr, *dV = nullptr;
  float *kw = nullptr, *kb = nullptr, *proj = nullptr, *dw = nullptr, *dkey = nullptr, *dq = nullptr;
  IndexCache prefix{};  // the prefix's keys alone
  Vec kw_h, kb_h;

  DsaLayer(int nh_, int Q_, int keep_, int base_, int rows_) : nh(nh_), Q(Q_), keep(keep_), base(base_), rows(rows_) {
    cap = base + rows + 2;
    ldw = Q + 3;
    ldk = kDim + 37;
    K = randv(size_t(cap) * kHd);
    V = randv(size_t(cap) * kHd);
    round_f16(K);
    round_f16(V);
    dK = up_f16(K);
    dV = up_f16(V);
    kw_h = randv(kDim, 0.5);
    for (double& v : kw_h) v += 1.0;
    kb_h = randv(kDim, 0.25);
    kw = up(kw_h);
    kb = up(kb_h);
    queries = dsa_f32(randv(size_t(rows) * (Q + 1) * kDim));
    std::vector<float> packed = as_f32(queries);
    for (int r = 0; r < rows; ++r)
      for (int d = 0; d < kDim; ++d) packed[(size_t(r) * (Q + 1) + Q) * kDim + d] = std::nanf("");
    proj = dsa_upload(packed);
    w = dsa_f32(randv(size_t(rows) * ldw));
    dw = up(w);
    keys = dsa_f32(randv(size_t(rows) * ldk));
    dkey = up(keys);
    q = dsa_f32(randv(size_t(rows) * nh * kHd));
    dq = up(q);
    prefix = dsa_cache(cap, kRing, kDim, kIndexFp16);
    dsa_random_keys(prefix, base, kDim);
  }
  ~DsaLayer() {
    dsa_free(prefix);
    for (void* p : std::initializer_list<void*>{dK, dV, kw, kb, proj, dw, dkey, dq}) CK(cudaFree(p));
  }
  int width() const { return (Q + 1) * kDim; }
  size_t row() const { return size_t(nh) * kHd; }
  // A cache holding the prefix's keys.
  IndexCache cache() const {
    IndexCache c = dsa_cache(cap, kRing, kDim, kIndexFp16);
    CK(cuda_copy(c.groups, prefix.groups, size_t(base) * kDim * 2, cudaMemcpyDeviceToDevice));
    return c;
  }
  SparseIndex index() const {
    SparseIndex ix = dsa_index(kDim, Q, keep, kw, kb, 16);
    ix.w = dw;
    ix.ldw = ldw;
    ix.key = dkey;
    ix.ldk = ldk;
    return ix;
  }
};

// indexed_attention on the layer's rows [first, first + n) at their positions, as attn_layer runs it: one score tile
// (scores [n][stride], selected [n][keep]); prefill_tc a wide pass's kernels, else a round's.
static void dsa_run(const DsaLayer& L, const IndexCache& c, KvRef kv, int first, int n, bool prefill_tc,
                    const TreeRows* tree, float* out, float* scores, int stride, int* selected) {
  SparseIndex ix = L.index();
  ix.w += size_t(first) * L.ldw;
  ix.key += size_t(first) * L.ldk;
  float* part = dev<float>(attention_partial_floats(std::min(n, FLYX_MAX_ROWS), L.nh, DsaLayer::kHd, kQsaDecodeSplits));
  void* scratch = dev<uint8_t>(qsa_select_scratch_bytes(FLYX_MAX_ROWS, L.keep));
  DevParams* p = params(L.base + first);
  indexed_attention(ix, L.proj + size_t(first) * L.width(), c, scores, stride, selected, L.dq + first * L.row(), kv,
                    L.nh, 1, DsaLayer::kHd, nullptr, 0, out, n, p, tree, 0, n, part,
                    prefill_tc ? 1 : kQsaDecodeSplits, prefill_tc, scratch);
  CK(cudaDeviceSynchronize());
  for (void* ptr : std::initializer_list<void*>{part, scratch, p}) CK(cudaFree(ptr));
}

// The layer's rows [0, rows) in one call against float64: their keys (ops::dsa_key of the projected keys, within a
// binary16 step), scores (ops::dsa_score over the device's keys and weights), selection (ops::qsa_positions of the
// device's scores; of float64's too) and outputs (ops::attend over that selection); then each row alone (rounds: R)
// or the pass split in two (K), the same bits.
static void dsa_attention_rows(int nh, int Q, int keep, int base, int rows, bool prefill_tc) {
  seed("dsa_attention", nh, Q, keep, base, rows, prefill_tc ? 1 : 0);
  const DsaLayer L(nh, Q, keep, base, rows);
  const int D = DsaLayer::kDim, hd = DsaLayer::kHd, positions = base + rows, stride = positions + 1;
  const KvRef kv{L.dK, L.dV, nullptr, nullptr};
  const IndexCache c = L.cache();
  float *out = dev<float>(size_t(rows) * L.row()), *scores = dev<float>(size_t(rows) * stride);
  int* selected = dev<int>(size_t(rows) * keep);
  dsa_run(L, c, kv, 0, rows, prefill_tc, nullptr, out, scores, stride, selected);
  const Vec got = down(out, size_t(rows) * L.row());
  const std::vector<uint8_t> groups = dsa_bytes(c.groups, size_t(positions) * D * 2);
  const std::vector<uint8_t> score_bytes = dsa_bytes(scores, size_t(rows) * stride * 4);
  const std::vector<int> sel = down_i(selected, size_t(rows) * keep);
  const std::string tag = std::to_string(nh) + " / 1 x 256, " + std::to_string(Q) + " x 128 keeping " +
                          std::to_string(keep) + ", " + std::to_string(rows) + " rows after " + std::to_string(base) +
                          (prefill_tc ? " (a pass)" : " (a round)");
  // keys
  Vec got_keys, want_keys(size_t(rows) * D);
  for (int r = 0; r < rows; ++r) {
    Vec k(static_cast<size_t>(D));
    for (int d = 0; d < D; ++d) k[size_t(d)] = L.keys[size_t(r) * L.ldk + d];
    ops::dsa_key(k.data(), L.kw_h.data(), L.kb_h.data(), 1e-5, D, 16, &want_keys[size_t(r) * D]);
    for (int d = 0; d < D; ++d) got_keys.push_back(dsa_cached(groups, kIndexFp16, D, base + r, d));
  }
  expect("DSA keys, " + tag, got_keys, want_keys, 2e-3);
  // scores, selection, outputs
  const float w_scale = float(1.0 / std::sqrt(double(D) * Q));
  Vec got_scores, want_scores;
  std::vector<std::vector<int>> picks(static_cast<size_t>(rows));
  int other = 0, wrong = 0;
  for (int r = 0; r < rows; ++r) {
    const int p = base + r;
    Vec wr(static_cast<size_t>(Q)), dev_scores(size_t(p) + 1), ref_scores(size_t(p) + 1),
        key(static_cast<size_t>(D));
    for (int h = 0; h < Q; ++h) wr[size_t(h)] = double(float(L.w[size_t(r) * L.ldw + h]) * w_scale);
    for (int s = 0; s <= p; ++s) {
      for (int d = 0; d < D; ++d) key[size_t(d)] = dsa_cached(groups, kIndexFp16, D, s, d);
      ref_scores[size_t(s)] = ops::dsa_score(&L.queries[size_t(r) * (Q + 1) * D], wr.data(), key.data(), Q, D);
      dev_scores[size_t(s)] = dsa_float_at(score_bytes, size_t(r) * stride + s);
      if (p + 1 > keep) got_scores.push_back(dev_scores[size_t(s)]), want_scores.push_back(ref_scores[size_t(s)]);
    }
    picks[size_t(r)] = p + 1 <= keep ? dsa_upto(p) : ops::qsa_positions(dev_scores, p + 1, 1, keep);
    if (p + 1 > keep && ops::qsa_positions(ref_scores, p + 1, 1, keep) != picks[size_t(r)]) ++other;
    for (size_t i = 0; i < picks[size_t(r)].size(); ++i) wrong += sel[size_t(r) * keep + i] != picks[size_t(r)][i];
  }
  if (!want_scores.empty()) expect("DSA scores, " + tag, got_scores, want_scores, 2e-6);
  dsa_check(wrong == 0 && other == 0, "DSA selection, " + tag + ": every position up to " + std::to_string(keep) +
                                          ", then the best by the scores (" + std::to_string(wrong) +
                                          " differ; float64's scores " + std::to_string(other) + " rows apart)");
  const Vec want = dsa_attend(L.q, L.K, L.V, rows, nh, hd, 1.0 / 16, [&](int r) { return picks[size_t(r)]; });
  expect("DSA selected attention, " + tag, got, want, prefill_tc ? 3e-3 : 2e-6);
  // R: a round's rows each alone (the rows before it cached); K: a pass in two passes of more than a round's rows
  float* again = dev<float>(size_t(rows) * L.row());
  if (!prefill_tc) {
    IndexCache one = L.cache();
    CK(cuda_copy(one.groups, c.groups, size_t(positions) * D * 2, cudaMemcpyDeviceToDevice));
    for (int r = 0; r < rows; ++r)
      dsa_run(L, one, kv, r, 1, false, nullptr, again + r * L.row(), scores, stride, selected);
    dsa_free(one);
    expect("DSA selected attention, " + tag + ": each row alone, the same bits", down(again, got.size()), got, 0);
  } else {
    const int cut = rows == 37 ? 17 : rows / 3;  // both passes of more rows than a round's
    IndexCache two = L.cache();
    dsa_run(L, two, kv, 0, cut, true, nullptr, again, scores, stride, selected);
    dsa_run(L, two, kv, cut, rows - cut, true, nullptr, again + cut * L.row(), scores, stride, selected);
    dsa_free(two);
    expect("DSA selected attention, " + tag + ": passes of " + std::to_string(cut) + " and " +
               std::to_string(rows - cut) + " rows, the same bits",
           down(again, got.size()), got, 0);
  }
  IndexCache cc = c;
  dsa_free(cc);
  for (void* ptr : std::initializer_list<void*>{out, scores, selected, again}) CK(cudaFree(ptr));
}

// A round's draft tree (R rows): each row's output the bits its path gives as a chain (the rows before it at their
// depths), its keys read from the raw ring; then compact_index on the deepest row's path caches the bits the chain
// caches, and a row after it selects and attends as after the chain.
static void dsa_attention_tree(int nh, int Q, int keep, int base, int R) {
  seed("dsa_attention tree", nh, Q, keep, base, R);
  const DsaLayer L(nh, Q, keep, base, R + 1);  // row R: the one after the accepted path
  const int D = DsaLayer::kDim, hd = DsaLayer::kHd, stride = L.cap + 1;
  TreeRows tree{};
  tree.n = R;
  for (int r = 1; r < R; ++r) {
    std::uniform_int_distribution<int> parent_of(std::max(0, r - 3), r - 1);
    const int parent = parent_of(rng);
    tree.depth[r] = tree.depth[parent] + 1;
    for (int d = 0; d < tree.depth[r]; ++d) tree.path[r][d] = tree.path[parent][d];
    tree.path[r][tree.depth[r]] = (unsigned char)r;
  }
  int deep = 0;
  for (int r = 0; r < R; ++r)
    if (tree.depth[r] > tree.depth[deep]) deep = r;
  TreeRows* d_tree = dsa_upload(std::vector<TreeRows>{tree});
  const KvRef kv{L.dK, L.dV, nullptr, nullptr};
  IndexCache tc = L.cache();
  float *out = dev<float>(size_t(R + 1) * L.row()), *scores = dev<float>(size_t(R + 1) * stride);
  int* selected = dev<int>(size_t(R + 1) * keep);
  dsa_run(L, tc, kv, 0, R, false, d_tree, out, scores, stride, selected);
  const Vec tree_out = down(out, size_t(R) * L.row());
  int bad = 0;
  std::vector<uint8_t> deep_groups;
  for (int r = 0; r < R; ++r) {
    const int depth = tree.depth[r];
    // the chain's inputs: rows gathered along the path into buffers of their own
    std::vector<float> proj_rows, w_rows, key_rows;
    for (int d = 0; d <= depth; ++d) {
      const int src = tree.path[r][d];
      const std::vector<float> pr = as_f32(Vec(L.queries.begin() + std::ptrdiff_t(size_t(src) * L.width()),
                                               L.queries.begin() + std::ptrdiff_t(size_t(src + 1) * L.width())));
      proj_rows.insert(proj_rows.end(), pr.begin(), pr.end());
      for (int i = 0; i < L.ldw; ++i) w_rows.push_back(float(L.w[size_t(src) * L.ldw + i]));
      for (int i = 0; i < L.ldk; ++i) key_rows.push_back(float(L.keys[size_t(src) * L.ldk + i]));
    }
    Vec K = L.K, V = L.V, q(size_t(depth + 1) * L.row());
    for (int d = 0; d <= depth; ++d) {
      const int src = tree.path[r][d];
      std::copy_n(&L.K[size_t(base + src) * hd], hd, &K[size_t(base + d) * hd]);
      std::copy_n(&L.V[size_t(base + src) * hd], hd, &V[size_t(base + d) * hd]);
      std::copy_n(&L.q[size_t(src) * L.row()], L.row(), &q[size_t(d) * L.row()]);
    }
    kv16 *cK = up_f16(K), *cV = up_f16(V);
    float *cproj = dsa_upload(proj_rows), *cw = dsa_upload(w_rows), *ckey = dsa_upload(key_rows), *cq = up(q);
    float* cout = dev<float>(size_t(depth + 1) * L.row());
    IndexCache lc = L.cache();
    SparseIndex ix = L.index();
    ix.w = cw;
    ix.key = ckey;
    float* part = dev<float>(attention_partial_floats(FLYX_MAX_ROWS, nh, hd, kQsaDecodeSplits));
    DevParams* p = params(base);
    indexed_attention(ix, cproj, lc, scores, stride, selected, cq, KvRef{cK, cV, nullptr, nullptr}, nh, 1, hd, nullptr,
                      0, cout, depth + 1, p, nullptr, 0, depth + 1, part, kQsaDecodeSplits, false, nullptr);
    const Vec row_out = down(cout + size_t(depth) * L.row(), L.row());
    if (std::memcmp(row_out.data(), &tree_out[size_t(r) * L.row()], L.row() * sizeof(double)) != 0) ++bad;
    if (r == deep) {
      deep_groups = dsa_bytes(lc.groups, size_t(base + depth + 1) * D * 2);
      // the row after the path, on the chain's cache and K/V: its own key at base + depth + 1
      float* next = dev<float>(L.row());
      SparseIndex nx = L.index();
      nx.w += size_t(R) * L.ldw;
      nx.key += size_t(R) * L.ldk;
      DevParams* pn = params(base + depth + 1);
      IndexCache chain_next = lc;
      indexed_attention(nx, L.proj + size_t(R) * L.width(), chain_next, scores, stride, selected, L.dq + R * L.row(),
                        KvRef{cK, cV, nullptr, nullptr}, nh, 1, hd, nullptr, 0, next, 1, pn, nullptr, 0, 1, part,
                        kQsaDecodeSplits, false, nullptr);
      const Vec after_chain = down(next, L.row());
      // compact_index: the deepest row's path accepted
      TreeRows taken = tree;
      taken.n_taken = depth;
      for (int d = 0; d <= depth; ++d) taken.taken[d] = tree.path[deep][d];
      TreeRows* d_taken = dsa_upload(std::vector<TreeRows>{taken});
      DevParams pc{};
      pc.position = base + depth + 1;
      pc.start = base;
      DevParams* d_pc = dsa_upload(std::vector<DevParams>{pc});
      compact_index(L.index(), tc, d_pc, d_taken, 0);
      const std::vector<uint8_t> compacted = dsa_bytes(tc.groups, size_t(base + depth + 1) * D * 2);
      dsa_check(compacted == deep_groups, "DSA compact_index, " + std::to_string(nh) + " / 1 x 256: the accepted " +
                                              std::to_string(depth + 1) + " rows' keys cached as their chain's");
      indexed_attention(nx, L.proj + size_t(R) * L.width(), tc, scores, stride, selected, L.dq + R * L.row(),
                        KvRef{cK, cV, nullptr, nullptr}, nh, 1, hd, nullptr, 0, next, 1, pn, nullptr, 0, 1, part,
                        kQsaDecodeSplits, false, nullptr);
      expect("DSA after compact_index: the next row as after the chain, the same bits", down(next, L.row()),
             after_chain, 0);
      for (void* ptr : std::initializer_list<void*>{next, pn, d_taken, d_pc}) CK(cudaFree(ptr));
    }
    dsa_free(lc);
    for (void* ptr : std::initializer_list<void*>{cK, cV, cproj, cw, ckey, cq, cout, part, p}) CK(cudaFree(ptr));
  }
  dsa_check(bad == 0, "DSA tree rows, " + std::to_string(nh) + " / 1 x 256, " + std::to_string(R) + " rows to depth " +
                          std::to_string(tree.depth[deep]) + ": each the bits of its path as a chain (" +
                          std::to_string(bad) + " differ)");
  dsa_free(tc);
  for (void* ptr : std::initializer_list<void*>{d_tree, out, scores, selected}) CK(cudaFree(ptr));
}

// Two tiles large enough to lend their output for packed keys. The second must leave the first tile's
// attention intact. Compare with smaller tiles that cannot lend their output, all on a non-default stream.
static void dsa_lent_output() {
  constexpr int rows = 288, base = 16384, stride = base + rows + 2, tile = 48;
  seed("dsa_lent_output", rows, base);
  const DsaLayer layer(16, 4, 128, base, rows);
  const KvRef kv{layer.dK, layer.dV, nullptr, nullptr};
  IndexCache cache = layer.cache();
  DevParams* p = params(base);
  float* scores = dev<float>(size_t(tile) * stride);
  int* selected = dev<int>(size_t(rows) * layer.keep);
  const size_t values = rows * layer.row();
  float* out = dev<float>(values);
  KernelOptions ko = opts(TL);
  ko.flash_fp8 = true;
  Launch l = TL;
  l.opt = &ko;
  CK(cudaStreamCreateWithFlags(&l.st, cudaStreamNonBlocking));
  CK(cudaDeviceSynchronize());  // inputs uploaded on the default stream
  auto run = [&](int attend_tile) {
    indexed_attention(layer.index(), layer.proj, cache, scores, stride, selected, layer.dq, kv, layer.nh, 1,
                      DsaLayer::kHd, nullptr, 0, out, rows, p, nullptr, l.st, tile, nullptr, 1, true, nullptr,
                      nullptr, 0, attend_tile, &l);
    CK(cudaStreamSynchronize(l.st));
    return dsa_bytes(out, values * sizeof(float));
  };
  const auto expected = run(tile);
  CK(cudaMemsetAsync(out, 0xff, values * sizeof(float), l.st));
  dsa_check(run(rows / 2) == expected, "DSA packed keys leave earlier attention tiles intact");
  CK(cudaStreamDestroy(l.st));
  for (void* ptr : std::initializer_list<void*>{out, scores, selected, p}) CK(cudaFree(ptr));
  dsa_free(cache);
}

// indexed_attention in DSA mode at NemoChonk's shapes (16 / 1 x 256 with 4 x 128, 32 / 1 x 256 with 8 x 128): a round's
// rows and a prompt pass's across the dense-to-sparse boundary and past it, tree rows, and compact_index.
void test_dsa_attention() {
  std::printf("dsa_attention\n");
  dsa_attention_rows(16, 4, 64, 56, 16, false);    // rows 0..7 every position, 8..15 the best 64
  dsa_attention_rows(32, 8, 256, 400, 5, false);   // decode splits (4)
  dsa_attention_rows(16, 4, 64, 40, 300, true);    // a pass across the boundary
  dsa_attention_rows(32, 8, 128, 200, 37, true);
  dsa_attention_tree(16, 4, 32, 100, 8);
  dsa_attention_tree(32, 8, 64, 150, 12);
  if (compiled_arch() >= 89) dsa_lent_output();
}

// An MTP layer's context keys (params_at, then index_keys with the keys read apart from the queries): row r's key goes
// a position before its row's, counted from the pass's position or from the start its round recorded, none before
// position 0, and none at all after a round that did nothing (skip_if_noop).  Each against the rows written one at a
// time at their own positions, over cleared caches: the cache and the raw ring bit for bit.
void test_dsa_context() {
  std::printf("dsa_context\n");
  constexpr int D = 128, Q = 4, R = 20, kRing = 64, kPositions = 80, ld = D + 5;
  seed("dsa_context", D, R);
  float *d_kw = up(randv(size_t(D), 0.5)), *d_kb = up(randv(size_t(D), 0.25)), *d_keys = up(randv(size_t(R) * ld));
  SparseIndex ix = dsa_index(D, Q, 16, d_kw, d_kb, 16);
  ix.ldk = ld;
  const size_t gbytes = size_t(kPositions) * D * dsa_key_bytes(kIndexFp16), rbytes = size_t(kRing) * (D + 3) * 4;
  struct Case {
    const char* what;
    int position, start, noop, sel;
    bool skip_if_noop;
    int first;  // row 0's position
  };
  const Case cases[] = {{"a pass from position 0", 0, 17, 0, kPosPosition, false, -1},
                        {"a pass from position 32", 32, 17, 1, kPosPosition, false, 31},
                        {"a round from its start", 43, 40, 0, kPosStart, true, 39},
                        {"a round that did nothing", 43, 40, 1, kPosStart, true, -R}};
  DevParams *p = dev<DevParams>(1), *at = dev<DevParams>(1);
  for (const Case& c : cases) {
    IndexCache cache[2] = {dsa_cache(kPositions, kRing, D, kIndexFp16), dsa_cache(kPositions, kRing, D, kIndexFp16)};
    for (const IndexCache& k : cache) {
      CK(cudaMemset(k.groups, 0, gbytes));
      CK(cudaMemset(k.raw, 0, rbytes));
    }
    DevParams h{};
    h.position = c.position, h.start = c.start, h.noop = c.noop;
    CK(cuda_copy(p, &h, sizeof(h), cudaMemcpyHostToDevice));
    params_at(p, at, -1, 0, c.sel, c.skip_if_noop);
    ix.key = d_keys;
    index_keys(ix, nullptr, cache[0], R, at, 0);
    CK(cudaDeviceSynchronize());
    for (int r = std::max(0, -c.first); r < R; ++r) {
      DevParams own{};
      own.position = c.first + r;
      CK(cuda_copy(at, &own, sizeof(own), cudaMemcpyHostToDevice));
      ix.key = d_keys + size_t(r) * ld;
      index_keys(ix, nullptr, cache[1], 1, at, 0);
      CK(cudaDeviceSynchronize());
    }
    dsa_check(dsa_bytes(cache[0].groups, gbytes) == dsa_bytes(cache[1].groups, gbytes) &&
                  dsa_bytes(cache[0].raw, rbytes) == dsa_bytes(cache[1].raw, rbytes),
              std::string("context keys, ") + c.what + ": each row's a position before it");
    for (IndexCache& k : cache) dsa_free(k);
  }
  for (void* ptr : std::initializer_list<void*>{d_kw, d_kb, d_keys, p, at}) CK(cudaFree(ptr));
}

}  // namespace flyx::optest
