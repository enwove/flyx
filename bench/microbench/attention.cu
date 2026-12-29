// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Attention and recurrences: rounds and prefill passes over a cache on the device, in host memory, indexed or in
// strata, and gated delta nets.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/variants/attention_rows.h"
#include "bench/microbench/bench.cuh"

namespace flyx::bench {
namespace {

// Decode attention of one row over 8 layers' caches in a graph (2 layers' past 32K), by context length, against a
// streaming read of the same K/V bytes:
//   cuda_bench attn [NH [SPLITS [CTX [NKV HD]]]]
// NH query heads (16) over NKV KV heads (4) of HD (256), SPLITS the partials' slots (32; rounds run kRoundSplits).
// CTX: only the short-context part, 1 row (FLYX_BENCH_ROWS=R: R rows) at that context (its last launch is the one a
// profiler takes).
void bench_attn(int argc, char** argv) {
  const int nh = argc > 2 ? std::atoi(argv[2]) : 16, splits = argc > 3 ? std::atoi(argv[3]) : 32;
  const int only_ctx = argc > 4 ? std::atoi(argv[4]) : 0;
  const int nkv = argc > 5 ? std::atoi(argv[5]) : 4, hd = argc > 6 ? std::atoi(argv[6]) : 256;
  header();
  // FLYX_BENCH_ROWS_MMA=0: rounds' rows on the float32 kernels (head dim 512: the per-head one) at every length
  if (const char* e = std::getenv("FLYX_BENCH_ROWS_MMA")) g_bench_opts.rows_mma = std::string(e) != "0";
  // FLYX_BENCH_WINDOW=W: the short contexts' rows over their last W keys alone (a sliding-window layer's)
  const int window = std::getenv("FLYX_BENCH_WINDOW") ? std::atoi(std::getenv("FLYX_BENCH_WINDOW")) : 0;
  // FLYX_BENCH_FLUSH=0: the short contexts' caches left in L2 (no write between the layers)
  const bool flushes = !std::getenv("FLYX_BENCH_FLUSH") || std::atoi(std::getenv("FLYX_BENCH_FLUSH")) != 0;
  // FLYX_BENCH_KV=fp8 or nvfp4: the caches in that format, not binary16
  flyx::kv_storage::KvFormat kv_fmt = flyx::kv_storage::KvFormat::binary16;
  if (const char* e = std::getenv("FLYX_BENCH_KV")) {
    const std::string v = e;
    if (v == "fp8") kv_fmt = flyx::kv_storage::KvFormat::fp8;
    else if (v == "nvfp4") kv_fmt = flyx::kv_storage::KvFormat::nvfp4;
    else if (v != "16" && v != "fp16") {
      std::fprintf(stderr, "FLYX_BENCH_KV: expected 16, fp8, or nvfp4 (got %s)\n", e);
      std::exit(2);
    }
  }
  const bool kv_scaled = kv_fmt != flyx::kv_storage::KvFormat::binary16;
  const size_t kv_row = size_t(flyx::kv_storage::row_bytes(nkv, hd, kv_fmt));
  const char* kv_label = kv_fmt == flyx::kv_storage::KvFormat::nvfp4 ? "nvfp4"
                         : kv_fmt == flyx::kv_storage::KvFormat::fp8 ? "fp8"
                                                                     : "binary16";
  const int layers = 8;
  int sms = 0;
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  Buffers mem;
  unsigned* sink = mem.alloc<unsigned>(1);
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  float* q = mem.zeroed<float>(size_t(nh) * hd);
  float* out = mem.alloc<float>(size_t(nh) * hd);
  float* part = mem.alloc<float>(attention_partial_floats(1, nh, hd, splits));
  DevParams* P = mem.alloc<DevParams>(1);
  std::printf("decode attention (%s), us per layer (graph of %d) | K/V MB | attention GB/s | read GB/s\n", kv_label,
              layers);
  for (int ctx : {1024, 4096, 8192, 16384, 32768, 65536, 131072, 200000}) {
    if (only_ctx) break;
    const size_t plane_bytes = size_t(ctx) * kv_row;
    const size_t sc_bytes = kv_scaled ? size_t(ctx) * size_t(nkv) * sizeof(float) : 0;
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    if (4 * (plane_bytes + sc_bytes) > free_b) break;  // two layers' K and V
    const int ls = ctx > 32768 ? 2 : layers;
    Buffers caches;
    std::vector<KvRef> refs(ls);
    for (int i = 0; i < ls; ++i) {
      const int byte = kv_fmt == flyx::kv_storage::KvFormat::nvfp4 ? 0x38 : 0;
      refs[i].k = caches.filled<uint8_t>(plane_bytes, byte);
      refs[i].v = caches.filled<uint8_t>(plane_bytes, byte);
      if (kv_scaled) {
        refs[i].ks = caches.floats(size_t(ctx) * nkv, 19u + i, 0.01f, 0.02f);
        refs[i].vs = caches.floats(size_t(ctx) * nkv, 23u + i, 0.01f, 0.02f);
      }
      refs[i].fmt = kv_fmt;
    }
    DevParams hp{};
    hp.position = ctx - 1;  // the row at position ctx - 1 sees ctx keys
    CK(cudaMemcpy(P, &hp, sizeof(hp), cudaMemcpyHostToDevice));
    const double att = graph_us(st, [&] {
      for (int i = 0; i < layers; ++i)
        attention(q, refs[i % ls], nh, nkv, hd, 1, true, 0, 0.0625f, P, nullptr, 0, out, nh * hd, part, splits,
                  BL(st), 0);
    }, 20) / layers;
    const double rd = graph_us(st, [&] {
      for (int i = 0; i < layers; ++i) {
        k_read<<<sms * 8, 256, 0, st>>>(static_cast<const uint4*>(refs[i % ls].k), plane_bytes / 16, sink);
        k_read<<<sms * 8, 256, 0, st>>>(static_cast<const uint4*>(refs[i % ls].v), plane_bytes / 16, sink);
      }
    }, 20) / layers;
    const double mb = 2.0 * double(plane_bytes + sc_bytes) / 1e6;
    std::printf("  ctx %6d | %7.1f us | %7.1f | %5.0f | %5.0f\n", ctx, att, mb, mb * 1e3 / att, mb * 1e3 / rd);
  }
  // Short contexts as decoding meets them: the cache comes from DRAM (a 96 MB
  // write before each layer evicts the 48 MB L2, as the weights do in a
  // round); us per layer = (write + attention) - write alone.  Rows 1 (plain
  // decoding) and 4 (a verification round; FLYX_BENCH_ROWS=R: R, and with CTX the one run's rows, R a drafter's block).
  const char* rows_asked = std::getenv("FLYX_BENCH_ROWS");
  const int wide = rows_asked ? std::max(1, std::atoi(rows_asked)) : 4;
  const size_t flush_bytes = size_t(96) << 20;
  void* flush = mem.alloc<uint8_t>(flush_bytes);
  float* q4 = mem.floats(size_t(wide) * nh * hd, 29u, -1.f, 2.f);
  float* out4 = mem.alloc<float>(size_t(wide) * nh * hd);
  float* part4 = mem.alloc<float>(attention_partial_floats(wide, nh, hd, splits));
  std::printf("short contexts (%s), cache from DRAM: us per layer, rows 1 | rows %d\n", kv_label, wide);
  for (int ctx : {64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384}) {
    if (only_ctx) ctx = only_ctx;
    const size_t n = size_t(ctx) * nkv * hd;
    const size_t plane_bytes = size_t(ctx) * kv_row;
    Buffers caches;
    std::vector<KvRef> refs(layers);
    for (int i = 0; i < layers; ++i) {
      if (kv_scaled) {
        refs[i].k = caches.bytes(plane_bytes, 31u + i, 0x20, 0x40);
        refs[i].v = caches.bytes(plane_bytes, 37u + i, 0x20, 0x40);
        refs[i].ks = caches.floats(size_t(ctx) * nkv, 41u + i, 0.01f, 0.02f);
        refs[i].vs = caches.floats(size_t(ctx) * nkv, 43u + i, 0.01f, 0.02f);
      } else {
        refs[i].k = caches.kv16s(n, 31u + i, -1.f, 2.f);
        refs[i].v = caches.kv16s(n, 37u + i, -1.f, 2.f);
      }
      refs[i].fmt = kv_fmt;
    }
    DevParams hp{};
    hp.position = ctx - wide;  // the wider rows' last row sees ctx keys
    CK(cudaMemcpy(P, &hp, sizeof(hp), cudaMemcpyHostToDevice));
    const double base = !flushes ? 0. : graph_us(st, [&] {
      for (int i = 0; i < layers; ++i) CK(cudaMemsetAsync(flush, i, flush_bytes, st));
    }, 20) / layers;
    std::printf("  ctx %5d |", ctx);
    for (int rows : {1, wide}) {
      if (only_ctx && rows != (rows_asked ? wide : 1)) continue;
      const double t = graph_us(st, [&] {
        for (int i = 0; i < layers; ++i) {
          if (flushes) CK(cudaMemsetAsync(flush, i, flush_bytes, st));
          attention(q4, refs[i], nh, nkv, hd, rows, true, 0, 0.0625f, P, nullptr, 0, out4, nh * hd, part4, splits,
                    BL(st), 0, window);
        }
      }, 20) / layers;
      std::printf(" %6.1f us", t - base);
    }
    std::printf("\n");
    if (only_ctx) {  // the outputs' FNV-1a hash (rows 1 and the wider rows on the first layer's cache): builds compare
                     // their bits
      std::printf("  checksum");
      for (int rows : {1, wide}) {
        attention(q4, refs[0], nh, nkv, hd, rows, true, 0, 0.0625f, P, nullptr, 0, out4, nh * hd, part4, splits,
                  BL(st), 0, window);
        std::printf(" rows %d %016llx", rows,
                    static_cast<unsigned long long>(device_fnv1a(out4, size_t(rows) * nh * hd)));
      }
      std::printf("\n");
    }
    if (only_ctx) break;
  }
}

// A round's exact attention over an FP8 cache in page-locked host memory: `cuda_bench attnhost
// NH NKV CTX` (by default the 27B: 24 query heads over 4 KV heads, head dim 256, 116,999 positions).  For 1 to 16
// rows: the attention reading the cache from device memory, reading it from host memory over the bus, and the copy
// of its host memory to a device staging (kv_stage, 256 blocks, as an attention that waits for it); us and GB/s.
void bench_attn_host(int argc, char** argv) {
  header();
  const int nh = argc > 2 ? std::atoi(argv[2]) : 24, nkv = argc > 3 ? std::atoi(argv[3]) : 4, hd = 256;
  const int ctx = argc > 4 ? std::atoi(argv[4]) : 116999;
  const size_t bytes = size_t(ctx) * nkv * hd;  // of K, and of V
  const cudaStream_t st = 0;  // time_ms's
  Buffers mem;
  float* q = mem.floats(size_t(16) * nh * hd, 3u, -2.f, 4.f);
  float* out = mem.alloc<float>(size_t(16) * nh * hd);
  float* part = mem.alloc<float>(attention_partial_floats(16, nh, hd, 64));
  float* ks = mem.floats(size_t(ctx) * nkv, 5u, 0.01f, 0.02f);
  float* vs = mem.floats(size_t(ctx) * nkv, 7u, 0.01f, 0.02f);
  const int one = 0x38;  // e4m3 1.0
  uint8_t *Kd = mem.filled<uint8_t>(bytes, one), *Vd = mem.filled<uint8_t>(bytes, one);
  uint8_t *Ks = mem.filled<uint8_t>(bytes, one), *Vs = mem.filled<uint8_t>(bytes, one);
  uint8_t *Kh = mem.pinned<uint8_t>(bytes), *Vh = mem.pinned<uint8_t>(bytes);
  std::memset(Kh, one, bytes);
  std::memset(Vh, one, bytes);
  DevParams* P = mem.alloc<DevParams>(1);
  const double gb = 2.0 * bytes / 1e9;
  std::printf("round attention over %d positions (FP8, %d over %d heads): us | GB/s of K and V (%.2f GB)\n", ctx, nh,
              nkv, gb);
  std::printf("  rows | device memory   | host memory     | staging copy\n");
  for (int rows : {1, 4, 8, 16}) {
    DevParams hp{};
    hp.position = ctx - rows;
    CK(cudaMemcpy(P, &hp, sizeof(hp), cudaMemcpyHostToDevice));
    auto attn = [&](uint8_t* K, uint8_t* V) {
      return 1e3 * time_ms([&] {
        attention(q, KvRef{K, V, ks, vs}, nh, nkv, hd, rows, true, 0, 0.0625f, P, nullptr, 0, out, nh * hd, part, 64,
                  BL(st), 0);
      }, 10);
    };
    const double dev = attn(Kd, Vd), host = attn(Kh, Vh);
    const double copy = 1e3 * time_ms([&] {
      kv_stage(Kh, Ks, Vh, Vs, size_t(nkv) * hd, 0, ctx, P, 0, rows, kStageAll, 256, st);
    }, 10);
    std::printf("  %4d | %7.0f %6.1f  | %7.0f %6.1f  | %7.0f %6.1f\n", rows, dev, gb * 1e6 / dev, host, gb * 1e6 / host,
                copy, gb * 1e6 / copy);
  }
}

// A round's exact attention over an FP8 or NVFP4 cache in device memory, at the key splits the engine gives the shape
// on this GPU (round_splits): `cuda_bench attnround [NH NKV CTX [ROWS,... [HD]]]` (by default the 27B's 24 query heads
// over 4 KV heads of 256 dims at 260,000 positions, rounds of 1, 2, 4, 8 and 16 rows), random queries, keys, values and
// scales.  us (the median of five timings of ten rounds) and GB/s of K and V, and the outputs' FNV-1a hash, so that
// two builds compare their bits.  FLYX_BENCH_SPLITS=N: N splits instead; FLYX_BENCH_Q8=1: the queries in e4m3, on the
// FP8 tensor cores where they sum in float32 (the backend option rows_attention_q=fp8); FLYX_BENCH_KV=nvfp4: an NVFP4
// cache instead (its queries binary16); FLYX_BENCH_ATTN_CFG=NAME|sweep: force one rows_attention_cfg configuration or
// sweep every compiled configuration against default and verify bit-identical hashes.
int bench_attn_round(int argc, char** argv) {
  header();
  const int nh = argc > 2 ? std::atoi(argv[2]) : 24, nkv = argc > 3 ? std::atoi(argv[3]) : 4;
  const int ctx = argc > 4 ? std::atoi(argv[4]) : 260000;
  std::vector<int> row_list = {1, 2, 4, 8, 16};
  if (argc > 5) {
    row_list.clear();
    for (const char* p = argv[5]; *p;) {
      row_list.push_back(std::atoi(p));
      while (*p && *p != ',') ++p;
      if (*p == ',') ++p;
    }
  }
  const int hd = argc > 6 ? std::atoi(argv[6]) : 256;
  if (nkv <= 0 || nh < nkv || nh % nkv != 0 || !attention_head_dim(hd)) {
    std::fprintf(stderr, "attnround: invalid shape nh=%d nkv=%d hd=%d\n", nh, nkv, hd);
    std::exit(2);
  }
  int max_rows = 1;
  for (int r : row_list) {
    if (r <= 0 || r > ctx) {
      std::fprintf(stderr, "attnround: invalid rows=%d for ctx=%d\n", r, ctx);
      std::exit(2);
    }
    max_rows = std::max(max_rows, r);
  }
  const int splits = std::getenv("FLYX_BENCH_SPLITS") ? std::atoi(std::getenv("FLYX_BENCH_SPLITS"))
                                                      : round_splits(g_bench_opts, nh, nkv, hd);
  if (const char* e = std::getenv("FLYX_BENCH_Q8"); e && std::string(e) == "1") {
    if (!has_candidates("attnround with FLYX_BENCH_Q8=1")) std::exit(2);
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    g_bench_opts.rows_mma_q8 = true;
    g_bench_opts.fp8_mma = prop.major * 10 + prop.minor >= 90 && compiled_arch() >= 89;
  }
  flyx::kv_storage::KvFormat kv_fmt = flyx::kv_storage::KvFormat::fp8;
  if (const char* e = std::getenv("FLYX_BENCH_KV")) {
    const std::string v = e;
    if (v == "nvfp4") kv_fmt = flyx::kv_storage::KvFormat::nvfp4;
    else if (v != "fp8") {
      std::fprintf(stderr, "FLYX_BENCH_KV: expected fp8 or nvfp4 (got %s)\n", e);
      std::exit(2);
    }
  }
  const int wr = attention_rows_warps_per_row(nh, nkv);
  bool sweep = false;
  if (const char* e = std::getenv("FLYX_BENCH_ATTN_CFG"); e && *e) {
    if (std::strcmp(e, "sweep") == 0) {
      sweep = true;
    } else {
      const int idx = attention_rows_cfg_index(e);
      if (idx < -1) {
        std::fprintf(stderr, "FLYX_BENCH_ATTN_CFG: unknown config %s (auto, default, sweep", e);
        for (int i = 1; i <= kAttentionRowsConfigCount; ++i) std::fprintf(stderr, ", %s", attention_rows_cfg_name(i));
        std::fprintf(stderr, ")\n");
        std::exit(2);
      }
      if (idx > 0 && !attention_rows_cfg_compiled(idx, kv_fmt, hd)) {
        std::fprintf(stderr,
                     "FLYX_BENCH_ATTN_CFG=%s is not compiled for %s hd=%d (configure with -DFLYX_TUNE_CANDIDATES=ON)\n",
                     e, kv_fmt == flyx::kv_storage::KvFormat::nvfp4 ? "nvfp4" : "fp8", hd);
        std::exit(2);
      }
      if (idx > 0 && wr != 1 && wr != 2) {
        std::fprintf(stderr,
                     "FLYX_BENCH_ATTN_CFG=%s only applies to WR 1..2 (G <= 16; got nh=%d nkv=%d, wr=%d)\n",
                     e, nh, nkv, wr);
        std::exit(2);
      }
      g_bench_opts.rows_mma_cfg = idx;
    }
  }
  const bool nv = kv_fmt == flyx::kv_storage::KvFormat::nvfp4;
  const float scale = 1.f / std::sqrt(float(hd));
  const size_t bytes = size_t(ctx) * size_t(flyx::kv_storage::row_bytes(nkv, hd, kv_fmt));  // of K, and of V
  const cudaStream_t st = 0;                                                               // time_ms's
  Buffers mem;
  float* q = mem.floats(size_t(max_rows) * nh * hd, 3u, -2.f, 4.f);
  float* out = mem.alloc<float>(size_t(max_rows) * nh * hd);
  float* part = mem.alloc<float>(attention_partial_floats(max_rows, nh, hd, splits));
  float* ks = mem.floats(size_t(ctx) * nkv, 5u, 0.01f, 0.02f);
  float* vs = mem.floats(size_t(ctx) * nkv, 7u, 0.01f, 0.02f);
  uint8_t* K = mem.bytes(bytes, 11u, 0x20, 0x40);  // positive e4m3 values (0.125 to 30): no NaN (NVFP4's scales too)
  uint8_t* V = mem.bytes(bytes, 13u, 0x20, 0x40);
  KvRef kv{K, V, ks, vs};
  kv.fmt = kv_fmt;
  DevParams* P = mem.alloc<DevParams>(1);
  const double gb = 2.0 * bytes / 1e9;
  const std::string cfg_tag = sweep                         ? ", sweep"
                              : g_bench_opts.rows_mma_cfg >= 0 ? std::string(", cfg ") +
                                                                     attention_rows_cfg_name(g_bench_opts.rows_mma_cfg)
                                                            : std::string{};
  std::printf("round attention over %d positions (%s, %d over %d heads of %d, %d splits%s%s): us | GB/s of K and V "
              "(%.2f GB) | outputs' hash\n",
              ctx, nv ? "NVFP4" : "FP8", nh, nkv, hd, splits, g_bench_opts.rows_mma_q8 && !nv ? ", q in e4m3" : "",
              cfg_tag.c_str(), gb);
  auto measure = [&](int rows) {
    auto run = [&] {
      attention(q, kv, nh, nkv, hd, rows, true, 0, scale, P, nullptr, 0, out, nh * hd, part, splits, BL(st), 0);
    };
    std::vector<double> us;
    for (int i = 0; i < 5; ++i) us.push_back(1e3 * time_ms(run, 10));
    std::sort(us.begin(), us.end());
    run();
    const uint64_t hash = device_fnv1a(out, size_t(rows) * nh * hd);
    return std::pair<double, uint64_t>{us[2], hash};
  };
  if (sweep) {
    std::vector<int> cfgs = {0};
    if (wr == 1 || wr == 2) {
      for (int i = 1; i <= kAttentionRowsConfigCount; ++i) {
        if (wr <= kAttentionRowsConfigs[i - 1].max_warps && attention_rows_cfg_compiled(i, kv_fmt, hd))
          cfgs.push_back(i);
      }
    }
    if (cfgs.size() == 1)
      std::printf("  note: only default applies/compiled for %s hd=%d wr=%d (configure with -DFLYX_TUNE_CANDIDATES=ON "
                  "for WR 1..2)\n",
                  nv ? "NVFP4" : "FP8", hd, wr);
    bool mismatch = false;
    for (int rows : row_list) {
      DevParams hp{};
      hp.position = ctx - rows;
      CK(cudaMemcpy(P, &hp, sizeof(hp), cudaMemcpyHostToDevice));
      double base_us = 0.0;
      uint64_t base_hash = 0;
      for (int cfg : cfgs) {
        g_bench_opts.rows_mma_cfg = cfg;
        const auto [med_us, hash] = measure(rows);
        if (cfg == 0) {
          base_us = med_us;
          base_hash = hash;
          std::printf("  rows %2d | %-8s | %7.1f us %7.1f | 1.00x | %016llx\n", rows, attention_rows_cfg_name(cfg),
                      med_us, gb * 1e6 / med_us, static_cast<unsigned long long>(hash));
        } else {
          if (hash != base_hash) mismatch = true;
          std::printf("  rows %2d | %-8s | %7.1f us %7.1f | %4.2fx | %016llx %s\n", rows, attention_rows_cfg_name(cfg),
                      med_us, gb * 1e6 / med_us, base_us / med_us, static_cast<unsigned long long>(hash),
                      hash == base_hash ? "ok" : "MISMATCH");
        }
      }
    }
    g_bench_opts.rows_mma_cfg = -1;
    return mismatch ? 1 : 0;
  }
  for (int rows : row_list) {
    DevParams hp{};
    hp.position = ctx - rows;
    CK(cudaMemcpy(P, &hp, sizeof(hp), cudaMemcpyHostToDevice));
    const auto [med_us, hash] = measure(rows);
    std::printf("  rows %2d | %7.1f us %7.1f | %016llx\n", rows, med_us, gb * 1e6 / med_us,
                static_cast<unsigned long long>(hash));
  }
  return 0;
}

// Prefill attention of one long prompt in passes of CHUNK rows, ms per pass and in all:
//   cuda_bench flash [NH NKV TOKENS CHUNK [HD [WINDOW [SUMS]]]]   (16 4 5760 1024 256 0 0 by default)
// over a binary16 cache, an FP8 one and an NVFP4 one (the two not at head dim 512 nor with a window).
// WINDOW > 0: a sliding window of that many keys (FlashWindow).  SUMS: KernelOptions::flash_sums; 8: the FP8 and
// NVFP4 caches on FP8 tensor cores (KernelOptions::flash_fp8).
// pack (`cuda_bench flash_pack`, the same arguments): the per-head kernel k_flash_prefill for every shape, a query head
// a block against two of a KV head a block (attention_flash_prefill_cfg, GQA packing), ms each way and whether the two
// gave the same bits (`-`: a layout the shape or the device does not take).
void bench_flash(int argc, char** argv, bool pack) {
  header();
  const int nh = argc > 2 ? std::atoi(argv[2]) : 16, nkv = argc > 3 ? std::atoi(argv[3]) : 4;
  const int total = argc > 4 ? std::atoi(argv[4]) : 5760, chunk = argc > 5 ? std::atoi(argv[5]) : 1024;
  const int hd = argc > 6 ? std::atoi(argv[6]) : 256, window = argc > 7 ? std::atoi(argv[7]) : 0;
  const int caches_n = hd > 256 || window > 0 ? 1 : 3;
  g_bench_opts.flash_sums = argc > 8 ? std::atoi(argv[8]) : 0;
  g_bench_opts.flash_fp8 = g_bench_opts.flash_sums == 8;
  if (g_bench_opts.flash_fp8) {
    g_bench_opts.flash_sums = 0;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major * 10 + prop.minor < 89 || compiled_arch() < 89) {
      std::fprintf(stderr, "cuda_bench flash: SUMS 8 runs on FP8 tensor cores, which take an sm_89 GPU or newer and "
                           "code built for one\n");
      std::exit(2);
    }
  }
  FlashWindow fw;
  fw.sliding = window;
  // the (query, key) pairs rows [p0, p0 + rows) attend to: causal, within the window
  auto pairs_of = [&](int p0, int rows) {
    if (window <= 0) return double(rows) * p0 + double(rows) * (rows + 1) / 2;
    double n = 0;
    for (int r = 0; r < rows; ++r) n += std::min(p0 + r + 1, window);
    return n;
  };
  Buffers mem;
  float* q = mem.floats(size_t(chunk) * nh * hd, 3u, -2.f, 4.f);
  float* gate = mem.floats(size_t(chunk) * nh * hd, 5u, -2.f, 4.f);
  float* out = mem.alloc<float>(size_t(chunk) * nh * hd);
  float* out2 = mem.alloc<float>(size_t(chunk) * nh * hd);
  kv16* K = mem.kv16s(size_t(total) * nkv * hd, 7u, -2.f, 4.f);
  kv16* V = mem.kv16s(size_t(total) * nkv * hd, 11u, -2.f, 4.f);
  uint8_t* K8 = mem.bytes(size_t(total) * nkv * hd, 13u, 0x20, 0x40);  // positive e4m3 values, no NaN
  uint8_t* V8 = mem.bytes(size_t(total) * nkv * hd, 17u, 0x20, 0x40);
  uint8_t *K4 = nullptr, *V4 = nullptr;
  if (caches_n >= 3) {
    const size_t b4 = size_t(total) * size_t(KvRef::nvfp4_row(nkv, hd));
    K4 = mem.bytes(b4, 29u, 0x20, 0x40);
    V4 = mem.bytes(b4, 31u, 0x20, 0x40);
  }
  float* ks = mem.floats(size_t(total) * nkv, 19u, 0.01f, 0.02f);
  float* vs = mem.floats(size_t(total) * nkv, 23u, 0.01f, 0.02f);
  DevParams* P = mem.zeroed<DevParams>(1);
  const float scale = float(1.0 / std::sqrt(double(hd)));
  KvRef caches[3] = {KvRef{K, V, nullptr, nullptr}, KvRef{K8, V8, ks, vs}, KvRef{K4, V4, ks, vs}};
  caches[1].fmt = flyx::kv_storage::KvFormat::fp8;
  caches[2].fmt = flyx::kv_storage::KvFormat::nvfp4;
  double sum[3] = {0, 0, 0}, sum2[3] = {0, 0, 0};
  if (pack)
    std::printf("prefill attention on k_flash_prefill, %d tokens in %d-row passes: ms per pass, a head a block / two "
                "heads a block, binary16 | FP8 | NVFP4 cache\n",
                total, chunk);
  else
    std::printf("prefill attention, %d tokens in %d-row passes%s: ms per pass (TFLOPS), binary16 | FP8 | NVFP4 cache\n",
                total, chunk, window > 0 ? (", a window of " + std::to_string(window)).c_str() : "");
  std::vector<float> h1, h2;
  for (int p0 = 0; p0 < total; p0 += chunk) {
    const int rows = std::min(chunk, total - p0);
    const double pairs = pairs_of(p0, rows);
    std::printf("  rows %5d at %5d:", rows, p0);
    for (int c = 0; c < caches_n; ++c) {
      if (pack) {
        auto run = [&](int heads, float* o) {
          return attention_flash_prefill_cfg(heads, q, caches[c], nh, nkv, hd, rows, scale, P, gate, nh * hd, o,
                                             nh * hd, BL(0), p0, fw);
        };
        if (!run(1, out) || !run(2, out2)) {
          CK(cudaDeviceSynchronize());
          std::printf(" %s -", c ? "|" : "");
          continue;
        }
        const double ms1 = time_ms([&] { run(1, out); }, 10), ms2 = time_ms([&] { run(2, out2); }, 10);
        h1.resize(size_t(rows) * nh * hd);
        h2.resize(h1.size());
        CK(cudaMemcpy(h1.data(), out, h1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h2.data(), out2, h2.size() * 4, cudaMemcpyDeviceToHost));
        const bool same = std::memcmp(h1.data(), h2.data(), h1.size() * 4) == 0;
        std::printf(" %s %7.3f / %7.3f ms%s", c ? "|" : "", ms1, ms2, same ? "" : " (bits differ)");
        sum[c] += ms1;
        sum2[c] += ms2;
        continue;
      }
      const double ms = time_ms([&] {
        attention_flash(q, caches[c], nh, nkv, hd, rows, scale, P, gate, nh * hd, out, nh * hd, BL(0), p0, fw);
      }, 10);
      std::printf(" %s %7.3f ms (%5.1f TFLOPS)", c ? "|" : "", ms, 4.0 * pairs * hd * nh / (ms * 1e9));
      sum[c] += ms;
    }
    std::printf("\n");
  }
  const double pairs = pairs_of(0, total);
  std::printf("  all:");
  for (int c = 0; c < caches_n; ++c)
    if (pack) std::printf(" %s%.3f / %.3f ms", c ? "| " : "", sum[c], sum2[c]);
    else std::printf(" %s%.3f ms (%.1f TFLOPS)", c ? "| " : "", sum[c], 4.0 * pairs * hd * nh / (sum[c] * 1e9));
  std::printf(" a layer\n");
}

// Random 32-bit words (codes of a low-bit copy).
__global__ void k_fill_words(uint32_t* p, size_t n, uint32_t seed) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    p[i] = weight_hash(i, seed);
}

// The strata benches' cache of `cap` positions over nkv KV heads at head dim 256: FP8 K/V with random scales (every
// position on the device) and a random copy of `bits` bits.
KvRef strata_bench_cache(Buffers& mem, int nkv, int cap, int bits) {
  const int hd = 256, words = strata_words(hd, bits);
  const size_t pos = size_t(cap) * nkv;
  uint8_t* K = mem.filled<uint8_t>(pos * hd, 0x30);  // e4m3 0.75: finite
  uint8_t* V = mem.filled<uint8_t>(pos * hd, 0x38);
  float* ks = mem.floats(pos, 5u, 0.01f, 0.02f);
  float* vs = mem.floats(pos, 6u, 0.01f, 0.02f);
  const size_t pos_copy = size_t(strata_positions(cap)) * nkv;  // whole tiles
  uint32_t* kq = mem.alloc<uint32_t>(pos_copy * words);
  uint32_t* vq = mem.alloc<uint32_t>(pos_copy * words);
  k_fill_words<<<1024, 256>>>(kq, pos_copy * words, 7u);
  k_fill_words<<<1024, 256>>>(vq, pos_copy * words, 8u);
  const std::vector<__half2> scales(pos, __halves2half2(__float2half(-1.5f), __float2half(3.f / (1 << bits))));
  __half2 *kqs = mem.copy(scales), *vqs = mem.copy(scales);
  return KvRef{K, V, ks, vs, kq, vq, kqs, vqs, bits, words, 0};
}

// Strata attention of one round over a long context: `cuda_bench strata NH NKV CTX ROWS BITS` (by
// default the 27B: 24 query heads over 4 KV heads, head dim 256, 531,072 positions, 7 rows, a 3-bit copy), random
// queries, copy and FP8 cache (every position on the device), 1 pair in 64 refined, at most 256 a row; ms a round.
// Under the CUPTI tracer the scan, selection and correction show apart.  FLYX_BENCH_STRATA=check also compares the
// tensor-core scan with the float32 one (strata_scan=cores): the heads' combined outputs and the pairs' log-sum-exps.
void bench_strata(int argc, char** argv) {
  header();
  const int nh = argc > 2 ? std::atoi(argv[2]) : 24, nkv = argc > 3 ? std::atoi(argv[3]) : 4, hd = 256;
  const int ctx = argc > 4 ? std::atoi(argv[4]) : 531072, rows = argc > 5 ? std::atoi(argv[5]) : 7;
  const int bits = argc > 6 ? std::atoi(argv[6]) : 3;
  if (!strata_supported(nh, nkv, hd, bits)) {
    std::printf("strata: not compiled for %d over %d at %d bits\n", nh, nkv, bits);
    return;
  }
  const int cap = ctx + rows + 16, slots = 64;
  Buffers mem;
  float* q = mem.floats(size_t(rows) * nh * hd, 3u, -2.f, 4.f);
  float* out = mem.alloc<float>(size_t(rows) * nh * hd);
  float* part = mem.alloc<float>(attention_partial_floats(rows, nh, hd, slots));
  const KvRef kv = strata_bench_cache(mem, nkv, cap, bits);
  StrataScratch sc;
  sc.how.denom = 64;
  sc.how.least = 32;
  sc.how.most = 256;
  sc.lse_stride = ((cap + 1) / 2 + 7) / 8 * 8;
  sc.sel_stride = std::max(1, sc.how.groups(cap));
  sc.chunks = std::clamp((sc.lse_stride + g_bench_opts.strata_chunk - 1) / g_bench_opts.strata_chunk, 1,
                         kStrataSelChunks);
  sc.lse = mem.alloc<__half>(size_t(rows) * nh * sc.lse_stride);
  sc.sel = mem.alloc<int>(size_t(rows) * nkv * sc.sel_stride);
  sc.sel_n = mem.alloc<int>(size_t(rows) * nkv);
  sc.cand = mem.alloc<int>(size_t(rows) * nkv * sc.chunks * sc.sel_stride);
  sc.cand_key = mem.alloc<uint32_t>(size_t(rows) * nkv * sc.chunks * sc.sel_stride);
  sc.cand_n = mem.alloc<int>(size_t(rows) * nkv * sc.chunks);
  sc.delta = mem.alloc<float>(size_t(rows) * nkv * kStrataSlices * (nh / nkv) * (2 * hd + 1));
  sc.qr = mem.alloc<float>(size_t(rows) * nh * hd);
  DevParams* P = mem.zeroed<DevParams>(1);
  CK(cudaMemcpy(&P->position, &ctx, sizeof(int), cudaMemcpyHostToDevice));
  if (const char* e = std::getenv("FLYX_BENCH_STRATA"); e && std::string(e) == "check") {
    if (!has_candidates("strata with FLYX_BENCH_STRATA=check")) std::exit(2);
    const size_t np = attention_partial_floats(rows, nh, hd, slots), nl = size_t(rows) * nh * sc.lse_stride;
    std::vector<float> pa(np), pr(np);
    std::vector<uint16_t> la(nl), lr(nl);
    for (int cores = 0; cores < 2; ++cores) {
      g_bench_opts.strata_mma = cores == 0;
      CK(cudaMemset(sc.lse, 0x7f, nl * 2));
      attention_strata(q, kv, sc, nh, nkv, hd, rows, 1.f / 16.f, P, nullptr, 0, out, nh * hd, part, slots, BL(0), 0);
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(cores ? pr.data() : pa.data(), part, np * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(cores ? lr.data() : la.data(), sc.lse, nl * 2, cudaMemcpyDeviceToHost));
    }
    g_bench_opts.strata_mma = true;
    auto combined = [&](const std::vector<float>& pp, int splits, int r, int h, std::vector<double>& o) {
      const int used = attn_split_used(ctx + r + 1, splits);
      double M = -std::numeric_limits<double>::infinity(), L = 0;
      for (int sp = 0; sp < used; ++sp) M = std::max(M, double(pp[((size_t(r) * nh + h) * slots + sp) * (hd + 2)]));
      o.assign(hd, 0.0);
      for (int sp = 0; sp < used; ++sp) {
        const float* x = &pp[((size_t(r) * nh + h) * slots + sp) * (hd + 2)];
        if (std::isinf(x[0])) continue;
        const double f = std::exp(double(x[0]) - M);
        L += x[1] * f;
        for (int d = 0; d < hd; ++d) o[d] += x[2 + d] * f;
      }
      for (int d = 0; d < hd; ++d) o[d] /= L;
    };
    double worst = 0, mean = 0, lworst = 0, lmean = 0;
    size_t n = 0, nn = 0;
    std::vector<double> oa, orf;
    for (int r = 0; r < rows; ++r)
      for (int h = 0; h < nh; ++h) {
        combined(pa, slots, r, h, oa);
        combined(pr, kAttnCoresSplits, r, h, orf);
        double big = 0, d = 0;
        for (int i = 0; i < hd; ++i) big = std::max(big, std::fabs(orf[i])), d = std::max(d, std::fabs(oa[i] - orf[i]));
        worst = std::max(worst, d / big), mean += d / big, ++n;
      }
    for (size_t i = 0; i < nl; ++i) {
      if (lr[i] == 0x7f7f) continue;
      const double x = __half2float(__ushort_as_half(lr[i])), y = __half2float(__ushort_as_half(la[i]));
      if (!std::isfinite(x)) continue;
      lworst = std::max(lworst, std::fabs(x - y)), lmean += std::fabs(x - y), ++nn;
    }
    std::printf("tensor-core scan against the float32 one: the heads' outputs %.2e worst, %.2e mean (relative to the "
                "largest value); the pairs' log-sum-exps %.2e worst, %.2e mean\n",
                worst, mean / n, lworst, lmean / nn);
  }
  const double ms = time_ms([&] {
    attention_strata(q, kv, sc, nh, nkv, hd, rows, 1.f / 16.f, P, nullptr, 0, out, nh * hd, part, slots, BL(0), 0);
  }, 10);
  std::printf("strata attention: %d over %d heads, %d positions, %d rows, %d bits: %.3f ms a round (a layer)\n", nh,
              nkv, ctx, rows, bits, ms);
}

// An MTP draft step's strata attention: `cuda_bench strata_mtp NH NKV CTX BITS WINDOW SLICES SPLITS` (by default
// Qwen4-35B-A3B's MTP layer: 16 query heads over 2 KV heads, head dim 256, 262,144 positions, a 2-bit copy, the last
// 4,096 positions exact, the layer's slices and splits): one row, the window's pairs refined and no others, random
// queries, copy and FP8 cache; ms a step, and the output's FNV-1a hash (builds compare their bits).  Under the
// CUPTI tracer the scan, correction and finish show apart.
void bench_strata_mtp(int argc, char** argv) {
  header();
  const int nh = argc > 2 ? std::atoi(argv[2]) : 16, nkv = argc > 3 ? std::atoi(argv[3]) : 2, hd = 256;
  const int ctx = argc > 4 ? std::atoi(argv[4]) : 262144, bits = argc > 5 ? std::atoi(argv[5]) : 2;
  const int window = argc > 6 ? std::atoi(argv[6]) : 4096;
  const int slices = argc > 7 ? std::atoi(argv[7]) : kMtpStrataSlices;
  const int slots = argc > 8 ? std::atoi(argv[8]) : kMtpStrataSplits;
  if (!strata_supported(nh, nkv, hd, bits)) {
    std::printf("strata_mtp: not compiled for %d over %d at %d bits\n", nh, nkv, bits);
    return;
  }
  const int cap = ctx + 16;
  Buffers mem;
  float* q = mem.floats(size_t(nh) * hd, 3u, -2.f, 4.f);
  float* out = mem.alloc<float>(size_t(nh) * hd);
  float* part = mem.alloc<float>(attention_partial_floats(1, nh, hd, slots));
  const KvRef kv = strata_bench_cache(mem, nkv, cap, bits);
  StrataScratch sc;  // as the MTP layer's (kv_cache_alloc.cpp: mtp copy)
  sc.how.denom = 1 << 20;
  sc.how.least = 0;
  sc.how.recent = window;
  sc.how.most = window / 2;
  sc.slices = slices;
  sc.sel_stride = std::max(1, sc.how.groups(cap));
  sc.sel = mem.alloc<int>(size_t(nkv) * sc.sel_stride);
  sc.sel_n = mem.alloc<int>(nkv);
  sc.delta = mem.alloc<float>(size_t(nkv) * slices * (nh / nkv) * (2 * hd + 1));
  sc.qr = mem.alloc<float>(size_t(nh) * hd);
  DevParams* P = mem.zeroed<DevParams>(1);
  CK(cudaMemcpy(&P->position, &ctx, sizeof(int), cudaMemcpyHostToDevice));
  const double ms = time_ms([&] {
    attention_strata(q, kv, sc, nh, nkv, hd, 1, 1.f / 16.f, P, nullptr, 0, out, nh * hd, part, slots, BL(0), 0);
  }, 20);
  std::printf("strata_mtp: %d over %d heads, %d positions, %d bits, the last %d exact, %d slices, %d splits: %.3f ms "
              "a step, checksum %016llx\n", nh, nkv, ctx, bits, window, slices, slots, ms,
              static_cast<unsigned long long>(device_fnv1a(out, size_t(nh) * hd)));
}

// Fill materialized group keys directly for microbenchmarking (FP32, FP16, or FP8 E4M3 + per-group scale).
__global__ void k_fill_group_keys(IndexCache cache, int groups, int dim, uint32_t seed) {
  const size_t n = size_t(groups) * dim;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const float v = float(weight_hash(i, seed) >> 8) * (2.f / 16777216.f) - 1.f;
    if (cache.prec == kIndexFp32) static_cast<float*>(cache.groups)[i] = v;
    else if (cache.prec == kIndexFp16) static_cast<kv16*>(cache.groups)[i] = __float2half_rn(v);
    else {
      const float sc = 1.f / 448.f;
      if (i % dim == 0) cache.group_scales[i / dim] = sc;
      static_cast<uint8_t*>(cache.groups)[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(
          fminf(fmaxf(v / sc, -448.f), 448.f), __NV_SATFINITE, __NV_E4M3));
    }
  }
}

__global__ void k_fill_index_raw(float* raw, int raw_ring, int dim, uint32_t seed) {
  const size_t width = size_t(dim) + 3, n = size_t(raw_ring) * width;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const size_t pos = i / width, d = i % width;
    raw[i] = d < size_t(dim) ? float(weight_hash(i, seed) >> 8) * (2.f / 16777216.f) - 1.f : __int_as_float(int(pos));
  }
}

// cuda_bench qsa [ROWS...] [prec=fp32|fp16|fp8] [kv=fp16|fp8] [stages=1] [host=1] [slots=N]
//   [store=exact|sym4|q4_0|k8v4|nvfp4] [nh=16] [nkv=2] [hd=256] [keep=512] [decode_tc=-1|0|1|2|3]
//   [union=auto|off|f16|e4m3] [q8=1]:
// QSA (indexed attention, kernels/indexed_attention.cu) per layer at 6K..1M positions.
// decode_tc: qsa_selected_attention's decode_tc_parts for a round's attention (-1 the backend's choice, 0 the float32
// kernel, which a rounded store always takes).  stages=1: a round's attention alone on the float32 kernel (att), on one
// binary16 part (att_tc1) and on three (att_tc3).  union: the layer under that qsa_union form.  q8=1: a prompt pass's
// output rows in 8 bits, staged after it ("+stage_q8") and written by the pass itself ("fused q8").
void bench_qsa(int argc, char** argv) {
  header();
  int nh = 16, nkv = 2, hd = 256, dim = 128, heads = 4, group = 4, keep = 2048 / group;
  int prec = kIndexFp32, store = 0, slots_opt = 0, decode_tc = -1;
  bool kv_fp8 = false, stages = false, use_host = false, q8_out = false;
  int union_form = -2;  // -2: no Launch, the engine's default form; else option qsa_union
  std::vector<int> row_counts, ctxs;
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "prec=fp32") prec = kIndexFp32;
    else if (arg == "union=auto") union_form = kQsaUnionAuto;
    else if (arg == "union=off") union_form = kQsaUnionOff;
    else if (arg == "union=f16") union_form = kQsaUnionF16;
    else if (arg == "union=e4m3") union_form = kQsaUnionE4m3;
    else if (arg == "q8=1") q8_out = true;
    else if (arg == "prec=fp16") prec = kIndexFp16;
    else if (arg == "prec=fp8") prec = kIndexFp8;
    else if (arg == "kv=fp16") kv_fp8 = false;
    else if (arg == "kv=fp8") kv_fp8 = true;
    else if (arg == "stages=1") stages = true;
    else if (arg == "host=1") use_host = true;
    else if (arg == "store=exact") store = 0;
    else if (arg == "store=sym4") store = kQsaStoreSym4, use_host = true;
    else if (arg == "store=q4_0") store = kQsaStoreQ4_0, use_host = true;
    else if (arg == "store=k8v4") store = kQsaStoreK8V4, use_host = true;
    else if (arg == "store=nvfp4") store = kQsaStoreNvfp4, use_host = true;
    else if (arg.rfind("slots=", 0) == 0) slots_opt = std::atoi(arg.c_str() + 6), use_host = true;
    else if (arg.rfind("nh=", 0) == 0) nh = std::atoi(arg.c_str() + 3);
    else if (arg.rfind("nkv=", 0) == 0) nkv = std::atoi(arg.c_str() + 4);
    else if (arg.rfind("hd=", 0) == 0) hd = std::atoi(arg.c_str() + 3);
    else if (arg.rfind("keep=", 0) == 0) keep = std::atoi(arg.c_str() + 5);
    else if (arg.rfind("decode_tc=", 0) == 0) decode_tc = std::atoi(arg.c_str() + 10);
    else if (arg.rfind("ctx=", 0) == 0) ctxs = ints(arg.substr(4));
    else row_counts.push_back(std::atoi(argv[i]));
  }
  if (union_form == kQsaUnionF16 && !has_candidates("qsa with union=f16")) std::exit(2);
  if (row_counts.empty()) row_counts = {1, 8, 1024};
  if (ctxs.empty()) ctxs = {6144, 32768, 131072, 262144, 524288, 1048576};
  cudaStream_t st = nullptr;
  const int max_rows = *std::max_element(row_counts.begin(), row_counts.end());
  Buffers mem;
  float* ones = mem.floats(dim, 1u, 1.f, 0.f);
  SparseIndex ix{dim, heads, group, keep, 64, 10000000.0, MRoPE{{11, 11, 10}, 1, nullptr}, ones, ones, 1e-6f, 0.f};
  rope_register(ix.theta, ix.rot, ix.rope.yarn);  // as the bind registers an attention block's
  float* proj = mem.alloc<float>(size_t(max_rows) * (heads + 1) * dim);
  float* q = mem.floats(size_t(max_rows) * nh * hd, 41u, -1.f, 2.f);
  float* gate = mem.floats(size_t(max_rows) * nh * hd, 43u, -1.f, 2.f);
  float* out = mem.alloc<float>(size_t(max_rows) * nh * hd);
  DevParams* P = mem.alloc<DevParams>(1);
  const char* pnames[3] = {"fp32", "fp16", "fp8"};
  const char* snames[5] = {"exact", "sym4", "q4_0", "k8v4", "nvfp4"};
  const size_t kv_bytes = size_t(2) * nkv * hd * (kv_fp8 ? 1 : 2) + (kv_fp8 ? size_t(2) * nkv * 4 : 0);
  const size_t grp_bytes = prec == kIndexFp32 ? size_t(dim) * 4
                           : prec == kIndexFp16 ? size_t(dim) * 2
                                                : size_t(dim) + sizeof(float);
  const double index_bpt = double(grp_bytes) / double(group);
  std::printf("QSA layer (%d x %d heads over %d, indexer %d x %d, groups of %d, top %d, kv=%s, index_prec=%s%s%s, "
              "rounds' attention %s): us a layer; a position keeps %.1f B (K/V %zu, group_keys %.2f)\n",
              nh, hd, nkv, heads, dim, group, keep * group, kv_fp8 ? "fp8" : "fp16", pnames[prec],
              use_host ? ", host=1, store=" : "", use_host ? snames[store] : "",
              qsa_decode_tc_parts(decode_tc, nh, nkv, hd) == 0 || store ? "float32"
              : qsa_decode_tc_parts(decode_tc, nh, nkv, hd) == 1 ? "tensor cores, 1 part"
              : qsa_decode_tc_parts(decode_tc, nh, nkv, hd) == 2 ? "tensor cores, 2 parts"
                                                                 : "tensor cores, 3 parts",
              double(kv_bytes) + index_bpt, kv_bytes, index_bpt);
  const int raw_ring = ((max_rows + 128 + group - 1) / group) * group;
  for (int ctx : ctxs) {
    const int max_groups = ctx / group + 2;
    const int stride = ctx / group + 1;
    const size_t score_budget = size_t(32) << 20;
    const int tile = std::max(FLYX_MAX_ROWS, std::min(kIndexTileMax, int(score_budget / (size_t(stride) * 4))));
    KvRef kv{};
    QsaCache qc{};
    const QsaCache* qsa_ptr = nullptr;
    Buffers here;  // of this context
    // the K/V of `cells` positions on the device
    auto fill_kv = [&](size_t cells) {
      const size_t values = cells * nkv * hd;
      if (kv_fp8) {
        kv.k = here.bytes(values, 31u, 0x20, 0x40);
        kv.v = here.bytes(values, 37u, 0x20, 0x40);
        kv.ks = here.floats(cells * nkv, 59u, 0.01f, 0.01f);
        kv.vs = here.floats(cells * nkv, 61u, 0.01f, 0.01f);
      } else {
        kv.k = here.kv16s(values, 31u, -1.f, 2.f);
        kv.v = here.kv16s(values, 37u, -1.f, 2.f);
      }
    };
    if (use_host) {
      qc.group = group;
      qc.keep = keep;
      qc.sink = (keep + 1) * group;
      qc.host_store = store;
      qc.exact_window = store ? keep * group : 0;
      qc.wide_rows = FLYX_MAX_ROWS;
      qc.tail = (std::max(max_rows, FLYX_MAX_ROWS) + qc.exact_window + 3 * group - 1) / group * group;
      qc.slots = slots_opt > 0 ? slots_opt : std::min(ctx / group + 1, std::max(keep * 8, 4096));
      qc.slots = std::max(qc.slots, keep);
      qc.nkv = nkv;
      qc.row = int(size_t(nkv) * hd * (kv_fp8 ? 1 : sizeof(kv16)));
      const int dev_cells = qc.sink + qc.slots * group + qc.tail;
      const size_t host_bytes = size_t(ctx) * qc.row;
      qc.host_k = here.pinned<uint8_t>(host_bytes);
      qc.host_v = here.pinned<uint8_t>(host_bytes);
      std::memset(qc.host_k, kv_fp8 ? 0x38 : 0x3c, host_bytes);
      std::memset(qc.host_v, kv_fp8 ? 0x38 : 0x3c, host_bytes);
      if (kv_fp8) {
        qc.host_ks = here.pinned<float>(size_t(ctx) * nkv);
        qc.host_vs = here.pinned<float>(size_t(ctx) * nkv);
        for (size_t i = 0; i < size_t(ctx) * nkv; ++i) qc.host_ks[i] = 0.015f, qc.host_vs[i] = 0.015f;
      }
      fill_kv(dev_cells);
      kv.ring = dev_cells;
      kv.sink = qc.sink;
      kv.ring_pad = qc.slots * group;
      qc.map = here.alloc<int>(max_groups);
      qc.owner = here.alloc<int>(qc.slots);
      qc.stamp = here.alloc<int>(qc.slots);
      qc.misses = here.alloc<int>(size_t(kQsaCacheTile) * keep);
      qc.placed = here.alloc<int>(size_t(kQsaCacheTile) * keep);
      qc.ctl = here.alloc<QsaCtl>(1);
      const size_t spill_cells = size_t(kQsaCacheTile) * keep * group;
      qc.spill.k = here.alloc<uint8_t>(spill_cells * qc.row);
      qc.spill.v = here.alloc<uint8_t>(spill_cells * qc.row);
      if (kv_fp8) {
        qc.spill.ks = here.alloc<float>(spill_cells * nkv);
        qc.spill.vs = here.alloc<float>(spill_cells * nkv);
      }
      qsa_init(qc, max_groups, st);
      CK(cudaMemcpy(&qc.ctl->host_hi, &ctx, sizeof ctx, cudaMemcpyHostToDevice));
      qsa_ptr = &qc;
    } else {
      fill_kv(ctx);
    }
    IndexCache cache{};
    cache.max_groups = max_groups;
    cache.raw_ring = raw_ring;
    cache.prec = prec;
    const size_t g_elem = prec == kIndexFp32 ? 4 : prec == kIndexFp16 ? 2 : 1;
    cache.groups = here.alloc<uint8_t>(size_t(max_groups) * dim * g_elem);
    if (prec == kIndexFp8) cache.group_scales = here.alloc<float>(max_groups);
    cache.raw = here.alloc<float>(size_t(raw_ring) * (dim + 3));
    k_fill_group_keys<<<1024, 256>>>(cache, max_groups, dim, 53u);
    k_fill_index_raw<<<256, 256>>>(cache.raw, raw_ring, dim, 55u);
    void* sel_scratch = nullptr;
    const int att_tile = max_rows;  // a pass's selections hold all its rows (its workspace's): one launch
    float* scores = here.alloc<float>(size_t(tile) * stride);
    int* selected = here.alloc<int>(size_t(att_tile) * keep);
    float* part = here.alloc<float>(size_t(std::max(tile, FLYX_MAX_ROWS)) * nh * kQsaDecodeSplits * (hd + 2));
    if (stride > kQsaSelectSplitMin) sel_scratch = here.alloc<uint8_t>(qsa_select_scratch_bytes(tile, keep));
    std::printf("  ctx %7d (tile %3d/%3d) |", ctx, tile, att_tile);
    for (int rows : row_counts) {
      const bool prefill_tc = rows > FLYX_MAX_ROWS;
      DevParams hp{};
      hp.position = ctx - rows;
      CK(cudaMemcpy(P, &hp, sizeof(hp), cudaMemcpyHostToDevice));
      const int iters = rows > 64 ? 3 : 20;
      const double fill = 1e3 * time_ms(
                                    [&] {
                                      k_fill_f<<<64, 256, 0, st>>>(proj, size_t(rows) * (heads + 1) * dim, 47u, -1.f,
                                                                   2.f);
                                    },
                                    20);
      const double us = 1e3 * time_ms(
                                  [&] {
                                    k_fill_f<<<64, 256, 0, st>>>(proj, size_t(rows) * (heads + 1) * dim, 47u, -1.f, 2.f);
                                    indexed_attention(ix, proj, cache, scores, stride, selected, q, kv, nh, nkv, hd,
                                                      gate, nh * hd, out, rows, P, nullptr, st, tile, part,
                                                      kQsaDecodeSplits, prefill_tc, sel_scratch, qsa_ptr,
                                                      prefill_tc ? 0 : decode_tc, att_tile);
                                  },
                                  iters);
      std::printf(" rows %4d %10.1f us |", rows, us - fill);
      if (union_form != -2 || q8_out) {
        // Option qsa_union's form (union=), and with q8=1 the out projection's 8-bit inputs: the pass's epilogue
        // writing them (stage_q8) against its float32 rows staged after it (blocks_stage, k_stage_q8).
        KernelOptions uo = g_bench_opts;
        if (union_form != -2) uo.qsa_union = union_form;
        const Launch ul{st, &g_bench_scratch, &uo};
        auto run = [&](bool fused_q8, bool staged_q8) {
          return 1e3 * time_ms(
                           [&] {
                             k_fill_f<<<64, 256, 0, st>>>(proj, size_t(rows) * (heads + 1) * dim, 47u, -1.f, 2.f);
                             indexed_attention(ix, proj, cache, scores, stride, selected, q, kv, nh, nkv, hd, gate,
                                               nh * hd, out, rows, P, nullptr, st, tile, part, kQsaDecodeSplits,
                                               prefill_tc, sel_scratch, qsa_ptr, prefill_tc ? 0 : decode_tc,
                                               att_tile, &ul, fused_q8);
                             if (staged_q8) blocks_stage(out, nh * hd, nh * hd, rows, ul, true);
                           },
                           iters) -
                 fill;
        };
        std::printf(" form %7.1f us |", run(false, false));
        if (q8_out && prefill_tc && rows <= 2048) {
          std::printf(" +stage_q8 %7.1f us | fused q8 %7.1f us |", run(false, true), run(true, false));
        }
      }
      if (stages) {
        const double w_us =
            1e3 * time_ms(
                      [&] {
                        k_fill_f<<<64, 256, 0, st>>>(proj, size_t(rows) * (heads + 1) * dim, 47u, -1.f, 2.f);
                        qsa_write_index(ix, proj, cache, rows, P, nullptr, st);
                      },
                      iters) -
            fill;
        const double ss_us =
            1e3 * time_ms(
                      [&] {
                        for (int f = 0; f < rows; f += tile)
                          qsa_score_and_select(ix, proj, cache, f, std::min(tile, rows - f), scores, stride, selected,
                                               P, nullptr, st, prefill_tc, sel_scratch);
                      },
                      iters);
        // The scores and the select alone (sel: every tile selects over the scores the last scored tile left, whose
        // rows score as many groups give or take a tile's).
        const double sc_us = 1e3 * time_ms(
                                       [&] {
                                         for (int f = 0; f < rows; f += tile)
                                           qsa_score_groups(ix, proj, cache, f, std::min(tile, rows - f), scores,
                                                            stride, P, nullptr, st, prefill_tc);
                                       },
                                       iters);
        const double sel_us = 1e3 * time_ms(
                                        [&] {
                                          for (int f = 0; f < rows; f += tile)
                                            qsa_select_groups(ix, scores, stride, selected, f,
                                                              std::min(tile, rows - f), P, nullptr, st, sel_scratch);
                                        },
                                        iters);
        QsaExactWindow ew{};
        if (qsa_ptr && qsa_ptr->host_store) {
          ew.sink = qsa_ptr->sink;
          ew.window = qsa_ptr->exact_window;
          ew.host_store = qsa_ptr->host_store;
          ew.round_fallback = rows > qsa_ptr->exact_window - ix.group + 1;
        }
        // The selected attention alone, a round's on the float32 kernel (tc_parts 0) or the tensor cores.
        auto att_us = [&](int tc_parts) {
          return 1e3 * time_ms(
                           [&] {
                             for (int f = 0; f < rows; f += att_tile) {
                               const int n = std::min(att_tile, rows - f);
                               if (!qsa_ptr) {
                                 qsa_selected_attention(ix, selected, q, kv, nh, nkv, hd, gate, nh * hd, out, f, n, P,
                                                        nullptr, st, part, kQsaDecodeSplits, prefill_tc, nullptr, {},
                                                        {}, tc_parts, nullptr, false, rows);
                               } else {
                                 for (int at = 0; at < n; at += kQsaCacheTile) {
                                   const int m = std::min(kQsaCacheTile, n - at);
                                   const int* rsel = selected + size_t(at) * ix.keep;
                                   qsa_prepare(*qsa_ptr, rsel, f + at, m, rows, kv, P, nullptr, st);
                                   qsa_selected_attention(ix, rsel, q, kv, nh, nkv, hd, gate, nh * hd, out, f + at, m,
                                                          P, nullptr, st, part, kQsaDecodeSplits, prefill_tc,
                                                          qsa_ptr->map, qsa_ptr->spill, ew, tc_parts, nullptr, false,
                                                          rows);
                                 }
                               }
                             }
                           },
                           iters);
        };
        const double a_us = att_us(0);
        std::printf(" [w=%.1f ss=%.1f (sc=%.1f sel=%.1f) att=%.1f", w_us, ss_us, sc_us, sel_us, a_us);
        if (!prefill_tc && rows <= FLYX_MAX_ROWS && !ew.host_store && qsa_decode_tc_parts(1, nh, nkv, hd))
          std::printf(" att_tc1=%.1f att_tc3=%.1f", att_us(1), att_us(3));
        std::printf("] |");
      }
    }
    std::printf("\n");
  }
}

// cuda_bench dsa [ROWS] [ctx=N,...] [heads=4|8] [keep=2048] [iters=5]:
// a DSA indexer's (NemoChonk's: heads of 128 dims, binary16 keys) prompt pass whose last row sees ctx positions, at the
// engine's rows of scores a launch: the scores alone, the selection alone and both, in float32 and under
// KernelOptions::flash_fp8 (both: qsa_score_and_select, which stores no scores there).
void bench_dsa(int argc, char** argv) {
  header();
  constexpr int dim = 128;
  int rows = 2048, heads = 4, keep = 2048, iters = 5;
  std::vector<int> ctxs;
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg.rfind("ctx=", 0) == 0) ctxs = ints(arg.substr(4));
    else if (arg.rfind("heads=", 0) == 0) heads = std::atoi(arg.c_str() + 6);
    else if (arg.rfind("keep=", 0) == 0) keep = std::atoi(arg.c_str() + 5);
    else if (arg.rfind("iters=", 0) == 0) iters = std::atoi(arg.c_str() + 6);
    else rows = std::atoi(argv[i]);
  }
  if (ctxs.empty()) ctxs = {8192, 16384, 32768, 65536, 131072, 262144};
  cudaStream_t st = nullptr;
  Buffers mem;
  float* proj = mem.floats(size_t(rows) * (heads + 1) * dim, 47u, -1.f, 2.f);
  int* selected = mem.alloc<int>(size_t(rows) * keep);
  DevParams* P = mem.alloc<DevParams>(1);
  SparseIndex ix{};
  ix.dim = dim;
  ix.heads = heads;
  ix.group = 1;
  ix.keep = keep;
  ix.mode = FLYX_INDEX_DSA;
  ix.w = mem.floats(size_t(rows) * heads, 49u, 0.25f, 1.f);
  ix.ldw = heads;
  ix.w_scale = 1.f / std::sqrt(float(dim * heads));
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, 0));
  const bool fp8_cores = prop.major * 10 + prop.minor >= 89 && compiled_arch() >= 89;
  KernelOptions fp8 = g_bench_opts;
  fp8.flash_fp8 = true;
  KernelOptions own = g_bench_opts;
  own.flash_fp8 = false;
  std::printf("DSA indexer, %d x %d heads, keep %d, a pass of %d rows: us a pass\n", heads, dim, keep, rows);
  std::printf("%9s %5s | %10s %10s %10s | %10s %10s | %6s\n", "ctx", "tile", "scores", "select", "both", "fp8 scores",
              "fp8 both", "ratio");
  for (int ctx : ctxs) {
    const int stride = (ctx + 2) & ~1;
    const int tile = std::min({rows, kIndexTileMax, std::max(FLYX_MAX_ROWS, int(kQsaScoreBudget / (size_t(stride) * 4)))});
    Buffers here;
    IndexCache cache{};
    cache.max_groups = ctx;
    cache.prec = kIndexFp16;
    cache.groups = here.kv16s(size_t(ctx) * dim, 53u, -1.f, 2.f);
    float* scores = here.alloc<float>(size_t(tile) * stride);
    DevParams hp{};
    hp.position = ctx - rows;
    CK(cudaMemcpy(P, &hp, sizeof(hp), cudaMemcpyHostToDevice));
    auto us = [&](const KernelOptions& o, bool score, bool select) {
      const Launch l{st, &g_bench_scratch, &o};
      return 1e3 * time_ms(
                       [&] {
                         if (score && select) {
                           qsa_score_and_select(ix, proj, cache, 0, rows, scores, stride, selected, P, nullptr, st, true,
                                                nullptr, &l, tile);
                           return;
                         }
                         for (int f = 0; f < rows; f += tile) {
                           const int n = std::min(tile, rows - f);
                           if (score) qsa_score_groups(ix, proj, cache, f, n, scores, stride, P, nullptr, st, true, &l);
                           else qsa_select_groups(ix, scores, stride, selected, f, n, P, nullptr, st, nullptr, &l);
                         }
                       },
                       iters);
    };
    const double sc = us(own, true, false), sel = us(own, false, true), both = us(own, true, true);
    std::printf("%9d %5d | %10.1f %10.1f %10.1f | ", ctx, tile, sc, sel, both);
    if (!fp8_cores) {
      std::printf("%10s %10s | %6s\n", "-", "-", "-");
      continue;
    }
    const double sc8 = us(fp8, true, false), both8 = us(fp8, true, true);
    std::printf("%10.1f %10.1f | %6.2f\n", sc8, both8, both / both8);
  }
}

// A GDN layer's prefill pass between its projections, kernel by kernel (graphs of `layers` layers, states and buffers
// per layer).  `bf16_rows` times the BF16 in-projection path used by Q8/NVFP4 prefill passes.
void bench_gdn_prefill(int rows, int layers, bool bf16_rows) {
  const GdnDims d{16, 32, 128, 128, 4};
  const int C = d.C(), vd = d.nv * d.dv, ld = C + vd + 2 * d.nv;
  const size_t s_stride = size_t(d.nv) * d.dv * d.dk, w_stride = size_t(d.ck - 1) * C;
  GdnBufs bf = GdnBufs::prefill(rows, d);
  Buffers mem;
  std::vector<float*> S(layers), W(layers), B(layers), proj(layers);
  std::vector<bf16*> proj16(layers);
  for (int i = 0; i < layers; ++i) {
    S[i] = mem.zeroed<float>(4 * s_stride);
    W[i] = mem.zeroed<float>(4 * w_stride);
    B[i] = mem.alloc<float>(bf.floats());
    if (bf16_rows) {
      proj16[i] = mem.zeroed<bf16>(size_t(rows) * ld);
    } else {
      proj[i] = mem.zeroed<float>(size_t(rows) * ld);
    }
  }
  float* z_f32 = nullptr;
  if (bf16_rows) {
    z_f32 = mem.zeroed<float>(size_t(rows) * vd);
  }
  float* cw = mem.zeroed<float>(size_t(C) * d.ck);
  float* al = mem.zeroed<float>(d.nv);
  float* dt = mem.zeroed<float>(d.nv);
  float* gw = mem.zeroed<float>(d.dv);
  float* o = mem.alloc<float>(size_t(rows) * vd);
  float* yv = mem.alloc<float>(size_t(rows) * vd);
  DevParams* P = mem.zeroed<DevParams>(1);
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  // us a layer of the graph of body(i) for every layer i
  auto layers_us = [&](auto&& body) {
    return graph_us(st, [&] { for (int i = 0; i < layers; ++i) body(i); }, 10) / layers;
  };
  auto bufs = [&](int i) {
    GdnBufs b = bf;
    b.base = B[i];
    return b;
  };
  auto run_conv = [&](int i) {
    if (bf16_rows) gdn_conv(proj16[i], ld, cw, W[i], w_stride, kSlotCur, kSlotCur, bufs(i), kSlotCur, P, rows, st);
    else gdn_conv(proj[i], ld, cw, W[i], w_stride, kSlotCur, kSlotCur, kSkipNever, bufs(i), kSlotCur, P, rows, st);
  };
  auto run_prep = [&](int i) {
    if (bf16_rows) gdn_prep(bufs(i), kSlotCur, proj16[i] + C + vd, proj16[i] + C + vd + d.nv, ld, al, dt, P, rows, st);
    else gdn_prep(bufs(i), kSlotCur, proj[i] + C + vd, proj[i] + C + vd + d.nv, ld, al, dt, P, rows, st);
  };
  auto run_gnorm = [&](int i) {
    if (bf16_rows) gdn_gated_norm(o, z_f32, vd, gw, 1e-6f, yv, rows, d, st);
    else gdn_gated_norm(o, proj[i] + C, ld, gw, 1e-6f, yv, rows, d, st);
  };
  const double conv = layers_us(run_conv);
  const double prep = layers_us(run_prep);
  auto run_recur = [&](int i) {
    gdn_recur(S[i], s_stride, kSlotCur, kSlotCur, bufs(i), kSlotCur, P, o, rows, nullptr, kSkipNever, st);
  };
  const double recur = rows <= 1024 ? layers_us(run_recur) : 0.0;
  const double gnorm = layers_us(run_gnorm);
  bool chunk_ok = true;  // false: no chunked kernel for these rows or this device
  const double chunked =
      layers_us([&](int i) { chunk_ok &= gdn_chunk(S[i], s_stride, kSlotCur, bufs(i), P, 0, o, rows, st); });
  std::printf("prefill, %d rows (%s), us per layer: conv %.1f | prep %.1f |", rows, bf16_rows ? "bf16" : "fp32", conv,
              prep);
  if (rows <= 1024) std::printf(" recurrence %.1f |", recur);
  std::printf(" gated norm %.1f | chunked ", gnorm);
  if (chunk_ok) std::printf("%.1f\n", chunked);
  else std::printf("-\n");
  // conv and prep in one kernel (gdn_conv_prep, what a prefill pass runs): the launcher's rows a block, then others
  // (the same bits at any).
  auto conv_prep = [&](int i, int r_step) {
    if (bf16_rows)
      return gdn_conv_prep(proj16[i], ld, proj16[i] + C + vd, proj16[i] + C + vd + d.nv, ld, cw, W[i], w_stride,
                           kSlotCur, kSlotCur, bufs(i), kSlotCur, al, dt, P, rows, st, -1, -1, r_step);
    return gdn_conv_prep(proj[i], ld, proj[i] + C + vd, proj[i] + C + vd + d.nv, ld, cw, W[i], w_stride, kSlotCur,
                         kSlotCur, bufs(i), kSlotCur, al, dt, P, rows, st, -1, -1, r_step);
  };
  bool fused_ok = true;
  const double fused = layers_us([&](int i) { fused_ok &= conv_prep(i, 0); });
  if (fused_ok) {
    std::printf("  conv+prep fused %.1f (conv + prep %.1f) | rows a block:", fused, conv + prep);
    for (const int r_step : {16, 32, 64, 128})
      std::printf(" %d %.1f", r_step, layers_us([&](int i) { conv_prep(i, r_step); }));
    std::printf("\n");
  }
  // The layer as a prefill pass runs it (each kernel reads what the one before wrote).
  auto layer = [&](int i, bool chunk, bool fuse) {
    if (!fuse || !conv_prep(i, 0)) {
      run_conv(i);
      run_prep(i);
    }
    if (!chunk || !gdn_chunk(S[i], s_stride, kSlotCur, bufs(i), P, 0, o, rows, st)) run_recur(i);
    run_gnorm(i);
  };
  const double chunk_layer = layers_us([&](int i) { layer(i, true, false); });
  const double fused_layer = layers_us([&](int i) { layer(i, true, true); });
  if (rows <= 1024) {
    const double seq_layer = layers_us([&](int i) { layer(i, false, false); });
    std::printf("  layer in order, us: row by row %.1f | chunked %.1f | chunked, conv+prep fused %.1f\n", seq_layer,
                chunk_layer, fused_layer);
  } else {
    std::printf("  layer in order, us: chunked %.1f | chunked, conv+prep fused %.1f (%.1f us saved)\n", chunk_layer,
                fused_layer, chunk_layer - fused_layer);
  }
  cudaStreamDestroy(st);
}

// One GDN layer's round path between the projections (Qwen3.5-4B shapes): the
// four kernels against the one-kernel path, replayed as CUDA graphs of 24
// layers (so launch gaps count as in a round).
void bench_gdn(bool big) {
  header();
  // Qwen3.5-4B's gated delta nets (24 layers), or with `27b` Qwen3.8-27B's (48 layers, 48 value heads)
  const GdnDims d{16, big ? 48 : 32, 128, 128, 4};
  const int C = d.C(), vd = d.nv * d.dv, ld = C + vd + 2 * d.nv, layers = big ? 48 : 24;
  std::printf("%s: %d key heads, %d value heads of %d x %d, %d layers; plain decoding reads and writes the state: "
              "%.2f MB a layer\n", big ? "Qwen3.8-27B" : "Qwen3.5-4B", d.nk, d.nv, d.dk, d.dv, layers,
              2.0 * d.nv * d.dv * d.dk * 4 / 1e6);
  const size_t s_stride = size_t(d.nv) * d.dv * d.dk, w_stride = size_t(d.ck - 1) * C;
  Buffers mem;
  std::vector<float*> S(layers), W(layers), B(layers);
  GdnBufs bf = GdnBufs::round(16, d);
  for (int i = 0; i < layers; ++i) {
    S[i] = mem.zeroed<float>(4 * s_stride);
    W[i] = mem.zeroed<float>(4 * w_stride);
    B[i] = mem.alloc<float>(4 * bf.slot_stride);
  }
  float* proj = mem.zeroed<float>(size_t(16) * ld);
  float* cw = mem.zeroed<float>(size_t(C) * d.ck);
  float* al = mem.zeroed<float>(d.nv);
  float* dt = mem.zeroed<float>(d.nv);
  float* gw = mem.zeroed<float>(d.dv);
  float* o = mem.alloc<float>(size_t(16) * vd);
  DevParams* P = mem.zeroed<DevParams>(1);
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  std::printf("us per layer (graph of %d layers): rows | four kernels | one kernel | one kernel, no cluster | plain "
              "(next slot): four | one | one, no cluster\n",
              layers);
  KernelOptions nocluster_opts = g_bench_opts;
  nocluster_opts.gdn_round_cluster = false;
  for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, 16}) {
    auto four = [&](int next) {
      return graph_us(st, [&] {
        for (int i = 0; i < layers; ++i) {
          GdnBufs b = bf;
          b.base = B[i];
          gdn_conv(proj, ld, cw, W[i], w_stride, kSlotCur, next, kSkipIfStopped, b, kSlotCur, P, rows, st);
          gdn_prep(b, kSlotCur, proj + C + vd, proj + C + vd + d.nv, ld, al, dt, P, rows, st);
          gdn_recur(S[i], s_stride, kSlotCur, next, b, kSlotCur, P, o, rows, nullptr,
                    next >= 0 ? kSkipIfStopped : kSkipNever, st);
          gdn_gated_norm_split(o, proj + C, ld, gw, 1e-6f, rows, d, BL(st));
        }
      }, 50) / layers;
    };
    bool ran = true;  // false: rows the one-kernel path does not take
    // cluster: the GPU's own form (clusters of blocks on sm_90 and later); false: one CTA a head, what GPUs before
    // sm_90 run (option gdn_round_cluster=0)
    auto one = [&](int next, bool cluster) {
      Launch l = BL(st);
      if (!cluster) l.opt = &nocluster_opts;
      return graph_us(st, [&] {
        for (int i = 0; i < layers; ++i) {
          GdnBufs b = bf;
          b.base = B[i];
          ran &= gdn_round(proj, ld, cw, W[i], w_stride, S[i], s_stride, next, al, dt, gw, 1e-6f, b, P, rows, nullptr,
                           l);
        }
      }, 50) / layers;
    };
    const double a = four(-1), b = one(-1, true), n = one(-1, false);
    if (!ran) {
      std::printf("  r%-2d | %6.2f |      - |      - |\n", rows, a);
    } else if (rows == 1) {
      const double c = four(kSlotNext), e = one(kSlotNext, true), f = one(kSlotNext, false);
      const double mb = 2.0 * d.nv * d.dv * d.dk * 4 / 1e6;
      std::printf("  r%-2d | %6.2f | %6.2f | %6.2f | %6.2f | %6.2f | %6.2f (the state at %.0f GB/s)\n", rows, a, b, n,
                  c, e, f, mb / e * 1e3);
    } else {
      std::printf("  r%-2d | %6.2f | %6.2f | %6.2f |\n", rows, a, b, n);
    }
  }
  if (!big) {
    bench_gdn_prefill(1024, 24, false);
    bench_gdn_prefill(8192, 4, false);
    bench_gdn_prefill(8192, 4, true);
  }
}

}  // namespace

std::vector<Benchmark> attention_benchmarks() {
  return {
      {"attn", "[NH [SPLITS [CTX [NKV HD]]]]", "decode attention by context length, against a read of the K/V",
       kScratch, [](int c, char** v) { return bench_attn(c, v), 0; }},
      {"attnhost", "[NH NKV CTX]", "a round's attention over an FP8 cache in host memory", kScratch,
       [](int c, char** v) { return bench_attn_host(c, v), 0; }},
      {"attnround", "[NH NKV CTX [ROWS,... [HD]]]",
       "a round's attention over an FP8 (or NVFP4) cache by rows, and its bits", kScratch,
       [](int c, char** v) { return bench_attn_round(c, v); }},
      {"flash", "[NH NKV TOKENS CHUNK [HD [WINDOW [SUMS]]]]", "prefill attention of one long prompt, pass by pass",
       kScratch, [](int c, char** v) { return bench_flash(c, v, false), 0; }},
      {"flash_pack", "[NH NKV TOKENS CHUNK [HD [WINDOW]]]", "the same passes: a query head a block against two",
       kScratch, [](int c, char** v) { return bench_flash(c, v, true), 0; }},
      {"strata", "[NH NKV CTX ROWS BITS]", "a round's strata attention over a long context", kScratch,
       [](int c, char** v) { return bench_strata(c, v), 0; }},
      {"strata_mtp", "[NH NKV CTX BITS WINDOW SLICES SPLITS]", "an MTP draft step's strata attention", kScratch,
       [](int c, char** v) { return bench_strata_mtp(c, v), 0; }},
      {"qsa", "[ROWS...] [KEY=VALUE...]", "indexed attention (QSA) at 6K..1M positions", kScratch,
       [](int c, char** v) { return bench_qsa(c, v), 0; }},
      {"dsa", "[ROWS] [KEY=VALUE...]", "a DSA indexer's prompt pass, float32 and FP8 tensor cores", kScratch,
       [](int c, char** v) { return bench_dsa(c, v), 0; }},
      {"gdn", "[27b]", "a gated delta net layer between its projections, in rounds and prefill passes", kScratch,
       [](int c, char** v) { return bench_gdn(std::string(arg_or(c, v, 2, "")) == "27b"), 0; }},
  };
}

}  // namespace flyx::bench
