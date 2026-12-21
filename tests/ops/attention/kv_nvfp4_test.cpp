// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit tests for NVFP4 K/V cache reference (ops/attention/kv_nvfp4.h), row-byte/storage helpers,
// and planner budgeting (KvCache, op_sizing, ExactStepWorkModel, copy_position_bytes).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "core/interfaces/op_sizing.h"
#include "core/plan/budget.h"
#include "core/plan/step_work.h"
#include "flyx/kv_storage.h"
#include "ops/attention/kv_nvfp4.h"
#include "ops/dtype/ref.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::kv_storage::KvFormat;
using flyx::test::check;

namespace {

void test_row_bytes_and_sizing() {
  // Muse Glimmer global layers (HD=128, nkv=2): 144 B data + 8 B scale -> 304 B exact K+V per token.
  check(kv_storage::row_bytes(2, 128, KvFormat::nvfp4) == 144, "Muse 128x2 NVFP4 data row = 144 B");
  check(ops::kv_nvfp4_row_bytes(2, 128) == 144, "ops::kv_nvfp4_row_bytes(2, 128) == 144 B");
  check(kv_storage::scale_row_bytes(2, KvFormat::nvfp4) == 8, "Muse 128x2 NVFP4 scale row = 8 B");
  check(interfaces::op_sizing::kv_exact_row_bytes(2, 128, KvFormat::nvfp4) == 304,
        "Muse 128x2 kv_exact_row_bytes = 304 B");
  check(interfaces::op_sizing::kv_exact_row_bytes(2, 128, KvFormat::fp8) == 528,
        "Muse 128x2 FP8 kv_exact_row_bytes = 528 B");
  check(interfaces::op_sizing::kv_exact_row_bytes(2, 128, KvFormat::binary16) == 1024,
        "Muse 128x2 binary16 kv_exact_row_bytes = 1024 B");

  // Padding cases (nkv * hd % 256 != 0 -> aligned up to 16 B).
  check(kv_storage::row_bytes(2, 32, KvFormat::nvfp4) == 48, "tiny golden 32x2 NVFP4 pads 36 -> 48 B");
  check(interfaces::op_sizing::kv_exact_row_bytes(2, 32, KvFormat::nvfp4) == 112,
        "tiny golden 32x2 NVFP4 exact K+V = 2 * (48 + 8) = 112 B");
  check(kv_storage::row_bytes(1, 32, KvFormat::nvfp4) == 32, "32x1 NVFP4 pads 18 -> 32 B");
  check(kv_storage::row_bytes(1, 64, KvFormat::nvfp4) == 48, "64x1 NVFP4 pads 36 -> 48 B");
  check(kv_storage::row_bytes(2, 64, KvFormat::nvfp4) == 80, "64x2 NVFP4 pads 72 -> 80 B");
  check(kv_storage::row_bytes(3, 128, KvFormat::nvfp4) == 224, "128x3 NVFP4 pads 216 -> 224 B");

  // Real-model zero-padding shapes.
  check(kv_storage::row_bytes(8, 128, KvFormat::nvfp4) == 576, "Llama/Qwen3 128x8 data row = 576 B");
  check(interfaces::op_sizing::kv_exact_row_bytes(8, 128, KvFormat::nvfp4) == 1216, "128x8 exact K+V = 1216 B");
  check(kv_storage::row_bytes(4, 256, KvFormat::nvfp4) == 576, "Qwen3.5/3.8 27B 256x4 data row = 576 B");
  check(interfaces::op_sizing::kv_exact_row_bytes(4, 256, KvFormat::nvfp4) == 1184, "256x4 exact K+V = 1184 B");
  check(kv_storage::row_bytes(8, 64, KvFormat::nvfp4) == 288, "gpt-oss 64x8 data row = 288 B");
  check(interfaces::op_sizing::kv_exact_row_bytes(8, 64, KvFormat::nvfp4) == 640, "64x8 exact K+V = 640 B");
  check(kv_storage::row_bytes(2, 256, KvFormat::nvfp4) == 288, "Qwen4 256x2 data row = 288 B");
  check(interfaces::op_sizing::kv_exact_row_bytes(2, 256, KvFormat::nvfp4) == 592, "256x2 exact K+V = 592 B");

  // Every NVFP4 data row is 16-byte aligned and scale chunks never straddle 16 B.
  for (int hd : {32, 64, 128, 256}) {
    for (int nkv : {1, 2, 3, 4, 6, 8, 16}) {
      const uint64_t pr = kv_storage::row_bytes(nkv, hd, KvFormat::nvfp4);
      check(pr % 16 == 0, "NVFP4 row_bytes is 16-byte aligned");
      const uint64_t code_bytes = uint64_t(nkv) * uint64_t(hd / 2);
      check(code_bytes % 16 == 0, "NVFP4 code region is 16-byte aligned");
      for (int h = 0; h < nkv; ++h) {
        const uint64_t off = uint64_t(h) * uint64_t(hd / 16);
        const uint64_t chunk = off & ~uint64_t(15);
        check(chunk + uint64_t(hd / 16) <= chunk + 16 && code_bytes + chunk + 16 <= pr,
              "head block scales stay within one 16-byte chunk inside PR");
      }
    }
  }

  // copy_takes: all three K/V formats (binary16, FP8, NVFP4) follow kCopyHeadDimMost (256).
  static_assert(kv_storage::copy_takes(256, KvFormat::binary16));
  static_assert(kv_storage::copy_takes(256, KvFormat::fp8));
  static_assert(kv_storage::copy_takes(256, KvFormat::nvfp4));
  static_assert(kv_storage::copy_takes(128, KvFormat::nvfp4));
  static_assert(kv_storage::copy_takes(32, KvFormat::nvfp4));
  static_assert(!kv_storage::copy_takes(512, KvFormat::binary16));
  static_assert(!kv_storage::copy_takes(512, KvFormat::nvfp4));

  // Pageable gather bounce bytes under NVFP4 use per-head NVFP4 row bytes (align16(hd/2 + hd/16)).
  for (int hd : {32, 64, 128, 256}) {
    const size_t hb = size_t(kv_storage::row_bytes(1, hd, KvFormat::nvfp4));
    check(kv_storage::pageable_gather_bytes(16, 4, hd, KvFormat::nvfp4, 32) ==
              kv_storage::pageable_gather_bytes_head(16, 4, hb, 32),
          "pageable_gather_bytes(nvfp4) matches pageable_gather_bytes_head for hd=" + std::to_string(hd));
  }

  // KvCache honors allow_scaled: global uses NVFP4, sliding window stays binary16.
  interfaces::KvCache global_kv;
  global_kv.n_kv = 2;
  global_kv.head_dim = 128;
  global_kv.allow_scaled = true;
  interfaces::KvCache swa_kv = global_kv;
  swa_kv.window = 1024;
  swa_kv.allow_scaled = false;
  interfaces::ManifestRequest req;
  req.kv_format = KvFormat::nvfp4;
  check(global_kv.format(req) == KvFormat::nvfp4 && global_kv.row_bytes(req) == 304,
        "KvCache global uses NVFP4 (304 B/tok)");
  check(swa_kv.format(req) == KvFormat::binary16 && swa_kv.row_bytes(req) == 1024,
        "KvCache sliding window stays binary16 (1024 B/tok)");

  // ExactStepWorkModel & copy_position_bytes under NVFP4.
  flyx_state st{};
  st.kind = FLYX_STATE_KV;
  st.layers = 1;
  st.n_kv = 2;
  st.head_dim = 128;
  flyx_block blk{};
  blk.kind = FLYX_BLOCK_ATTN;
  blk.attn.hidden = 512;
  blk.attn.n_heads = 32;
  blk.attn.n_kv = 2;
  blk.attn.head_dim = 128;
  blk.attn.kv = 0;
  flyx_model_desc d{};
  d.hidden = 512;
  d.n_states = 1;
  d.states = &st;
  d.n_blocks = 1;
  d.blocks = &blk;
  const uint64_t fp8_copy = plan::copy_position_bytes(d, 2, KvFormat::fp8);
  check(fp8_copy > 0, "FP8 tiered cache has copy_position_bytes > 0");
  check(plan::copy_position_bytes(d, 2, KvFormat::nvfp4) == fp8_copy,
        "NVFP4 tiered cache has the same Strata copy_position_bytes as FP8");
  const auto sw4 = plan::ExactStepWorkModel::from_desc(d, {}, KvFormat::nvfp4);
  check(sw4->visits().size() == 1 && sw4->visits()[0].kv_bytes_per_token == 304.0,
        "ExactStepWorkModel NVFP4 Muse 128x2 = 304 B/tok");
}

void test_pack_unpack_matches_round_nvfp4() {
  std::mt19937 rng(0x4E564634u);
  std::normal_distribution<float> dist(0.f, 1.5f);
  for (int hd : {32, 64, 128, 256}) {
    for (int nkv : {1, 2, 3, 4, 8}) {
      const size_t n = size_t(nkv) * size_t(hd);
      std::vector<float> x(n);
      for (size_t i = 0; i < n; ++i) x[i] = dist(rng);
      // Mix in scale diversity across heads and blocks.
      if (nkv >= 2) {
        for (int d = 0; d < hd; ++d) x[size_t(hd) + size_t(d)] *= 1e-4f;
      }
      const size_t pr = ops::kv_nvfp4_row_bytes(nkv, hd);
      std::vector<uint8_t> row(pr, 0xA5u);  // sentinel to verify pad zeroing
      std::vector<float> inv(size_t(nkv), -1.f);
      ops::kv_nvfp4_pack(x.data(), nkv, hd, row.data(), inv.data());

      // Verify padding bytes are strictly zeroed.
      const size_t used = size_t(nkv) * size_t(hd / 2) + size_t(nkv) * size_t(hd / 16);
      bool pad_zero = true;
      for (size_t b = used; b < pr; ++b) pad_zero &= (row[b] == 0);
      check(pad_zero, "padding bytes zeroed for hd=" + std::to_string(hd) + " nkv=" + std::to_string(nkv));

      // Verify unpack(pack(x)) == ops::round_nvfp4 per head bit-for-bit.
      std::vector<double> got(n), ref(n);
      ops::kv_nvfp4_unpack(row.data(), inv.data(), nkv, hd, got.data());
      for (int h = 0; h < nkv; ++h) {
        for (int d = 0; d < hd; ++d) ref[size_t(h) * size_t(hd) + size_t(d)] = double(x[size_t(h) * size_t(hd) + size_t(d)]);
        ops::round_nvfp4(ref.data() + size_t(h) * size_t(hd), hd);
      }
      bool exact = true;
      for (size_t i = 0; i < n; ++i) {
        if (got[i] != ref[i]) {
          exact = false;
          break;
        }
      }
      check(exact, "unpack(pack(x)) == ops::round_nvfp4 bit-exact for hd=" + std::to_string(hd) +
                       " nkv=" + std::to_string(nkv));
    }
  }
}

void test_edge_cases_ties_zeros_outliers() {
  // 1. All-zero head and negative-zero canonicalization (no nibble 0x8).
  {
    const int nkv = 2, hd = 32;
    std::vector<float> x(size_t(nkv) * size_t(hd), 0.f);
    for (int d = 0; d < hd; ++d) x[size_t(d)] = -0.0f;
    // Head 1 has one nonzero value plus -0.0f entries.
    x[size_t(hd)] = 3.0f;
    for (int d = 1; d < hd; ++d) x[size_t(hd) + size_t(d)] = -0.0f;
    std::vector<uint8_t> row(ops::kv_nvfp4_row_bytes(nkv, hd), 0xFFu);
    std::vector<float> inv(size_t(nkv), 0.f);
    ops::kv_nvfp4_pack(x.data(), nkv, hd, row.data(), inv.data());
    check(inv[0] == 1.0f, "all-zero head has inv == 1.0f");
    bool zero_codes_clean = true;
    for (int i = 0; i < hd / 2; ++i) zero_codes_clean &= (row[size_t(i)] == 0);
    for (int b = 0; b < hd / 16; ++b) zero_codes_clean &= (row[size_t(nkv * hd / 2 + b)] == 0);
    check(zero_codes_clean, "all-zero/-0 head packs to zero codes and zero block scales");
    // In head 1, all dims 1..31 must be +0 (code 0, never code 8).
    bool no_neg_zero = true;
    for (int d = 1; d < hd; ++d) {
      const uint8_t byte = row[size_t(hd / 2 + d / 2)];
      const uint8_t nib = (d & 1) ? uint8_t(byte >> 4) : uint8_t(byte & 0xFu);
      no_neg_zero &= (nib == 0);
    }
    check(no_neg_zero, "-0.0f beside nonzero value canonicalizes to code 0 (never 8)");
    std::vector<double> unpacked(size_t(nkv) * size_t(hd));
    ops::kv_nvfp4_unpack(row.data(), inv.data(), nkv, hd, unpacked.data());
    check(std::fabs(unpacked[size_t(hd)] - 3.0) < 1e-6, "single nonzero value 3.0 unpacks accurately");
  }

  // 2. E2M1 half-way ties (round to even code): with row max = 2688, g = 1, block max = 6 -> sc = 1.0, fac = 1.0.
  {
    const int nkv = 1, hd = 32;
    std::vector<float> x(static_cast<size_t>(hd), 0.f);
    // Block 0: max = 2688 so g = 1.0f, inv = 1.0f.
    x[0] = 2688.f;
    // Block 1: max = 6.0f so sc = e4m3(1.0) = 1.0f, fac = 1.0f; test all positive & negative midpoints.
    const float mids[14] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f,
                            -0.25f, -0.75f, -1.25f, -1.75f, -2.5f, -3.5f, -5.0f};
    const double want[14] = {0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0,
                             0.0, -1.0, -1.0, -2.0, -2.0, -4.0, -4.0};
    x[16] = 6.0f;
    for (int i = 0; i < 14; ++i) x[17 + i] = mids[i];
    std::vector<uint8_t> row(ops::kv_nvfp4_row_bytes(nkv, hd), 0);
    std::vector<float> inv(1, 0.f);
    ops::kv_nvfp4_pack(x.data(), nkv, hd, row.data(), inv.data());
    std::vector<double> unpacked(static_cast<size_t>(hd));
    ops::kv_nvfp4_unpack(row.data(), inv.data(), nkv, hd, unpacked.data());
    bool ties_ok = inv[0] == 1.0f && unpacked[0] == 2688.0 && unpacked[16] == 6.0;
    for (int i = 0; i < 14; ++i) ties_ok &= (unpacked[17 + i] == want[i]);
    check(ties_ok, "all 14 E2M1 half-way ties round to even code");
  }

  // 3. Single huge outlier beside normal and tiny blocks (subnormal E4M3 scale & underflow floor).
  {
    const int nkv = 1, hd = 64;
    std::vector<float> x(static_cast<size_t>(hd), 0.f);
    x[0] = 1e6f;           // block 0: row amax -> sc = 448, code = 6
    x[16] = 1e3f;          // block 1: bmax/amax = 1e-3 -> normal E4M3 scale
    x[32] = 10.f;          // block 2: bmax/amax = 1e-5 -> subnormal E4M3 scale
    x[48] = 1e-3f;         // block 3: bmax/amax = 1e-9 -> below E4M3 min subnormal -> 0
    std::vector<uint8_t> row(ops::kv_nvfp4_row_bytes(nkv, hd), 0);
    std::vector<float> inv(1, 0.f);
    ops::kv_nvfp4_pack(x.data(), nkv, hd, row.data(), inv.data());
    std::vector<double> unpacked(static_cast<size_t>(hd)), ref(static_cast<size_t>(hd));
    ops::kv_nvfp4_unpack(row.data(), inv.data(), nkv, hd, unpacked.data());
    for (int d = 0; d < hd; ++d) ref[size_t(d)] = double(x[size_t(d)]);
    ops::round_nvfp4(ref.data(), hd);
    check(row[size_t(hd / 2 + 0)] == 0x7Eu, "outlier block gets max E4M3 scale 0x7E (448)");
    check(std::fabs(unpacked[0] - 1e6) / 1e6 < 1e-6, "outlier value preserved to fp32 precision");
    check(std::fabs(unpacked[16] - 1e3) / 1e3 < 0.07, "1e-3 relative block stays within E4M3 step");
    check(unpacked[32] > 0.0, "1e-5 relative block uses subnormal E4M3 scale");
    check(unpacked[48] == 0.0 && row[size_t(hd / 2 + 3)] == 0, "1e-9 relative block underflows cleanly to 0");
    check(unpacked == ref, "outlier row unpack matches ops::round_nvfp4 bit-for-bit");
  }

  // 4. Exhaustive exactness: e2m1(code) * e4m3(scale) is exact in binary16 for all 16 x 127 nonnegative finite codes.
  {
    bool f16_exact = true;
    for (int s = 0; s <= 0x7E; ++s) {
      const double sv = ops::e4m3_to_double(uint8_t(s));
      for (int c = 0; c < 16; ++c) {
        const double prod = ops::e2m1_to_double(uint8_t(c)) * sv;
        if (ops::round_f16(prod) != prod) f16_exact = false;
      }
    }
    check(f16_exact, "e2m1 * e4m3 is exact in binary16 for all 16 x 127 nonnegative finite codes");
  }
}

}  // namespace

int main() {
  test_row_bytes_and_sizing();
  test_pack_unpack_matches_round_nvfp4();
  test_edge_cases_ties_zeros_outliers();
  return flyx::test::finish("kv_nvfp4_test");
}
