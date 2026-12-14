// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// ops/ple/hash.h (the host's PLE hash, the CUDA kernel's bit for bit) against ple_indices (ops/ple/ref.h): every row
// of a pass, with and without the tokens before it, across PLE EOS resets and sign-extended token ids.

#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "ops/ple/hash.h"
#include "ops/ple/ref.h"
#include "tests/common/check.h"

using flyx::test::check;

namespace {

constexpr uint64_t kMul[] = {23703573157769, 20109073645365, 8052911324071, 1234567890123, 9876543210987};
constexpr uint64_t kMod[] = {20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
                             20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171};
constexpr uint64_t kOff[] = {0,         20000003,  40000026,  60000059,  80000106,  100000165, 120000228, 140000297,
                             160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275};

flyx_ple_block block(int ngram, int heads_per_order) {
  flyx_ple_block b{};
  b.ngram = ngram;
  b.heads_per_order = heads_per_order;
  b.eos = 248044;
  b.multipliers = kMul;
  b.moduli = kMod;
  b.offsets = kOff;
  return b;
}

// ple_indices of row r of seq (the whole sequence; the pass starts at pos0), its ancestors newest first, clipped to
// what the sequence holds before r: `known` of them at most before the pass (its prev_tokens).
std::vector<int32_t> reference(const flyx_ple_block& b, const std::vector<int32_t>& seq, int pos0, int r, int known) {
  const int heads = (b.ngram - 1) * b.heads_per_order;
  std::vector<int32_t> prior;
  for (int d = 1; d < b.ngram; ++d) {
    const int at = pos0 + r - d;
    if (at < 0 || at < pos0 - known) break;
    prior.push_back(seq[size_t(at)]);
  }
  std::vector<int32_t> out(static_cast<size_t>(heads));
  flyx::ops::ple_indices(seq[size_t(pos0 + r)], prior.data(), int(prior.size()), b, out.data());
  return out;
}

}  // namespace

int main() {
  // The qwen4exp_ops_test vector (tests/ops/ple/qwen4exp_test.cpp): token 44 after 42, 43.
  {
    const flyx_ple_block b = block(3, 8);
    const int32_t tokens[] = {42, 43, 44};
    std::array<int32_t, 16> got{};
    flyx::ops::ple::hash_row(b, kMul, kOff, kMod, 0, tokens, 2, nullptr, 0, got.data());
    check(got == std::array<int32_t, 16>{15934461, 32323911, 40518776, 71991788, 81825914, 105104047, 130021251,
                                         156577564, 173528038, 186094676, 214089569, 222648464, 248932794, 275217214,
                                         290645427, 307786149},
          "three consumed tokens, as qwen4exp_ops_test pins them");
    // The same row as the first of a pass at position 2, its ancestors from prev_tokens.
    const int32_t prev[] = {42, 43};
    std::array<int32_t, 16> split{};
    flyx::ops::ple::hash_row(b, kMul, kOff, kMod, 2, tokens + 2, 0, prev, 2, split.data());
    check(split == got, "ancestors before the pass read from prev_tokens");
    // pos0 > 0 with no prev_tokens: the pass's start reads as PLE EOS.
    std::array<int32_t, 16> blind{}, start{};
    flyx::ops::ple::hash_row(b, kMul, kOff, kMod, 2, tokens + 2, 0, nullptr, 0, blind.data());
    flyx::ops::ple::hash_row(b, kMul, kOff, kMod, 0, tokens + 2, 0, nullptr, 0, start.data());
    check(blind == start, "unknown ancestors hash as a sequence start");
  }

  std::mt19937 rng(1234);
  int rows = 0;
  for (int ngram = 2; ngram <= 5; ++ngram)
    for (int hpo : {1, 2, 4}) {
      if ((ngram - 1) * hpo > 16) continue;
      const flyx_ple_block b = block(ngram, hpo);
      const int heads = (ngram - 1) * hpo;
      for (int trial = 0; trial < 40; ++trial) {
        const int len = 1 + int(rng() % 40);
        std::vector<int32_t> seq(static_cast<size_t>(len));
        for (auto& t : seq) {
          const uint32_t pick = rng() % 16;
          // EOS resets, negative ids (sign-extended into the hash), large and small ids.
          t = pick == 0 ? b.eos : pick == 1 ? -int32_t(rng() % 1000) - 1 : int32_t(rng() % 300000);
        }
        const int pos0 = int(rng() % uint32_t(len));
        const int n = len - pos0;
        for (int known : {0, 1, ngram - 1, 8}) {
          const int n_prev = std::min(known, pos0);
          const int32_t* prev = n_prev ? seq.data() + pos0 - n_prev : nullptr;
          std::vector<int32_t> pass(size_t(n) * heads);
          flyx::ops::ple::hash_pass(b, kMul, kOff, kMod, pos0, seq.data() + pos0, n, prev, n_prev, pass.data());
          for (int r = 0; r < n; ++r, ++rows) {
            const auto want = reference(b, seq, pos0, r, n_prev);
            const std::vector<int32_t> got(pass.begin() + size_t(r) * heads, pass.begin() + size_t(r + 1) * heads);
            check(got == want, "hash_pass row " + std::to_string(r) + " of ngram " + std::to_string(ngram) +
                                   " heads/order " + std::to_string(hpo) + " pos0 " + std::to_string(pos0) +
                                   " prev " + std::to_string(n_prev) + " matches ple_indices");
          }
        }
      }
    }
  check(rows > 1000, "covered " + std::to_string(rows) + " rows");
  return flyx::test::finish("ple_hash_test");
}
