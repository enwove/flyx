// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// bench/quality/llama_kld_base.{h,cpp} on files this test writes in llama.cpp's KL base layout (the header comment
// of llama_kld_base.h): the header, the tokens and each chunk's as the model reads them, every record decoded to its
// log-probabilities within half a code, the entries below the floor, an odd vocabulary's unused value, the comparison
// of one position (the KL over the entries above log-probability -16, the same top-1, both next-token losses), and
// every file the reader refuses rather than misread.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

#include "bench/quality/llama_kld_base.h"
#include "core/os/path.h"
#include "tests/common/check.h"

namespace {

namespace fs = std::filesystem;
using flyx::bench::LlamaKldBase;
using flyx::bench::LlamaKldRecord;
using flyx::test::check;

// log_softmax in double.
std::vector<double> log_probs(const std::vector<float>& logits) {
  double m = -INFINITY;
  for (float v : logits) m = std::max(m, double(v));
  double sum = 0;
  for (float v : logits) sum += std::exp(double(v) - m);
  std::vector<double> out;
  for (float v : logits) out.push_back(double(v) - m - std::log(sum));
  return out;
}

// flyx's log-probabilities are float32.
std::vector<float> to_float(const std::vector<double>& v) {
  std::vector<float> out;
  for (double x : v) out.push_back(float(x));
  return out;
}

// A file in the layout, made of its parts.
struct Bytes {
  std::string s;
  void raw(const void* p, size_t n) { s.append(static_cast<const char*>(p), n); }
  void i32(int32_t v) { raw(&v, sizeof(v)); }
  void u16(uint16_t v) { raw(&v, sizeof(v)); }
  void f32(float v) { raw(&v, sizeof(v)); }
  // A record as the layout describes it: the entries more than 16 below the largest logit at the least code, the rest
  // spread over the codes between it and the largest, the scale and the floor (the least code's log-probability) first.
  void record(const std::vector<float>& logits) {
    const float hi = *std::max_element(logits.begin(), logits.end());
    const float lo = std::max(*std::min_element(logits.begin(), logits.end()), hi - 16.f);
    double sum = 0;
    for (float v : logits) sum += std::exp(double(v) - double(hi));
    const float scale = (hi - lo) / 65535.f;
    f32(scale);
    f32(float(double(lo) - double(hi) - std::log(sum)));
    for (float v : logits)
      u16(scale > 0 && v > lo ? uint16_t(std::lround(double(v - lo) / double(scale))) : uint16_t(0));
    if (logits.size() % 2) u16(0);
  }
  void header(const char* magic, int32_t n_ctx, int32_t n_vocab, int32_t n_chunk) {
    raw(magic, 8);
    i32(n_ctx);
    i32(n_vocab);
    i32(n_chunk);
  }
};

std::string write(const fs::path& dir, const std::string& name, const std::string& bytes) {
  const fs::path p = dir / name;
  std::ofstream(p, std::ios::binary).write(bytes.data(), std::streamsize(bytes.size()));
  return flyx::os::from_path(p);
}

// Whether open() refuses the file, saying `why`.
void refused(const std::string& path, const std::string& why, const char* what) {
  LlamaKldBase b;
  std::string err;
  const bool ok = b.open(path, &err);
  check(!ok && err.find(why) != std::string::npos, what);
  if (ok || err.find(why) == std::string::npos) std::printf("  open: %s\n", ok ? "accepted" : err.c_str());
}

}  // namespace

int main() {
  const fs::path dir = fs::temp_directory_path() / "flyx_llama_kld_base_test";
  fs::remove_all(dir);
  fs::create_directories(dir);

  // n_ctx 6: records of positions 3 and 4 a chunk.  A vocabulary of 5, odd: a record is 4 + 6 uint16 values.
  const int32_t kCtx = 6, kVocab = 5, kChunks = 2, kBos = 1;
  const std::vector<int32_t> tokens = {kBos, 3, 4, 2, 0, 4,  // the first chunk's, the bos first
                                       2,    0, 4, 4, 1, 3};  // the second's, its first token as the text has it
  const std::vector<std::vector<float>> logits = {
      {0.f, -15.8f, -20.f, -1.f, -2.f},  // -15.8 resolved (code > 0) but below -16 as a log-probability; -20 floored
      {3.f, 2.5f, 2.5f, -40.f, 1.f},     // -40 floored
      {0.5f, 0.5f, 0.5f, 0.5f, 0.5f},    // all equal: scale 0, every code 0
      {-1.f, 4.f, 4.f, 0.f, 2.f},        // two equal largest: the lower id is the top
  };
  Bytes good;
  good.header("_logits_", kCtx, kVocab, kChunks);
  for (int32_t t : tokens) good.i32(t);
  for (const auto& l : logits) good.record(l);
  check(good.s.size() == size_t(20 + 4 * 12 + 4 * 2 * 10), "the test's file is the size the layout gives");
  const std::string path = write(dir, "good.kld", good.s);

  {
    LlamaKldBase b;
    std::string err;
    check(b.open(path, &err), "a file in the layout opens");
    if (!err.empty()) std::printf("  open: %s\n", err.c_str());
    check(b.n_ctx() == kCtx && b.n_vocab() == kVocab && b.n_chunk() == kChunks, "its header");
    check(b.first() == 3 && b.positions() == 2, "a chunk's records are of positions n_ctx/2 .. n_ctx-2");
    check(b.first_token() == kBos, "the file's first token");
    const auto c1 = b.chunk_tokens(1, kBos);
    check(c1 == std::vector<int32_t>({kBos, 0, 4, 4, 1, 3}), "a chunk read from the bos: its first token replaced");
    check(b.chunk_tokens(1, -1) == std::vector<int32_t>({2, 0, 4, 4, 1, 3}), "a chunk read as the file holds it");
    check(b.chunk_tokens(0, kBos) == std::vector<int32_t>(tokens.begin(), tokens.begin() + kCtx),
          "the first chunk starts with the bos already");

    for (size_t r = 0; r < logits.size(); ++r) {
      LlamaKldRecord rec;
      check(b.next(&rec, &err), "a record reads");
      check(rec.codes.size() == size_t(kVocab), "a record has a code for every token (not the unused value)");
      const auto want = log_probs(logits[r]);
      const double hi = *std::max_element(logits[r].begin(), logits[r].end());
      bool close = true, floored = true;
      for (size_t i = 0; i < want.size(); ++i) {
        if (double(logits[r][i]) > hi - 16) {
          // Half a code, and float32's rounding of the floor and the scale.
          close &= std::abs(rec.log_prob(i) - want[i]) <= 0.5 * double(rec.scale) + 1e-5;
        } else {
          floored &= rec.codes[i] == 0 && rec.log_prob(i) == double(rec.floor) && want[i] <= double(rec.floor) + 1e-5;
        }
      }
      check(close, "each resolved entry's log-probability within half a code of the logits'");
      check(floored, "each entry 16 or more below the largest at the floor, at or below it");
      if (r == 2) {
        check(rec.scale == 0.f, "equal logits: scale 0");
        check(std::abs(rec.log_prob(4) + std::log(5.0)) < 1e-6, "equal logits: every entry 1/5");
      }

      // The position compared with flyx's exact log-probabilities of the same logits: the codes' rounding alone.
      const std::vector<float> same = to_float(want);
      const int32_t next = tokens[size_t(r / 2) * kCtx + 3 + r % 2 + 1];
      const auto at = flyx::bench::compare_position(rec, same.data(), next);
      check(std::abs(at.kl) <= 0.5 * double(rec.scale) + 1e-5,
            "against the same distribution: KL of the codes' rounding alone");
      check(at.same_top, "against the same distribution: the same top-1");
      check(std::abs(at.nll - at.nll_base) <= 0.5 * double(rec.scale) + 1e-5 &&
                std::abs(at.nll + want[size_t(next)]) < 1e-5,
            "the next token's losses: flyx's from its log-probabilities, llama.cpp's from the code");
    }
    LlamaKldRecord past;
    check(!b.next(&past, &err) && err.find("no record after its last") != std::string::npos, "no record past the last");
  }

  // The KL over the entries above log-probability -16, against a distribution of another top-1.
  {
    LlamaKldBase b;
    std::string err;
    check(b.open(path, &err), "the file opens again");
    LlamaKldRecord rec;
    check(b.next(&rec, &err), "its first record reads");
    const std::vector<float> q = {-2.f, -0.5f, -3.f, -1.5f, -2.5f};  // its own top-1 is token 1
    const auto lq = log_probs(q);
    const std::vector<float> lqf = to_float(lq);
    double resolved = 0, every = 0;
    for (size_t i = 0; i < lq.size(); ++i) {
      const double lp = rec.log_prob(i);
      const double term = std::exp(lp) * (lp - double(lqf[i]));
      every += term;
      if (lp > -16) resolved += term;
    }
    const auto at = flyx::bench::compare_position(rec, lqf.data(), 3);
    check(std::abs(at.kl - resolved) < 1e-12, "KL: sum p (log p - log q) over the entries with log p > -16");
    check(std::abs(every - resolved) > 1e-9, "the entries left out (a floored one, one at log p -16.2) count");
    check(!at.same_top, "another top-1");
    check(std::abs(at.nll + double(lqf[3])) < 1e-12 && std::abs(at.nll_base + rec.log_prob(3)) < 1e-12,
          "both losses of the next token");
    // Equal largest entries: each side's lowest id.
    LlamaKldRecord skip, tied;
    check(b.next(&skip, &err) && b.next(&skip, &err) && b.next(&tied, &err), "the tied record reads");
    std::vector<float> lower = {-9.f, -1.f, -1.f, -5.f, -3.f}, upper = {-9.f, -1.5f, -1.f, -5.f, -3.f};
    check(flyx::bench::compare_position(tied, lower.data(), 0).same_top, "ties on both sides: the lower ids agree");
    check(!flyx::bench::compare_position(tied, upper.data(), 0).same_top, "a tie broken the other way disagrees");
  }

  // What the reader refuses.
  refused(flyx::os::from_path(dir / "missing.kld"), "cannot open", "a file not there");
  {
    Bytes bad;
    bad.header("_logitz_", kCtx, kVocab, kChunks);
    refused(write(dir, "magic.kld", bad.s), "does not start with _logits_", "another file's start");
  }
  {
    Bytes bad;
    bad.raw("_logits_", 8);
    bad.i32(kCtx);
    bad.i32(kVocab);
    refused(write(dir, "head.kld", bad.s), "ends inside its header", "a header cut short");
  }
  for (const auto& [n_ctx, n_vocab, n_chunk] : {std::tuple{2, 5, 2}, std::tuple{6, 0, 2}, std::tuple{6, 5, 0},
                                                std::tuple{-6, 5, 2}}) {
    Bytes bad;
    bad.header("_logits_", n_ctx, n_vocab, n_chunk);
    refused(write(dir, "none.kld", bad.s), "gives no position to compare", "a header with nothing to compare");
  }
  {
    Bytes bad;
    const int32_t big = std::numeric_limits<int32_t>::max();
    bad.header("_logits_", big, big, big);
    refused(write(dir, "big.kld", bad.s), "gives a file larger than any", "a header of a file no disk holds");
  }
  {
    Bytes bad;
    bad.header("_logits_", kCtx, kVocab, kChunks);
    refused(write(dir, "empty.kld", bad.s), "where its header", "a header with no tokens or records after it");
    bad.s = good.s.substr(0, good.s.size() - 1);
    refused(write(dir, "short.kld", bad.s), "where its header", "a file one byte short");
    bad.s = good.s + '\0';
    refused(write(dir, "long.kld", bad.s), "where its header", "a file one byte long");
    bad.s = good.s.substr(0, good.s.size() - 2 * 10 * 2);  // the second chunk's two records gone
    refused(write(dir, "chunk.kld", bad.s), "where its header", "a file without its last chunk's records");
  }
  for (const int32_t token : {kVocab, -1}) {
    Bytes bad = good;
    std::memcpy(bad.s.data() + 20 + 4 * 7, &token, sizeof(token));  // the second chunk's second token
    refused(write(dir, "token.kld", bad.s), "outside its vocabulary", "a token outside the vocabulary");
  }
  for (const auto& [scale, floor, what] :
       {std::tuple{std::numeric_limits<float>::quiet_NaN(), -1.f, "a scale that is no number"},
        std::tuple{-1e-4f, -1.f, "a negative scale"}, std::tuple{1e-4f, 0.5f, "a floor above 0"},
        std::tuple{1e-4f, -std::numeric_limits<float>::infinity(), "a floor that is no number"}}) {
    Bytes bad = good;
    const size_t second = 20 + 4 * 12 + 2 * 10;  // the second record
    std::memcpy(bad.s.data() + second, &scale, sizeof(scale));
    std::memcpy(bad.s.data() + second + 4, &floor, sizeof(floor));
    LlamaKldBase b;
    std::string err;
    LlamaKldRecord rec;
    check(b.open(write(dir, "record.kld", bad.s), &err) && b.next(&rec, &err), "the record before reads");
    check(!b.next(&rec, &err) && err.find("no distribution's") != std::string::npos, what);
  }

  fs::remove_all(dir);
  return flyx::test::finish("llama_kld_base_test");
}
