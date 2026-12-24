// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "bench/quality/llama_kld_base.h"

#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <system_error>

#include "core/os/path.h"

namespace flyx::bench {

static_assert(std::endian::native == std::endian::little, "the file is little-endian, read in place");

namespace {

constexpr char kMagic[8] = {'_', 'l', 'o', 'g', 'i', 't', 's', '_'};
constexpr uint64_t kHeaderBytes = sizeof(kMagic) + 3 * sizeof(int32_t);

// uint16 values a record: the two floats, the codes, even.
int64_t record_values(int32_t n_vocab) { return 2 * ((int64_t(n_vocab) + 1) / 2) + 4; }

}  // namespace

LlamaKldPosition compare_position(const LlamaKldRecord& base, const float* log_probs, int32_t next) {
  LlamaKldPosition out;
  size_t top = 0, top_base = 0;
  for (size_t i = 0; i < base.codes.size(); ++i) {
    if (log_probs[i] > log_probs[top]) top = i;
    // log_prob grows with the code (scale >= 0, open() and next() check it): the largest code is the largest entry.
    if (base.codes[i] > base.codes[top_base]) top_base = i;
    const double lp = base.log_prob(i);
    if (lp > kLlamaKldResolved) out.kl += std::exp(lp) * (lp - double(log_probs[i]));
  }
  out.same_top = top == top_base;
  out.nll = -double(log_probs[next]);
  out.nll_base = -base.log_prob(size_t(next));
  return out;
}

bool LlamaKldBase::open(const std::string& path, std::string* err) {
  path_ = path;
  raw_.clear();
  const auto fs_path = os::to_path(path);
  in_.open(fs_path, std::ios::binary);
  if (!in_) {
    *err = "cannot open " + path;
    return false;
  }
  char magic[sizeof(kMagic)] = {};
  int32_t head[3] = {};
  if (!in_.read(magic, sizeof(magic)) || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
    *err = path + " is no llama.cpp KL base file (it does not start with _logits_)";
    return false;
  }
  if (!in_.read(reinterpret_cast<char*>(head), sizeof(head))) {
    *err = path + " ends inside its header";
    return false;
  }
  n_ctx_ = head[0];
  n_vocab_ = head[1];
  n_chunk_ = head[2];
  const std::string what = " (n_ctx " + std::to_string(n_ctx_) + ", n_vocab " + std::to_string(n_vocab_) +
                           ", n_chunk " + std::to_string(n_chunk_) + ")";
  if (n_ctx_ < 3 || n_vocab_ < 1 || n_chunk_ < 1) {
    *err = path + "'s header" + what + " gives no position to compare (n_ctx 3 or more, a vocabulary, a chunk)";
    return false;
  }
  // Every count is below 2^31, so each product below fits 64 bits but their sum might not: bound it in double first.
  const double tokens_d = double(n_ctx_) * double(n_chunk_);
  const double records_d = double(n_chunk_) * double(positions());
  const double bytes_d = double(kHeaderBytes) + 4.0 * tokens_d + 2.0 * double(record_values(n_vocab_)) * records_d;
  if (bytes_d > 9e18) {
    *err = path + "'s header" + what + " gives a file larger than any";
    return false;
  }
  const uint64_t expected = kHeaderBytes + 4 * uint64_t(n_ctx_) * uint64_t(n_chunk_) +
                            2 * uint64_t(record_values(n_vocab_)) * uint64_t(positions()) * uint64_t(n_chunk_);
  std::error_code ec;
  const uint64_t size = std::filesystem::file_size(fs_path, ec);
  if (ec) {
    *err = "cannot read the size of " + path + ": " + ec.message();
    return false;
  }
  if (size != expected) {
    *err = path + " is " + std::to_string(size) + " bytes where its header" + what + " gives " +
           std::to_string(expected) + ": not the layout of llama.cpp 075e6c75's llama-perplexity --kl-divergence-base";
    return false;
  }
  tokens_.resize(size_t(n_ctx_) * size_t(n_chunk_));
  if (!in_.read(reinterpret_cast<char*>(tokens_.data()), std::streamsize(tokens_.size() * sizeof(int32_t)))) {
    *err = path + " ends inside its tokens";
    return false;
  }
  for (size_t i = 0; i < tokens_.size(); ++i)
    if (tokens_[i] < 0 || tokens_[i] >= n_vocab_) {
      *err = path + ": token " + std::to_string(tokens_[i]) + " (chunk " + std::to_string(i / size_t(n_ctx_)) +
             ", position " + std::to_string(i % size_t(n_ctx_)) + ") is outside its vocabulary of " +
             std::to_string(n_vocab_);
      return false;
    }
  raw_.resize(size_t(record_values(n_vocab_)));
  records_read_ = 0;
  return true;
}

std::vector<int32_t> LlamaKldBase::chunk_tokens(int32_t chunk, int32_t bos) const {
  const auto begin = tokens_.begin() + std::ptrdiff_t(chunk) * n_ctx_;
  std::vector<int32_t> t(begin, begin + n_ctx_);
  if (bos >= 0) t.front() = bos;
  return t;
}

bool LlamaKldBase::next(LlamaKldRecord* r, std::string* err) {
  if (raw_.empty()) {
    *err = "no llama.cpp KL base file open";
    return false;
  }
  const int64_t chunk = records_read_ / positions(), position = first() + records_read_ % positions();
  const std::string where = " (chunk " + std::to_string(chunk) + ", position " + std::to_string(position) + ")";
  if (records_read_ >= int64_t(n_chunk_) * positions()) {
    *err = path_ + " has no record after its last" + where;
    return false;
  }
  if (!in_.read(reinterpret_cast<char*>(raw_.data()), std::streamsize(raw_.size() * sizeof(uint16_t)))) {
    *err = path_ + " ends inside a record" + where;
    return false;
  }
  ++records_read_;
  std::memcpy(&r->scale, raw_.data(), sizeof(float));
  std::memcpy(&r->floor, raw_.data() + 2, sizeof(float));
  // floor = (the least resolved logit - the largest) - log(sum exp(logit - the largest)): never above 0.
  if (!std::isfinite(r->scale) || r->scale < 0 || !std::isfinite(r->floor) || r->floor > 0) {
    *err = path_ + ": the record" + where + " has scale " + std::to_string(r->scale) + " and floor " +
           std::to_string(r->floor) + ", no distribution's";
    return false;
  }
  r->codes.assign(raw_.begin() + 4, raw_.begin() + 4 + n_vocab_);
  return true;
}

}  // namespace flyx::bench
