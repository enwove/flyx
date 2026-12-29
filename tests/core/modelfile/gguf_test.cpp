// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The GGUF reader, which reads the container and knows no model: files the
// gguf package wrote from the tiny models (make_gguf.py) give the tokenizer
// tables, stop tokens and chat template of the .flyx file of the same
// model, the file's own metadata, and its tensors under their GGUF names with
// row-major shapes; a damaged file is rejected with a message, nothing kept.
// A vision projector beside a model is the same split into shards as in one
// file, opened from any shard; a projector is never the model.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/modelfile/readers.h"
#include "core/modelfile/sampling.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "core/tokenizer/tokenizer.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

std::vector<uint8_t> read(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), {}};
}

template <class T>
void patch(std::vector<uint8_t>* data, size_t at, T value) {
  if (at > data->size() || sizeof(T) > data->size() - at) throw std::runtime_error("bad fixture patch");
  std::memcpy(data->data() + at, &value, sizeof(T));
}

size_t locate(const std::vector<uint8_t>& data, const std::string& s) {
  const auto at = std::search(data.begin(), data.end(), s.begin(), s.end());
  if (at == data.end()) throw std::runtime_error("missing fixture string " + s);
  return size_t(at - data.begin());
}

// The same model as .flyx (python/convert) and as GGUF.
void same_file(const std::string& canonical, const std::string& gguf, const std::string& arch) {
  ModelFile a, b;
  std::string error;
  if (!a.open(canonical, &error) || !b.open(gguf, &error)) {
    check(false, error);
    return;
  }
  const auto& h = b.header();
  check(b.arch() == arch && a.arch() == arch, "architecture name: " + gguf);
  check(h.at("source").at("format") == "gguf" && h.at("gguf").at("general.architecture") == arch &&
            h.at("gguf").contains(arch + ".embedding_length") && !h.at("gguf").contains("tokenizer.ggml.tokens"),
        "the file's metadata, without the vocabulary");

  auto ae = a.eos_ids(), be = b.eos_ids();
  std::sort(ae.begin(), ae.end());
  std::sort(be.begin(), be.end());
  check(ae == be, "stop tokens");
  for (const char* key : {"tokenizer.vocab", "tokenizer.merges", "chat_template.jinja"})
    check(!a.blob(key).empty() && a.blob(key) == b.blob(key), std::string("blob ") + key);
  Tokenizer ta, tb;
  check(ta.load(a, &error) && tb.load(b, &error), "tokenizer loads: " + error);
  for (const std::string s : {"Hello world! 123", "<|im_start|>user\nhello<|im_end|>\n<think>abc</think>",
                             "e\xcc\x81! \n\t<|endoftext|>"}) {
    check(ta.encode(s) == tb.encode(s), "raw prompt tokenization");
    const std::vector<TextSpan> literal;
    check(ta.encode(s, &literal) == tb.encode(s, &literal), "client text special-token handling");
  }

  // A matrix both files store the same way: the first layer's down projection.
  const auto* x = a.tensor("target.L0.mlp.down");
  const auto* y = b.tensor("blk.0.ffn_down.weight");
  bool same = x && y && x->ndim == 2 && y->ndim == 2 && x->shape[0] == y->shape[0] && x->shape[1] == y->shape[1] &&
              std::string(y->name) == "blk.0.ffn_down.weight";
  auto value = [](const flyx_tensor_view* t, size_t i) {  // float32 or bf16
    float v;
    if (t->dtype == FLYX_DT_F32) {
      std::memcpy(&v, static_cast<const uint8_t*>(t->data) + 4 * i, 4);
    } else {
      uint16_t h;
      std::memcpy(&h, static_cast<const uint8_t*>(t->data) + 2 * i, 2);
      const uint32_t bits = uint32_t(h) << 16;
      std::memcpy(&v, &bits, 4);
    }
    return v;
  };
  for (size_t i = 0; same && i < size_t(x->shape[0] * x->shape[1]); ++i) same = value(x, i) == value(y, i);
  check(same, "a matrix under its GGUF name: row-major shape and values");
}

void damaged(const std::string& path) {
  const auto original = read(path);
  auto reject = [&](const std::vector<uint8_t>& data, const std::string& what) {
    ModelFile::Contents c;
    std::string error;
    const bool ok = modelfile::read_gguf(data.data(), data.size(), "fixture", &c, &error);
    check(!ok && !error.empty() && c.tensors.empty() && c.owned.empty(), "reject " + what + (ok ? "" : ": " + error));
  };
  for (size_t length : {size_t(0), size_t(3), size_t(7), size_t(23), original.size() / 2, original.size() - 1})
    reject({original.begin(), original.begin() + length}, "truncation at " + std::to_string(length));
  for (uint32_t ver : {1u, 4u, 0x03000000u}) {
    auto data = original;
    patch(&data, 4, ver);
    reject(data, "version/byte order");
  }
  for (size_t at : {size_t(8), size_t(16), size_t(24)}) {
    auto data = original;
    patch(&data, at, UINT64_MAX);
    reject(data, "count/string overflow");
  }
  const std::string name = "token_embd.weight";
  const size_t info = locate(original, name) + name.size();
  uint32_t rank;
  std::memcpy(&rank, original.data() + info, 4);
  for (auto [at, value] : std::vector<std::pair<size_t, uint64_t>>{
           {info + 4, 0}, {info + 4, UINT64_MAX}, {info + 4 + rank * 8 + 4, UINT64_MAX - 31}, {info + 4 + rank * 8 + 4, 1}}) {
    auto data = original;
    patch(&data, at, value);
    reject(data, "tensor shape/offset");
  }
  {
    auto data = original;
    patch(&data, info, uint32_t(5));
    reject(data, "rank");
  }
  {
    auto data = original;
    patch(&data, info + 4 + rank * 8, uint32_t(999));
    reject(data, "unknown tensor type");
  }
  {
    auto data = original;
    patch(&data, info + 4 + rank * 8 + 4, uint64_t(0));
    reject(data, "overlapping tensor ranges");
  }
  const size_t tokens = locate(original, "tokenizer.ggml.tokens") + std::strlen("tokenizer.ggml.tokens") + 4;
  {
    auto data = original;
    patch(&data, tokens + 4, UINT64_MAX);
    reject(data, "array size overflow");
  }
  {
    auto data = original;
    patch(&data, tokens, uint32_t(99));
    reject(data, "unknown array element type");
  }
  const std::string nfc = "tokenizer.ggml.normalizer.nfc";
  {
    auto data = original;
    data[locate(original, nfc) + nfc.size() + 4] = 2;
    reject(data, "invalid boolean");
  }
  {
    auto data = original;
    data[locate(data, "blk.0.attn_k.weight") + 11] = 'q';
    reject(data, "duplicate tensor name");
  }
  ModelFile::Contents c;
  std::string error;
  auto data = original;
  patch(&data, 4, uint32_t(2));
  check(modelfile::read_gguf(data.data(), data.size(), "v2", &c, &error), "GGUF version 2");
  check(data.size() == original.size() && std::equal(data.begin() + 8, data.end(), original.begin() + 8),
        "the reader leaves the mapping unchanged");
  // An architecture this build has no model for is the reader's to read all the same.
  data = original;
  std::memcpy(data.data() + locate(data, "general.architecture") + std::strlen("general.architecture") + 12, "llama", 5);
  check(modelfile::read_gguf(data.data(), data.size(), "arch", &c, &error) && c.arch == "llama",
        "any architecture name is read");
}

// Gemma 4's kind of tokenizer (SentencePiece's BPE) as llama.cpp's converter writes it into a GGUF file
// (tokenizer.ggml.model gemma4), and through python/convert from its tokenizer.json (gemma4_tokenizer.py): the same
// description and tables, the marks of its replies text in both (special in the tokenizer.json), the same tokens.
void same_gemma4_tokenizer(const std::string& flyx, const std::string& gguf) {
  ModelFile a, b;
  std::string error;
  if (!a.open(flyx, &error) || !b.open(gguf, &error)) {
    check(false, error);
    return;
  }
  check(a.header().at("tokenizer") == b.header().at("tokenizer") &&
            a.header().at("tokenizer").value("pretokenizer", "") == "gemma4",
        "gemma4 tokenizer: the same description (pipeline gemma4, the byte tokens' ids)");
  for (const char* key : {"tokenizer.vocab", "tokenizer.merges"})
    check(!a.blob(key).empty() && a.blob(key) == b.blob(key), std::string("gemma4 tokenizer: blob ") + key);
  auto added = [](const ModelFile& f) {
    const auto blob = f.blob("tokenizer.added");
    return nlohmann::json::parse(blob.begin(), blob.end(), nullptr, false);
  };
  const auto added_a = added(a);
  auto special = [&](const std::string& content) {  // 1 special, 0 text, -1 not added
    for (const auto& t : added_a)
      if (t.is_object() && t.value("content", "") == content) return t.value("special", true) ? 1 : 0;
    return -1;
  };
  check(added_a.is_array() && added_a == added(b) && special("<bos>") == 1 && special("<eos>") == 1 &&
            special("<turn|>") == 1 && special("<|channel>") == 0 && special("<tool_call|>") == 0,
        "gemma4 tokenizer: the same added tokens; <bos>, <eos> (a normal token in the GGUF file) and its turns' "
        "marks special, its replies' marks text");
  Tokenizer ta, tb;
  check(ta.load(a, &error) && tb.load(b, &error), "gemma4 tokenizer loads: " + error);
  for (const std::string s : {"the quick  brown fox\n\nline two ", "<|turn>user\nhi<turn|><|channel>thought<channel|>",
                             "na\xc3\xafve \xe6\x97\xa5\xe6\x9c\xac \xf0\x9f\x98\x80"}) {
    check(ta.encode(s) == tb.encode(s), "gemma4 tokenizer: raw prompt tokenization");
    const std::vector<TextSpan> literal;
    check(ta.encode(s, &literal) == tb.encode(s, &literal), "gemma4 tokenizer: client text special-token handling");
  }
}

// Where the elements of a GGUF metadata array (`key`, of `element` type) begin in the file: each string's bytes and
// its length (element 8), or each 4-byte integer (4, 5; length 4).
std::vector<std::pair<size_t, size_t>> gguf_array(const std::vector<uint8_t>& data, const std::string& key,
                                                  uint32_t element) {
  size_t at = locate(data, key) + key.size();
  uint32_t type = 0, got = 0;
  uint64_t count = 0;
  if (at + 16 > data.size()) throw std::runtime_error("bad fixture array " + key);
  std::memcpy(&type, data.data() + at, 4);
  std::memcpy(&got, data.data() + at + 4, 4);
  std::memcpy(&count, data.data() + at + 8, 8);
  if (type != 9 || got != element) throw std::runtime_error("fixture array of another type: " + key);
  at += 16;
  std::vector<std::pair<size_t, size_t>> out;
  for (uint64_t i = 0; i < count; ++i) {
    uint64_t length = 4;
    if (element == 8) {
      if (at + 8 > data.size()) throw std::runtime_error("bad fixture array " + key);
      std::memcpy(&length, data.data() + at, 8);
      at += 8;
    }
    if (length > data.size() - at) throw std::runtime_error("bad fixture array " + key);
    out.push_back({at, size_t(length)});
    at += size_t(length);
  }
  return out;
}

// A gemma4 tokenizer whose byte tokens are not <0x00>..<0xFF> once each, or with a raw space in a piece (SentencePiece
// writes a space U+2581): rejected with a message, nothing kept.
void damaged_gemma4_tokenizer(const std::string& path) {
  const auto original = read(path);
  const auto tokens = gguf_array(original, "tokenizer.ggml.tokens", 8);
  const auto types = gguf_array(original, "tokenizer.ggml.token_type", 5);
  auto text = [&](size_t i) { return std::string(original.begin() + tokens[i].first,
                                                 original.begin() + tokens[i].first + tokens[i].second); };
  auto token = [&](const std::string& s) {
    for (size_t i = 0; i < tokens.size(); ++i)
      if (text(i) == s) return i;
    throw std::runtime_error("missing fixture token " + s);
  };
  auto type_at = [&](size_t i) {
    int32_t t;
    std::memcpy(&t, original.data() + types.at(i).first, 4);
    return t;
  };
  auto reject = [&](const std::vector<uint8_t>& data, const std::string& what, const std::string& because) {
    ModelFile::Contents c;
    std::string error;
    const bool ok = modelfile::read_gguf(data.data(), data.size(), "fixture", &c, &error);
    check(!ok && error.find(because) != std::string::npos && c.tensors.empty() && c.owned.empty(),
          "reject a gemma4 tokenizer with " + what + (ok ? "" : ": " + error));
  };
  {
    ModelFile::Contents c;
    std::string error;
    check(tokens.size() == types.size() && type_at(token("<0x41>")) == 6 &&
              modelfile::read_gguf(original.data(), original.size(), "fixture", &c, &error),
          "the gemma4 tokenizer as written: " + error);
  }
  // Two hexadecimal digits: no sign (a negative byte indexed far past the reader's table of 256), space or other.
  for (const char* digits : {"G1", "-1", "+1", " 1", "-F"}) {
    auto data = original;
    std::memcpy(data.data() + tokens[token("<0x41>")].first + 3, digits, 2);
    reject(data, std::string("byte token <0x") + digits + ">", "byte token is not <0xNN>");
  }
  {
    auto data = original;  // <0x6A> written <0x4a>: byte 0x4A's second token (the same text twice is a duplicate)
    std::memcpy(data.data() + tokens[token("<0x6A>")].first + 3, "4a", 2);
    reject(data, "the token of byte 0x4A twice", "byte token twice");
  }
  {
    auto data = original;
    const int32_t normal = 1;
    std::memcpy(data.data() + types[token("<0x41>")].first, &normal, 4);
    reject(data, "no byte token for 0x41 (<0x41> a piece)", "without the token of byte 65");
  }
  {
    auto data = original;
    bool patched = false;
    for (size_t i = 0; i < tokens.size() && !patched; ++i) {
      if (type_at(i) != 1 || text(i).front() == '<') continue;  // a learned piece, not <eos>
      for (size_t k = 0; k < tokens[i].second && !patched; ++k) {
        uint8_t& c = data[tokens[i].first + k];
        if (c >= 'a' && c <= 'z') {
          c = ' ';
          patched = true;
        }
      }
    }
    check(patched, "a piece with a letter in the gemma4 tokenizer");
    reject(data, "a space in a piece", "token with a space in it");
  }
}

void quantization_version(const std::string& path) {
  auto data = read(path);
  const std::string key = "general.quantization_version";
  patch(&data, locate(data, key) + key.size() + 4, uint32_t(3));
  ModelFile::Contents c;
  std::string error;
  check(!modelfile::read_gguf(data.data(), data.size(), "quant", &c, &error) &&
            error.find("quantization version") != std::string::npos,
        "reject another GGUF quantization version");
}

void split_gguf(const std::string& dir) {
  namespace fs = std::filesystem;
  const std::string single = dir + "/tiny_gguf.gguf";
  const std::string shard1 = dir + "/tiny_split-00001-of-00003.gguf";
  const std::string shard2 = dir + "/tiny_split-00002-of-00003.gguf";
  const std::string shard3 = dir + "/tiny_split-00003-of-00003.gguf";
  const std::string q8_single = dir + "/tiny_q8.gguf";
  const std::string q8_shard1 = dir + "/tiny_q8_split-00001-of-00002.gguf";

  ModelFile ref, s1, s2;
  std::string err;
  check(ref.open(single, &err), "open single GGUF: " + err);
  check(s1.open(shard1, &err), "open split GGUF from shard 1: " + err);
  check(s2.open(shard2, &err), "open split GGUF from shard 2: " + err);
  if (s1.arch().empty() || s2.arch().empty()) return;

  check(s1.header().at("source").at("shards") == 3 && s2.header().at("source").at("shards") == 3,
        "split GGUF records shard count");
  check(s1.tensor_names().size() == ref.tensor_names().size() && s2.tensor_names().size() == ref.tensor_names().size(),
        "split GGUF exposes all tensors across shards");
  std::atomic<bool> stop{false};
  s1.read_ahead(stop);
  bool exact = true;
  for (const std::string& name : ref.tensor_names()) {
    const auto* a = ref.tensor(name);
    const auto* b = s1.tensor(name);
    const auto* c = s2.tensor(name);
    if (!a || !b || !c || a->dtype != b->dtype || a->nbytes != b->nbytes || a->ndim != b->ndim ||
        std::string(b->name) != name || std::string(c->name) != name ||
        std::memcmp(a->data, b->data, a->nbytes) != 0 || std::memcmp(a->data, c->data, a->nbytes) != 0) {
      exact = false;
      break;
    }
  }
  check(exact, "split GGUF tensor bytes, dtypes, shapes, and names match single file");
  const uint64_t expected_bytes = fs::file_size(os::to_path(shard1)) + fs::file_size(os::to_path(shard2)) +
                                  fs::file_size(os::to_path(shard3));
  check(s1.bytes() == expected_bytes && s2.bytes() == expected_bytes, "split GGUF bytes() sums all shards");
  check(gguf_peek(shard1).valid && gguf_peek(shard1).mtp_layers == gguf_peek(single).mtp_layers &&
            gguf_peek(shard2).valid && gguf_peek(shard2).mtp_layers == gguf_peek(single).mtp_layers,
        "gguf_peek's MTP layers on shard 1 and shard 2");

  // Quantized split GGUF
  ModelFile qref, qs1;
  check(qref.open(q8_single, &err) && qs1.open(q8_shard1, &err), "open quantized split GGUF: " + err);
  bool qexact = qs1.tensor_names().size() == qref.tensor_names().size();
  for (const std::string& name : qref.tensor_names()) {
    const auto* a = qref.tensor(name);
    const auto* b = qs1.tensor(name);
    if (!a || !b || a->dtype != b->dtype || a->nbytes != b->nbytes || std::memcmp(a->data, b->data, a->nbytes) != 0)
      qexact = false;
  }
  check(qexact, "quantized split GGUF matches single quantized GGUF");

  // Failure modes in an isolated temp directory
  const fs::path tmp = fs::temp_directory_path() / ("flyx-split-gguf-test-" + std::to_string(os::process_id()));
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp, ec);
  auto cleanup = [&] { fs::remove_all(tmp, ec); };
  try {
    // Missing shard 3
    fs::copy_file(os::to_path(shard1), tmp / "m-00001-of-00003.gguf", fs::copy_options::overwrite_existing);
    fs::copy_file(os::to_path(shard2), tmp / "m-00002-of-00003.gguf", fs::copy_options::overwrite_existing);
    ModelFile bad;
    err.clear();
    check(!bad.open(os::from_path(tmp / "m-00001-of-00003.gguf"), &err) && err.find("missing split") != std::string::npos,
          "reject missing split shard: " + err);

    // Non-split filename for a split shard
    fs::copy_file(os::to_path(shard1), tmp / "wrong_name.gguf", fs::copy_options::overwrite_existing);
    err.clear();
    check(!bad.open(os::from_path(tmp / "wrong_name.gguf"), &err) && err.find("-XXXXX-of-YYYYY") != std::string::npos,
          "reject split GGUF with non-shard filename: " + err);

    // Mismatched split.no (put shard 2 bytes at shard 3 path)
    fs::copy_file(os::to_path(shard2), tmp / "m-00003-of-00003.gguf", fs::copy_options::overwrite_existing);
    err.clear();
    check(!bad.open(os::from_path(tmp / "m-00001-of-00003.gguf"), &err) && err.find("split.no") != std::string::npos,
          "reject mismatched split.no: " + err);

    // Mismatched filename total count
    fs::copy_file(os::to_path(shard1), tmp / "badcnt-00001-of-00002.gguf", fs::copy_options::overwrite_existing);
    err.clear();
    check(!bad.open(os::from_path(tmp / "badcnt-00001-of-00002.gguf"), &err) &&
              err.find("header says 3") != std::string::npos,
          "reject split.count mismatch with filename: " + err);
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
}

// A GGUF file of float tensors, as a projector's converter writes one: its metadata (strings, split.no and
// split.count as u16, split.tensors.count as i32; a tokenizer's u32 ids, bools and arrays) and its tensors, row-major
// shapes given.
class GgufBytes {
 public:
  void str(const std::string& key, const std::string& v) {
    this->key(key, 8);
    u64(v.size());
    bytes(v);
  }
  void u16(const std::string& key, uint16_t v) {
    this->key(key, 2);
    raw(&v, 2);
  }
  void u32(const std::string& key, uint32_t v) {
    this->key(key, 4);
    raw(&v, 4);
  }
  void i32(const std::string& key, int32_t v) {
    this->key(key, 5);
    raw(&v, 4);
  }
  void f32(const std::string& key, float v) {
    this->key(key, 6);
    raw(&v, 4);
  }
  void boolean(const std::string& key, bool v) {
    this->key(key, 7);
    const uint8_t b = v ? 1 : 0;
    raw(&b, 1);
  }
  void strs(const std::string& key, const std::vector<std::string>& v) {
    this->key(key, 9);
    const uint32_t string = 8;
    raw(&string, 4);
    u64(v.size());
    for (const std::string& s : v) {
      u64(s.size());
      bytes(s);
    }
  }
  void i32s(const std::string& key, const std::vector<int32_t>& v) {
    this->key(key, 9);
    const uint32_t int32 = 5;
    raw(&int32, 4);
    u64(v.size());
    raw(v.data(), v.size() * 4);
  }
  void tensor(const std::string& name, const std::vector<uint64_t>& shape, const std::vector<float>& values) {
    tensors_.push_back({name, shape, values});
  }
  std::vector<uint8_t> data() const {
    std::vector<uint8_t> out = {'G', 'G', 'U', 'F'};
    auto put = [&](const void* p, size_t n) { out.insert(out.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n); };
    const uint32_t version = 3;
    const uint64_t n_tensors = tensors_.size(), n_kv = n_kv_;
    put(&version, 4);
    put(&n_tensors, 8);
    put(&n_kv, 8);
    out.insert(out.end(), kv_.begin(), kv_.end());
    uint64_t offset = 0;
    for (const auto& t : tensors_) {
      const uint64_t len = t.name.size();
      const uint32_t rank = uint32_t(t.shape.size()), f32 = 0;
      put(&len, 8);
      put(t.name.data(), t.name.size());
      put(&rank, 4);
      for (size_t d = t.shape.size(); d-- > 0;) put(&t.shape[d], 8);  // the fastest dimension first
      put(&f32, 4);
      put(&offset, 8);
      offset += (t.values.size() * 4 + 31) / 32 * 32;
    }
    if (!tensors_.empty()) out.resize((out.size() + 31) / 32 * 32);
    for (const auto& t : tensors_) {
      put(t.values.data(), t.values.size() * 4);
      out.resize((out.size() + 31) / 32 * 32);
    }
    return out;
  }
  void write(const std::filesystem::path& path) const {
    auto out = data();
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(out.data()), std::streamsize(out.size()));
  }

 private:
  struct Tensor {
    std::string name;
    std::vector<uint64_t> shape;
    std::vector<float> values;
  };
  void raw(const void* p, size_t n) { kv_.insert(kv_.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n); }
  void u64(uint64_t v) { raw(&v, 8); }
  void bytes(const std::string& v) { kv_.insert(kv_.end(), v.begin(), v.end()); }
  void key(const std::string& k, uint32_t type) {
    u64(k.size());
    bytes(k);
    raw(&type, 4);
    ++n_kv_;
  }
  std::vector<uint8_t> kv_;
  uint64_t n_kv_ = 0;
  std::vector<Tensor> tensors_;
};

void sampling_metadata() {
  GgufBytes file;
  file.str("general.architecture", "inkling2_loop");
  file.f32("general.sampling.temp", 1);
  file.i32("general.sampling.top_k", 0);
  file.f32("general.sampling.top_p", 1);
  file.f32("general.sampling.min_p", 0);
  file.tensor("weight", {1}, {1.f});
  ModelFile::Contents c;
  std::string err;
  auto data = file.data();
  auto parse = [&] { return modelfile::read_gguf(data.data(), data.size(), "test", &c, &err, false); };
  check(parse(), "GGUF with optional sampling fields loads " + err);
  auto fields = read_model_sampling(c.header);
  check(fields.gguf.temperature == 1 && fields.gguf.top_k == 0 && fields.gguf.top_p == 1 &&
        fields.warnings.empty() && c.header.at("gguf").at("general.sampling.min_p") == 0,
        "explicit GGUF settings and inactive original metadata");
  std::string key = "general.sampling.temp";
  patch(&data, locate(data, key) + key.size() + 4, std::numeric_limits<float>::quiet_NaN());
  check(parse(), "an optional NaN does not prevent loading " + err);
  fields = read_model_sampling(c.header);
  check(!fields.gguf.temperature && fields.gguf.top_k == 0 && fields.warnings.size() == 1,
        "invalid optional temperature diagnosed without losing other defaults");
  file.f32("inkling2_loop.attention.layer_norm_rms_epsilon", std::numeric_limits<float>::infinity());
  data = file.data();
  check(!parse(), "nonfinite architecture metadata still rejects the file");
}

// A vision projector (general.type mmproj) beside a model: one file, and the same tensors in two shards whose second
// says nothing of its type, or says the same; opened from either shard, each gives the one file's tensors.  Refused:
// a projector as the model, single or split, and shards of two types.
void projector_split(const std::string& dir) {
  namespace fs = std::filesystem;
  const fs::path tmp = fs::temp_directory_path() / ("flyx-mmproj-split-test-" + std::to_string(os::process_id()));
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp, ec);
  struct T {
    std::string name;
    std::vector<uint64_t> shape;
    std::vector<float> values;
  };
  const std::vector<T> tensors = {{"v.patch_embd.weight", {2, 3}, {0.5f, -1.25f, 2, 3.75f, -0.125f, 6}},
                                  {"v.blk.0.attn_q.weight", {4}, {1, 2, 4, 8}},
                                  {"mm.0.weight", {3, 2}, {-6, 5, -4, 3, -2, 1}}};
  // first..last of `tensors` into one file: its metadata, then split keys when it is one of `count` shards.
  auto write = [&](const std::string& file, size_t first, size_t last, const char* type, int no, int count) {
    GgufBytes g;
    g.str("general.architecture", "clip");
    if (type) g.str("general.type", type);
    if (first == last) g.str("general.name", std::string(30, 'x'));  // Ends six bytes before alignment.
    if (count > 1) {
      g.u16("split.no", uint16_t(no));
      g.u16("split.count", uint16_t(count));
      g.i32("split.tensors.count", int32_t(tensors.size()));
    }
    for (size_t i = first; i < last; ++i) g.tensor(tensors[i].name, tensors[i].shape, tensors[i].values);
    g.write(tmp / file);
    return os::from_path(tmp / file);
  };
  const std::string single = write("mmproj.gguf", 0, 3, "mmproj", 0, 1);
  const std::string empty1 = write("empty-00001-of-00002.gguf", 0, 0, "mmproj", 0, 2);
  const std::string empty2 = write("empty-00002-of-00002.gguf", 0, 3, nullptr, 1, 2);
  check(fs::file_size(os::to_path(empty1)) % 32 == 26, "metadata-only first shard ends six bytes before alignment");
  const std::string split1 = write("mmproj-00001-of-00002.gguf", 0, 2, "mmproj", 0, 2);
  const std::string split2 = write("mmproj-00002-of-00002.gguf", 2, 3, nullptr, 1, 2);       // says no type
  const std::string typed1 = write("typed-00001-of-00002.gguf", 0, 1, "mmproj", 0, 2);
  const std::string typed2 = write("typed-00002-of-00002.gguf", 1, 3, "mmproj", 1, 2);       // says the same
  const std::string mixed1 = write("mixed-00001-of-00002.gguf", 0, 2, "mmproj", 0, 2);
  const std::string mixed2 = write("mixed-00002-of-00002.gguf", 2, 3, "model", 1, 2);        // another type
  const std::string model1 = write("modelmix-00001-of-00002.gguf", 0, 2, nullptr, 0, 2);
  const std::string model2 = write("modelmix-00002-of-00002.gguf", 2, 3, "mmproj", 1, 2);   // a model's shard 1

  // The reader, as ModelFile::add calls it (no tokenizer): the names and the values, in order.
  auto contents = [](const std::string& path, std::vector<std::unique_ptr<os::MappedFile>>* maps,
                     ModelFile::Contents* c, std::string* err) {
    maps->clear();
    maps->push_back(std::make_unique<os::MappedFile>());
    return maps->back()->open(path, err) && modelfile::read_gguf(maps, path, c, err, /*need_tokenizer=*/false);
  };
  std::vector<std::unique_ptr<os::MappedFile>> one_maps;
  ModelFile::Contents one;
  std::string err;
  check(contents(single, &one_maps, &one, &err), "a single-file projector opens beside a model: " + err);
  bool values_ok = one.names.size() == tensors.size();
  for (const T& t : tensors) {
    const auto it = one.index.find(t.name);
    values_ok = values_ok && it != one.index.end() && one.tensors[it->second].nbytes == t.values.size() * 4 &&
                std::memcmp(one.tensors[it->second].data, t.values.data(), t.values.size() * 4) == 0;
  }
  check(values_ok, "the single-file projector's tensors are the ones written");
  for (const std::string& path : {split1, split2, typed1, typed2, empty1, empty2}) {
    std::vector<std::unique_ptr<os::MappedFile>> maps;
    ModelFile::Contents c;
    err.clear();
    const bool opened = contents(path, &maps, &c, &err);
    bool same = opened && c.names == one.names && c.header.at("source").at("shards") == 2 &&
                c.arch == one.arch && c.header.at("gguf").at("general.type") == "mmproj";
    for (size_t i = 0; same && i < one.tensors.size(); ++i) {
      const auto& a = one.tensors[i];
      const auto& b = c.tensors[c.index.at(one.names[i])];
      same = a.dtype == b.dtype && a.ndim == b.ndim && a.nbytes == b.nbytes &&
             std::equal(a.shape, a.shape + a.ndim, b.shape) && std::memcmp(a.data, b.data, a.nbytes) == 0;
    }
    check(same, "a split projector opened from " + fs::path(path).filename().string() +
                    " gives the single file's tensor names and values " + err);
  }
  {
    // Cut into the final tensor (three floats with 20 trailing padding bytes).
    fs::resize_file(os::to_path(empty2), fs::file_size(os::to_path(empty2)) - 21);
    std::vector<std::unique_ptr<os::MappedFile>> maps;
    ModelFile::Contents c;
    check(!contents(empty1, &maps, &c, &err) && err.find("tensor outside the file") != std::string::npos,
          "truncated tensor-bearing sibling is refused");
  }
  // Through ModelFile, beside the tiny model: one companion per projector, its tensors under companion names.
  ModelFile mf;
  err.clear();
  bool added = mf.open(dir + "/tiny_gguf.gguf", &err) && mf.add(single, &err) && mf.add(split1, &err) &&
               mf.add(split2, &err) && mf.add(typed2, &err);
  check(added && mf.companions() == 4, "ModelFile::add takes a single and a split projector from either shard " + err);
  bool companions_same = added && mf.companions() == 4;
  for (int i = 1; companions_same && i < 4; ++i)
    for (const T& t : tensors) {
      const auto* a = mf.tensor(ModelFile::companion_name(0, t.name));
      const auto* b = mf.tensor(ModelFile::companion_name(i, t.name));
      companions_same = companions_same && a && b && a->nbytes == b->nbytes && std::memcmp(a->data, b->data, a->nbytes) == 0;
    }
  check(companions_same, "the split projector's companions hold the single file's tensors");

  // Refused: a projector as the model (single, split from either shard), and shards of two types.
  for (const std::string& path : {single, split1, split2}) {
    ModelFile primary;
    err.clear();
    const bool refused = !primary.open(path, &err) && err.find("multimodal projector") != std::string::npos;
    check(refused, "a projector is not the model (" + fs::path(path).filename().string() + "): " + err);
  }
  for (const std::string& path : {mixed1, mixed2, model1, model2}) {
    ModelFile beside;
    err.clear();
    const bool refused = beside.open(dir + "/tiny_gguf.gguf", &err) && !beside.add(path, &err) &&
                         err.find("general.type") != std::string::npos && err.find("does not match") != std::string::npos;
    check(refused, "shards of two types are refused (" + fs::path(path).filename().string() + "): " + err);
  }
  fs::remove_all(tmp, ec);
}

void companion_skips_tokenizer(const std::string& path) {
  const auto original = read(path);
  ModelFile::Contents c;
  std::string err;
  const bool ok = modelfile::read_gguf(original.data(), original.size(), path, &c, &err, /*need_tokenizer=*/false);
  check(ok && c.owned.empty() && c.blobs.empty() && !c.tensors.empty() && c.header.contains("gguf") &&
            c.header.at("gguf").contains("general.architecture"),
        "companion GGUF skips unused tokenizer blobs while keeping metadata and tensors");

  ModelFile mf;
  check(mf.open(path, &err) && mf.add(path, &err) && mf.companions() == 1 &&
            mf.tensor(ModelFile::companion_name(0, "token_embd.weight")) != nullptr &&
            mf.header().at("companions").at(0).contains("gguf") &&
            !mf.header().at("companions").at(0).contains("tokenizer"),
        "ModelFile::add loads companion GGUF tensors and metadata without building tokenizer tables");
}

void array_stride_bounds() {
  auto append_u32 = [](std::vector<uint8_t>* b, uint32_t v) {
    const size_t at = b->size();
    b->resize(at + 4);
    std::memcpy(b->data() + at, &v, 4);
  };
  auto append_u64 = [](std::vector<uint8_t>* b, uint64_t v) {
    const size_t at = b->size();
    b->resize(at + 8);
    std::memcpy(b->data() + at, &v, 8);
  };
  auto make_bad_array = [&](const std::string& key, uint32_t elem_type, uint64_t count, size_t trailing) {
    std::vector<uint8_t> b = {'G', 'G', 'U', 'F'};
    append_u32(&b, 3);  // version
    append_u64(&b, 1);  // tensors (non-zero so header count check passes into KV parsing)
    append_u64(&b, 1);  // kv pairs
    append_u64(&b, key.size());
    b.insert(b.end(), key.begin(), key.end());
    append_u32(&b, 9);          // GGUF_TYPE_ARRAY
    append_u32(&b, elem_type);  // element type
    append_u64(&b, count);      // element count (> remaining / elem_size, but <= remaining)
    b.resize(b.size() + trailing, 0);
    return b;
  };
  ModelFile::Contents c;
  std::string err;
  // 100 strings need >= 800 bytes (8-byte length prefix each); 120 trailing bytes must reject before reserve().
  const auto bad_toks = make_bad_array("tokenizer.ggml.tokens", 8, 100, 120);
  bool ok = modelfile::read_gguf(bad_toks.data(), bad_toks.size(), "bad_toks", &c, &err);
  check(!ok && err.find("invalid GGUF array type or length") != std::string::npos,
        "reject tokenizer.ggml.tokens array exceeding remaining/8 before reserve: " + err);
  // 100 int32s need 400 bytes; 120 trailing bytes must reject before reserve().
  const auto bad_types = make_bad_array("tokenizer.ggml.token_type", 5, 100, 120);
  err.clear();
  ok = modelfile::read_gguf(bad_types.data(), bad_types.size(), "bad_types", &c, &err);
  check(!ok && err.find("invalid GGUF array type or length") != std::string::npos,
        "reject tokenizer.ggml.token_type array exceeding remaining/4 before reserve: " + err);
}

void dflash_gguf_peek_and_open(const std::string& dir) {
  const std::string model = dir + "/tiny_gguf.gguf", drafter = dir + "/tiny_draft.gguf";
  const GgufPeek pm = gguf_peek(model);
  check(pm.valid && pm.arch == "qwen35" && pm.mtp_layers == 1, "gguf_peek reports arch and mtp_layers on target GGUF");
  const GgufPeek pd = gguf_peek(drafter);
  check(pd.valid && pd.arch == "dflash" && pd.mtp_layers == 0, "gguf_peek identifies arch='dflash' drafter GGUF");
  ModelFile f;
  std::string err;
  const bool opened = f.open(drafter, &err);
  check(!opened && err.find("a drafter alone, not a model") != std::string::npos,
        "standalone arch='dflash' GGUF refused by ModelFile::open (" + err + ")");
}

void qwen4_pretokenizer() {
  namespace fs = std::filesystem;
  auto append_u32 = [](std::vector<uint8_t>* b, uint32_t v) {
    const size_t at = b->size();
    b->resize(at + 4);
    std::memcpy(b->data() + at, &v, 4);
  };
  auto append_u64 = [](std::vector<uint8_t>* b, uint64_t v) {
    const size_t at = b->size();
    b->resize(at + 8);
    std::memcpy(b->data() + at, &v, 8);
  };
  auto append_str = [&](std::vector<uint8_t>* b, const std::string& s) {
    append_u64(b, s.size());
    b->insert(b->end(), s.begin(), s.end());
  };
  auto append_utf8 = [](std::string* out, uint32_t cp) {
    if (cp < 0x80) {
      out->push_back(char(cp));
    } else {
      out->push_back(char(0xC0 | (cp >> 6)));
      out->push_back(char(0x80 | (cp & 0x3F)));
    }
  };
  // GPT-2 byte-level encoding for all 256 byte values, plus a whole-word token with no merges and an EOS token.
  std::vector<std::string> tokens;
  tokens.reserve(258);
  uint32_t next_cp = 256;
  std::vector<int32_t> byte_to_id(256, -1);
  for (uint32_t b = 0; b < 256; ++b) {
    const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    std::string s;
    append_utf8(&s, direct ? b : next_cp++);
    byte_to_id[b] = int32_t(tokens.size());
    tokens.push_back(std::move(s));
  }
  const int32_t hello_id = int32_t(tokens.size());
  tokens.push_back("hello");
  const int32_t eos_id = int32_t(tokens.size());
  tokens.push_back("<|im_end|>");

  const fs::path tmp = fs::temp_directory_path() / ("flyx-qwen4-pre-test-" + std::to_string(os::process_id()));
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp);

  auto write_file = [&](const std::string& name, bool add_overrides, const std::string& pre = "qwen4") {
    std::vector<uint8_t> buf = {'G', 'G', 'U', 'F'};
    append_u32(&buf, 3);
    append_u64(&buf, 1);                          // 1 tiny dummy tensor
    append_u64(&buf, add_overrides ? 10u : 8u);   // KV pairs
    auto kv_str = [&](const std::string& k, const std::string& v) {
      append_str(&buf, k);
      append_u32(&buf, 8);  // STRING
      append_str(&buf, v);
    };
    auto kv_u32 = [&](const std::string& k, uint32_t v) {
      append_str(&buf, k);
      append_u32(&buf, 4);  // UINT32
      append_u32(&buf, v);
    };
    auto kv_bool = [&](const std::string& k, bool v) {
      append_str(&buf, k);
      append_u32(&buf, 7);  // BOOL
      buf.push_back(v ? 1u : 0u);
    };
    kv_str("general.architecture", "qwen4");
    kv_str("tokenizer.ggml.model", "gpt2");
    kv_str("tokenizer.ggml.pre", pre);
    append_str(&buf, "tokenizer.ggml.tokens");
    append_u32(&buf, 9);  // ARRAY
    append_u32(&buf, 8);  // STRING
    append_u64(&buf, tokens.size());
    for (const std::string& t : tokens) append_str(&buf, t);
    append_str(&buf, "tokenizer.ggml.token_type");
    append_u32(&buf, 9);  // ARRAY
    append_u32(&buf, 5);  // INT32
    append_u64(&buf, tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) append_u32(&buf, i == size_t(eos_id) ? 3u : 1u);
    append_str(&buf, "tokenizer.ggml.merges");
    append_u32(&buf, 9);  // ARRAY
    append_u32(&buf, 8);  // STRING
    append_u64(&buf, 0);  // empty merges list
    kv_u32("tokenizer.ggml.eos_token_id", uint32_t(eos_id));
    kv_u32("general.quantization_version", 2u);
    if (add_overrides) {
      kv_bool("tokenizer.ggml.ignore_merges", false);
      kv_bool("tokenizer.ggml.normalizer.nfc", true);
    }
    append_str(&buf, "token_embd.weight");
    append_u32(&buf, 1);  // rank 1
    append_u64(&buf, 1);  // 1 float
    append_u32(&buf, 0);  // F32
    append_u64(&buf, 0);  // offset 0
    while (buf.size() % 32 != 0) buf.push_back(0);
    append_u32(&buf, 0);  // 1 float payload
    const std::string path = (tmp / name).string();
    std::ofstream f(os::to_path(path), std::ios::binary);
    f.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
    return path;
  };

  {
    ModelFile mf;
    Tokenizer tok;
    std::string err;
    const std::string p = write_file("qwen4_default.gguf", false);
    const bool ok = mf.open(p, &err) && tok.load(mf, &err);
    check(ok, "tokenizer.ggml.pre=qwen4 loads cleanly: " + err);
    if (ok) {
      const auto& t = mf.header().at("tokenizer");
      check(t.at("pretokenizer") == "qwen4" && t.at("normalizer") == "none" && t.at("ignore_merges") == true,
            "qwen4 pre-tokenizer defaults to ignore_merges=true and normalizer=none");
      check(tok.encode("hello") == std::vector<int32_t>{hello_id},
            "qwen4 ignore_merges=true matches whole vocabulary pieces without BPE merges");
      check(tok.encode("e\xcc\x81") == std::vector<int32_t>{byte_to_id['e'], byte_to_id[0xcc], byte_to_id[0x81]},
            "qwen4 normalizer=none preserves decomposed UTF-8");
    }
  }
  {
    ModelFile mf;
    Tokenizer tok;
    std::string err;
    const std::string p = write_file("qwen4_override.gguf", true);
    const bool ok = mf.open(p, &err) && tok.load(mf, &err);
    check(ok, "tokenizer.ggml.pre=qwen4 with explicit overrides loads cleanly: " + err);
    if (ok) {
      const auto& t = mf.header().at("tokenizer");
      check(t.at("pretokenizer") == "qwen4" && t.at("normalizer") == "nfc" && t.at("ignore_merges") == false,
            "qwen4 honors explicit GGUF ignore_merges and normalizer.nfc overrides");
      check(tok.encode("hello") ==
                std::vector<int32_t>{byte_to_id['h'], byte_to_id['e'], byte_to_id['l'], byte_to_id['l'],
                                     byte_to_id['o']},
            "explicit ignore_merges=false falls back to BPE merges");
      check(tok.encode("e\xcc\x81") == std::vector<int32_t>{byte_to_id[0xc3], byte_to_id[0xa9]},
            "explicit normalizer.nfc=true composes decomposed UTF-8");
    }
  }
  // one split, named by either of two models that have it
  struct Named {
    std::string pre, split;
  };
  for (const auto& [pre, split] : {Named{"tekken", "tekken"}, Named{"pixtral", "tekken"}, Named{"inkling2", "inkling2"},
                                   Named{"llama4", "inkling2"}}) {
    ModelFile mf;
    Tokenizer tok;
    std::string err;
    const bool ok = mf.open(write_file(pre + ".gguf", false, pre), &err) && tok.load(mf, &err);
    check(ok, "tokenizer.ggml.pre=" + pre + " loads cleanly: " + err);
    if (ok) {
      const auto& t = mf.header().at("tokenizer");
      check(t.at("pretokenizer") == split && t.at("normalizer") == "none" && t.at("ignore_merges") == true &&
                !t.contains("prefix_ids"),
            pre + ": the split of " + split + ", whole pieces taken, no normalizer, no bos the file does not ask for");
      check(tok.encode("hello") == std::vector<int32_t>{hello_id}, pre + ": a piece that is a token taken whole");
      check(tok.encode("helloA") == std::vector<int32_t>{hello_id, byte_to_id['A']},
            pre + ": a letter run ends where a capital follows a small letter");
    }
  }
  fs::remove_all(tmp, ec);
}

void padded_four_dim_tensors() {
  namespace fs = std::filesystem;
  const fs::path tmp = fs::temp_directory_path() / ("flyx-padded4d-test-" + std::to_string(os::process_id()));
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp);
  auto append_u32 = [](std::vector<uint8_t>* b, uint32_t v) {
    const size_t at = b->size();
    b->resize(at + 4);
    std::memcpy(b->data() + at, &v, 4);
  };
  auto append_u64 = [](std::vector<uint8_t>* b, uint64_t v) {
    const size_t at = b->size();
    b->resize(at + 8);
    std::memcpy(b->data() + at, &v, 8);
  };
  auto append_str = [&](std::vector<uint8_t>* b, const std::string& s) {
    append_u64(b, s.size());
    b->insert(b->end(), s.begin(), s.end());
  };
  std::vector<uint8_t> buf = {'G', 'G', 'U', 'F'};
  append_u32(&buf, 3);  // version
  append_u64(&buf, 7);  // 7 tensors
  append_u64(&buf, 1);  // 1 kv pair: general.architecture
  append_str(&buf, "general.architecture");
  append_u32(&buf, 8);  // GGUF_TYPE_STRING
  append_str(&buf, "muse-glimmer");
  struct Spec {
    const char* name;
    std::vector<uint64_t> dims;
  };
  // GGUF stores fastest dim first:
  // - 1D norm padded to 4 dims: (8, 1, 1, 1) -> [8]
  // - 2D matrix padded to 4 dims: (8, 4, 1, 1) -> [4, 8]
  // - 3D stack padded to 4 dims: (8, 4, 2, 1) -> [2, 4, 8]
  // - Genuine 4D conv kernel: (2, 2, 3, 4) -> [4, 3, 2, 2]
  // - Genuine 2D leading-1 matrix (rank=2): (8, 1) -> [1, 8]
  // - A single value padded to 4 dims: (1, 1, 1, 1) -> [1]
  // - Genuine 3D leading-1 stack (rank=3): (3, 2, 1) -> [1, 2, 3]
  const Spec specs[] = {
      {"pad1d", {8, 1, 1, 1}},
      {"pad2d", {8, 4, 1, 1}},
      {"pad3d", {8, 4, 2, 1}},
      {"conv4d", {2, 2, 3, 4}},
      {"row1_2d", {8, 1}},
      {"pad0d", {1, 1, 1, 1}},
      {"row1_3d", {3, 2, 1}},
  };
  uint64_t off = 0;
  std::vector<uint64_t> bytes;
  for (const Spec& sp : specs) {
    append_str(&buf, sp.name);
    append_u32(&buf, uint32_t(sp.dims.size()));
    uint64_t n = 1;
    for (uint64_t d : sp.dims) {
      append_u64(&buf, d);
      n *= d;
    }
    append_u32(&buf, 0);  // F32
    append_u64(&buf, off);
    const uint64_t nb = n * 4;
    bytes.push_back(nb);
    off = (off + nb + 31) / 32 * 32;
  }
  while (buf.size() % 32 != 0) buf.push_back(0);
  buf.resize(buf.size() + size_t(off), 0);
  const std::string path = (tmp / "padded4d.gguf").string();
  {
    std::ofstream f(os::to_path(path), std::ios::binary);
    f.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
  }
  ModelFile::Contents c;
  std::string err;
  const bool ok = modelfile::read_gguf(buf.data(), buf.size(), "padded4d.gguf", &c, &err, /*need_tokenizer=*/false);
  check(ok, "4-dim trailing-1 GGUF opens cleanly: " + err);
  if (ok) {
    auto expect_shape = [&](const char* name, std::initializer_list<int64_t> want) {
      auto it = c.index.find(name);
      const flyx_tensor_view* t = it == c.index.end() ? nullptr : &c.tensors[it->second];
      bool eq = t && t->ndim == int32_t(want.size()) && std::equal(want.begin(), want.end(), t->shape);
      check(eq, std::string("4-dim trailing-1 normalization: ") + name);
    };
    expect_shape("pad1d", {8});
    expect_shape("pad2d", {4, 8});
    expect_shape("pad3d", {2, 4, 8});
    expect_shape("conv4d", {4, 3, 2, 2});
    expect_shape("row1_2d", {1, 8});
    expect_shape("pad0d", {1});
    expect_shape("row1_3d", {1, 2, 3});
  }
  fs::remove_all(tmp, ec);
}

void nested_array_peek() {
  auto append_u32 = [](std::vector<uint8_t>* b, uint32_t v) {
    const size_t at = b->size();
    b->resize(at + 4);
    std::memcpy(b->data() + at, &v, 4);
  };
  auto append_u64 = [](std::vector<uint8_t>* b, uint64_t v) {
    const size_t at = b->size();
    b->resize(at + 8);
    std::memcpy(b->data() + at, &v, 8);
  };
  auto append_str = [&](std::vector<uint8_t>* b, const std::string& s) {
    append_u64(b, s.size());
    b->insert(b->end(), s.begin(), s.end());
  };
  std::vector<uint8_t> buf = {'G', 'G', 'U', 'F'};
  append_u32(&buf, 3);  // version
  append_u64(&buf, 1);  // 1 tensor
  append_u64(&buf, 2);  // 2 kv pairs
  // KV 1: nested array [[10, 20], [30]]
  append_str(&buf, "meta.nested");
  append_u32(&buf, 9);  // GGUF_TYPE_ARRAY
  append_u32(&buf, 9);  // element type: GGUF_TYPE_ARRAY
  append_u64(&buf, 2);  // 2 inner arrays
  append_u32(&buf, 5);  // inner[0]: INT32
  append_u64(&buf, 2);
  append_u32(&buf, 10);
  append_u32(&buf, 20);
  append_u32(&buf, 5);  // inner[1]: INT32
  append_u64(&buf, 1);
  append_u32(&buf, 30);
  // KV 2: general.architecture = "qwen35"
  append_str(&buf, "general.architecture");
  append_u32(&buf, 8);
  append_str(&buf, "qwen35");
  // Tensor info
  append_str(&buf, "w");
  append_u32(&buf, 1);
  append_u64(&buf, 1);
  append_u32(&buf, 0);  // F32
  append_u64(&buf, 0);
  while (buf.size() % 32 != 0) buf.push_back(0);
  append_u32(&buf, 0);

  ModelFile::Contents c;
  std::string err;
  check(modelfile::read_gguf(buf.data(), buf.size(), "nested.gguf", &c, &err, /*need_tokenizer=*/false),
        "valid GGUF with nested array metadata loads: " + err);
  const GgufPeek p = gguf_peek_prefix(std::string(reinterpret_cast<const char*>(buf.data()), buf.size()));
  check(p.valid && p.arch == "qwen35" && p.tensors == 1 && p.first_tensor == "w",
        "gguf_peek_prefix accepts valid GGUF containing nested array metadata");

  // Arrays nested deeper than GGUF's limit (8) must be rejected cleanly by gguf_peek_prefix.
  std::vector<uint8_t> deep = {'G', 'G', 'U', 'F'};
  append_u32(&deep, 3);
  append_u64(&deep, 0);
  append_u64(&deep, 1);
  append_str(&deep, "meta.deep");
  append_u32(&deep, 9);
  for (int d = 0; d < 9; ++d) {
    append_u32(&deep, 9);
    append_u64(&deep, 1);
  }
  append_u32(&deep, 5);
  append_u64(&deep, 0);
  check(!gguf_peek_prefix(std::string(reinterpret_cast<const char*>(deep.data()), deep.size())).valid,
        "gguf_peek_prefix rejects arrays nested deeper than 8");
}

// Mistral's Tekken split (tokenizer.ggml.pre tekken-num3): its defaults (no normalizer, a whole piece looked up before
// the merges), and the <s> its raw prompt begins with (add_bos_token, on unless the file turns it off, written as the
// tokenizer's prefix), where another gpt2 pre-tokenizer puts its bos token there only when its file asks.
void tekken_pretokenizer() {
  namespace fs = std::filesystem;
  // GPT-2's byte alphabet (byte b is token b), Tekken's first control tokens, then a few whole pieces and no merges.
  std::vector<std::string> tokens;
  for (uint32_t b = 0, next = 256; b < 256; ++b) {
    const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    const uint32_t cp = direct ? b : next++;
    tokens.push_back(cp < 0x80 ? std::string(1, char(cp))
                               : std::string{char(0xC0 | (cp >> 6)), char(0x80 | (cp & 0x3F))});
  }
  const int32_t unk = 256, bos = 257, eos = 258, inst = 259;
  for (const char* control : {"<unk>", "<s>", "</s>", "[INST]"}) tokens.push_back(control);
  const int32_t hello = 260, twelve = 261, three45 = 262, it = 263, apostrophe_s = 264;
  for (const char* piece : {"hello", "12", "345", "it", "'s"}) tokens.push_back(piece);
  std::vector<int32_t> types(tokens.size(), 1);
  for (int32_t id : {unk, bos, eos, inst}) types[size_t(id)] = 3;

  const fs::path tmp = fs::temp_directory_path() / ("flyx-tekken-pre-test-" + std::to_string(os::process_id()));
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp);
  struct Keys {
    std::string pre = "tekken-num3";
    std::optional<bool> add_bos = true;
    bool bos_id = true;
    bool overrides = false;  // ignore_merges false, normalizer.nfc true
  };
  auto open = [&](const std::string& name, const Keys& keys, ModelFile* mf, std::string* err) {
    GgufBytes file;
    file.str("general.architecture", "nemochonk");
    file.str("tokenizer.ggml.model", "gpt2");
    file.str("tokenizer.ggml.pre", keys.pre);
    file.strs("tokenizer.ggml.tokens", tokens);
    file.i32s("tokenizer.ggml.token_type", types);
    file.strs("tokenizer.ggml.merges", {});
    if (keys.bos_id) file.u32("tokenizer.ggml.bos_token_id", uint32_t(bos));
    file.u32("tokenizer.ggml.eos_token_id", uint32_t(eos));
    file.u32("tokenizer.ggml.unknown_token_id", uint32_t(unk));
    if (keys.add_bos) file.boolean("tokenizer.ggml.add_bos_token", *keys.add_bos);
    file.boolean("tokenizer.ggml.add_eos_token", false);
    if (keys.overrides) {
      file.boolean("tokenizer.ggml.ignore_merges", false);
      file.boolean("tokenizer.ggml.normalizer.nfc", true);
    }
    file.u32("general.quantization_version", 2);
    file.tensor("token_embd.weight", {1}, {0.f});
    file.write(tmp / name);
    return mf->open((tmp / name).string(), err);
  };

  {
    ModelFile mf;
    Tokenizer tok;
    std::string err;
    const bool ok = open("tekken.gguf", {}, &mf, &err) && tok.load(mf, &err);
    check(ok, "tokenizer.ggml.pre=tekken-num3 with add_bos_token loads: " + err);
    if (ok) {
      const auto& t = mf.header().at("tokenizer");
      check(t.at("pretokenizer") == "tekken-num3" && t.at("normalizer") == "none" && t.at("ignore_merges") == true,
            "tekken-num3 defaults to normalizer none and ignore_merges");
      check(t.at("prefix_ids") == nlohmann::json::array({bos}) && tok.prefix() == std::vector<int32_t>{bos},
            "tekken-num3 with add_bos_token: <s> is the raw prompt's prefix");
      check(tok.encode("hello") == std::vector<int32_t>{hello} &&
                tok.encode_prompt("hello") == std::vector<int32_t>{bos, hello},
            "tekken-num3: the whole piece's token, and <s> before a raw prompt only");
      check(tok.encode("12345") == std::vector<int32_t>{twelve, three45},
            "tekken-num3: a run of numbers cut into threes from its right end");
      check(tok.encode("it's") == std::vector<int32_t>{it, apostrophe_s}, "tekken-num3: no contraction joins its word");
      check(tok.encode("e\xcc\x81") == std::vector<int32_t>{'e', 0xcc, 0x81},
            "tekken-num3: normalizer none keeps decomposed UTF-8");
      check(tok.encode("[INST]hello") == std::vector<int32_t>{inst, hello},
            "tekken-num3: a control token is read where special tokens are");
    }
  }
  {
    ModelFile mf;
    Tokenizer tok;
    std::string err;
    Keys keys;
    keys.add_bos.reset();
    const bool ok = open("tekken_default_bos.gguf", keys, &mf, &err) && tok.load(mf, &err);
    check(ok && tok.prefix() == std::vector<int32_t>{bos},
          "tekken-num3 without add_bos_token: <s> before a raw prompt, llama.cpp's default " + err);
  }
  {
    ModelFile mf;
    Tokenizer tok;
    std::string err;
    Keys keys;
    keys.add_bos = false;
    keys.overrides = true;
    const bool ok = open("tekken_no_bos.gguf", keys, &mf, &err) && tok.load(mf, &err);
    check(ok && !mf.header().at("tokenizer").contains("prefix_ids") && tok.prefix().empty(),
          "tekken-num3 with add_bos_token false: no prefix " + err);
    if (ok) {
      const auto& t = mf.header().at("tokenizer");
      check(t.at("normalizer") == "nfc" && t.at("ignore_merges") == false,
            "tekken-num3 honors explicit ignore_merges and normalizer.nfc");
    }
  }
  {
    ModelFile mf;
    std::string err;
    Keys keys;
    keys.bos_id = false;
    check(!open("tekken_no_bos_id.gguf", keys, &mf, &err) && err.find("bos_token_id") != std::string::npos,
          "tekken-num3 adding a BOS without a bos_token_id refused (" + err + ")");
  }
  for (const char* pre : {"gpt-4o", "qwen35"}) {
    for (const bool asked : {true, false}) {
      ModelFile mf;
      std::string err;
      Keys keys;
      keys.pre = pre;
      if (!asked) keys.add_bos.reset();
      const bool ok = open(std::string(pre) + (asked ? "_bos.gguf" : "_no_bos.gguf"), keys, &mf, &err);
      nlohmann::json prefix;  // null: none
      if (ok && mf.header().at("tokenizer").contains("prefix_ids"))
        prefix = mf.header().at("tokenizer").at("prefix_ids");
      check(ok && prefix == (asked ? nlohmann::json::array({bos}) : nlohmann::json()),
            std::string("gpt2 pre-tokenizer ") + pre +
                (asked ? " with add_bos_token: the bos token before a raw prompt"
                       : " without add_bos_token: no prefix (tekken-num3's default is its own)") +
                " " + err);
    }
  }
  fs::remove_all(tmp, ec);
}

// How far a GGUF's key/value metadata reaches, by the file's first bytes (what a reader of a Hub file without it asks
// for): where they hold it all, its end, the tensor infos after it not needed; where they stop inside it, the end of
// the item they stop in (a string's or a count's by the bytes it takes, an array of fixed-size values by its count),
// no further; 0 for bytes that are no GGUF.
void metadata_bytes() {
  std::string b = "GGUF";
  auto u32 = [&](uint32_t v) { b.append(reinterpret_cast<const char*>(&v), 4); };
  auto u64 = [&](uint64_t v) { b.append(reinterpret_cast<const char*>(&v), 8); };
  auto str = [&](const std::string& s) { u64(s.size()), b += s; };
  u32(3), u64(1), u64(3);
  str("general.architecture"), u32(8), str("dflash");
  str("tokenizer.ggml.tokens"), u32(9), u32(8), u64(1000);
  std::vector<size_t> token_end;
  for (int i = 0; i < 1000; ++i) str("token" + std::to_string(i)), token_end.push_back(b.size());
  str("tokenizer.ggml.scores"), u32(9), u32(6), u64(1000);
  const size_t scores = b.size();
  b.append(1000 * 4, '\0');
  const size_t end = b.size();
  str("w"), u32(1), u64(1), u32(0), u64(0);  // a tensor's info
  const auto reach = [&](size_t n) { return gguf_metadata_bytes(std::string_view(b).substr(0, n)); };
  check(reach(b.size()) == end && reach(end) == end, "all of the metadata held: its end, the tensor infos not needed");
  check(reach(token_end[2] - 3) == token_end[2], "cut inside a token's string: that string's end");
  check(reach(token_end[1] + 3) == token_end[1] + 8, "cut inside a string's length: the length's end");
  check(reach(scores + 10) == end, "cut inside an array of fixed-size values: the array's end, by its count");
  check(reach(6) == 8 && reach(10) == 16, "cut inside the version, the tensor count: its end");
  check(gguf_metadata_bytes("GGUX" + b.substr(4)) == 0 && gguf_metadata_bytes("") == 4,
        "bytes that are no GGUF: 0 (none at all: the magic's 4 bytes)");
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc != 2) return 2;
  const std::string dir = argv[1];
  same_file(dir + "/tiny.flyx", dir + "/tiny_gguf.gguf", "qwen35");
  same_file(dir + "/tiny.flyx", dir + "/tiny_bf16.gguf", "qwen35");
  same_file(dir + "/tiny_qwen3.flyx", dir + "/tiny_qwen3_gguf.gguf", "qwen3");
  damaged(dir + "/tiny_qwen3_gguf.gguf");
  same_gemma4_tokenizer(dir + "/gemma4_tok.flyx", dir + "/gemma4_tok.gguf");
  damaged_gemma4_tokenizer(dir + "/gemma4_tok.gguf");
  quantization_version(dir + "/quant_Q4_K.gguf");
  split_gguf(dir);
  companion_skips_tokenizer(dir + "/tiny_gguf.gguf");
  projector_split(dir);
  sampling_metadata();
  array_stride_bounds();
  dflash_gguf_peek_and_open(dir);
  qwen4_pretokenizer();
  padded_four_dim_tensors();
  nested_array_peek();
  tekken_pretokenizer();
  metadata_bytes();
  return flyx::test::finish("gguf_test");
}
