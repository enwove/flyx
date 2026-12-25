// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The tokenizer's BPE against the rule said the plain way (core/tokenizer/tokenizer.cpp, Tokenizer::merge): of the
// pairs side by side that have a merge, the one of lowest rank, the leftmost of several, one merge and look again.
// On vocabularies made here (random merges over a few letters, so pairs of equal rank and merges that undo each
// other's neighbours are common), random texts, added tokens between them, and a piece long enough that a pass over
// it per merge would not end in the time allowed; and tables that are wrong (offsets and ids the file gives, held to
// the tables they index).  No model and no Python: the files are written here.
//
//   merge_test DIR        (the files are written there)
#include <array>
#include <chrono>
#include <climits>
#include <cstdio>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "core/modelfile/modelfile.h"
#include "core/tokenizer/tokenizer.h"
#include "tests/common/check.h"
#include "tests/core/modelfile/write_flyx.h"

using namespace flyx;
using namespace flyx::testing;

namespace {

void put32(std::string* s, uint32_t v) { s->append(reinterpret_cast<const char*>(&v), 4); }

// A vocabulary: the 256 bytes, then tokens made by merges in rank order, then the added tokens.
struct Vocabulary {
  std::vector<std::string> tokens;
  std::map<std::pair<int32_t, int32_t>, std::pair<int32_t, int32_t>> merges;  // (left, right) -> (rank, merged)
  std::vector<std::pair<int32_t, int32_t>> order;                              // by rank
  std::vector<std::pair<std::string, bool>> added;                             // content, special
  int32_t first_added = 0;

  // `count` merges of two tokens picked at random among those made of `letters`.
  Vocabulary(const std::string& letters, int count, std::mt19937* rng) {
    for (int b = 0; b < 256; ++b) tokens.emplace_back(1, static_cast<char>(b));
    std::vector<int32_t> pool;
    for (char c : letters) pool.push_back(static_cast<uint8_t>(c));
    std::map<std::string, int32_t> by_bytes;
    for (int tries = 0; int(order.size()) < count && tries < 100 * count; ++tries) {
      const int32_t l = pool[(*rng)() % pool.size()], r = pool[(*rng)() % pool.size()];
      const std::string bytes = tokens[size_t(l)] + tokens[size_t(r)];
      if (bytes.size() > 12 || merges.count({l, r}) || by_bytes.count(bytes)) continue;
      const int32_t id = static_cast<int32_t>(tokens.size());
      merges[{l, r}] = {static_cast<int32_t>(order.size()), id};
      order.push_back({l, r});
      by_bytes[bytes] = id;
      tokens.push_back(bytes);
      pool.push_back(id);
    }
    first_added = static_cast<int32_t>(tokens.size());
    added = {{"<|turn|>", true}, {"<note>", false}, {"<|turn|>more", false}};
    for (const auto& a : added) tokens.push_back(a.first);
  }

  // The three tables as python/convert/flyx_convert/tokenizer_export.py writes them.
  struct Tables {
    std::string vocab, merges, added;
    size_t n_tokens = 0;
  };
  Tables tables() const {
    Tables t;
    std::string bytes;
    put32(&t.vocab, 0);
    for (const auto& tok : tokens) {
      bytes += tok;
      put32(&t.vocab, static_cast<uint32_t>(bytes.size()));
    }
    t.vocab += bytes;
    for (const auto& lr : order) {
      put32(&t.merges, uint32_t(lr.first));
      put32(&t.merges, uint32_t(lr.second));
      put32(&t.merges, uint32_t(merges.at(lr).second));
    }
    t.added = "[";
    for (size_t i = 0; i < added.size(); ++i)
      t.added += std::string(i ? "," : "") + R"({"id": )" + std::to_string(first_added + int32_t(i)) +
                 R"(, "content": ")" + added[i].first + R"(", "special": )" + (added[i].second ? "true" : "false") + "}";
    t.added += "]";
    t.n_tokens = tokens.size();
    return t;
  }

  static bool write(const std::string& path, const Tables& t) {
    const std::string header =
        R"({"arch": "test", "tensors": {}, "tokenizer": {"pretokenizer": "qwen35", "normalizer": "none", "n_tokens": )" +
        std::to_string(t.n_tokens) + R"(}, "blobs": {"tokenizer.vocab": {"offset": 0, "nbytes": )" +
        std::to_string(t.vocab.size()) + R"(}, "tokenizer.merges": {"offset": )" + std::to_string(t.vocab.size()) +
        R"(, "nbytes": )" + std::to_string(t.merges.size()) + R"(}, "tokenizer.added": {"offset": )" +
        std::to_string(t.vocab.size() + t.merges.size()) + R"(, "nbytes": )" + std::to_string(t.added.size()) + "}}}";
    return write_file(path, flyx_file(header, t.vocab + t.merges + t.added));
  }
  bool write(const std::string& path) const { return write(path, tables()); }

  // The rule, a pass over the piece per merge.
  void piece(std::string_view text, std::vector<int32_t>* out) const {
    std::vector<int32_t> sym;
    for (unsigned char b : text) sym.push_back(b);
    while (sym.size() > 1) {
      int32_t best = INT32_MAX, at = -1, res = -1;
      for (size_t i = 0; i + 1 < sym.size(); ++i) {
        auto it = merges.find({sym[i], sym[i + 1]});
        if (it != merges.end() && it->second.first < best) {
          best = it->second.first;
          at = static_cast<int32_t>(i);
          res = it->second.second;
        }
      }
      if (at < 0) break;
      sym[size_t(at)] = res;
      sym.erase(sym.begin() + at + 1);
    }
    out->insert(out->end(), sym.begin(), sym.end());
  }

  // Text without added tokens in it.
  std::vector<int32_t> plain(const std::string& text) const {
    std::vector<int32_t> out;
    for (const auto& p : Tokenizer::pretokenize(text)) piece(p, &out);
    return out;
  }
};

// A vocabulary of Gemma 4's kind (SentencePiece's BPE, pipeline gemma4) as python/convert writes it: the 256 byte
// tokens first (each one's text its byte, the header's byte_ids their ids), then `pieces` (U+2581 written a space),
// then `added` (not special); `merges` (left, right, merged) by id, in rank order; `edit` changes the header's
// tokenizer description.
bool write_sentencepiece(const std::string& path, const std::vector<std::string>& pieces,
                         const std::vector<std::array<int32_t, 3>>& merges, const std::vector<std::string>& added,
                         const std::function<void(nlohmann::json&)>& edit = {}) {
  std::vector<std::string> tokens;
  for (int b = 0; b < 256; ++b) tokens.emplace_back(1, static_cast<char>(b));
  tokens.insert(tokens.end(), pieces.begin(), pieces.end());
  nlohmann::json added_list = nlohmann::json::array(), byte_ids = nlohmann::json::array();
  for (const std::string& a : added) {
    added_list.push_back({{"id", tokens.size()}, {"content", a}, {"special", false}});
    tokens.push_back(a);
  }
  for (int b = 0; b < 256; ++b) byte_ids.push_back(b);
  std::string vocab, text, merge_blob;
  put32(&vocab, 0);
  for (const std::string& t : tokens) {
    text += t;
    put32(&vocab, static_cast<uint32_t>(text.size()));
  }
  vocab += text;
  for (const auto& m : merges)
    for (int32_t id : m) put32(&merge_blob, uint32_t(id));
  const std::string added_blob = added_list.dump();
  nlohmann::json tokenizer = {
      {"pretokenizer", "gemma4"}, {"normalizer", "none"}, {"byte_ids", byte_ids}, {"n_tokens", tokens.size()}};
  if (edit) edit(tokenizer);
  const nlohmann::json header = {
      {"arch", "test"},
      {"tensors", nlohmann::json::object()},
      {"tokenizer", tokenizer},
      {"blobs",
       {{"tokenizer.vocab", {{"offset", 0}, {"nbytes", vocab.size()}}},
        {"tokenizer.merges", {{"offset", vocab.size()}, {"nbytes", merge_blob.size()}}},
        {"tokenizer.added", {{"offset", vocab.size() + merge_blob.size()}, {"nbytes", added_blob.size()}}}}}};
  return write_file(path, flyx_file(header.dump(), vocab + merge_blob + added_blob));
}

std::string random_text(const std::string& letters, int length, int space_one_in, std::mt19937* rng) {
  std::string s;
  for (int i = 0; i < length; ++i)
    s += space_one_in && (*rng)() % unsigned(space_one_in) == 0 ? ' ' : letters[(*rng)() % letters.size()];
  return s;
}

std::string show(const std::vector<int32_t>& ids) {
  std::string s;
  for (size_t i = 0; i < ids.size() && i < 40; ++i) s += " " + std::to_string(ids[i]);
  return s + (ids.size() > 40 ? " ..." : "");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: merge_test DIR\n");
    return 2;
  }
  const std::string path = std::string(argv[1]) + "/merge_test.flyx";
  std::mt19937 rng(20261112);
  int texts = 0;
  std::string err;

  // Random vocabularies and texts: few letters and many merges, so most pairs have one.
  for (const auto& [letters, merges] : std::vector<std::pair<std::string, int>>{
           {"a", 6}, {"ab", 40}, {"abc", 200}, {"abcd", 600}, {"abcdefgh", 1500}}) {
    Vocabulary v(letters, merges, &rng);
    ModelFile file;
    Tokenizer tok;
    if (!v.write(path) || !file.open(path, &err) || !tok.load(file, &err)) {
      std::printf("FAIL the vocabulary over \"%s\": %s\n", letters.c_str(), err.c_str());
      return 1;
    }
    for (int i = 0; i < 400 && flyx::test::failures < 5; ++i, ++texts) {
      // Lengths 0..: one piece (no spaces) or words; long ones too.
      const int length = i < 300 ? int(rng() % 60) : int(rng() % 3000);
      const std::string text = random_text(letters, length, i % 3 == 0 ? 0 : 7, &rng);
      const auto want = v.plain(text), got = tok.encode(text);
      if (got != want) {
        ++flyx::test::failures;
        std::printf("FAIL \"%s\" over \"%s\"\n  want:%s\n  got: %s\n", text.substr(0, 80).c_str(), letters.c_str(),
                    show(want).c_str(), show(got).c_str());
      }
      if (tok.decode(got) != text) check(false, "decoding gives the text back: " + text.substr(0, 80));
    }

    // Added tokens between pieces: read where they stand, the longest of two that begin alike, special ones only
    // where the template wrote them; a '<' that begins none is text.
    const int32_t turn = v.first_added, note = v.first_added + 1, turn_more = v.first_added + 2;
    auto cat = [](std::vector<int32_t> a, const std::vector<int32_t>& b) {
      a.insert(a.end(), b.begin(), b.end());
      return a;
    };
    const std::string w = random_text(letters, 9, 0, &rng), x = random_text(letters, 5, 0, &rng);
    check(tok.encode(w + "<|turn|>" + x) == cat(cat(v.plain(w), {turn}), v.plain(x)), "a special token in a raw prompt");
    check(tok.encode(w + "<note>" + x + "<note>") == cat(cat(cat(v.plain(w), {note}), v.plain(x)), {note}),
          "an added token twice");
    check(tok.encode("<|turn|>more" + x) == cat({turn_more}, v.plain(x)), "the longest of two that begin alike");
    check(tok.encode(w + "<" + x + "<|tur" + x) == v.plain(w + "<" + x + "<|tur" + x), "a '<' that begins no token");
    const std::string in_message = w + "<|turn|>" + x + "<note>";
    const std::vector<TextSpan> none;  // the template wrote none of it: special tokens are text, the others read
    check(tok.encode(in_message, &none) == cat(v.plain(w + "<|turn|>" + x), {note}),
          "a special token in a client's string is text");
  }

  // A piece of 400,000 letters: a pass per merge is some 10^10 steps (minutes); the heap's are counted in millions.
  {
    Vocabulary v("ab", 60, &rng);
    ModelFile file;
    Tokenizer tok;
    if (!v.write(path) || !file.open(path, &err) || !tok.load(file, &err)) {
      std::printf("FAIL the vocabulary for the long piece: %s\n", err.c_str());
      return 1;
    }
    const std::string text = random_text("ab", 400000, 0, &rng);
    const auto t0 = std::chrono::steady_clock::now();
    const auto got = tok.encode(text);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    check(tok.decode(got) == text, "the long piece decodes to itself");
    check(got.size() < text.size() / 2, "the long piece was merged");
    check(s < 20.0, "a piece of 400,000 letters in " + std::to_string(s) + " s (allowed 20)");
    std::printf("a piece of %zu letters: %zu tokens in %.3f s\n", text.size(), got.size(), s);
    // Its first 20,000 letters against the rule (a piece's tokens depend on all of it, so a piece of its own).
    const std::string head = text.substr(0, 20000);
    check(tok.encode(head) == v.plain(head), "a piece of 20,000 letters as the rule gives it");
  }

  // Concurrent multi-thread encode (both cold misses and warm hits) must produce identical ids and stay race-free.
  {
    Vocabulary v("abcdefgh", 500, &rng);
    ModelFile file;
    Tokenizer tok;
    if (!v.write(path) || !file.open(path, &err) || !tok.load(file, &err)) {
      std::printf("FAIL the vocabulary for concurrent encode: %s\n", err.c_str());
      return 1;
    }
    std::vector<std::string> inputs;
    std::vector<std::vector<int32_t>> expected;
    for (int i = 0; i < 16; ++i) {
      inputs.push_back(random_text("abcdefgh", 400 + i * 37, 6, &rng));
      expected.push_back(v.plain(inputs.back()));
    }
    std::vector<std::thread> threads;
    std::vector<int> thread_bad(4, 0);
    for (int t = 0; t < 4; ++t) {
      threads.emplace_back([&, t] {
        for (int rep = 0; rep < 4; ++rep) {
          for (size_t i = 0; i < inputs.size(); ++i) {
            const size_t idx = (i + size_t(t) * 3) % inputs.size();
            if (tok.encode(inputs[idx]) != expected[idx]) ++thread_bad[size_t(t)];
          }
        }
      });
    }
    for (auto& th : threads) th.join();
    int total_bad = 0;
    for (int b : thread_bad) total_bad += b;
    check(total_bad == 0, "concurrent multi-thread encode matches reference");
    // Mixed warm-hit + repeated-miss segment: hits before first miss, repeated misses, and hits after misses.
    const std::string warm_prefix = inputs[0];
    const std::string mixed_seg = warm_prefix + " zzxxccvv " + warm_prefix + " zzxxccvv aabbccdd " + inputs[1];
    check(tok.encode(mixed_seg) == v.plain(mixed_seg), "mixed warm/cold segment matches reference");
    check(tok.encode(mixed_seg) == v.plain(mixed_seg), "second encode of mixed segment (all warm) matches reference");
    // NFC fast path on pure ASCII and composition on decomposed UTF-8.
    check(Tokenizer::nfc("hello world 123\n") == "hello world 123\n", "nfc keeps ASCII identical");
    check(Tokenizer::nfc("cafe\xCC\x81") == "caf\xC3\xA9", "nfc composes combining acute accent");
  }

  // ignore_merges: true must not match added/special tokens through by_bytes_ on untrusted client text.
  {
    Vocabulary v("STOPab", 20, &rng);
    const int32_t stop_id = static_cast<int32_t>(v.tokens.size());
    v.added.push_back({"STOP", true});
    v.tokens.push_back("STOP");
    const Vocabulary::Tables t = v.tables();
    const std::string header =
        R"({"arch": "test", "tensors": {}, "tokenizer": {"pretokenizer": "qwen35", "normalizer": "none", "ignore_merges": true, "n_tokens": )" +
        std::to_string(t.n_tokens) + R"(}, "blobs": {"tokenizer.vocab": {"offset": 0, "nbytes": )" +
        std::to_string(t.vocab.size()) + R"(}, "tokenizer.merges": {"offset": )" + std::to_string(t.vocab.size()) +
        R"(, "nbytes": )" + std::to_string(t.merges.size()) + R"(}, "tokenizer.added": {"offset": )" +
        std::to_string(t.vocab.size() + t.merges.size()) + R"(, "nbytes": )" + std::to_string(t.added.size()) + "}}}";
    ModelFile file;
    Tokenizer tok;
    check(write_file(path, flyx_file(header, t.vocab + t.merges + t.added)) && file.open(path, &err) &&
              tok.load(file, &err),
          "ignore_merges vocabulary loads: " + err);
    const std::vector<TextSpan> none;
    const auto untrusted = tok.encode("STOP", &none);
    const auto trusted = tok.encode("STOP");
    check(trusted == std::vector<int32_t>{stop_id}, "raw prompt still emits special token STOP");
    check(untrusted != std::vector<int32_t>{stop_id} && tok.decode(untrusted) == "STOP",
          "ignore_merges does not bypass special-token isolation via by_bytes_");
  }

  // Tables that are wrong: the tokenizer says so when it loads, and reads nothing outside them.
  {
    Vocabulary v("ab", 20, &rng);
    const Vocabulary::Tables good = v.tables();
    auto loads = [&](const Vocabulary::Tables& t, std::string* why) {
      ModelFile file;
      Tokenizer tok;
      return Vocabulary::write(path, t) && file.open(path, why) && tok.load(file, why);
    };
    check(loads(good, &err), "the tables as they are: " + err);
    Vocabulary::Tables t = good;
    const uint32_t far = 1u << 30;
    t.vocab.replace(4 * 300, 4, reinterpret_cast<const char*>(&far), 4);  // token 299 ends a gigabyte on
    check(!loads(t, &err), "a token whose bytes lie outside the vocabulary table");
    t = good;
    t.vocab.resize(4 * 100);  // fewer offsets than tokens
    check(!loads(t, &err), "a vocabulary table shorter than its offsets");
    t = good;
    t.n_tokens = 0;
    check(!loads(t, &err), "no tokens");
    t = good;
    const uint32_t beyond = static_cast<uint32_t>(good.n_tokens);
    t.merges.replace(8, 4, reinterpret_cast<const char*>(&beyond), 4);  // the first merge makes a token past the last
    check(!loads(t, &err), "a merge that makes a token the vocabulary does not have");
    t = good;
    t.added = R"({"id": 3})";
    check(!loads(t, &err), "added tokens that are not a list");
    t = good;
    t.added = R"([{"content": "<x>"}])";
    check(!loads(t, &err), "an added token without an id");
    t = good;
    t.added = "[";
    check(!loads(t, &err), "added tokens that are not JSON");
    // Truncated tokenizer.merges (trailing bytes not divisible by 12) must be rejected, and any failed load must
    // leave the Tokenizer cleanly cleared (n_tokens() == 0) rather than half-populated.
    t = good;
    t.merges.push_back('\x00');
    {
      ModelFile file;
      Tokenizer tok;
      err.clear();
      check(Vocabulary::write(path, t) && file.open(path, &err) && !tok.load(file, &err) &&
                err.find("truncated") != std::string::npos && tok.n_tokens() == 0,
            "truncated tokenizer.merges refused and tokenizer state cleared: " + err);
    }
    t = good;
    t.added = "[";
    {
      ModelFile file;
      Tokenizer tok;
      err.clear();
      check(Vocabulary::write(path, t) && file.open(path, &err) && !tok.load(file, &err) && tok.n_tokens() == 0,
            "failed load after vocab parse clears n_tokens() to 0");
    }

    // StreamDecoder must emit invalid RFC 3629 UTF-8 lead bytes (0xC0, 0xC1, 0xF5..0xF7) immediately rather than
    // stalling in pending_, while still buffering valid incomplete multi-byte UTF-8 sequences.
    {
      ModelFile file;
      Tokenizer tok;
      check(Vocabulary::write(path, good) && file.open(path, &err) && tok.load(file, &err),
            "stream decoder test vocab loads: " + err);
      for (uint8_t bad_lead : {uint8_t(0xC0), uint8_t(0xC1), uint8_t(0xF5), uint8_t(0xF6), uint8_t(0xF7)}) {
        StreamDecoder dec(&tok);
        const int32_t id = bad_lead;
        const std::string emitted = dec.feed(&id, 1);
        const std::string flushed = dec.flush();
        check(emitted.size() == 1 && static_cast<uint8_t>(emitted[0]) == bad_lead && flushed.empty(),
              "StreamDecoder emits invalid lead byte immediately: " + std::to_string(bad_lead));
      }
      StreamDecoder dec(&tok);
      const int32_t euro[3] = {0xE2, 0x82, 0xAC};
      check(dec.feed(&euro[0], 1).empty() && dec.feed(&euro[1], 1).empty() &&
                dec.feed(&euro[2], 1) == "\xE2\x82\xAC" && dec.flush().empty(),
            "StreamDecoder still buffers valid split 3-byte UTF-8");
    }

    // SentencePiece character_symbols must reject overlong, surrogate, and >U+10FFFF UTF-8 sequences per RFC 3629
    // and fall back to byte tokens rather than matching them as valid single UTF-8 characters.
    {
      ModelFile file;
      Tokenizer tok;
      const std::vector<std::string> invalid_pieces = {
          std::string("\xC0\xAF", 2),         // overlong '/'
          std::string("\xED\xA0\x80", 3),     // UTF-16 high surrogate U+D800
          std::string("\xF4\x90\x80\x80", 4)  // > U+10FFFF
      };
      check(write_sentencepiece(path, invalid_pieces, {}, {}) && file.open(path, &err) && tok.load(file, &err),
            "sentencepiece invalid-UTF-8 vocab loads: " + err);
      check(tok.encode(invalid_pieces[0]) == std::vector<int32_t>({0xC0, 0xAF}),
            "sentencepiece overlong UTF-8 falls back to byte tokens");
      check(tok.encode(invalid_pieces[1]) == std::vector<int32_t>({0xED, 0xA0, 0x80}),
            "sentencepiece surrogate UTF-8 falls back to byte tokens");
      check(tok.encode(invalid_pieces[2]) == std::vector<int32_t>({0xF4, 0x90, 0x80, 0x80}),
            "sentencepiece >U+10FFFF UTF-8 falls back to byte tokens");
    }
  }

  // Inkling-2 (GPT-4o / o200k) pre-tokenizer splits: camelCase, contractions, 1..3 digit chunks, punctuation + /.
  {
    auto split = [](std::string_view s) { return Tokenizer::pretokenize(s, Pretokenizer::kInkling2); };
    check(split("HelloWorld's 12345") == std::vector<std::string>({"Hello", "World's", " ", "123", "45"}),
          "inkling2 pretokenizer: camelCase + contraction + 3-digit numbers");
    check(split("HTTP_Server don't\n/foo") == std::vector<std::string>({"HTTP", "_Server", " don't", "\n", "/foo"}),
          "inkling2 pretokenizer: acronym + underscore + contraction + newline + slash");
    check(split("HTTPServer") == std::vector<std::string>({"HTTPServer"}),
          "inkling2 pretokenizer: upper run followed by lower stays one piece");
    check(split("!!!\n/a") == std::vector<std::string>({"!!!\n/", "a"}),
          "inkling2 pretokenizer: punctuation consumes trailing newline and slash");
    check(split("你好World 42") == std::vector<std::string>({"你好World", " ", "42"}),
          "inkling2 pretokenizer: CJK (Lo) + TitleCase stays one U*L+ piece");
    check(split("你好ABC") == std::vector<std::string>({"你好", "ABC"}),
          "inkling2 pretokenizer: CJK (Lo) followed by uppercase backtracks U*L+ before Lu");
  }

  // Tekken's split (Nemotron-H's): GPT-4o's without the contractions, each number a piece of its own.
  {
    auto split = [](std::string_view s) { return Tokenizer::pretokenize(s, Pretokenizer::kTekken); };
    check(split("HelloWorld's 12345") ==
              std::vector<std::string>({"Hello", "World", "'s", " ", "1", "2", "3", "4", "5"}),
          "tekken pretokenizer: camelCase, an apostrophe with the letters after it, single digits");
    check(split("I'M don't\n/foo") == std::vector<std::string>({"I", "'M", " don", "'t", "\n", "/foo"}),
          "tekken pretokenizer: no contraction joins its word, in either case");
    check(split("你好World ٣x") == std::vector<std::string>({"你好World", " ", "٣", "x"}),
          "tekken pretokenizer: CJK + TitleCase one piece, a number of another script alone");
    check(split("a!!!\n/  b") == std::vector<std::string>({"a", "!!!\n/", " ", " b"}),
          "tekken pretokenizer: punctuation takes the newline and slash after it");
  }

  // Mistral's Tekken (tekken-num3): o200k's split without its contractions (an apostrophe goes with what follows it,
  // as punctuation), and a run of numbers of any kind (Arabic-Indic digits, superscripts, Roman numerals, mixed)
  // cut into threes from its right end.  The pieces are those of the pattern in Mistral's tekken.json.
  {
    auto split = [](std::string_view s) { return Tokenizer::pretokenize(s, Pretokenizer::kTekkenNum3); };
    const std::vector<std::pair<std::string, std::vector<std::string>>> cases = {
        {"1", {"1"}},
        {"12", {"12"}},
        {"123", {"123"}},
        {"1234", {"1", "234"}},
        {"12345", {"12", "345"}},
        {"123456", {"123", "456"}},
        {"1234567", {"1", "234", "567"}},
        {"3.14159", {"3", ".", "14", "159"}},
        {"1,000,000", {"1", ",", "000", ",", "000"}},
        {"x1234y", {"x", "1", "234", "y"}},
        {" 2024-12-19", {" ", "2", "024", "-", "12", "-", "19"}},
        {"٠١٢٣٤", {"٠١", "٢٣٤"}},
        {"¹²³⁴", {"¹", "²³⁴"}},
        {"ⅠⅡⅢⅣ", {"Ⅰ", "ⅡⅢⅣ"}},
        {"12٣٤5", {"12", "٣٤5"}},
        {"it's", {"it", "'s"}},
        {"don't", {"don", "'t"}},
        {"I'LL", {"I", "'LL"}},
        {"She'd", {"She", "'d"}},
        {"HelloWorld's 12345", {"Hello", "World", "'s", " ", "12", "345"}},
        {"HTTP_Server don't\n/foo", {"HTTP", "_Server", " don", "'t", "\n", "/foo"}},
        {"HTTPServer", {"HTTPServer"}},
        {"écoleÉCOLE", {"école", "ÉCOLE"}},
        {"приветМИР", {"привет", "МИР"}},
        {"αβγΑΒΓ", {"αβγ", "ΑΒΓ"}},
        {"你好World 42", {"你好World", " ", "42"}},
        {"你好ABC", {"你好", "ABC"}},
        {"!!!\n/a", {"!!!\n/", "a"}},
        {"a\r\n\r\nb", {"a", "\r\n\r\n", "b"}},
        {"path/to/x\n/", {"path", "/to", "/x", "\n", "/"}},
        {"  x  ", {" ", " x", "  "}},
        {"", {}},
    };
    for (const auto& [text, pieces] : cases) check(split(text) == pieces, "tekken-num3 pretokenizer: " + text);
    // A long run is measured once: a million digits, cut 1 then threes, in well under the time allowed.
    const std::string digits(1000000, '7');
    const auto long_run = split(digits);
    check(long_run.size() == 333334 && long_run.front() == "7" && long_run.back() == "777",
          "tekken-num3 pretokenizer: a run of a million digits cut as 1 + 333333 threes");
  }

  // Gemma 4's split (its spaces written U+2581 already): runs of newlines cut from the rest, nothing else; a carriage
  // return stays with its text.
  {
    auto split = [](std::string_view s) { return Tokenizer::pretokenize(s, Pretokenizer::kGemma4); };
    const std::string m = "\xE2\x96\x81";  // U+2581
    check(split("").empty(), "gemma4 pretokenizer: no text, no piece");
    check(split("The" + m + "rain," + m + "3.14" + m + "日本語!") ==
              std::vector<std::string>({"The" + m + "rain," + m + "3.14" + m + "日本語!"}),
          "gemma4 pretokenizer: words, numbers, punctuation and other scripts are one piece");
    check(split("a\nb\n\n\nc") == std::vector<std::string>({"a", "\n", "b", "\n\n\n", "c"}),
          "gemma4 pretokenizer: each run of newlines a piece of its own");
    check(split("\n\n" + m + "x\r\n") == std::vector<std::string>({"\n\n", m + "x\r", "\n"}),
          "gemma4 pretokenizer: newlines that begin and end a text; a carriage return with its text");
  }

  // The cut gives the whole text's merges only while no token mixes a newline with other text: a vocabulary of
  // Gemma 4's kind with one is refused as it loads (whole, "a\n" below would be one token, cut it is two).  An added
  // token is matched whole before the cut: it may.
  {
    // 256 a, 257 b, 258 ab, 259 U+2581, 260 U+2581a, 261 \n, 262 \n\n (and 263 a\n)
    const std::vector<std::string> pieces = {"a", "b", "ab", " ", " a", "\n", "\n\n"};
    const std::vector<std::array<int32_t, 3>> merges = {{256, 257, 258}, {259, 256, 260}, {261, 261, 262}};
    {
      ModelFile file;  // mapped while it lives: the next write of the path waits for it to go
      Tokenizer tok;
      check(write_sentencepiece(path, pieces, merges, {"<br>\n"}) && file.open(path, &err) && tok.load(file, &err),
            "a vocabulary of Gemma 4's kind loads: " + err);
      check(tok.encode("ab\n\nab a<br>\nb") == std::vector<int32_t>({258, 262, 258, 260, 263, 257}),
            "its text cut at newlines, its spaces U+2581, then merged; an added token with a newline read whole");
    }
    auto mixed = pieces;
    mixed.push_back("a\n");
    auto more = merges;
    more.push_back({256, 261, 263});
    ModelFile mixed_file;
    Tokenizer mixed_tok;
    err.clear();
    check(write_sentencepiece(path, mixed, more, {}) && mixed_file.open(path, &err) &&
              !mixed_tok.load(mixed_file, &err) && err.find("token 263 mixes a newline") != std::string::npos,
          "a piece that mixes a newline with other text: refused (" + err + ")");
  }

  // A vocabulary that names its byte tokens (byte_ids) is SentencePiece's, its symbols a piece's characters by their
  // text, whose spaces the gemma4 pre-tokenizer alone writes U+2581 in NFC's place: the pipeline and the byte tokens
  // come together, and that pipeline with no normalizer, or the vocabulary is refused as it loads.
  for (const auto& [what, edit] : std::vector<std::pair<std::string, std::function<void(nlohmann::json&)>>>{
           {"the gemma4 pipeline without its byte tokens", [](nlohmann::json& t) { t.erase("byte_ids"); }},
           {"byte tokens beside the qwen35 pre-tokenizer", [](nlohmann::json& t) { t["pretokenizer"] = "qwen35"; }},
           {"the gemma4 pipeline after NFC", [](nlohmann::json& t) { t["normalizer"] = "nfc"; }}}) {
    ModelFile file;
    Tokenizer tok;
    err.clear();
    const bool refused = write_sentencepiece(path, {"a", "b", "ab"}, {{256, 257, 258}}, {}, edit) &&
                         file.open(path, &err) && !tok.load(file, &err) &&
                         err.find("unsupported tokenizer pipeline") != std::string::npos;
    check(refused, what + ": refused (" + err + ")");
  }

  // Flat merge table keeps the lowest-rank (first) merge on duplicate pairs, CSR added buckets preserve
  // longest-first order per starting byte, and reloading the same Tokenizer resets all tables cleanly.
  {
    const std::vector<std::string> pieces = {"a", "b", "ab1", "ab2"};
    const std::vector<std::array<int32_t, 3>> merges = {{256, 257, 258}, {256, 257, 259}};
    Tokenizer tok;
    {
      ModelFile file;
      check(write_sentencepiece(path, pieces, merges, {"<x>", "<xyz>", "[t]"}) && file.open(path, &err) &&
                tok.load(file, &err),
            "duplicate-merge & multi-bucket added vocabulary loads: " + err);
      // 260 = <x>, 261 = <xyz>, 262 = [t]; <xyz> must match before <x> in the '<' bucket; duplicate merge keeps 258.
      check(tok.encode("ab<xyz><x>[t]") == std::vector<int32_t>({258, 261, 260, 262}),
            "duplicate merge keeps first rank and CSR added buckets match longest-first per byte");
    }
    // Reload the same Tokenizer with empty added_ and no merges to confirm full state reset.
    {
      ModelFile file;
      check(write_sentencepiece(path, {"a", "b"}, {}, {}) && file.open(path, &err) && tok.load(file, &err),
            "reload with empty merges and no added tokens succeeds: " + err);
      check(tok.encode("ab") == std::vector<int32_t>({256, 257}),
            "reloaded Tokenizer clears prior merges and added-token buckets");
    }
  }

  // Where an added token can begin (encode passes over a position by its byte and the next one): a one-byte added
  // token, one that a longer one begins, one whose second byte is not ASCII; texts that end one or two bytes into an
  // added token, and positions whose first byte begins one and whose second begins none.
  {
    Tokenizer tok;
    ModelFile file;
    // 256 a, 257 b, 258 ab; 259 ~, 260 ~b~, 261 <x>, 262 <xyz>, 263 <é>; the rest their bytes ('<' 60, 'x' 120).
    check(write_sentencepiece(path, {"a", "b", "ab"}, {{256, 257, 258}},
                              {"~", "~b~", "<x>", "<xyz>", "<\xC3\xA9>"}) &&
              file.open(path, &err) && tok.load(file, &err),
          "a vocabulary with added tokens of one byte and of non-ASCII second bytes loads: " + err);
    using Ids = std::vector<int32_t>;
    check(tok.encode("~") == Ids({259}), "a one-byte added token, the whole text");
    check(tok.encode("a~a~") == Ids({256, 259, 256, 259}), "a one-byte added token, last in the text");
    check(tok.encode("a~b~b") == Ids({256, 260, 257}), "the longer of two added tokens that begin alike");
    check(tok.encode("ab<") == Ids({258, 60}), "a '<' that ends the text");
    check(tok.encode("ab<x") == Ids({258, 60, 120}), "an added token's first two bytes, the end of the text");
    check(tok.encode("<<x>") == Ids({60, 261}), "a '<' no added token's second byte follows, then an added token");
    check(tok.encode("<y<xy") == Ids({60, 121, 60, 120, 121}), "first bytes of added tokens followed by none");
    check(tok.encode("<\xC3\xA9><\xC3\xA8") == Ids({263, 60, 0xC3, 0xA8}),
          "an added token whose second byte is not ASCII, and its first two bytes before another");
  }

  std::printf("merge: %d texts against the rule\n", texts);
  return flyx::test::finish("merge_test");
}
