// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The differences from upstream in third_party/xgrammar (README.flyx.md there), on vocabularies made by hand.  At
// every step of a reply and for every token of the vocabulary, the mask's bit, whether the matcher takes the token
// and what the grammar allows (worked out by hand) agree, and rolling an accepted token back restores the mask.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <future>
#include <optional>
#include <string>
#include <vector>

#include "dlpack/dlpack.h"
#include "xgrammar/xgrammar.h"

namespace {

using namespace xgrammar;
using Ids = std::vector<int32_t>;
int failures = 0;

std::vector<uint32_t> mask(GrammarMatcher& matcher, int vocab_size) {
  int64_t words = GetBitmaskSize(vocab_size);
  std::vector<uint32_t> bits(words);
  DLTensor t{};
  t.data = bits.data();
  t.device = DLDevice{kDLCPU, 0};
  t.ndim = 1;
  t.dtype = GetBitmaskDLType();
  t.shape = &words;
  matcher.FillNextTokenBitmask(&t);
  return bits;
}

struct Step {
  int32_t take;
  Ids allowed;
};

void reply(const char* name, const CompiledGrammar& grammar, const std::vector<Step>& steps, const Ids& at_end) {
  GrammarMatcher matcher(grammar);
  const auto tokenizer = grammar.GetTokenizerInfo();
  const auto& vocab = tokenizer.GetDecodedVocab();
  auto check_state = [&](size_t step, const Ids& allowed) {
    const auto before = mask(matcher, tokenizer.GetVocabSize());
    for (int id = 0; id < tokenizer.GetVocabSize(); ++id) {
      const bool bit = (before[id >> 5] >> (id & 31)) & 1u;
      const bool took = matcher.AcceptToken(id);
      const bool want = std::find(allowed.begin(), allowed.end(), id) != allowed.end();
      if (bit != took || took != want) {
        std::printf("FAIL %s step %zu, token '%s': mask %d, acceptance %d, expected %d\n",
                    name, step, vocab[id].c_str(), bit, took, want);
        ++failures;
      }
      if (took) {
        matcher.Rollback(1);
        if (mask(matcher, tokenizer.GetVocabSize()) != before) {
          std::printf("FAIL %s step %zu: rollback across '%s' changed the mask\n", name, step, vocab[id].c_str());
          ++failures;
        }
      }
    }
  };
  for (size_t i = 0; i < steps.size(); ++i) {
    check_state(i, steps[i].allowed);
    if (!matcher.AcceptToken(steps[i].take)) {
      std::printf("FAIL %s step %zu rejected '%s'\n", name, i, vocab[steps[i].take].c_str());
      ++failures;
      return;
    }
  }
  if (!matcher.IsCompleted() || matcher.IsTerminated() != at_end.empty()) {
    std::printf("FAIL %s ended in the wrong state\n", name);
    ++failures;
  }
  if (!matcher.IsTerminated()) check_state(steps.size(), at_end);
}

enum { X, Y, Bang, Quote, Open, Close, LongOpen, Stop };
const std::vector<std::string> vocab{"x", "y", "!", "\"", "xx", "yy", "xxy", ""};
const Ids markers{Open, Close, LongOpen};

std::string structural_tag(const char* format) { return std::string("{\"format\":") + format + "}"; }

GrammarCompiler compiler_for(const TokenizerInfo& info, bool lazy) {
  return GrammarCompiler(info, 1, /*cache_enabled=*/!lazy, /*max_memory_bytes=*/-1,
                         /*enable_dynamic_compilation=*/lazy);
}

void atomic_literals(bool lazy) {
  TokenizerInfo info(vocab, VocabType::RAW, std::nullopt, Ids{Stop}, false, markers);
  auto compiler = compiler_for(info, lazy);
  auto compile = [&](const char* format) { return compiler.CompileStructuralTag(structural_tag(format)); };

  const Ids text{X, Y, Quote, Close};
  reply("free text", compile(R"({"type":"tag","begin":"xx","end":"yy",
        "content":{"type":"any_text","excludes":["!"]}})"),
        {{Open, {Open}}, {X, text}, {X, text}, {Y, text}, {Y, text}, {Close, text}}, {Stop});
  reply("character budget", compile(R"({"type":"tag","begin":"xx","end":"yy",
        "content":{"type":"any_text","max_chars":1}})"),
        {{Open, {Open}}, {X, {X, Y, Bang, Quote, Close}}, {Close, {Close}}}, {Stop});
  reply("wildcard token", compile(R"({"type":"tag","begin":"xx","end":"yy","content":{"type":"exclude_token"}})"),
        {{Open, {Open}}, {X, {X, Y, Bang, Quote}}, {Close, {Close}}}, {Stop});

  const Ids string_body{X, Y, Bang, Quote}, character{X, Y, Bang};
  reply("JSON string", compile(R"({"type":"tag","begin":"xx","end":"yy",
        "content":{"type":"json_schema","json_schema":{"type":"string"}}})"),
        {{Open, {Open}}, {Quote, {Quote}}, {Y, string_body}, {Y, string_body}, {Quote, string_body}, {Close, {Close}}},
        {Stop});
  reply("length-bounded JSON string", compile(R"({"type":"tag","begin":"xx","end":"yy",
        "content":{"type":"json_schema","json_schema":{"type":"string","minLength":2,"maxLength":2}}})"),
        {{Open, {Open}}, {Quote, {Quote}}, {Y, character}, {Y, character}, {Quote, {Quote}}, {Close, {Close}}}, {Stop});

  reply("separator", compile(R"({"type":"tags_with_separator","at_least_one":true,"separator":"xx",
        "tags":[{"begin":"!","content":{"type":"const_string","value":"x"},"end":"!"}]})"),
        {{Bang, {Bang}}, {X, {X}}, {Bang, {Bang}}, {Open, {Open, Stop}}, {Bang, {Bang}}, {X, {X}}, {Bang, {Bang}}},
        {Open, Stop});
  reply("mixed literal", compile(R"({"type":"const_string","value":"!yy!xxyxx!","content":"annotation"})"),
        {{Bang, {Bang}}, {Close, {Close}}, {Bang, {Bang}}, {LongOpen, {LongOpen}}, {Open, {Open}}, {Bang, {Bang}}},
        {Stop});
  const auto ends = compile(R"({"type":"tag","begin":"x","end":["yy","!xx"],
      "content":{"type":"const_string","value":"y"}})");
  reply("first end", ends, {{X, {X}}, {Y, {Y}}, {Close, {Close, Bang}}}, {Stop});
  reply("second end", ends, {{X, {X}}, {Y, {Y}}, {Bang, {Close, Bang}}, {Open, {Open}}}, {Stop});
  reply("triggered tag end", compile(R"({"type":"triggered_tags","triggers":["!"],"stop_after_first":true,
        "tags":[{"begin":"!","content":{"type":"const_string","value":"x"},"end":"yy"}]})"),
        {{Bang, {X, Y, Bang, Quote, Stop}}, {X, {X}}, {Close, {Close}}}, {Stop});

  auto refused = [&](const char* field, const char* format) {
    try {
      compile(format);
      std::printf("FAIL accepted atomic token text in %s\n", field);
    } catch (const std::exception& e) {
      const std::string error = e.what();
      if (error.find(field) != std::string::npos && error.find("atomic token") != std::string::npos) return;
      std::printf("FAIL unexpected %s error: %s\n", field, e.what());
    }
    ++failures;
  };
  refused("trigger", R"({"type":"triggered_tags","triggers":["!","xyy!"],"at_least_one":true,"stop_after_first":true,
          "tags":[{"begin":"!","content":{"type":"const_string","value":"x"},"end":"!"}]})");
  refused("tag begin", R"({"type":"triggered_tags","triggers":["!"],"tags":[
          {"begin":"!xx","content":{"type":"const_string","value":"x"},"end":"!"}]})");
  refused("dispatch key", R"({"type":"dispatch","rules":[["!xx",{"type":"const_string","value":"x"}]]})");
}

void stop_marker(bool lazy) {
  TokenizerInfo info(vocab, VocabType::RAW, std::nullopt, Ids{Stop, Close}, false, markers);
  auto compiler = compiler_for(info, lazy);
  // Both alternatives use the stop marker. Only the second can end on it.
  auto grammar = compiler.CompileStructuralTag(structural_tag(R"({"type":"or","elements":[
      {"type":"const_string","value":"yy!"},{"type":"const_string","value":"xyy"}]})"));
  reply("stop marker", grammar, {{X, {X}}, {Close, {Close}}}, {});
}

void byte_literals(bool lazy) {
  TokenizerInfo info(vocab, VocabType::RAW, std::nullopt, Ids{Stop});
  auto compiler = compiler_for(info, lazy);
  auto tag = compiler.CompileStructuralTag(structural_tag(
      R"({"type":"tag","begin":"xx","end":"yy","content":{"type":"const_string","value":"!"}})"));
  reply("byte tag", tag, {{X, {X, Open}}, {X, {X}}, {Bang, {Bang}}, {Close, {Y, Close}}}, {Stop});
  auto triggered = compiler.CompileStructuralTag(structural_tag(R"({"type":"triggered_tags","triggers":["xx"],
      "stop_after_first":true,"tags":[{"begin":"xx","end":"yy","content":{"type":"const_string","value":"!"}}]})"));
  const Ids gap{X, Y, Bang, Quote, Open, Close, Stop};
  reply("byte trigger", triggered, {{Y, gap}, {Open, gap}, {Bang, {Bang}}, {Y, {Y, Close}}, {Y, {Y}}}, {Stop});
}

void subtree_ranges(bool lazy) {
  enum { Eos, A, B, C, Ab, Acab, Ac };
  std::vector<std::string> tokens{"", "a", "b", "c", "ab", "acab"};
  auto check = [&](const char* name, const Ids& atomic, const Ids& allowed) {
    TokenizerInfo info(tokens, VocabType::RAW, std::nullopt, Ids{Eos}, false, atomic);
    auto compiler = compiler_for(info, lazy);
    reply(name, compiler.CompileGrammar(R"(root ::= "acab")"), {{Acab, allowed}}, {Eos});
  };
  check("subtree without ac", {}, {A, Acab});
  tokens.push_back("ac");
  check("subtree with ordinary ac", {}, {A, Ac, Acab});
  check("subtree with atomic ac", {Ac}, {A, Acab});
}

void any_order_required_keys(bool lazy) {
  // Exact per-step bitmask, acceptance, and rollback parity on a small hand-made vocabulary.
  enum { TStop, LBrace, RBrace, Comma, Colon, TQuote, A, B, C, One, Two };
  const std::vector<std::string> toks{"", "{", "}", ",", ":", "\"", "a", "b", "c", "1", "2"};
  TokenizerInfo info(toks, VocabType::RAW, std::nullopt, Ids{TStop});
  auto compiler = compiler_for(info, lazy);
  auto compile = [&](const char* format) { return compiler.CompileStructuralTag(structural_tag(format)); };

  const char* r1_fmt = R"({"type":"json_schema","any_order":true,"json_schema":{"type":"object",
      "properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"required":["a"],"additionalProperties":false}})";
  const auto r1_small = compile(r1_fmt);
  reply("any_order R=1 opt then req", r1_small,
        {{LBrace, {LBrace}},
         {TQuote, {TQuote}},
         {B, {A, B}},
         {TQuote, {TQuote}},
         {Colon, {Colon}},
         {One, {One, Two}},
         {Comma, {Comma, One, Two}},
         {TQuote, {TQuote}},
         {A, {A, B}},
         {TQuote, {TQuote}},
         {Colon, {Colon}},
         {Two, {One, Two}},
         {RBrace, {RBrace, Comma, One, Two}}},
        {TStop});
  reply("any_order R=1 req then opt", r1_small,
        {{LBrace, {LBrace}},
         {TQuote, {TQuote}},
         {A, {A, B}},
         {TQuote, {TQuote}},
         {Colon, {Colon}},
         {One, {One, Two}},
         {Comma, {RBrace, Comma, One, Two}},
         {TQuote, {TQuote}},
         {B, {B}},
         {TQuote, {TQuote}},
         {Colon, {Colon}},
         {Two, {One, Two}},
         {RBrace, {RBrace, Comma, One, Two}}},
        {TStop});

  const char* r2_max2_fmt = R"({"type":"json_schema","any_order":true,"json_schema":{"type":"object",
      "properties":{"a":{"type":"integer"},"b":{"type":"integer"},"c":{"type":"integer"}},
      "required":["a","b"],"maxProperties":2,"additionalProperties":false}})";
  reply("any_order R=2 maxProperties=2", compile(r2_max2_fmt),
        {{LBrace, {LBrace}},
         {TQuote, {TQuote}},
         {B, {A, B}},
         {TQuote, {TQuote}},
         {Colon, {Colon}},
         {Two, {One, Two}},
         {Comma, {Comma, One, Two}},
         {TQuote, {TQuote}},
         {A, {A}},
         {TQuote, {TQuote}},
         {Colon, {Colon}},
         {One, {One, Two}},
         {RBrace, {RBrace, One, Two}}},
        {TStop});

  // Direct matcher checks (mask == accept, rollback parity, and stop-mask parity on every character)
  // across exact (R=1, R=2, R=2 maxProperties=2) and fallback (R=7, bounded min/maxProperties) schemas.
  const std::vector<std::string> char_vocab{"",  "{", "}", ",", ":", "\"", "a", "b", "c",
                                            "r", "o", "0", "1", "2", "3",  "4", "5", "6"};
  TokenizerInfo char_info(char_vocab, VocabType::RAW, std::nullopt, Ids{0});
  auto char_compiler = compiler_for(char_info, lazy);
  auto compile_chars = [&](const char* format) { return char_compiler.CompileStructuralTag(structural_tag(format)); };

  auto admits_str = [&](const CompiledGrammar& grammar, const std::string& text) {
    GrammarMatcher matcher(grammar);
    const int vocab_size = grammar.GetTokenizerInfo().GetVocabSize();
    for (char ch : text) {
      int32_t id = -1;
      for (size_t i = 1; i < char_vocab.size(); ++i) {
        if (char_vocab[i].size() == 1 && char_vocab[i][0] == ch) {
          id = static_cast<int32_t>(i);
          break;
        }
      }
      if (id < 0) {
        std::printf("FAIL test character '%c' missing from char_vocab\n", ch);
        ++failures;
        return false;
      }
      const auto before = mask(matcher, vocab_size);
      const bool bit = (before[static_cast<size_t>(id) >> 5] >> (id & 31)) & 1u;
      const bool took = matcher.AcceptToken(id);
      if (bit != took) {
        std::printf("FAIL mask %d != accept %d on '%c' in '%s'\n", bit, took, ch, text.c_str());
        ++failures;
      }
      if (!took) return false;
      matcher.Rollback(1);
      if (mask(matcher, vocab_size) != before) {
        std::printf("FAIL rollback changed mask on '%c' in '%s'\n", ch, text.c_str());
        ++failures;
      }
      if (!matcher.AcceptToken(id)) {
        std::printf("FAIL re-accept after rollback failed on '%c' in '%s'\n", ch, text.c_str());
        ++failures;
        return false;
      }
    }
    const auto at_end = mask(matcher, vocab_size);
    const bool stop_bit = (at_end[0] & 1u) != 0;
    const bool completed = matcher.IsCompleted();
    if (stop_bit != completed) {
      std::printf("FAIL stop mask %d != IsCompleted %d on '%s'\n", stop_bit, completed, text.c_str());
      ++failures;
    }
    return completed;
  };
  auto expect_str = [&](const char* name, const CompiledGrammar& grammar, const std::string& text, bool want) {
    if (admits_str(grammar, text) != want) {
      std::printf("FAIL %s (lazy=%d): %s '%s'\n", name, lazy, want ? "rejected" : "admitted", text.c_str());
      ++failures;
    }
  };

  // R = 1 (required: ["a"], optional "b").
  const auto r1 = compile_chars(r1_fmt);
  expect_str("R=1 empty", r1, "{}", false);
  expect_str("R=1 optional only", r1, R"({"b":1})", false);
  expect_str("R=1 required alone", r1, R"({"a":1})", true);
  expect_str("R=1 optional then required", r1, R"({"b":1,"a":1})", true);
  expect_str("R=1 required then optional", r1, R"({"a":1,"b":1})", true);
  expect_str("R=1 duplicate required", r1, R"({"a":1,"a":1})", false);

  // R = 2 (required: ["a","b"], optional "c").
  const auto r2 = compile_chars(R"({"type":"json_schema","any_order":true,"json_schema":{"type":"object",
      "properties":{"a":{"type":"integer"},"b":{"type":"integer"},"c":{"type":"integer"}},
      "required":["a","b"],"additionalProperties":false}})");
  expect_str("R=2 forward", r2, R"({"a":1,"b":2})", true);
  expect_str("R=2 reversed", r2, R"({"b":2,"a":1})", true);
  expect_str("R=2 interleaved optional", r2, R"({"c":1,"b":2,"c":3,"a":1,"c":2})", true);
  expect_str("R=2 missing b", r2, R"({"a":1})", false);
  expect_str("R=2 missing a", r2, R"({"b":1})", false);
  expect_str("R=2 missing b with c", r2, R"({"a":1,"c":2})", false);
  expect_str("R=2 duplicate a", r2, R"({"a":1,"a":1})", false);

  // R = 2 with maxProperties: 2 + optional "c".
  const auto r2_max2 = compile_chars(r2_max2_fmt);
  expect_str("R=2 max2 forward", r2_max2, R"({"a":1,"b":2})", true);
  expect_str("R=2 max2 reversed", r2_max2, R"({"b":2,"a":1})", true);
  expect_str("R=2 max2 duplicate a", r2_max2, R"({"a":1,"a":2})", false);
  expect_str("R=2 max2 optional instead of b", r2_max2, R"({"a":1,"c":2})", false);

  // R = 7 fallback (required: ["r0".."r6"], optional "o0").
  const auto r7 = compile_chars(R"({"type":"json_schema","any_order":true,"json_schema":{"type":"object",
      "properties":{"r0":{"type":"integer"},"r1":{"type":"integer"},"r2":{"type":"integer"},
                    "r3":{"type":"integer"},"r4":{"type":"integer"},"r5":{"type":"integer"},
                    "r6":{"type":"integer"},"o0":{"type":"integer"}},
      "required":["r0","r1","r2","r3","r4","r5","r6"],"additionalProperties":false}})");
  expect_str("R=7 optional only", r7, R"({"o0":1,"o0":1,"o0":1,"o0":1,"o0":1,"o0":1,"o0":1})", false);
  expect_str("R=7 too few with required", r7, R"({"r0":1,"r1":1,"r2":1,"r3":1,"r4":1,"r5":1})", false);
  expect_str("R=7 all required reversed", r7, R"({"r6":1,"r5":1,"r4":1,"r3":1,"r2":1,"r1":1,"r0":1})", true);
  expect_str("R=7 optional plus required at end", r7,
             R"({"o0":1,"o0":1,"o0":1,"o0":1,"o0":1,"o0":1,"r3":1})", true);

  // R = 1 with minProperties: 2, maxProperties: 3, optional "b".
  const auto r1_bounded = compile_chars(R"({"type":"json_schema","any_order":true,"json_schema":{"type":"object",
      "properties":{"a":{"type":"integer"},"b":{"type":"integer"}},
      "required":["a"],"minProperties":2,"maxProperties":3,"additionalProperties":false}})");
  expect_str("R=1 bounded too few", r1_bounded, R"({"a":1})", false);
  expect_str("R=1 bounded optional only (2)", r1_bounded, R"({"b":1,"b":2})", false);
  expect_str("R=1 bounded optional only (3)", r1_bounded, R"({"b":1,"b":2,"b":3})", false);
  expect_str("R=1 bounded opt then req (2)", r1_bounded, R"({"b":1,"a":2})", true);
  expect_str("R=1 bounded req then opt (3)", r1_bounded, R"({"a":1,"b":2,"b":3})", true);
  expect_str("R=1 bounded too many (4)", r1_bounded, R"({"a":1,"b":2,"b":3,"b":1})", false);
}

// Independent sessions can first need a mask at different points in the same compiled tag. Compare
// each complete bitmask with eager compilation, including inside a UTF-8 character and a repetition.
void shared_masks() {
  auto tokens = vocab;
  enum { Lead = Stop + 1, Middle, Last, Whole };
  tokens.insert(tokens.end(), {"\xe6", "\xb5", "\xb7", "\xe6\xb5\xb7", "xxx", "xy"});
  TokenizerInfo info(tokens, VocabType::RAW, std::nullopt, Ids{Stop}, false, markers);
  const auto tag = structural_tag(R"({"type":"tag","begin":"xx","end":"yy","content":{
      "type":"json_schema","json_schema":{"type":"string","minLength":2,"maxLength":4}}})");
  const auto eager = compiler_for(info, false).CompileStructuralTag(tag);
  const auto lazy = compiler_for(info, true).CompileStructuralTag(tag);
  auto compare = [&](Ids ids) {
    GrammarMatcher reference(eager), actual(lazy);
    for (int id : ids) {
      if (mask(actual, info.GetVocabSize()) != mask(reference, info.GetVocabSize())) return false;
      if (!reference.AcceptToken(id) || !actual.AcceptToken(id)) return false;
    }
    return actual.IsTerminated() && reference.IsTerminated();
  };
  auto split = std::async(std::launch::async, compare, Ids{Open, Quote, Lead, Middle, Last, X, Quote, Close, Stop});
  const bool whole = compare({Open, Quote, Whole, X, Y, Y, Quote, Close, Stop});
  if (!split.get() || !whole) {
    std::printf("FAIL cached masks across sessions\n");
    ++failures;
  }
}

}  // namespace

int main() {
  try {
    for (bool lazy : {false, true}) {
      subtree_ranges(lazy);
      atomic_literals(lazy);
      stop_marker(lazy);
      byte_literals(lazy);
      any_order_required_keys(lazy);
    }
    shared_masks();
  } catch (const std::exception& e) {
    std::printf("FAIL %s\n", e.what());
    return 1;
  }
  return failures ? 1 : 0;
}
