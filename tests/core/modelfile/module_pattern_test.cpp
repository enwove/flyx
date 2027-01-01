// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// rank_pattern's and alpha_pattern's keys (core/modelfile/module_pattern.h) against what Python's
// re.match(rf"(.*\.)?({key})$", module) says of them, which PEFT asks.
#include "core/modelfile/module_pattern.h"

#include <chrono>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tests/common/check.h"

using flyx::modelfile::ModulePattern;
using flyx::modelfile::PatternTable;
using flyx::test::check;

namespace {

const std::string kQ = "model.layers.11.self_attn.q_proj";

void matches() {
  struct Case {
    const char* key;
    std::vector<std::string> yes, no;
  };
  const std::vector<Case> cases = {
      // a name: the module's own, or what follows a dot of it
      {"q_proj", {"q_proj", kQ}, {"xq_proj", "q_proj.x", "model.q_projs", ""}},
      {"self_attn\\.q_proj", {kQ}, {"self_attn_q_proj", "x.self_attnXq_proj"}},
      // dots that are wildcards
      {"layers.1.self_attn.q_proj", {"model.layers.1.self_attn.q_proj", "layers_1xself_attn.q_proj"}, {kQ}},
      {"layers.1..self_attn.q_proj", {kQ}, {"model.layers.1.self_attn.q_proj"}},
      // alternatives, groups, classes
      {"q_proj|v_proj", {kQ, "v_proj"}, {"k_proj", "q_projv_proj"}},
      {"layers\\.(?:[0-9]|1[01])\\.self_attn\\.(q|v)_proj", {kQ, "layers.9.self_attn.v_proj"},
       {"layers.12.self_attn.q_proj", "layers.9.self_attn.k_proj"}},
      {"(|a)b()", {"b", "ab", "x.b"}, {"a", "bb"}},
      {"[^0-9]1", {"a1", "-1"}, {"11", "1"}},
      {"[]a-]x", {"]x", "ax", "-x"}, {"bx"}},
      {"[\\d_]+", {"12_", "a.0"}, {"a", "1a"}},
      {"\\D\\W\\S", {"a.b"}, {"1.b", "aab"}},
      // repeats; one of a part that can be empty ends
      {"a*b+c?", {"b", "aabbc", "x.b"}, {"a", "ac", "bcc"}},
      {"a{2}", {"aa", "b.aa"}, {"a", "aaa"}},
      {"a{1,3}?b{,2}c{2,}", {"acc", "aaabbccc"}, {"cc", "aaaacc", "abbbcc", "ac"}},
      {"(a|b){0}c", {"c"}, {"ac"}},
      {"(a*)*(b*)*", {"", "aab", "x."}, {"ba"}},
      {"a{,}", {"", "aaa"}, {"a{,}"}},
      {"a{}{x}", {"a{}{x}"}, {"a", "aa"}},
      // anchors, in the middle too
      {"^model.*q_proj$", {kQ}, {"x.model.q_proj"}},
      {"\\Ab|a\\Z", {"b", "a", "x.a"}, {"x.b"}},
      {"a^b", {}, {"ab", "a", "b"}},
  };
  for (const Case& c : cases) {
    const ModulePattern p(c.key);
    for (const std::string& name : c.yes) check(p.matches(name), std::string(c.key) + " matches \"" + name + "\"");
    for (const std::string& name : c.no)
      check(!p.matches(name), std::string(c.key) + " does not match \"" + name + "\"");
  }
}

void refusals() {
  const std::vector<std::pair<std::string, std::string>> cases = {
      {"(?=a)", "lookaround"},       {"(?<!a)b", "lookaround"},  {"(?P<x>a)", "group syntax"},
      {"(a", "unclosed"},            {"a)", "unmatched"},        {"[a", "unterminated"},
      {"[\\d-z]", "bad character"},  {"[z-a]", "reversed"},      {"*a", "nothing to repeat"},
      {"a|+", "nothing to repeat"},  {"a**", "multiple repeat"}, {"a{2}{3}", "multiple repeat"},
      {"a{65}", "exceeds limit"},    {"a{3,2}", "min repeat"},   {"a\\", "trailing backslash"},
      {"(a)\\1", "backreferences"},  {"\\bq", "unsupported escape"},
      {"((a{64}){64}){64}", "too many repeats"},
      {std::string(64, '(') + "a" + std::string(64, ')'), "nested too deep"}};
  for (const auto& [key, want] : cases) {
    std::string why = "(accepted)";
    try {
      ModulePattern{key};
    } catch (const std::runtime_error& e) {
      why = e.what();
    }
    check(why.find(want) != std::string::npos, key + " refused: " + why);
  }
}

// A name goes through the states once, whatever the key: no backtracking.
void bounded_time() {
  const ModulePattern p("((a+)+)+b");
  const auto t0 = std::chrono::steady_clock::now();
  check(!p.matches(std::string(4096, 'a')) && p.matches(std::string(4096, 'a') + "b"), "nested repeats");
  const std::chrono::duration<double> took = std::chrono::steady_clock::now() - t0;
  check(took.count() < 2.0, "nested repeats over 4096 characters in " + std::to_string(took.count()) + " s");
}

void first_entry() {
  const PatternTable<int> t({{"layers.*", 1}, {"q_proj", 2}, {"self_attn\\.q_proj", 3}, {"q_proj", 4}, {".*", 5}});
  const auto value = [&](const char* module) { return t.find(module) ? *t.find(module) : 0; };
  check(value("model.layers.0.q_proj") == 1, "a pattern before the names");
  check(value("x.self_attn.q_proj") == 2, "the first of the names that match, and of one name twice");
  check(value("k_proj") == 5, "a pattern after the names");
  check(!PatternTable<int>({{"q_proj", 1}}).find("k_proj") && !PatternTable<int>({}).find("q_proj"), "no match");
}

}  // namespace

int main() {
  matches();
  refusals();
  bounded_time();
  first_entry();
  return flyx::test::finish("module_pattern_test");
}
