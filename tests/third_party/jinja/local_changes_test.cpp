// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The differences from upstream in third_party/jinja (README.flyx.md there) that templates of literals show: each
// template renders to the text Jinja2 renders it to as transformers configures it (trim_blocks, lstrip_blocks).
#include <exception>
#include <string>

#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "jinja/value.h"
#include "tests/common/check.h"

using flyx::test::check;

namespace {

// The text `src` renders to, or false with the engine's error.
bool render(const std::string& src, std::string* text, std::string* err) {
  try {
    jinja::lexer lexer;
    const jinja::program program = jinja::parse_from_tokens(lexer.tokenize(src));
    jinja::context ctx(src);
    jinja::runtime runtime(ctx);
    const jinja::value result = runtime.execute(program);
    const jinja::value_string parts = jinja::runtime::gather_string_parts(result);
    text->clear();
    for (const auto& part : parts->val_str.parts) *text += part.val;
    return true;
  } catch (const std::exception& e) {
    *err = e.what();
    return false;
  }
}

std::string shown(const std::string& s) {
  std::string out = "'";
  for (char c : s) out += c == '\n' ? std::string("\\n") : c == '\t' ? std::string("\\t") : std::string(1, c);
  return out + "'";
}

void renders(const std::string& src, const std::string& want) {
  std::string got, err;
  const bool ok = render(src, &got, &err);
  check(ok && got == want, shown(src) + " renders " + shown(want) + ", got " + (ok ? shown(got) : "error: " + err));
}

}  // namespace

int main() {
  // lstrip_blocks takes the spaces and tabs from a line's start to a block or comment tag, nothing else: the text
  // before a template's first tag keeps its characters and its newline.
  renders("a{% if true %}b{% endif %}", "ab");
  renders("x   {% if true %}b{% endif %}", "x   b");
  renders("a\t{% if true %}b{% endif %}", "a\tb");
  renders("a{%- if true %}b{% endif %}", "ab");
  renders("a{# note #}b", "ab");
  renders("\n{% if true %}b{% endif %}", "\nb");
  renders("\n{# note #}b", "\nb");
  renders("  {% if true %}b{% endif %}", "b");
  renders("\t {# note #}b", "b");
  renders("a\n  {% if true %}b{% endif %}", "a\nb");
  renders("  \n  {% if true %}b{% endif %}", "  \nb");
  renders("a{{ 'b' }}", "ab");

  // A negative index counts from a string's end, as it does a list's.
  renders("{{ 'abc'[-1] }}", "c");
  renders("{{ 'abc'[-3] }}", "a");
  renders("{{ 'abc'[-4] }}", "");
  renders("{{ 'abc'[3] }}", "");
  renders("{% set s = 'abc' %}{% if s[-1] == 'c' %}yes{% else %}no{% endif %}", "yes");
  renders("{{ [1, 2, 3][-1] }}", "3");

  return flyx::test::finish("jinja_local_changes_test");
}
