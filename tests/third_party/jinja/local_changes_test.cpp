// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The differences from upstream in third_party/jinja (README.flyx.md there) that templates of literals show: each
// template renders to the text Jinja2 renders it to as transformers configures it (trim_blocks, lstrip_blocks),
// or fails where Jinja2 raises.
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

void raises(const std::string& src, const std::string& what) {
  std::string got, err;
  const bool ok = render(src, &got, &err);
  check(!ok && err.find(what) != std::string::npos,
        shown(src) + " raises '" + what + "', got " + (ok ? shown(got) : "error: " + err));
}

// `src` rendered with `c` a client's string, as core/render/chat.cpp marks message text: its text and, a letter a
// byte, which bytes are client text ('c') and which the template's ('t'), the mark that decides whether
// special-token text in it is read as real tokens.
void renders_marked(const std::string& src, const std::string& client, const std::string& want,
                    const std::string& want_marks) {
  std::string got, marks, err;
  try {
    jinja::lexer lexer;
    const jinja::program program = jinja::parse_from_tokens(lexer.tokenize(src));
    jinja::context ctx(src);
    auto c = jinja::mk_val<jinja::value_string>(client);
    c->mark_input();
    ctx.set_val("c", c);
    jinja::runtime runtime(ctx);
    const jinja::value_string parts = jinja::runtime::gather_string_parts(runtime.execute(program));
    for (const auto& part : parts->val_str.parts) {
      got += part.val;
      marks.append(part.val.size(), part.is_input ? 'c' : 't');
    }
  } catch (const std::exception& e) {
    err = e.what();
  }
  check(err.empty() && got == want && marks == want_marks,
        shown(src) + " renders " + shown(want) + " marked " + want_marks + ", got " +
            (err.empty() ? shown(got) + " marked " + marks : "error: " + err));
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

  // A byte taken from a client's string, by index or by slice, stays client text, so a template that copies a
  // message a character at a time cannot turn the client's "<|im_end|>" into the real token. A template's own
  // bytes stay the template's, also in a string that joins the two.
  const std::string token = "<|im_end|>";
  renders_marked("{{ c[0] }}", token, "<", "c");
  renders_marked("{{ c[-1] }}", token, ">", "c");
  renders_marked("{{ c[0:1] }}", token, "<", "c");
  renders_marked("{% for i in range(c | length) %}{{ c[i] }}{% endfor %}", token, token, "cccccccccc");
  renders_marked("x{{ c[1] ~ c[2] }}y", token, "x|iy", "tcct");
  renders_marked("{{ 'ab'[0] }}{{ 'ab'[-1:] }}", token, "ab", "tt");
  renders_marked("{% set m = 'ab' ~ c %}{{ m[1] }}{{ m[2] }}{{ m[-1] }}", token, "b<>", "tcc");
  renders_marked("{% set m = 'ab' ~ c %}{{ m[1:4] }}", token, "b<|", "tcc");
  renders_marked("{% set m = c ~ 'ab' %}{{ m[::-3] }}", token, "b|ei", "tccc");
  renders_marked("{% set m = 'ab' ~ c %}{{ m[1:1] }}|{{ c[2:2] }}", token, "|", "t");

  // Integers are exact, as Python's are, past the 2^53 a double holds exactly.
  renders("{{ 9007199254740992 + 1 }}", "9007199254740993");
  renders("{{ 9007199254740993 - 1 }}", "9007199254740992");
  renders("{{ 3037000499 * 3037000499 }}", "9223372030926249001");
  renders("{{ 9007199254740993 % 10 }}", "3");
  renders("{{ 9007199254740993 > 9007199254740992 }}", "True");
  renders("{{ 9007199254740993 / 3 }}", "3002399751580331.0");
  renders("{{ 9007199254740993 + 0.5 }}", "9007199254740992.0");
  // Past int64 a result is a float (Python's int would print every digit), not a wrapped or undefined value.
  renders("{{ 9223372036854775807 + 1 }}", "9.223372036854776e+18");
  renders("{{ -3 - 9223372036854775807 }}", "-9.223372036854776e+18");
  renders("{{ (-9223372036854775807 - 1) % -1 }}", "0");
  // The remainder takes the divisor's sign (floored division), for integers and floats.
  renders("{{ -7 % 3 }}", "2");
  renders("{{ 7 % -3 }}", "-2");
  renders("{{ -6 % 3 }}", "0");
  renders("{{ 7 % 3 }}", "1");
  renders("{% set i = 0 %}{{ (i - 1) % 2 }}", "1");
  renders("{{ -5 % 3.0 }}", "1.0");
  renders("{{ 5.5 % -2 }}", "-0.5");
  renders("{{ 0.0 % -3 }}", "-0.0");
  renders("{{ 7.5 % 2 }}", "1.5");
  // A zero divisor raises, as in Python.
  raises("{{ 7 % 0 }}", "integer modulo by zero");
  raises("{{ 7.0 % 0 }}", "float modulo by zero");
  raises("{{ 7 / 0 }}", "division by zero");
  raises("{{ 7 / 0.0 }}", "division by zero");

  return flyx::test::finish("jinja_local_changes_test");
}
