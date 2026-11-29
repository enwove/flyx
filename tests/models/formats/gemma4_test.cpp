// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Reading Gemma 4's replies back (models/formats/gemma4.h): the thought channel as thinking, its label and the format's
// newlines left out; tool calls in Gemma's values as JSON arguments; an unclosed thought a call opens, empty, doubled
// and stray channel marks; a malformed call as its text; the same whether the reply arrives at once or byte by byte.
// The template recognised by its marks; the chat of Gemma 4's own template with its thinking marks wherever the
// engine looks for them: a generation prompt's open thought, a thinking budget's markers, the reply grammar.
//
//   gemma4_format_test GEMMA4.jinja
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "core/modelfile/modelfile.h"
#include "models/formats/gemma4.h"
#include "tests/common/check.h"
#include "tests/models/formats/replies.h"

using namespace flyx;
using namespace flyx::models::formats;
using interfaces::ojson;
using test::same_at_every_step;

namespace {

const std::vector<ojson> kTools = {ojson::parse(R"({"type": "function", "function": {"name": "get_weather",
  "parameters": {"type": "object", "properties": {"location": {"type": "string"}, "days": {"type": "integer"}}}}})")};

// The parser for a reply to a prompt that leaves a thought open (in_reasoning) or not, to a request with these tools.
test::MakeParser gemma4(bool in_reasoning = false, const std::vector<ojson>* tools = &kTools) {
  return [=] { return make_gemma4_parser(in_reasoning, tools); };
}

interfaces::ToolCall call(const std::string& name, const std::string& args) {
  interfaces::ToolCall c;
  c.name = name;
  c.arguments = ojson::parse(args);
  return c;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: gemma4_format_test GEMMA4.jinja\n");
    return 2;
  }
  flyx::test::print_passes = true;
  same_at_every_step("a thought, then the answer", "<|channel>thought\nThe user greets me.\n<channel|>Hello!",
                     {"The user greets me.", "Hello!", {}}, gemma4());
  same_at_every_step("no thought", "Just text, with < and > in it.", {"", "Just text, with < and > in it.", {}},
                     gemma4());
  same_at_every_step("the prompt opened the thought", "still thinking\n<channel|>\nDone.",
                     {"still thinking", "Done.", {}}, gemma4(true));
  same_at_every_step(
      "a call after a thought",
      "<|channel>thought\nneed the weather\n<channel|><|tool_call>call:get_weather{days:2,location:<|\"|>Paris, "
      "France<|\"|>}<tool_call|>",
      {"need the weather", "", {call("get_weather", R"({"days": 2, "location": "Paris, France"})")}}, gemma4());
  same_at_every_step("a call from an unclosed thought",
                     "<|channel>thought\nI should call it<|tool_call>call:get_weather{location:<|\"|>Oslo<|\"|>}"
                     "<tool_call|>",
                     {"I should call it", "", {call("get_weather", R"({"location": "Oslo"})")}}, gemma4());
  same_at_every_step("two calls, nested values",
                     "<|tool_call>call:get_weather{location:<|\"|>a{b}:c<|\"|>,opts:{units:[<|\"|>c<|\"|>,1.5e3,true,"
                     "null],\"quoted key\":'x'}}<tool_call|><|tool_call>call:get_weather{}<tool_call|>",
                     {"", "",
                      {call("get_weather",
                            R"({"location": "a{b}:c", "opts": {"units": ["c", 1500.0, true, null], "quoted key": "x"}})"),
                       call("get_weather", "{}")}},
                     gemma4());
  same_at_every_step("an empty thought and a stray close", "<|channel>thought\n<channel|><channel|>Answer.",
                     {"", "Answer.", {}}, gemma4());
  same_at_every_step("a doubled channel mark", "<|channel>thought\n<|channel>thinking<channel|>A.",
                     {"thinking", "A.", {}}, gemma4());
  same_at_every_step("a malformed call stays text", "<|tool_call>call:get_weather{location:}<tool_call|>",
                     {"", "<|tool_call>call:get_weather{location:}<tool_call|>", {}}, gemma4());
  same_at_every_step("no tools: a call is text", "<|tool_call>call:f{}<tool_call|>",
                     {"", "<|tool_call>call:f{}<tool_call|>", {}}, gemma4(false, nullptr));
  same_at_every_step("a stop token's text dropped", "Bye.<turn|>", {"", "Bye.", {}}, gemma4());

  check(parse_gemma4_value("{a:1,b:[<|\"|>x<|\"|>]}") == ojson::parse(R"({"a": 1, "b": ["x"]})"),
        "Gemma values: bare keys, <|\"|> strings");
  check(parse_gemma4_value("{a:}").is_null() && parse_gemma4_value("{a:1} trailing").is_null(),
        "Gemma values: a malformed one is none");
  check(is_gemma4_template("{{ '<|turn>' }}<|channel>x<|tool_call>call:{{ name }}"), "the template by its marks");
  check(!is_gemma4_template("<|im_start|><tool_call>"), "another template is not Gemma 4's");
  const std::vector<ojson> tools = kTools;
  interfaces::ReplyRules rules;
  rules.tools = interfaces::ReplyRules::kRequired;
  const std::string g = reply_grammar(kGemma4Syntax, tools, rules, false);
  check(g.find("<|tool_call>call:get_weather") != std::string::npos && g.find("<tool_call|>") != std::string::npos &&
            g.find("\"gemma\"") != std::string::npos && g.find("<think>") == std::string::npos,
        "the reply grammar: Gemma's call marks and argument style, no <think>");

  std::ifstream in(argv[1], std::ios::binary);
  std::string err;
  const auto chat = interfaces::open_chat(ModelFile(), std::string(std::istreambuf_iterator<char>(in), {}), &err);
  if (!chat || std::string(chat->format()) != "gemma4") {
    check(false, std::string(argv[1]) + ": not Gemma 4's chat format (" + (chat ? chat->format() : err) + ")");
    return flyx::test::finish("gemma4_format_test");
  }
  check(chat->opens_reasoning("<|turn>model\n<|channel>thought\n") &&
            !chat->opens_reasoning("<|turn>model\n<|channel>thought\n<channel|>") &&
            !chat->opens_reasoning("<|turn>model\n"),
        "the template's chat: a generation prompt's open thought");
  std::string open, close;
  const bool markers = chat->thinking_markers(&open, &close);
  check(markers && open == "<|channel>" && close == "<channel|>" && !chat->spent_budget(false) &&
            !chat->spent_budget(true),
        "the template's chat: a thinking budget's markers are the channel's, \"" + open + "\" and \"" + close +
            "\", nothing refused once it is spent");
  for (bool in_reasoning : {false, true})
    check(chat->reply_grammar(tools, rules, in_reasoning) == reply_grammar(kGemma4Syntax, tools, rules, in_reasoning),
          std::string("the template's chat: the reply grammar in Gemma's syntax") + (in_reasoning ? ", thought open" : ""));
  return flyx::test::finish("gemma4_format_test");
}
