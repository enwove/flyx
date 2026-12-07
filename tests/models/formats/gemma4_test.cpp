// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Reading Gemma 4's replies back (models/formats/gemma4.h): the thought channel as thinking, its label and the format's
// newlines left out; tool calls in Gemma's values as JSON arguments; an unclosed thought a call opens, empty, doubled
// and stray channel marks; a malformed call as its text; the same whether the reply arrives at once or byte by byte.
// The template recognised by its marks; the chat of Gemma 4's own template with its marks wherever the engine looks
// for them: a generation prompt's open thought, a thinking budget's markers, the reply tokens, the reply grammar; and
// that it takes a turn's thinking as text.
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
  // Arguments nest as deep as a request's JSON may (interfaces::kMaxJsonDepth, their object counted): a deeper call
  // stays text, so no call goes out that the next request would be refused for, and a model that writes '[' without
  // end is read no deeper than that.
  {
    const auto lists = [](size_t n, const char* key) { return key + std::string(n, '[') + std::string(n, ']') + "}"; };
    const size_t most = size_t(interfaces::kMaxJsonDepth) - 1;  // lists inside the arguments' object
    same_at_every_step("arguments nested as deep as JSON may be",
                       "<|tool_call>call:get_weather" + lists(most, "{a:") + "<tool_call|>",
                       {"", "", {call("get_weather", lists(most, "{\"a\":"))}}, gemma4());
    const std::string deeper = "<|tool_call>call:get_weather" + lists(most + 1, "{a:") + "<tool_call|>";
    same_at_every_step("a call nested deeper than JSON may be stays text", deeper, {"", deeper, {}}, gemma4());
    const std::string endless(100000, '[');  // read level by level without the bound, past a thread's stack
    check(parse_gemma4_value(lists(most, "{a:")).is_object() && parse_gemma4_value(lists(most + 1, "{a:")).is_null() &&
              parse_gemma4_value(lists(endless.size(), "{a:")).is_null() && parse_gemma4_value(endless).is_null(),
          "Gemma values: one nested deeper than JSON may be is none, however deep and closed or not");
  }
  same_at_every_step("no tools: a call is text", "<|tool_call>call:f{}<tool_call|>",
                     {"", "<|tool_call>call:f{}<tool_call|>", {}}, gemma4(false, nullptr));
  same_at_every_step("a stop token's text dropped", "Bye.<turn|>", {"", "Bye.", {}}, gemma4());

  check(parse_gemma4_value("{a:1,b:[<|\"|>x<|\"|>]}") == ojson::parse(R"({"a": 1, "b": ["x"]})"),
        "Gemma values: bare keys, <|\"|> strings");
  check(parse_gemma4_value("{a:}").is_null() && parse_gemma4_value("{a:1} trailing").is_null(),
        "Gemma values: a malformed one is none");
  check(is_gemma4_template("{{ '<|turn>' }}<|channel>x<|tool_call>call:{{ name }}"), "the template by its marks");
  check(!is_gemma4_template("<|im_start|><tool_call>"), "another template is not Gemma 4's");

  // The chat of Gemma 4's own template.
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
  // The reply tokens are its own marks, the thought's and a call's, and none of the tag formats' (<think>,
  // <tool_call>): the engine takes those a vocabulary marks special as their tokens (in Gemma 4's own files they are
  // text, which a grammar matches as text).
  const std::vector<std::string> marks = {"<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>"};
  std::string named;
  for (const std::string& mark : chat->reply_tokens()) named += " " + mark;
  check(chat->reply_tokens() == marks,
        "the template's chat: the reply tokens are the channel's and a call's marks:" + named);
  check(chat->stop_tokens().empty() && chat->writes_reply_grammars(),
        "the template's chat: no stop tokens of its own, replies held by grammars");
  // The template adds a turn's thinking to a string: blocks must reach it as their text (chat_test renders them).
  check(chat->thinking_as_text(), "the template's chat: thinking given as blocks reaches the template as text");
  interfaces::ReplyRules rules;
  rules.tools = interfaces::ReplyRules::kRequired;
  // Each reply token is a delimiter of the reply grammar: there a grammar takes the token of one that is special.
  for (const std::string& mark : marks)
    check(chat->reply_grammar(kTools, rules, false).find(mark) != std::string::npos,
          "the template's chat: the reply grammar writes " + mark);
  // The grammar Gemma's syntax gives (what replies it admits: grammar_test).
  for (bool in_reasoning : {false, true})
    check(chat->reply_grammar(kTools, rules, in_reasoning) == reply_grammar(kGemma4Syntax, kTools, rules, in_reasoning),
          std::string("the template's chat: the reply grammar in Gemma's syntax") + (in_reasoning ? ", thought open" : ""));
  return flyx::test::finish("gemma4_format_test");
}
