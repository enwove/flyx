// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Reading Mistral's replies back (models/formats/mistral.h): [THINK]..[/THINK] as thinking, its newlines and the
// answer's first ones left out; calls [TOOL_CALLS]NAME[ARGS]{..} one after another, the spaces around their parts
// left out, their arguments read to where the JSON value closes (brackets and escaped quotes inside its strings are
// text); a thought left open that a call ends; what is not a call (no [ARGS], a name with a space, arguments that are
// no JSON object, a mark inside them) as its text; without tools a call's text as text; the same whether the reply
// arrives at once, a few bytes at a time or in two pieces cut anywhere.  The template recognised by its marks; the
// chat of a template of its kind with its marks wherever the engine looks for them: no generation prompt's thought,
// a thinking budget's markers, the reply tokens, the reply grammar, a turn's thinking as text, and the effort of
// thinking off (low: the template has no level that turns it off).
#include <cstdio>
#include <string>
#include <vector>

#include "core/modelfile/modelfile.h"
#include "models/formats/mistral.h"
#include "tests/common/check.h"
#include "tests/models/formats/mistral_template.h"
#include "tests/models/formats/replies.h"

using namespace flyx;
using namespace flyx::models::formats;
using interfaces::ojson;
using interfaces::OutputEvent;

namespace {

const std::vector<ojson> kTools = {ojson::parse(R"({"type": "function", "function": {"name": "get_weather",
  "parameters": {"type": "object", "properties": {"location": {"type": "string"}, "days": {"type": "integer"}}}}})")};

// The parser for a reply to a prompt that leaves a thought open (in_reasoning) or not, to a request with these tools.
test::MakeParser mistral(bool in_reasoning = false, const std::vector<ojson>* tools = &kTools) {
  return [=] { return make_mistral_parser(in_reasoning, tools); };
}

interfaces::ToolCall call(const std::string& name, const std::string& args) {
  interfaces::ToolCall c;
  c.name = name;
  c.arguments = ojson::parse(args);
  return c;
}

bool same(const test::Reply& a, const test::Reply& b) {
  if (a.reasoning != b.reasoning || a.content != b.content || a.calls.size() != b.calls.size()) return false;
  for (size_t i = 0; i < a.calls.size(); ++i)
    if (a.calls[i].name != b.calls[i].name || a.calls[i].arguments != b.calls[i].arguments) return false;
  return true;
}

// The reply as `want` at once, 7 bytes and 1 byte at a time, and in two pieces cut at every byte.
void reads_as(const std::string& what, const std::string& reply, const test::Reply& want,
              const test::MakeParser& make = mistral()) {
  test::same_at_every_step(what, reply, want, make);
  int cuts_apart = 0;
  for (size_t cut = 1; cut < reply.size(); ++cut) {
    auto p = make();
    test::Reply got;
    for (auto events : {p->feed(reply.substr(0, cut)), p->feed(reply.substr(cut)), p->finish()})
      for (auto& e : events) {
        if (e.kind == OutputEvent::kReasoning) got.reasoning += e.text;
        else if (e.kind == OutputEvent::kContent) got.content += e.text;
        else if (e.kind == OutputEvent::kToolCall) got.calls.push_back(e.call);
      }
    cuts_apart += !same(got, want);
  }
  check(cuts_apart == 0, what + ": in two pieces, " + std::to_string(cuts_apart) + " cuts read otherwise");
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  const std::string plain = "Hello, [world] and [TOOL] or [THINKING].";
  reads_as("plain text", plain, {"", plain, {}});
  reads_as("a thought, then the answer", "[THINK]The user greets me.[/THINK]Hello!",
           {"The user greets me.", "Hello!", {}});
  reads_as("the format's newlines", "[THINK]\nhmm\n\n[/THINK]\n\nHi\n\nthere\n", {"hmm", "Hi\n\nthere", {}});
  reads_as("a thought the reply ends in", "[THINK]still thinking", {"still thinking", "", {}});
  reads_as("the prompt opened the thought", "still[/THINK]Done.", {"still", "Done.", {}}, mistral(true));
  reads_as("a doubled thought mark and a stray close", "[THINK]a[THINK]b[/THINK]c[/THINK]d", {"ab", "cd", {}});
  reads_as("a call",
           "[TOOL_CALLS]get_weather[ARGS]{\"location\": \"Paris\", \"days\": 3}",
           {"", "", {call("get_weather", R"({"location": "Paris", "days": 3})")}});
  reads_as("text, then a call", "Let me check.\n\n[TOOL_CALLS]get_weather[ARGS]{\"location\": \"Paris\"}",
           {"", "Let me check.", {call("get_weather", R"({"location": "Paris"})")}});
  reads_as("a call ends a thought left open",
           "[THINK]I should call it\n[TOOL_CALLS]get_weather[ARGS]{\"location\": \"Oslo\"}",
           {"I should call it", "", {call("get_weather", R"({"location": "Oslo"})")}});
  reads_as("two calls back to back, after a thought",
           "[THINK]two cities[/THINK][TOOL_CALLS]get_weather[ARGS]{\"location\": \"Paris\"}[TOOL_CALLS]get_weather"
           "[ARGS]{\"location\": \"Oslo\"}",
           {"two cities", "",
            {call("get_weather", R"({"location": "Paris"})"), call("get_weather", R"({"location": "Oslo"})")}});
  reads_as("spaces around a call's name and arguments, and between calls",
           "[TOOL_CALLS] get_weather \n[ARGS]\n {\"location\": \"Rome\"} \n[TOOL_CALLS]lookup[ARGS]{}\n\n",
           {"", "", {call("get_weather", R"({"location": "Rome"})"), call("lookup", "{}")}});
  reads_as("brackets, braces, quotes and marks inside the arguments' strings",
           R"([TOOL_CALLS]run[ARGS]{"code": "if (x) { y(); } // }]\"[", "opts": {"list": [1, {"k": "]}"}]},)"
           R"( "note": "[TOOL_CALLS]x[ARGS]{} [/THINK]"})",
           {"", "",
            {call("run", R"({"code": "if (x) { y(); } // }]\"[", "opts": {"list": [1, {"k": "]}"}]},)"
                         R"( "note": "[TOOL_CALLS]x[ARGS]{} [/THINK]"})")}});
  reads_as("arguments as a string holding an object", R"([TOOL_CALLS]get_weather[ARGS]"{\"location\": \"Paris\"}")",
           {"", "", {call("get_weather", R"({"location": "Paris"})")}});
  reads_as("text after a call", "[TOOL_CALLS]get_weather[ARGS]{}\n\nDone.", {"", "Done.", {call("get_weather", "{}")}});

  // Not calls: their text as written.
  for (const std::string reply :
       {std::string(R"([TOOL_CALLS]get_weather[ARGS]{"location": })"),
        std::string("[TOOL_CALLS]get_weather[ARGS]Paris"), std::string("[TOOL_CALLS]get_weather[ARGS][1, 2]"),
        std::string("[TOOL_CALLS]get_weather[ARGS]{\"a\": 1"),
        std::string("[TOOL_CALLS]get_weather[ARGS]\"Paris\""), std::string("[TOOL_CALLS]get_weather"),
        std::string("[TOOL_CALLS]get weather[ARGS]{}"), std::string("[TOOL_CALLS][ARGS]{}"),
        std::string("[TOOL_CALLS]get_weather[ARGS][THINK]x")})
    reads_as("not a call, its text: " + reply, reply,
             {reply.ends_with("[THINK]x") ? "x" : "", reply.ends_with("[THINK]x") ? "[TOOL_CALLS]get_weather[ARGS]"
                                                                                    : reply,
              {}});
  reads_as("a mark outside the arguments' strings: the call so far its text, then the next",
           "Hi.\n[TOOL_CALLS]a[ARGS]{\"x\": [TOOL_CALLS]get_weather[ARGS]{\"location\": \"Paris\"}",
           {"", "Hi.\n[TOOL_CALLS]a[ARGS]{\"x\": ", {call("get_weather", R"({"location": "Paris"})")}});
  reads_as("a doubled call mark", "[TOOL_CALLS][TOOL_CALLS]get_weather[ARGS]{}",
           {"", "[TOOL_CALLS]", {call("get_weather", "{}")}});
  reads_as("no tools: a call is text", "[THINK]x[/THINK][TOOL_CALLS]get_weather[ARGS]{}",
           {"x", "[TOOL_CALLS]get_weather[ARGS]{}", {}}, mistral(false, nullptr));

  // Arguments nest as deep as a request's JSON may (interfaces::kMaxJsonDepth, their object counted): a deeper call
  // stays text, and a model that writes '[' without end is read no deeper than that.
  {
    const auto lists = [](size_t n) { return "{\"a\": " + std::string(n, '[') + std::string(n, ']') + "}"; };
    const size_t most = size_t(interfaces::kMaxJsonDepth) - 1;  // lists inside the arguments' object
    reads_as("arguments nested as deep as JSON may be", "[TOOL_CALLS]f[ARGS]" + lists(most),
             {"", "", {call("f", lists(most))}});
    const std::string deeper = "[TOOL_CALLS]f[ARGS]" + lists(most + 1);
    reads_as("a call nested deeper than JSON may be stays text", deeper, {"", deeper, {}});
    const std::string endless = "[TOOL_CALLS]f[ARGS]{\"a\": " + std::string(100000, '[');
    check(same(test::read(endless, endless.size(), mistral()), {"", endless, {}}),
          "a call whose arguments open without end stays text");
  }

  // A call goes out as interfaces::OutputParser frames one: its start with the name, its arguments, the call.
  {
    auto p = make_mistral_parser(false, &kTools);
    std::vector<OutputEvent> ev =
        p->feed("[TOOL_CALLS]get_weather[ARGS]{\"days\": 2}[TOOL_CALLS]get_weather[ARGS]{}");
    for (auto& e : p->finish()) ev.push_back(std::move(e));
    bool framed = ev.size() == 6 && p->tool_calls() == 2;
    for (size_t i = 0; framed && i < ev.size(); i += 3)
      framed = ev[i].kind == OutputEvent::kToolCallStart && ev[i].call.name == "get_weather" &&
               ev[i + 1].kind == OutputEvent::kToolCallDelta &&
               ojson::parse(ev[i + 1].text) == ev[i + 2].call.arguments && ev[i + 2].kind == OutputEvent::kToolCall;
    check(framed, "each call: its start, its arguments, the call (two calls counted)");
  }

  check(is_mistral_template(test::kMistralTemplate), "the template by its marks");
  check(!is_mistral_template(std::string(test::kMistralTemplate) + "[CALL_ID]"),
        "a template that names its calls' ids ([CALL_ID]) is an earlier Mistral format's");
  check(!is_mistral_template("[INST][/INST][TOOL_CALLS][ARGS][SYSTEM_PROMPT]"),
        "a Mistral template without [THINK] and [MODEL_SETTINGS] is not this format's");

  // The chat of a template of its kind.
  std::string err;
  const auto chat = interfaces::open_chat(ModelFile(), test::kMistralTemplate, &err);
  if (!chat || std::string(chat->format()) != "mistral") {
    check(false, std::string("the test template is not Mistral's chat format (") + (chat ? chat->format() : err) + ")");
    return flyx::test::finish("mistral_format_test");
  }
  check(chat->reads_tool_calls() && !chat->opens_reasoning("") && !chat->opens_reasoning("[THINK]"),
        "the template's chat: calls read, no generation prompt's thought (the model opens its own)");
  std::string open, close;
  check(chat->thinking_markers(&open, &close) && open == "[THINK]" && close == "[/THINK]" &&
            !chat->spent_budget(false),
        "the template's chat: a thinking budget's markers are [THINK] and [/THINK]");
  const std::vector<std::string> marks = {"[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"};
  check(chat->reply_tokens() == marks, "the template's chat: the reply tokens are its four marks");
  check(chat->stop_tokens().empty() && chat->writes_reply_grammars(),
        "the template's chat: no stop tokens of its own (</s> is the file's), replies held by grammars");
  check(chat->thinking_as_text(), "the template's chat: thinking given as blocks reaches the template as text");
  interfaces::ChatOptions off;
  off.enable_thinking = false;
  check(chat->option_variables(off) == ojson{{"reasoning_effort", "low"}} &&
            chat->option_variables(interfaces::ChatOptions{}).empty(),
        "the template's chat: thinking off is its least effort, low; on, the template's own default");
  interfaces::ReplyRules rules;
  rules.tools = interfaces::ReplyRules::kRequired;
  for (bool in_reasoning : {false, true})
    check(chat->reply_grammar(kTools, rules, in_reasoning) ==
              reply_grammar(kMistralSyntax, kTools, rules, in_reasoning),
          std::string("the template's chat: the reply grammar in Mistral's syntax") +
              (in_reasoning ? ", thought open" : ""));
  for (const std::string& mark : marks)
    check(chat->reply_grammar(kTools, rules, false).find(mark) != std::string::npos,
          "the template's chat: the reply grammar writes " + mark);
  return flyx::test::finish("mistral_format_test");
}
