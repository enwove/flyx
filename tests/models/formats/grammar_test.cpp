// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Reply grammars (models/formats/grammar.cpp through core/grammar): which
// replies a tool_choice or response_format admits, in both call languages, in
// Gemma 4's (its thought channel, its calls' arguments) and in Mistral's (calls
// with no end mark, back to back), spelled with a real byte-level tokenizer;
// and Mistral's marks as the control tokens of a Tekken vocabulary.
//
//   grammar_test MODEL.flyx TEKKEN_TOK.gguf
#include <cstdio>
#include <string>
#include <vector>

#include "core/grammar/grammar.h"
#include "core/modelfile/modelfile.h"
#include "core/tokenizer/tokenizer.h"
#include "models/formats/calls.h"
#include "models/formats/gemma4.h"
#include "models/formats/inkling2.h"
#include "models/formats/mistral.h"
#include "models/formats/tags.h"

using namespace flyx;
using namespace flyx::models::formats;
using Rules = interfaces::ReplyRules;

namespace {

int failures = 0, passed = 0;

const std::vector<ojson> kTools = {
    ojson::parse(R"({"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
      "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
      "required": ["city"]}}})"),
    ojson::parse(R"({"type": "function", "function": {"name": "get_time", "parameters": {"type": "object",
      "properties": {"tz": {"type": "string"}}, "required": ["tz"]}}})")};

const TagSyntax kXml{true, read_xml_call, &kXmlCallSyntax};
const TagSyntax kJson{true, read_json_call, &kJsonCallSyntax};

// Whether the grammar takes the whole reply, token by token, and lets it end there.
bool admits(Grammar& g, const std::string& tag, const std::vector<int32_t>& reply) {
  std::string err;
  auto m = g.matcher(tag, &err);
  if (!m) {
    std::printf("FAIL grammar does not compile: %s\n%s\n", err.c_str(), tag.c_str());
    ++failures;
    return false;
  }
  std::vector<uint32_t> mask(size_t(g.words()));
  for (int32_t t : reply) {
    m->allowed(mask.data());  // the mask and accept() agree on every token
    const bool in_mask = (mask[size_t(t) >> 5] >> (t & 31)) & 1u;
    const bool ok = m->accept(t);
    if (ok != in_mask) {
      std::printf("FAIL mask says %d, accept says %d for token %d\n", in_mask, ok, t);
      ++failures;
    }
    if (!ok) return false;
  }
  return m->can_end();
}

// The reply as its tokens; `shown`, its text.
void expect(Grammar& g, const char* what, const std::string& tag, const std::vector<int32_t>& reply,
            const std::string& shown, bool want) {
  if (admits(g, tag, reply) == want) {
    ++passed;
    return;
  }
  ++failures;
  std::printf("FAIL %s: %s\n  reply: %s\n  tag: %s\n", what, want ? "rejected" : "admitted", shown.c_str(),
              tag.c_str());
}

void expect(Grammar& g, const Tokenizer& tok, const char* what, const std::string& tag, const std::string& reply,
            bool want) {
  expect(g, what, tag, tok.encode(reply), reply, want);
}

Rules rules(Rules::Tools t, const std::string& forced = "", bool parallel = true) {
  Rules r;
  r.tools = t;
  r.forced = forced;
  r.parallel = parallel;
  return r;
}

std::string xml_call(const std::string& name, const std::vector<std::pair<std::string, std::string>>& params) {
  std::string s = "<tool_call>\n<function=" + name + ">\n";
  for (const auto& [k, v] : params) s += "<parameter=" + k + ">\n" + v + "\n</parameter>\n";
  return s + "</function>\n</tool_call>";
}

std::string json_call(const std::string& name, const std::string& args) {
  return "<tool_call>\n{\"name\": \"" + name + "\", \"arguments\": " + args + "}\n</tool_call>";
}

std::string gemma_call(const std::string& name, const std::string& args) {
  return "<|tool_call>call:" + name + args + "<tool_call|>";
}

std::string inkling2_call(const std::string& name, const std::string& args) {
  return "<|message_model|>" + name + "<|content_invoke_tool_json|>{\"name\":\"" + name + "\",\"args\":" + args +
         "}<|end_message|>";
}

std::string mistral_call(const std::string& name, const std::string& args) {
  return "[TOOL_CALLS]" + name + "[ARGS]" + args;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: grammar_test MODEL.flyx TEKKEN_TOK.gguf\n");
    return 2;
  }
  ModelFile file;
  Tokenizer tok;
  std::string err;
  if (!file.open(argv[1], &err) || !tok.load(file, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  Grammar g;
  g.init(tok, tok.n_tokens() + 64, file.eos_ids());  // + padding ids past the tokenizer, as model vocabularies have

  const std::string think = "Let me see.\n</think>\n\n";  // the prompt opened <think>
  const std::string paris = xml_call("get_weather", {{"city", "Paris"}});
  const std::string tokyo = xml_call("get_time", {{"tz", "Asia/Tokyo"}});

  // XML calls (Qwen3.5, qwen3_coder), thinking open in the prompt.
  std::string auto_tag = reply_grammar(kXml, kTools, rules(Rules::kAuto), true);
  expect(g, tok, "auto: text", auto_tag, think + "Hello!", true);
  expect(g, tok, "auto: a call", auto_tag, think + paris, true);
  expect(g, tok, "auto: text, then two calls", auto_tag, think + "Checking.\n\n" + paris + "\n" + tokyo, true);
  expect(g, tok, "auto: an enum value", auto_tag,
         think + xml_call("get_weather", {{"city", "Oslo"}, {"unit", "celsius"}}), true);
  expect(g, tok, "auto: a value outside the enum", auto_tag,
         think + xml_call("get_weather", {{"city", "Oslo"}, {"unit", "kelvin"}}), false);
  expect(g, tok, "auto: an unknown tool", auto_tag, think + xml_call("get_stock", {{"sym", "X"}}), false);
  expect(g, tok, "auto: an unknown parameter", auto_tag, think + xml_call("get_time", {{"zone", "UTC"}}), false);
  expect(g, tok, "auto: a required parameter missing", auto_tag, think + xml_call("get_weather", {}), false);
  expect(g, tok, "auto: a second <think>", auto_tag, think + "<think>again</think>", false);

  std::string required = reply_grammar(kXml, kTools, rules(Rules::kRequired), true);
  expect(g, tok, "required: text only", required, think + "Hello!", false);
  expect(g, tok, "required: a call", required, think + tokyo, true);

  std::string forced = reply_grammar(kXml, kTools, rules(Rules::kForced, "get_time"), true);
  expect(g, tok, "forced: the named tool", forced, think + tokyo, true);
  expect(g, tok, "forced: another tool", forced, think + paris, false);
  expect(g, tok, "forced: text first", forced, think + "Sure. " + tokyo, false);

  std::string single = reply_grammar(kXml, kTools, rules(Rules::kRequired, "", false), true);
  expect(g, tok, "one call: one", single, think + paris, true);
  expect(g, tok, "one call: two", single, think + paris + "\n" + tokyo, false);

  // Thinking not opened by the prompt: a whole block, or none.
  std::string closed = reply_grammar(kXml, kTools, rules(Rules::kRequired), false);
  expect(g, tok, "closed thinking: a block, then a call", closed, "<think>\nhm\n</think>\n\n" + paris, true);
  expect(g, tok, "closed thinking: a call alone", closed, paris, true);

  // Thinking off (the request's; the prompt closed an empty block): no block, the call or the answer alone.
  Rules off = rules(Rules::kRequired);
  off.thinking = false;
  std::string no_think = reply_grammar(kXml, kTools, off, false);
  expect(g, tok, "thinking off: a call alone", no_think, paris, true);
  expect(g, tok, "thinking off: a block, then a call", no_think, "<think>\nhm\n</think>\n\n" + paris, false);

  // JSON calls (hermes, Qwen3).
  std::string hermes = reply_grammar(kJson, kTools, rules(Rules::kRequired), true);
  expect(g, tok, "hermes: a call", hermes, think + json_call("get_weather", R"({"city": "Paris"})"), true);
  expect(g, tok, "hermes: an unknown tool", hermes, think + json_call("get_stock", R"({"sym": "X"})"), false);
  expect(g, tok, "hermes: a wrong type", hermes, think + json_call("get_time", R"({"tz": 9})"), false);

  // A JSON answer (response_format).
  Rules json;
  json.json = true;
  json.schema = ojson::parse(R"({"type": "object", "properties": {"name": {"type": "string"},
    "age": {"type": "integer"}}, "required": ["name", "age"], "additionalProperties": false})");
  std::string person = reply_grammar(kXml, {}, json, true);
  expect(g, tok, "json: fits", person, think + R"({"name": "Ada", "age": 36})", true);
  expect(g, tok, "json: a field missing", person, think + R"({"name": "Ada"})", false);
  expect(g, tok, "json: duplicate key cannot satisfy missing required field", person,
         think + R"({"name": "Ada", "name": "Ada"})", false);
  expect(g, tok, "json: text", person, think + "Ada, 36", false);
  json.thinking = false;  // thinking off: the answer at once, no block before it
  std::string person_off = reply_grammar(kJson, {}, json, false);
  expect(g, tok, "json, thinking off: fits", person_off, R"({"name": "Ada", "age": 36})", true);
  expect(g, tok, "json, thinking off: a block first", person_off,
         "<think>\nhm\n</think>\n\n" + std::string(R"({"name": "Ada", "age": 36})"), false);
  json.thinking = true;

  for (bool xml : {true, false}) {
    const TagSyntax& syntax = xml ? kXml : kJson;
    const std::string call = xml ? xml_call("get_time", {{"tz", "UTC"}}) : json_call("get_time", R"({"tz": "UTC"})");
    const std::string two = call + "\n" + call;
    const std::string valid = R"({"name": "Ada", "age": 36})";
    Rules both = json;
    std::string tag = reply_grammar(syntax, kTools, both, true);
    expect(g, tok, "schema and tools: a JSON answer", tag, think + valid, true);
    expect(g, tok, "schema and tools: a JSON answer missing a field", tag, think + R"({"name": "Ada"})", false);
    expect(g, tok, "schema and tools: plain text cannot bypass the schema", tag, think + "hello", false);
    expect(g, tok, "schema and tools: parallel calls", tag, think + two, true);
    both.parallel = false;
    both.tools = Rules::kRequired;
    tag = reply_grammar(syntax, kTools, both, true);
    expect(g, tok, "schema and a required tool: a call", tag, think + call, true);
    expect(g, tok, "schema and a required tool: parallel disabled", tag, think + two, false);
    expect(g, tok, "schema and a required tool: a JSON answer alone", tag, think + valid, false);
    both.tools = Rules::kForced;
    both.forced = "get_time";
    tag = reply_grammar(syntax, kTools, both, true);
    expect(g, tok, "schema and a named tool: only a call", tag, think + call, true);
    expect(g, tok, "schema and a named tool: a JSON answer alone", tag, think + valid, false);
  }

  // Tools none of which a call can name (none of them a function: a server tool's shape): under tool_choice auto the
  // reply is held as without tools, to the JSON answer where one is asked; a call required of them has no grammar.
  {
    const std::vector<ojson> server = {ojson::parse(R"({"type": "web_search"})")};
    Rules required = rules(Rules::kRequired);
    for (bool xml : {true, false}) {
      const TagSyntax& syntax = xml ? kXml : kJson;
      const std::string tag = reply_grammar(syntax, server, json, true);
      expect(g, tok, "no tool a call can name, a JSON answer", tag, think + R"({"name": "Ada", "age": 36})", true);
      expect(g, tok, "no tool a call can name, a JSON answer: text", tag, think + "hello", false);
      if (tag != reply_grammar(syntax, {}, json, true) ||
          !reply_grammar(syntax, server, rules(Rules::kAuto), true).empty() ||
          !reply_grammar(syntax, server, required, true).empty()) {
        ++failures;
        std::printf("FAIL tools none of which a call can name: not as without tools under tool_choice auto, or a "
                    "grammar for a call required of them\n");
      }
    }
  }

  // XML zero-parameter tool call (matches Qwen3.5 template spelling without an extra blank line),
  // <tool_call> grammar bypass prevention, and JSON-escaped tool names.
  {
    std::vector<ojson> extra_tools = kTools;
    extra_tools.push_back(ojson::parse(
        R"({"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}, "additionalProperties": false}}})"));
    std::string xml_auto = reply_grammar(kXml, extra_tools, rules(Rules::kAuto), true);
    expect(g, tok, "xml zero-param call", xml_auto, think + xml_call("ping", {}), true);
    expect(g, tok, "xml bypass: <tool_call> without newline", xml_auto,
           think + "<tool_call><function=get_stock><parameter=sym>\nX\n</parameter></function></tool_call>", false);
    expect(g, tok, "xml bypass: <tool_call> with space", xml_auto,
           think + "<tool_call> <function=get_stock></function></tool_call>", false);
    std::string xml_single = reply_grammar(kXml, extra_tools, rules(Rules::kRequired, "", false), true);
    expect(g, tok, "xml one call: cannot sneak second call without newline", xml_single,
           think + paris + "<tool_call><function=ping></function></tool_call>", false);

    std::vector<ojson> tricky = {ojson::parse(
        R"({"type": "function", "function": {"name": "say\"hi\\x", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}})")};
    std::string hermes_tricky = reply_grammar(kJson, tricky, rules(Rules::kRequired), true);
    expect(g, tok, "hermes: JSON-escaped tool name", hermes_tricky,
           think + json_call(R"(say\"hi\\x)", R"({"city": "Paris"})"), true);
  }

  // Compact thinking (Qwen4): 0+ newlines after </think>, adjacent </tool_call><tool_call>, and partial '<' in text.
  {
    const TagSyntax kCompactXml{true, read_xml_call, &kXmlCallSyntax, true};
    const std::string cthink0 = "Let me see.</think>";
    const std::string cthink1 = "Let me see.</think>\n";
    const std::string cthink2 = "Let me see.</think>\n\n";
    const std::string valid_json = R"({"name": "Ada", "age": 36})";

    std::string cjson = reply_grammar(kCompactXml, {}, json, true);
    expect(g, tok, "compact json: 0 newlines after </think>", cjson, cthink0 + valid_json, true);
    expect(g, tok, "compact json: 1 newline after </think>", cjson, cthink1 + valid_json, true);
    expect(g, tok, "compact json: 2 newlines after </think>", cjson, cthink2 + valid_json, true);
    expect(g, tok, "compact json: non-newline after </think>", cjson, cthink0 + " " + valid_json, false);

    std::string cauto = reply_grammar(kCompactXml, kTools, rules(Rules::kAuto), true);
    expect(g, tok, "compact auto: text directly after </think>", cauto, cthink0 + "x < y is true", true);
    expect(g, tok, "compact auto: call directly after </think>", cauto, cthink0 + paris, true);
    expect(g, tok, "compact auto: adjacent calls", cauto, cthink0 + paris + tokyo, true);
    expect(g, tok, "compact auto: newline-separated calls", cauto, cthink0 + paris + "\n" + tokyo, true);
    expect(g, tok, "compact auto: bypass without newline", cauto,
           cthink0 + "<tool_call><function=get_stock></function></tool_call>", false);

    std::string creq = reply_grammar(kCompactXml, kTools, rules(Rules::kRequired), true);
    expect(g, tok, "compact required: adjacent calls", creq, cthink0 + paris + tokyo, true);
    expect(g, tok, "compact required: text only rejected", creq, cthink0 + "hello", false);

    std::string csingle = reply_grammar(kCompactXml, kTools, rules(Rules::kRequired, "", false), true);
    expect(g, tok, "compact single: one call", csingle, cthink0 + paris, true);
    expect(g, tok, "compact single: two adjacent calls rejected", csingle, cthink0 + paris + tokyo, false);

    std::string cforced = reply_grammar(kCompactXml, kTools, rules(Rules::kForced, "get_time"), true);
    expect(g, tok, "compact forced: directly after </think>", cforced, cthink0 + tokyo, true);

    Rules cboth = json;
    cboth.parallel = true;
    std::string cboth_tag = reply_grammar(kCompactXml, kTools, cboth, true);
    expect(g, tok, "compact json+tools: json answer", cboth_tag, cthink0 + valid_json, true);
    expect(g, tok, "compact json+tools: adjacent calls", cboth_tag, cthink0 + paris + tokyo, true);
    expect(g, tok, "compact json+tools: newline-separated calls", cboth_tag, cthink0 + paris + "\n" + tokyo, true);
    expect(g, tok, "compact json+tools: free text rejected", cboth_tag, cthink0 + "hello", false);
  }

  // Gemma 4: the thought in its channel with nothing after its end, calls with Gemma's arguments (keys bare,
  // strings between <|"|> marks).
  {
    const std::string thought = "<|channel>thought\nok<channel|>";  // the reply's own
    const std::string rest = "Let me see.\n<channel|>";               // the rest of one the prompt opened
    const std::string paris = gemma_call("get_weather", "{city:<|\"|>Paris<|\"|>}");
    const std::string tokyo = gemma_call("get_time", "{tz:<|\"|>Asia/Tokyo<|\"|>}");
    std::string required = reply_grammar(kGemma4Syntax, kTools, rules(Rules::kRequired), false);
    expect(g, tok, "gemma, required: a thought, then a call", required, thought + paris, true);
    expect(g, tok, "gemma, required: a call alone", required, paris, true);
    expect(g, tok, "gemma, required: text only", required, thought + "Hello!", false);
    expect(g, tok, "gemma, required: an enum value", required,
           thought + gemma_call("get_weather", "{city:<|\"|>Oslo<|\"|>,unit:<|\"|>celsius<|\"|>}"), true);
    expect(g, tok, "gemma, required: a value outside the enum", required,
           thought + gemma_call("get_weather", "{city:<|\"|>Oslo<|\"|>,unit:<|\"|>kelvin<|\"|>}"), false);
    expect(g, tok, "gemma, required: an unknown tool", required, thought + gemma_call("get_stock", "{sym:<|\"|>X<|\"|>}"),
           false);
    expect(g, tok, "gemma, required: a required parameter missing", required,
           thought + gemma_call("get_weather", "{}"), false);
    expect(g, tok, "gemma, required: JSON arguments", required,
           thought + gemma_call("get_weather", R"({"city": "Paris"})"), false);
    expect(g, tok, "gemma, required: a <think> block, not its channel", required, "<think>\nok\n</think>\n\n" + paris,
           false);
    expect(g, tok, "gemma, required: two calls", required, thought + paris + tokyo, true);

    std::string reopened = reply_grammar(kGemma4Syntax, kTools, rules(Rules::kRequired), true);
    expect(g, tok, "gemma, the prompt opened the thought: its rest, then a call", reopened, rest + paris, true);
    expect(g, tok, "gemma, the prompt opened the thought: a thought opened again", reopened, thought + paris, false);
    expect(g, tok, "gemma, the prompt opened the thought: a call inside it", reopened, paris, false);

    std::string forced = reply_grammar(kGemma4Syntax, kTools, rules(Rules::kForced, "get_time"), false);
    expect(g, tok, "gemma, forced: the named tool", forced, thought + tokyo, true);
    expect(g, tok, "gemma, forced: another tool", forced, thought + paris, false);
    expect(g, tok, "gemma, forced: text first", forced, thought + "Sure. " + tokyo, false);

    std::string single = reply_grammar(kGemma4Syntax, kTools, rules(Rules::kRequired, "", false), false);
    expect(g, tok, "gemma, one call: one", single, thought + paris, true);
    expect(g, tok, "gemma, one call: two", single, thought + paris + tokyo, false);

    std::string auto_tag = reply_grammar(kGemma4Syntax, kTools, rules(Rules::kAuto), false);
    expect(g, tok, "gemma, auto: text", auto_tag, thought + "Hello!", true);
    expect(g, tok, "gemma, auto: text, then a call", auto_tag, thought + "Checking.\n" + paris, true);
    expect(g, tok, "gemma, auto: a second thought", auto_tag, thought + "<|channel>thought\nagain<channel|>Hi", false);

    Rules off = rules(Rules::kRequired);
    off.thinking = false;
    std::string no_think = reply_grammar(kGemma4Syntax, kTools, off, false);
    expect(g, tok, "gemma, thinking off: a call alone", no_think, paris, true);
    expect(g, tok, "gemma, thinking off: a thought, then a call", no_think, thought + paris, false);

    std::string person = reply_grammar(kGemma4Syntax, {}, json, false);
    expect(g, tok, "gemma, json: a thought, then the answer", person, thought + R"({"name": "Ada", "age": 36})", true);
    expect(g, tok, "gemma, json: text", person, thought + "Ada, 36", false);

    // A JSON answer with tools (tool_choice auto, parallel calls): the answer, or calls alone and back to back, as
    // Gemma 4's template writes them (the tag formats' newline between two is none of its format).
    std::string both = reply_grammar(kGemma4Syntax, kTools, json, false);
    expect(g, tok, "gemma, json+tools: a JSON answer", both, thought + R"({"name": "Ada", "age": 36})", true);
    expect(g, tok, "gemma, json+tools: two calls back to back", both, thought + paris + tokyo, true);
    expect(g, tok, "gemma, json+tools: a newline between calls", both, thought + paris + "\n" + tokyo, false);
    expect(g, tok, "gemma, json+tools: free text", both, thought + "hello", false);
  }

  // Mistral (NemoChonk): the thought between [THINK] and [/THINK] with nothing after its end, a call
  // [TOOL_CALLS]NAME[ARGS] and its JSON arguments with no mark after them (the call ends where they close), calls back
  // to back.  First its marks as text (the tiny model has none of them), then as its vocabulary's control tokens.
  {
    const std::string thought = "[THINK]ok[/THINK]";
    const std::string paris = mistral_call("get_weather", R"({"city": "Paris"})");
    const std::string tokyo = mistral_call("get_time", R"({"tz": "Asia/Tokyo"})");
    const std::string answer = R"({"name": "Ada", "age": 36})";
    std::string required = reply_grammar(kMistralSyntax, kTools, rules(Rules::kRequired), false);
    expect(g, tok, "mistral, required: a thought, then a call", required, thought + paris, true);
    expect(g, tok, "mistral, required: a call alone", required, paris, true);
    expect(g, tok, "mistral, required: arguments without spaces", required,
           mistral_call("get_weather", R"({"city":"Paris"})"), true);
    expect(g, tok, "mistral, required: two calls back to back", required, thought + paris + tokyo, true);
    expect(g, tok, "mistral, required: text only", required, thought + "Hello!", false);
    expect(g, tok, "mistral, required: an enum value", required,
           thought + mistral_call("get_weather", R"({"city": "Oslo", "unit": "celsius"})"), true);
    expect(g, tok, "mistral, required: a value outside the enum", required,
           thought + mistral_call("get_weather", R"({"city": "Oslo", "unit": "kelvin"})"), false);
    expect(g, tok, "mistral, required: an unknown tool", required,
           thought + mistral_call("get_stock", R"({"sym": "X"})"), false);
    expect(g, tok, "mistral, required: a required parameter missing", required,
           thought + mistral_call("get_weather", "{}"), false);
    expect(g, tok, "mistral, required: no [ARGS]", required,
           thought + "[TOOL_CALLS]get_weather" + R"({"city": "Paris"})", false);
    expect(g, tok, "mistral, required: arguments not JSON", required,
           thought + mistral_call("get_weather", "{city: Paris}"), false);
    expect(g, tok, "mistral, required: a <think> block, not its marks", required, "<think>\nok\n</think>\n\n" + paris,
           false);

    std::string forced = reply_grammar(kMistralSyntax, kTools, rules(Rules::kForced, "get_time"), false);
    expect(g, tok, "mistral, forced: the named tool", forced, thought + tokyo, true);
    expect(g, tok, "mistral, forced: another tool", forced, thought + paris, false);
    expect(g, tok, "mistral, forced: text first", forced, thought + "Sure. " + tokyo, false);

    std::string single = reply_grammar(kMistralSyntax, kTools, rules(Rules::kRequired, "", false), false);
    expect(g, tok, "mistral, one call: one", single, thought + paris, true);
    expect(g, tok, "mistral, one call: two", single, thought + paris + tokyo, false);

    std::string auto_tag = reply_grammar(kMistralSyntax, kTools, rules(Rules::kAuto), false);
    expect(g, tok, "mistral, auto: text", auto_tag, thought + "Hello!", true);
    expect(g, tok, "mistral, auto: text, then a call", auto_tag, thought + "Checking." + paris, true);
    expect(g, tok, "mistral, auto: a second thought", auto_tag, thought + "[THINK]again[/THINK]Hi", false);
    expect(g, tok, "mistral, auto: a call's mark with no call", auto_tag, thought + "[TOOL_CALLS]Hi", false);

    Rules off = rules(Rules::kRequired);
    off.thinking = false;
    std::string no_think = reply_grammar(kMistralSyntax, kTools, off, false);
    expect(g, tok, "mistral, thinking off: a call alone", no_think, paris, true);
    expect(g, tok, "mistral, thinking off: a thought, then a call", no_think, thought + paris, false);

    std::string person = reply_grammar(kMistralSyntax, {}, json, false);
    expect(g, tok, "mistral, json: a thought, then the answer", person, thought + answer, true);
    expect(g, tok, "mistral, json: the answer alone", person, answer, true);
    expect(g, tok, "mistral, json: text", person, thought + "Ada, 36", false);

    // A JSON answer with tools (tool_choice auto, parallel calls): the answer, or calls alone and back to back, as
    // the template writes them.
    std::string both = reply_grammar(kMistralSyntax, kTools, json, false);
    expect(g, tok, "mistral, json+tools: a JSON answer", both, thought + answer, true);
    expect(g, tok, "mistral, json+tools: two calls back to back", both, thought + paris + tokyo, true);
    expect(g, tok, "mistral, json+tools: a newline between calls", both, thought + paris + "\n" + tokyo, false);
    expect(g, tok, "mistral, json+tools: free text", both, thought + "hello", false);

    // The marks as control tokens (the Tekken fixture): each taken as its token where the grammar writes it and
    // nowhere else, its text spelled in ordinary tokens never; a call with no end mark compiles with them too.
    ModelFile tfile;
    Tokenizer ttok;
    if (!tfile.open(argv[2], &err) || !ttok.load(tfile, &err)) {
      std::fprintf(stderr, "%s: %s\n", argv[2], err.c_str());
      return 1;
    }
    std::vector<int32_t> markers;
    for (const std::string& mark : mistral_reply_tokens()) {
      const int32_t id = ttok.added_id(mark);
      if (!ttok.special(id)) {
        ++failures;
        std::printf("FAIL %s is no control token of %s\n", mark.c_str(), argv[2]);
      }
      markers.push_back(id);
    }
    Grammar tg;
    tg.init(ttok, ttok.n_tokens() + 64, tfile.eos_ids(), markers);
    const std::vector<TextSpan> no_spans;  // where special tokens are read: nowhere, every mark spelled out
    auto expect_marks = [&](const char* what, const std::string& tag, const std::string& reply, bool want) {
      expect(tg, what, tag, ttok.encode(reply), reply, want);
      if (want)
        expect(tg, (std::string(what) + ", its marks spelled out").c_str(), tag, ttok.encode(reply, &no_spans),
               reply, false);
    };
    expect_marks("mistral tokens, required: a thought, then two calls", required, thought + paris + tokyo, true);
    expect_marks("mistral tokens, required: a call alone", required, paris, true);
    expect_marks("mistral tokens, required: text only", required, thought + "Hello!", false);
    expect_marks("mistral tokens, one call: one", single, thought + paris, true);
    expect_marks("mistral tokens, one call: two", single, thought + paris + tokyo, false);
    expect_marks("mistral tokens, auto: text, then a call", auto_tag, thought + "Checking." + paris, true);
    expect_marks("mistral tokens, auto: a call's mark with no call", auto_tag, thought + "[TOOL_CALLS]Hi", false);
    expect_marks("mistral tokens, json+tools: two calls back to back", both, thought + paris + tokyo, true);
    expect_marks("mistral tokens, json+tools: a JSON answer", both, thought + answer, true);
  }

  // Tool arguments in arbitrary property order (any_order: true) across XML (qwen_xml), JSON (hermes), Gemma 4
  // (gemma), and Inkling-2 (inkling2): top-level reversed optional/required fields, nested objects, arrays of objects,
  // zero-parameter tools, strict: false, and full constraint enforcement (enum, type, unknown keys, required count).
  {
    const std::vector<ojson> rich_tools = {
        kTools[0],
        ojson::parse(R"({
          "type": "function",
          "function": {
            "name": "update_card",
            "parameters": {
              "type": "object",
              "properties": {
                "contentType": {"type": "string", "enum": ["text", "html"]},
                "content": {"type": "string"},
                "textColor": {"type": "string"},
                "backgroundColor": {"type": "string"},
                "count": {"type": "integer"},
                "color": {
                  "type": "object",
                  "properties": {
                    "textColor": {"type": "string"},
                    "backgroundColor": {"type": "string"}
                  },
                  "additionalProperties": false
                },
                "body": {
                  "type": "object",
                  "properties": {
                    "contentType": {"type": "string", "enum": ["text", "html"]},
                    "content": {"type": "string"}
                  },
                  "required": ["content"],
                  "additionalProperties": false
                },
                "members": {
                  "type": "array",
                  "items": {
                    "type": "object",
                    "properties": {
                      "roles": {"type": "array", "items": {"type": "string"}},
                      "displayName": {"type": "string"}
                    },
                    "required": ["displayName"],
                    "additionalProperties": false
                  }
                }
              },
              "required": ["content"],
              "additionalProperties": false
            }
          }
        })"),
        ojson::parse(R"({
          "type": "function",
          "function": {
            "name": "ping",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": false}
          }
        })"),
        ojson::parse(R"({
          "type": "function",
          "function": {
            "name": "freeform",
            "strict": false,
            "parameters": {
              "type": "object",
              "properties": {"a": {"type": "integer"}},
              "required": ["a"],
              "additionalProperties": false
            }
          }
        })")};

    // 1. XML (qwen_xml): auto, required, forced.
    for (const auto choice : {Rules::kAuto, Rules::kRequired, Rules::kForced}) {
      const std::string tag =
          reply_grammar(kXml, rich_tools, rules(choice, choice == Rules::kForced ? "get_weather" : ""), true);
      expect(g, tok, "xml any_order: optional unit before required city", tag,
             think + xml_call("get_weather", {{"unit", "celsius"}, {"city", "Oslo"}}), true);
      expect(g, tok, "xml any_order: reversed order still rejects bad enum", tag,
             think + xml_call("get_weather", {{"unit", "kelvin"}, {"city", "Oslo"}}), false);
    }
    const std::string xml_req = reply_grammar(kXml, rich_tools, rules(Rules::kRequired), true);
    expect(g, tok, "xml any_order: later field before earlier optional fields", xml_req,
           think + xml_call("update_card", {{"content", "Hello"},
                                            {"contentType", "html"},
                                            {"backgroundColor", "#000"},
                                            {"textColor", "#fff"}}),
           true);
    expect(g, tok, "xml any_order: nested object and array-of-objects reversed", xml_req,
           think + xml_call("update_card", {{"members", R"([{"displayName": "Ada", "roles": ["owner"]}])"},
                                            {"body", R"({"content": "hi", "contentType": "html"})"},
                                            {"color", R"({"backgroundColor": "#111", "textColor": "#eee"})"},
                                            {"count", "3"},
                                            {"content", "Main"}}),
           true);
    expect(g, tok, "xml any_order: nested bad enum rejected", xml_req,
           think + xml_call("update_card", {{"body", R"({"content": "hi", "contentType": "markdown"})"},
                                            {"content", "Main"}}),
           false);
    expect(g, tok, "xml any_order: wrong type rejected", xml_req,
           think + xml_call("update_card", {{"count", "five"}, {"content", "Main"}}), false);
    expect(g, tok, "xml any_order: unknown top-level parameter rejected", xml_req,
           think + xml_call("update_card", {{"bogus", "x"}, {"content", "Main"}}), false);
    expect(g, tok, "xml any_order: unknown nested property rejected", xml_req,
           think + xml_call("update_card", {{"color", R"({"borderColor": "#f00"})"}, {"content", "Main"}}), false);
    expect(g, tok, "xml any_order: unknown array item property rejected", xml_req,
           think + xml_call("update_card", {{"members", R"([{"displayName": "Ada", "extra": 1}])"},
                                            {"content", "Main"}}),
           false);
    expect(g, tok, "xml any_order: empty args when required>=1 rejected", xml_req,
           think + xml_call("update_card", {}), false);
    expect(g, tok, "xml any_order: empty nested object when required>=1 rejected", xml_req,
           think + xml_call("update_card", {{"body", "{}"}, {"content", "Main"}}), false);
    expect(g, tok, "xml any_order: empty array item object when required>=1 rejected", xml_req,
           think + xml_call("update_card", {{"members", "[{}]"}, {"content", "Main"}}), false);
    expect(g, tok, "xml any_order: zero-param ping accepted", xml_req, think + xml_call("ping", {}), true);
    expect(g, tok, "xml any_order: zero-param ping rejects extra parameter", xml_req,
           think + xml_call("ping", {{"x", "1"}}), false);
    expect(g, tok, "xml any_order: strict:false accepts free parameters", xml_req,
           think + xml_call("freeform", {{"z", "any"}, {"a", "not_int"}}), true);
    expect(g, tok, "xml any_order: strict:false accepts empty parameters", xml_req,
           think + xml_call("freeform", {}), true);

    // 2. JSON (hermes): auto, required, forced.
    for (const auto choice : {Rules::kAuto, Rules::kRequired, Rules::kForced}) {
      const std::string tag =
          reply_grammar(kJson, rich_tools, rules(choice, choice == Rules::kForced ? "get_weather" : ""), true);
      expect(g, tok, "hermes any_order: optional unit before required city", tag,
             think + json_call("get_weather", R"({"unit": "fahrenheit", "city": "Oslo"})"), true);
      expect(g, tok, "hermes any_order: reversed order still rejects bad enum", tag,
             think + json_call("get_weather", R"({"unit": "kelvin", "city": "Oslo"})"), false);
    }
    const std::string hermes_req = reply_grammar(kJson, rich_tools, rules(Rules::kRequired), true);
    expect(g, tok, "hermes any_order: later field before earlier optional fields", hermes_req,
           think + json_call("update_card",
                             R"({"content": "Hello", "contentType": "text", "backgroundColor": "#000", "textColor": "#fff"})"),
           true);
    expect(g, tok, "hermes any_order: nested object and array-of-objects reversed", hermes_req,
           think + json_call("update_card",
                             R"({"members": [{"displayName": "Ada", "roles": ["owner"]}], "body": {"content": "hi", "contentType": "html"}, "color": {"backgroundColor": "#111", "textColor": "#eee"}, "count": 3, "content": "Main"})"),
           true);
    expect(g, tok, "hermes any_order: top-level bad enum rejected", hermes_req,
           think + json_call("update_card", R"({"content": "hi", "contentType": "markdown"})"), false);
    expect(g, tok, "hermes any_order: nested bad enum rejected", hermes_req,
           think + json_call("update_card", R"({"body": {"content": "hi", "contentType": "markdown"}, "content": "Main"})"),
           false);
    expect(g, tok, "hermes any_order: wrong type rejected", hermes_req,
           think + json_call("update_card", R"({"count": "five", "content": "Main"})"), false);
    expect(g, tok, "hermes any_order: unknown top-level property rejected", hermes_req,
           think + json_call("update_card", R"({"bogus": "x", "content": "Main"})"), false);
    expect(g, tok, "hermes any_order: unknown nested property rejected", hermes_req,
           think + json_call("update_card", R"({"color": {"borderColor": "#f00"}, "content": "Main"})"), false);
    expect(g, tok, "hermes any_order: unknown array item property rejected", hermes_req,
           think + json_call("update_card", R"({"members": [{"displayName": "Ada", "extra": 1}], "content": "Main"})"),
           false);
    expect(g, tok, "hermes any_order: empty args when required>=1 rejected", hermes_req,
           think + json_call("update_card", "{}"), false);
    expect(g, tok, "hermes any_order: empty nested object when required>=1 rejected", hermes_req,
           think + json_call("update_card", R"({"body": {}, "content": "Main"})"), false);
    expect(g, tok, "hermes any_order: zero-param ping accepted", hermes_req, think + json_call("ping", "{}"), true);
    expect(g, tok, "hermes any_order: zero-param ping rejects extra property", hermes_req,
           think + json_call("ping", R"({"x": 1})"), false);
    expect(g, tok, "hermes any_order: strict:false accepts free object", hermes_req,
           think + json_call("freeform", R"({"z": "any", "a": "not_int"})"), true);
    expect(g, tok, "hermes any_order: strict:false accepts empty object", hermes_req,
           think + json_call("freeform", "{}"), true);

    // 3. Gemma 4 (gemma): auto, required, forced.
    const std::string gthought = "<|channel>thought\nok<channel|>";
    for (const auto choice : {Rules::kAuto, Rules::kRequired, Rules::kForced}) {
      const std::string tag =
          reply_grammar(kGemma4Syntax, rich_tools, rules(choice, choice == Rules::kForced ? "get_weather" : ""), false);
      expect(g, tok, "gemma any_order: optional unit before required city", tag,
             gthought + gemma_call("get_weather", "{unit:<|\"|>celsius<|\"|>,city:<|\"|>Oslo<|\"|>}"), true);
      expect(g, tok, "gemma any_order: reversed order still rejects bad enum", tag,
             gthought + gemma_call("get_weather", "{unit:<|\"|>kelvin<|\"|>,city:<|\"|>Oslo<|\"|>}"), false);
    }
    const std::string gemma_req = reply_grammar(kGemma4Syntax, rich_tools, rules(Rules::kRequired), false);
    expect(g, tok, "gemma any_order: later field before earlier optional fields", gemma_req,
           gthought + gemma_call("update_card",
                                 "{content:<|\"|>Hello<|\"|>,contentType:<|\"|>text<|\"|>,"
                                 "backgroundColor:<|\"|>#000<|\"|>,textColor:<|\"|>#fff<|\"|>}"),
           true);
    expect(g, tok, "gemma any_order: nested object and array-of-objects reversed", gemma_req,
           gthought + gemma_call("update_card",
                                 "{members:[{displayName:<|\"|>Ada<|\"|>,roles:[<|\"|>owner<|\"|>]}],"
                                 "body:{content:<|\"|>hi<|\"|>,contentType:<|\"|>html<|\"|>},"
                                 "color:{backgroundColor:<|\"|>#111<|\"|>,textColor:<|\"|>#eee<|\"|>},"
                                 "count:3,content:<|\"|>Main<|\"|>}"),
           true);
    expect(g, tok, "gemma any_order: nested bad enum rejected", gemma_req,
           gthought + gemma_call("update_card",
                                 "{body:{content:<|\"|>hi<|\"|>,contentType:<|\"|>markdown<|\"|>},"
                                 "content:<|\"|>Main<|\"|>}"),
           false);
    expect(g, tok, "gemma any_order: wrong type rejected", gemma_req,
           gthought + gemma_call("update_card", "{count:<|\"|>five<|\"|>,content:<|\"|>Main<|\"|>}"), false);
    expect(g, tok, "gemma any_order: unknown top-level property rejected", gemma_req,
           gthought + gemma_call("update_card", "{bogus:<|\"|>x<|\"|>,content:<|\"|>Main<|\"|>}"), false);
    expect(g, tok, "gemma any_order: unknown nested property rejected", gemma_req,
           gthought + gemma_call("update_card", "{color:{borderColor:<|\"|>#f00<|\"|>},content:<|\"|>Main<|\"|>}"),
           false);
    expect(g, tok, "gemma any_order: empty args when required>=1 rejected", gemma_req,
           gthought + gemma_call("update_card", "{}"), false);
    expect(g, tok, "gemma any_order: zero-param ping accepted", gemma_req, gthought + gemma_call("ping", "{}"), true);
    expect(g, tok, "gemma any_order: zero-param ping rejects extra property", gemma_req,
           gthought + gemma_call("ping", "{x:1}"), false);
    expect(g, tok, "gemma any_order: strict:false accepts free object", gemma_req,
           gthought + gemma_call("freeform", "{z:<|\"|>any<|\"|>,a:<|\"|>not_int<|\"|>}"), true);

    // 4. Inkling-2 (inkling2_reply_grammar): reversed top-level, nested, and constraints.
    const std::string ink_think = "<|message_model|><|content_thinking|>ok<|end_message|>";
    for (const auto choice : {Rules::kAuto, Rules::kRequired, Rules::kForced}) {
      const std::string tag =
          inkling2_reply_grammar(rich_tools, rules(choice, choice == Rules::kForced ? "get_weather" : ""));
      expect(g, tok, "inkling2 any_order: optional unit before required city", tag,
             ink_think + inkling2_call("get_weather", R"({"unit":"celsius","city":"Oslo"})"), true);
      expect(g, tok, "inkling2 any_order: reversed order still rejects bad enum", tag,
             ink_think + inkling2_call("get_weather", R"({"unit":"kelvin","city":"Oslo"})"), false);
    }
    const std::string ink_req = inkling2_reply_grammar(rich_tools, rules(Rules::kRequired));
    expect(g, tok, "inkling2 any_order: nested object and array-of-objects reversed", ink_req,
           ink_think + inkling2_call(
                           "update_card",
                           R"({"members":[{"displayName":"Ada","roles":["owner"]}],"body":{"content":"hi","contentType":"html"},"color":{"backgroundColor":"#111","textColor":"#eee"},"backgroundColor":"#000","textColor":"#fff","count":3,"content":"Main","contentType":"text"})"),
           true);
    expect(g, tok, "inkling2 any_order: wrong type rejected", ink_req,
           ink_think + inkling2_call("update_card", R"({"count":"five","content":"Main"})"), false);
    expect(g, tok, "inkling2 any_order: unknown property rejected", ink_req,
           ink_think + inkling2_call("update_card", R"({"bogus":"x","content":"Main"})"), false);
    expect(g, tok, "inkling2 any_order: empty args when required>=1 rejected", ink_req,
           ink_think + inkling2_call("update_card", "{}"), false);
    expect(g, tok, "inkling2 any_order: zero-param ping accepted", ink_req, ink_think + inkling2_call("ping", "{}"),
           true);
    expect(g, tok, "inkling2 any_order: strict:false accepts free object", ink_req,
           ink_think + inkling2_call("freeform", R"({"z":"any","a":"not_int"})"), true);
  }

  // Required-key enforcement under any_order: true and qwen_xml closing-tag exclusions (</function>, </tool_call>).
  {
    const std::vector<ojson> req_tools = {
        ojson::parse(R"({
          "type": "function",
          "function": {
            "name": "update_files",
            "parameters": {
              "type": "object",
              "properties": {
                "fileId": {"type": "string"},
                "name": {"type": "string"},
                "description": {"type": "string"}
              },
              "required": ["fileId"],
              "additionalProperties": {"type": "string"}
            }
          }
        })"),
        ojson::parse(R"({
          "type": "function",
          "function": {
            "name": "update_revisions",
            "parameters": {
              "type": "object",
              "properties": {
                "fileId": {"type": "string"},
                "revisionId": {"type": "string"},
                "published": {"type": "boolean"}
              },
              "required": ["fileId", "revisionId"],
              "additionalProperties": false
            }
          }
        })"),
        ojson::parse(R"({
          "type": "function",
          "function": {
            "name": "create_record",
            "parameters": {
              "type": "object",
              "properties": {
                "r0": {"type": "string"},
                "r1": {"type": "string"},
                "r2": {"type": "string"},
                "r3": {"type": "string"},
                "r4": {"type": "string"},
                "r5": {"type": "string"},
                "r6": {"type": "string"},
                "opt": {"type": "string"}
              },
              "required": ["r0", "r1", "r2", "r3", "r4", "r5", "r6"],
              "additionalProperties": false
            }
          }
        })")};

    const std::string xml_req = reply_grammar(kXml, req_tools, rules(Rules::kRequired), true);
    // update_files (R = 1 with optional + additionalProperties) in qwen_xml.
    expect(g, tok, "qwen_xml update_files: empty call rejected", xml_req, think + xml_call("update_files", {}), false);
    expect(g, tok, "qwen_xml update_files: optional-only rejected", xml_req,
           think + xml_call("update_files", {{"name", "doc.txt"}}), false);
    expect(g, tok, "qwen_xml update_files: additional-only rejected", xml_req,
           think + xml_call("update_files", {{"extra", "val"}}), false);
    expect(g, tok, "qwen_xml update_files: required alone accepted", xml_req,
           think + xml_call("update_files", {{"fileId", "f1"}}), true);
    expect(g, tok, "qwen_xml update_files: required in any order with optional and additional", xml_req,
           think + xml_call("update_files",
                            {{"name", "doc.txt"}, {"extra", "val"}, {"fileId", "f1"}, {"description", "notes"}}),
           true);

    // qwen_xml closing-tag exclusions prevent unclosed string parameters from escaping the call.
    expect(g, tok, "qwen_xml excludes: escaped phantom call rejected", xml_req,
           think +
               "<tool_call>\n<function=update_files>\n<parameter=fileId>\nfoo</function>\n</tool_call>\n"
               "<tool_call>\n<function=update_files>\n</function>\n</tool_call>",
           false);
    expect(g, tok, "qwen_xml excludes: standalone </function> in string param rejected", xml_req,
           think + xml_call("update_files", {{"fileId", "foo</function>bar"}}), false);
    expect(g, tok, "qwen_xml excludes: standalone </tool_call> in string param rejected", xml_req,
           think + xml_call("update_files", {{"fileId", "foo</tool_call>bar"}}), false);
    expect(g, tok, "qwen_xml excludes: benign XML/HTML tag in string param accepted", xml_req,
           think + xml_call("update_files", {{"fileId", "<div>hello</div>"}}), true);

    // update_revisions (R = 2, optional "published") across qwen_xml, json (hermes), gemma, and inkling2.
    expect(g, tok, "qwen_xml update_revisions: missing revisionId rejected", xml_req,
           think + xml_call("update_revisions", {{"fileId", "1"}}), false);
    expect(g, tok, "qwen_xml update_revisions: duplicate fileId rejected", xml_req,
           think + xml_call("update_revisions", {{"fileId", "1"}, {"fileId", "2"}}), false);
    expect(g, tok, "qwen_xml update_revisions: forward order accepted", xml_req,
           think + xml_call("update_revisions", {{"fileId", "1"}, {"revisionId", "2"}}), true);
    expect(g, tok, "qwen_xml update_revisions: reversed order with optional interleaved accepted", xml_req,
           think + xml_call("update_revisions", {{"published", "true"}, {"revisionId", "2"}, {"fileId", "1"}}), true);

    const std::string hermes_req = reply_grammar(kJson, req_tools, rules(Rules::kRequired), true);
    expect(g, tok, "hermes update_revisions: missing revisionId rejected", hermes_req,
           think + json_call("update_revisions", R"({"fileId": "1"})"), false);
    expect(g, tok, "hermes update_revisions: duplicate fileId rejected", hermes_req,
           think + json_call("update_revisions", R"({"fileId": "1", "fileId": "2"})"), false);
    expect(g, tok, "hermes update_revisions: forward order accepted", hermes_req,
           think + json_call("update_revisions", R"({"fileId": "1", "revisionId": "2"})"), true);
    expect(g, tok, "hermes update_revisions: reversed order with optional interleaved accepted", hermes_req,
           think + json_call("update_revisions", R"({"revisionId": "2", "published": true, "fileId": "1"})"), true);

    const std::string gthought = "<|channel>thought\nok<channel|>";
    const std::string gemma_req = reply_grammar(kGemma4Syntax, req_tools, rules(Rules::kRequired), false);
    expect(g, tok, "gemma update_revisions: missing revisionId rejected", gemma_req,
           gthought + gemma_call("update_revisions", "{fileId:<|\"|>1<|\"|>}"), false);
    expect(g, tok, "gemma update_revisions: duplicate fileId rejected", gemma_req,
           gthought + gemma_call("update_revisions", "{fileId:<|\"|>1<|\"|>,fileId:<|\"|>2<|\"|>}"), false);
    expect(g, tok, "gemma update_revisions: forward order accepted", gemma_req,
           gthought + gemma_call("update_revisions", "{fileId:<|\"|>1<|\"|>,revisionId:<|\"|>2<|\"|>}"), true);
    expect(g, tok, "gemma update_revisions: reversed order with optional interleaved accepted", gemma_req,
           gthought +
               gemma_call("update_revisions", "{revisionId:<|\"|>2<|\"|>,published:true,fileId:<|\"|>1<|\"|>}"),
           true);

    const std::string ink_think = "<|message_model|><|content_thinking|>ok<|end_message|>";
    const std::string ink_req = inkling2_reply_grammar(req_tools, rules(Rules::kRequired));
    expect(g, tok, "inkling2 update_revisions: missing revisionId rejected", ink_req,
           ink_think + inkling2_call("update_revisions", R"({"fileId":"1"})"), false);
    expect(g, tok, "inkling2 update_revisions: duplicate fileId rejected", ink_req,
           ink_think + inkling2_call("update_revisions", R"({"fileId":"1","fileId":"2"})"), false);
    expect(g, tok, "inkling2 update_revisions: forward order accepted", ink_req,
           ink_think + inkling2_call("update_revisions", R"({"fileId":"1","revisionId":"2"})"), true);
    expect(g, tok, "inkling2 update_revisions: reversed order with optional interleaved accepted", ink_req,
           ink_think + inkling2_call("update_revisions", R"({"revisionId":"2","published":true,"fileId":"1"})"), true);

    // R = 7 fallback in qwen_xml and json: rejects 7 optional-only properties, accepts required keys in any order.
    expect(g, tok, "qwen_xml R=7: 7 optional-only rejected", xml_req,
           think + xml_call("create_record",
                            {{"opt", "0"}, {"opt", "1"}, {"opt", "2"}, {"opt", "3"},
                             {"opt", "4"}, {"opt", "5"}, {"opt", "6"}}),
           false);
    expect(g, tok, "qwen_xml R=7: required keys in reversed order accepted", xml_req,
           think + xml_call("create_record",
                            {{"r6", "6"}, {"r5", "5"}, {"r4", "4"}, {"r3", "3"},
                             {"r2", "2"}, {"r1", "1"}, {"r0", "0"}}),
           true);
    expect(g, tok, "hermes R=7: 7 optional-only rejected", hermes_req,
           think + json_call("create_record",
                             R"({"opt":"0","opt":"1","opt":"2","opt":"3","opt":"4","opt":"5","opt":"6"})"),
           false);
    expect(g, tok, "hermes R=7: required keys in reversed order accepted", hermes_req,
           think + json_call("create_record",
                             R"({"r6":"6","r5":"5","r4":"4","r3":"3","r2":"2","r1":"1","r0":"0"})"),
           true);
  }

  // Nothing to hold the reply to.
  if (!reply_grammar(kXml, {}, rules(Rules::kAuto), true).empty() ||
      !reply_grammar(kXml, kTools, rules(Rules::kNone), true).empty()) {
    ++failures;
    std::printf("FAIL a reply with no tools (or tool_choice none) and no JSON answer gets a grammar\n");
  }

  std::printf("%s: %d replies as expected, %d failures\n", failures ? "FAIL" : "ok", passed, failures);
  return failures ? 1 : 0;
}
