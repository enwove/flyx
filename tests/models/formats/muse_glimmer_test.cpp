// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Reading Muse Glimmer's replies back (models/formats/muse_glimmer.h): a message to self as thinking, to commentary or
// user as text, one to a tool as its call (the atem block, its values typed by the tool's schema, a string's
// whitespace kept, the template's escapes in names undone), parallel calls a message each, the same whether the
// reply arrives at once or byte by byte; a call when the request offers no tools, or a body that is no atem block, as
// text; a reply that is no Muse at all as text; a message whose end the reply left out ended by the next <|start|>;
// a reply after a generation prompt that leaves a message to self open, from inside it; the reply a thinking budget
// closes (its markers), the model's own next message after it; the template recognised by its control tokens.
#include <string>
#include <vector>

#include "models/formats/calls.h"
#include "models/formats/muse_glimmer.h"
#include "tests/common/check.h"
#include "tests/models/formats/replies.h"

using namespace flyx;
using namespace flyx::models::formats;
using interfaces::ojson;
using test::same_at_every_step;

namespace {

const std::vector<ojson> kTools = {
    ojson::parse(R"({"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
      "properties": {"location": {"type": "string"}, "days": {"type": "integer"},
                     "units": {"type": "object"}}}}})"),
    ojson::parse(R"({"type": "function", "function": {"name": "write_file", "parameters": {"type": "object",
      "properties": {"path": {"type": "string"}, "text": {"type": "string"}}}}})")};

// The parser for a reply to a request with these tools (in_reasoning: from inside a message to self the generation
// prompt left open).
test::MakeParser muse(const std::vector<ojson>* tools = &kTools, bool in_reasoning = false) {
  return [tools, in_reasoning] { return make_muse_glimmer_parser(in_reasoning, tools); };
}

interfaces::ToolCall call(const std::string& name, const char* arguments) {
  interfaces::ToolCall c;
  c.name = name;
  c.arguments = ojson::parse(arguments);
  return c;
}

// The atem block the template writes for one call (render_atem), around these parameters.
std::string atem(const std::string& name, const std::string& params) {
  return "<atem:function_calls>\n<atem:invoke name=\"" + name + "\">\n" + params +
         "</atem:invoke>\n</atem:function_calls>";
}

void calls_read() {
  // The generation prompt ends "<|start|>assistant": the reply writes the rest of its first header.
  same_at_every_step("self then a call, its values typed by the schema",
                     " to=self<|message|>Need the weather.<|eom|><|start|>assistant to=get_weather<|message|>" +
                         atem("get_weather",
                              "<atem:parameter name=\"location\">Tokyo</atem:parameter>\n"
                              "<atem:parameter name=\"days\">3</atem:parameter>\n"
                              "<atem:parameter name=\"units\">{\"temp\": \"C\"}</atem:parameter>\n") +
                         "<|eot|>",
                     {"Need the weather.", "", {call("get_weather", R"({"location": "Tokyo", "days": 3,
                                                                         "units": {"temp": "C"}})")}},
                     muse());
  same_at_every_step("a string keeps its whitespace and quotes, a number-like string stays a string",
                     " to=write_file<|message|>" +
                         atem("write_file",
                              "<atem:parameter name=\"path\">007</atem:parameter>\n"
                              "<atem:parameter name=\"text\">two\n\"lines\" \n</atem:parameter>\n") +
                         "<|eot|>",
                     {"", "", {call("write_file", R"({"path": "007", "text": "two\n\"lines\" \n"})")}}, muse());
  same_at_every_step("commentary, then parallel calls a message each",
                     " to=commentary<|message|>Checking both.<|eom|><|start|>assistant to=get_weather<|message|>" +
                         atem("get_weather", "<atem:parameter name=\"location\">Paris</atem:parameter>\n") +
                         "<|eom|><|start|>assistant to=get_weather<|message|>" +
                         atem("get_weather", "<atem:parameter name=\"location\">Rome</atem:parameter>\n") + "<|eot|>",
                     {"", "Checking both.",
                      {call("get_weather", R"({"location": "Paris"})"), call("get_weather", R"({"location": "Rome"})")}},
                     muse());
  same_at_every_step("a name with the template's escapes",
                     " to=a&b<|message|>" + atem("a&amp;b", "<atem:parameter name=\"x&lt;y\">1</atem:parameter>\n") +
                         "<|eot|>",
                     {"", "", {call("a&b", R"({"x<y": "1"})")}}, muse());
  same_at_every_step("a call without tools given: its body as text",
                     " to=get_weather<|message|>" + atem("get_weather", "") + "<|eot|>",
                     {"", atem("get_weather", ""), {}}, muse(nullptr));
  same_at_every_step("a message to a tool that is no atem block: as text", " to=get_weather<|message|>{\"a\": 1}<|eot|>",
                     {"", "{\"a\": 1}", {}}, muse());
  same_at_every_step("a call cut short: what was read of it", " to=get_weather<|message|>" +
                         std::string("<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                                     "<atem:parameter name=\"location\">Ber"),
                     {"", "", {call("get_weather", R"({"location": "Ber"})")}}, muse());
}

void messages_read() {
  same_at_every_step("self then user", " to=self<|message|>The user greets.<|eom|><|start|>assistant to=user"
                                       "<|message|>Hello! <b>Hi</b><|eot|>",
                     {"The user greets.", "Hello! <b>Hi</b>", {}}, muse());
  same_at_every_step("commentary then user, joined as the reply's text",
                     " to=commentary<|message|>Looking. <|eom|><|start|>assistant to=user<|message|>Done.",
                     {"", "Looking. Done.", {}}, muse());
  same_at_every_step("a message whose end the reply left out, ended by the next <|start|>",
                     " to=self<|message|>Think<|start|>assistant to=user<|message|>Say", {"Think", "Say", {}}, muse());
  same_at_every_step("a reply cut short inside the next message's header: the header left out",
                     " to=user<|message|>Answer.<|eom|><|start|>assistant to=us", {"", "Answer.", {}}, muse());
  same_at_every_step("text that is no Muse reply", "just words <|eot|>", {"", "just words ", {}}, muse());
  same_at_every_step("a header with no recipient: its body as text", "<|message|>Plain.<|eot|>", {"", "Plain.", {}},
                     muse());
}

void reasoning_open() {
  const std::string open_self = "<|start|>assistant to=self<|message|>";
  check(muse_glimmer_opens_reasoning(open_self) && !muse_glimmer_opens_reasoning("<|start|>assistant") &&
            !muse_glimmer_opens_reasoning("<|start|>assistant to=user<|message|>") &&
            !muse_glimmer_opens_reasoning(open_self + "Done.<|eom|><|start|>assistant"),
        "a generation prompt opens reasoning where it ends inside a message to self (the model's own ends at "
        "<|start|>assistant)");
  same_at_every_step("from inside a message to self the prompt opened",
                     "Weigh it.<|eom|><|start|>assistant to=user<|message|>Yes.<|eot|>", {"Weigh it.", "Yes.", {}},
                     muse(&kTools, true));
  same_at_every_step("from inside a message to self, cut short", "Still weig", {"Still weig", "", {}},
                     muse(&kTools, true));

  // The reply a thinking budget closes: its thinking up to the close, then the model's own next message.
  std::string open, close;
  muse_glimmer_thinking_markers(&open, &close);
  check(open == open_self && close == "<|eom|>",
        "thinking markers: a message to self's header from its <|start|>assistant, and its <|eom|>");
  const std::string role = "<|start|>assistant";  // the generation prompt: the header's start
  same_at_every_step("a reply whose thinking a budget closed, then the model's call",
                     open.substr(role.size()) + "The user asks wh" + close + "<|start|>assistant to=get_weather" +
                         "<|message|>" + atem("get_weather", "<atem:parameter name=\"location\">Oslo</atem:parameter>\n") +
                         "<|eot|>",
                     {"The user asks wh", "", {call("get_weather", R"({"location": "Oslo"})")}}, muse());
  const std::vector<std::string> tokens = muse_glimmer_reply_tokens();
  check(tokens == std::vector<std::string>{"<|start|>", "<|message|>", "<|eom|>"},
        "reply tokens: <|start|>, <|message|> and <|eom|> (<|eot|> is the file's stop token)");
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  calls_read();
  messages_read();
  reasoning_open();
  check(is_muse_glimmer_template("{{- '<|start|>assistant to=' + r + '<|message|>' + c + '<|eom|>' -}}<|eot|>"
                                 "<atem:function_calls>"),
        "a template with Muse Glimmer's control tokens and atem calls is Muse Glimmer's");
  check(!is_muse_glimmer_template("{{- '<|start|>' + role + '<|channel|>final<|message|>' + content + '<|end|>' }}"),
        "harmony is not Muse Glimmer");
  return flyx::test::finish("muse_glimmer_format_test");
}
