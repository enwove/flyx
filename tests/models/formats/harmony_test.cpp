// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Reading gpt-oss's harmony replies back (models/formats/harmony.h): the analysis channel as thinking, final and
// commentary as text, a message to functions.NAME as that tool's call, the same whether the reply arrives at once
// or byte by byte; a reply that is no harmony at all as text; a reply after a generation prompt that leaves an
// analysis message open, from inside it; the reply a thinking budget closes (its markers), the model's tool call after
// it read with its recipient after the channel or in the role, or its final channel; what a spent budget refuses, by
// the parser's own reading: a header may end where the parser reads it as final's or as a call (with or without a
// content type), not where it reads text of another channel or no channel; its channel word only a beginning of final
// (or with tools of commentary), commentary's recipient only functions.'s beginning; no end of the reply before the
// reply's first message; what it keeps bounded and read as the whole text; every header it lets the reply reach able
// to end, read as final's or a call where it ends; the template recognised by its control tokens.
#include <algorithm>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "models/formats/harmony.h"
#include "tests/common/check.h"

using namespace flyx;
using namespace flyx::models::formats;
using interfaces::ojson;
using interfaces::OutputEvent;

namespace {

const std::vector<ojson> kTools = {ojson::parse(R"({"type": "function", "function": {"name": "get_weather",
  "parameters": {"type": "object", "properties": {"location": {"type": "string"}}}}})")};

struct Reply {
  std::string reasoning, content;
  std::vector<interfaces::ToolCall> calls;
};

// The reply's events fed `step` bytes at a time, neighbouring deltas joined.
Reply read(const std::string& reply, size_t step, const std::vector<ojson>* tools = &kTools,
           bool in_reasoning = false) {
  auto p = make_harmony_parser(in_reasoning, tools);
  Reply r;
  auto take = [&](std::vector<OutputEvent> ev) {
    for (auto& e : ev) {
      if (e.kind == OutputEvent::kReasoning) r.reasoning += e.text;
      else if (e.kind == OutputEvent::kContent) r.content += e.text;
      else if (e.kind == OutputEvent::kToolCall) r.calls.push_back(e.call);
    }
  };
  for (size_t i = 0; i < reply.size(); i += step) take(p->feed(reply.substr(i, step)));
  take(p->finish());
  return r;
}

void same_at_every_step(const std::string& what, const std::string& reply, const Reply& want,
                        const std::vector<ojson>* tools = &kTools, bool in_reasoning = false) {
  for (size_t step : {reply.size(), size_t(7), size_t(1)}) {
    const Reply got = read(reply, step, tools, in_reasoning);
    bool calls = got.calls.size() == want.calls.size();
    for (size_t i = 0; calls && i < got.calls.size(); ++i)
      calls = got.calls[i].name == want.calls[i].name && got.calls[i].arguments == want.calls[i].arguments;
    check(got.reasoning == want.reasoning && got.content == want.content && calls,
          what + " (" + std::to_string(step) + " bytes at a time): thinking \"" + got.reasoning + "\", text \"" +
              got.content + "\", " + std::to_string(got.calls.size()) + " calls");
  }
}

// The channel of a header's text as harmony writes it: the word after its first <|channel|>, up to a space or a
// control token (the test's own reading).
std::string channel_of(const std::string& header) {
  const size_t at = header.find("<|channel|>");
  if (at == std::string::npos) return "";
  const size_t from = at + 11, to = header.find_first_of(" <", from);
  return header.substr(from, to == std::string::npos ? std::string::npos : to - from);
}

// Where a spent budget's verdicts after `after` are not each of `refused` refused and each of `allowed` not: those
// tokens, quoted ("" where none).
std::string wrong(const interfaces::SpentBudget& rule, const std::string& after,
                  const std::vector<std::string>& refused, const std::vector<std::string>& allowed) {
  std::string all;
  for (const auto& t : refused)
    if (!rule.refuses(after, t)) all += " \"" + t + "\" allowed;";
  for (const auto& t : allowed)
    if (rule.refuses(after, t)) all += " \"" + t + "\" refused;";
  return all;
}

// `after` as the rule keeps it, each of `tokens` followed in turn.
std::string followed(const interfaces::SpentBudget& rule, const std::vector<std::string>& tokens,
                     std::string after = "") {
  for (const auto& t : tokens) rule.follow(&after, t);
  return after;
}

// The budget spent: a header's channel word, as the parser reads it, only a beginning of final (or with tools of
// commentary) while it is typed, and ended only as all of one, in whatever tokens it comes: a word that is neither
// (gpt-oss's tokenizer has " final", " analysis", " commentary" and "Final" as tokens, the parser reading the channel
// as "" or "Final") refused where it would begin, a word past final (finally) where it would go past.
void spent_channel_words() {
  for (bool tools : {false, true}) {
    const interfaces::SpentBudget& rule = *harmony_spent_budget(tools);
    const std::string name = tools ? "tools offered" : "no tools";
    const std::string channel = "<|start|>assistant<|channel|>";
    std::vector<std::string> refused = {" final", " analysis", " commentary", "Final", "finally", "fx", "analysis",
                                        "a", " ", "<|message|>", "<", "<|constrain|>", "<|channel|>", "\n"};
    std::vector<std::string> allowed = {"f", "fin", "final"};
    for (const char* c : {"c", "comment", "commentary"}) (tools ? allowed : refused).push_back(c);
    const std::string at_channel = wrong(rule, channel, refused, allowed);
    check(at_channel.empty(), name + ", the budget spent: at a header's channel, a beginning of final" +
                                  (tools ? " or commentary" : "") + " the model's, any other word refused" +
                                  at_channel);
    const std::string past = wrong(rule, channel + "final", {"ly", "s", "\n", "."},
                                   {" json", "<|message|>", "<|constrain|>", " to", "<", " ", "<|end|>"});
    check(past.empty(), name + ": after final, a word going past it refused, what ends the word the model's" + past);
    const std::string begun =
        wrong(rule, channel + "fin", {" ", "<|message|>", "<", "<|constrain|>", "x"}, {"al", "a"});
    check(begun.empty(), name + ": after fin, the word ended there refused, final's rest the model's" + begun);
    const std::string role = wrong(rule, "<|start|>assistant to=functions.get_weather<|channel|>",
                                   {" final", "Final", "analysis"}, {"final"});
    check(role.empty(), name + ": the same with a recipient in the role" + role);
  }
}

// The budget spent, tools offered: commentary may end only as a call, so its recipient, as it is typed, only
// functions.'s beginning until it is a function's (to=user refused at its u); a recipient read in the role that is no
// function's leaves the header final's channel alone.
void spent_recipients() {
  const interfaces::SpentBudget& rule = *harmony_spent_budget(true);
  const std::string commentary = "<|start|>assistant<|channel|>commentary";
  const std::string begun = wrong(rule, commentary + " to=", {"user", "u", " ", "<|message|>", "<"},
                                  {"functions", "fun", "f"});
  check(begun.empty(), "tools offered, the budget spent: commentary's recipient only functions.'s beginning" + begun);
  const std::string typed = wrong(rule, commentary + " to=fun", {"x", " ", "<", "<|constrain|>"}, {"ctions", "c"});
  check(typed.empty(), "  to=fun: functions.'s rest only" + typed);
  const std::string named =
      wrong(rule, commentary + " to=functions.", {}, {"get_weather", "x", " json", "<|constrain|>", "<|message|>"});
  check(named.empty(), "  to=functions.: a function's, the rest the model's" + named);
  const std::string role = wrong(rule, "<|start|>assistant to=user<|channel|>", {"c", "comment"}, {"final", "f"}) +
                           wrong(rule, "<|start|>assistant to=fun", {}, {"x", " ", "<|channel|>"});
  check(role.empty(), "  a recipient in the role that is no function's: commentary refused after it, final the "
                      "model's; before the channel it is the model's" + role);
  const std::string none = wrong(*harmony_spent_budget(false), "<|start|>assistant to=user<|channel|>", {"c"},
                                 {"final"});
  check(none.empty(), "no tools: the same header, final the model's" + none);
}

// The budget spent: until the reply's first message since the close has begun, the reply may not end (may_stop
// false: the engine refuses its stop tokens there), right after the close, after <|start|>assistant, or after a header
// that may end; a message's end in a header is the header's text to the parser, the model's to write (it may go on to
// a header of its own after it).  In a message's text, and once a message has ended, the reply may end.
void spent_stops() {
  for (bool tools : {false, true}) {
    const interfaces::SpentBudget& rule = *harmony_spent_budget(tools);
    const std::string name = tools ? "tools offered" : "no tools";
    const std::vector<std::string> ends = {"<|end|>", "<|return|>", "<|call|>"};
    std::string before;
    for (const std::string& after : {std::string(), followed(rule, {"<|start|>", "assistant"}),
                                     followed(rule, {"<|start|>", "assistant", "<|channel|>", "final"}),
                                     followed(rule, {"<|start|>", "assistant", " to", "=functions.get_weather"}),
                                     followed(rule, {"<|end|>", "<|start|>", "assistant"})})
      before += (rule.may_stop(after) ? " the reply may end after \"" + after + "\";" : std::string()) +
                wrong(rule, after, {}, {"<|end|>"});
    check(before.empty(), name + ", the budget spent: before the reply's first message the reply may not end, a "
                                 "message's end in a header the model's" + before);
    const std::string body = followed(rule, {"<|start|>", "assistant", "<|channel|>", "final", "<|message|>", "Hi"});
    const std::string next = followed(rule, {"<|end|>"}, body);
    const std::string after = wrong(rule, body, {}, ends) + wrong(rule, next, {}, {"<|end|>", "<|return|>"}) +
                              wrong(rule, followed(rule, {"<|start|>", "assistant", "<|channel|>"}, next),
                                    {"analysis"}, {"final"});
    const bool may = rule.may_stop(body) && rule.may_stop(next) &&
                     rule.may_stop(followed(rule, {"<|start|>", "assistant"}, next));
    check(may && after.empty(), "  in the final message's text the reply may end; after its <|end|> too, the next "
                                "header's channel held still" + after);
  }
}

// What follow() keeps stays a few dozen bytes however long the header grows, and the rule reads it as the whole text:
// a long role, a long word after final, a long recipient.
void spent_state_bounded() {
  const interfaces::SpentBudget& rule = *harmony_spent_budget(true);
  const std::vector<std::string> probes = {"<|message|>", "<", " ", "x", "<|end|>", "<|channel|>", "final", "c",
                                           " to", "=", "functions", "<|constrain|>", "|", "message|>", " <",
                                           "analysis"};
  struct Long {
    std::vector<std::string> head;
    std::string word;
    std::vector<std::string> tail;
  };
  const std::vector<Long> forms = {
      {{"<|start|>", "assistant"}, " word", {}},
      {{"<|start|>", "assistant", "<|channel|>", "final"}, " word", {}},
      {{"<|start|>", "assistant", "<|channel|>", "comment", "ary", " to", "=functions."}, "x", {}},
      {{"<|start|>", "assistant", " to", "=functions."}, "y", {"<|channel|>", "comment"}},
      {{"<|start|>", "assistant", "<|channel|>", "final", "<|message|>"}, " word", {"<|en"}},
      {{"<|start|>", "assistant", "<|channel|>", "final", "<|message|>"},
       " word",
       {"<", "|", "return", "|", ">", "<|start|>", "assistant", "<|channel|>"}}};
  for (const Long& f : forms) {
    std::string after, whole;
    size_t most = 0;
    std::string wrong;
    auto take = [&](const std::string& t) {
      for (const auto& p : probes)
        if (rule.refuses(after, p) != rule.refuses(whole, p))
          wrong = " \"" + p + "\" after \"" + after + "\"";
      rule.follow(&after, t);
      whole += t;
      most = std::max(most, after.size());
    };
    for (const auto& t : f.head) take(t);
    for (int k = 0; k < 2000; ++k) take(f.word);
    for (const auto& t : f.tail) take(t);
    check(most <= 64 && wrong.empty(),
          "the budget spent, \"" + f.head.back() + "\" and 2000 \"" + f.word + "\": the rule keeps at most " +
              std::to_string(most) + " bytes, its verdicts the whole text's" + wrong);
  }
}

// The budget spent: every header the rule lets the reply reach can still end where the parser reads it as final's or
// a call, and where it ends, the parser reads that.  The states reached from the close by three tokens of a header's
// pieces and of the spellings the rule refuses, breadth first; from each, one of the texts that complete a header
// (the rest of final or commentary, a recipient's rest, a channel) and <|message|> the rule allows; each header that
// may end there read as final's or a call.
void spent_headers_can_end() {
  const std::vector<std::string> pieces = {"<|start|>", "assistant", "<|channel|>", "final", "fin", "al", "comment",
                                           "ary", "c", " to", "=", "=functions.", "functions", ".", "x", " ",
                                           "<|constrain|>", "json", "<|message|>", "<|end|>", "analysis", "a", "<",
                                           "|", ">", "message", "channel", " final", "Final", "finally", "user",
                                           "=user", "\n"};
  for (bool tools : {false, true}) {
    const interfaces::SpentBudget& rule = *harmony_spent_budget(tools);
    std::vector<std::string> rests = {"", "<|channel|>final"};
    for (size_t k = 0; k < 5; ++k) rests.push_back(std::string("final").substr(k));
    if (tools) {
      const std::string call = " to=functions.x", name = "functions.x";
      rests.insert(rests.end(), {call, "<|channel|>commentary" + call});
      for (size_t k = 0; k < 10; ++k) rests.push_back(std::string("commentary").substr(k) + call);
      for (size_t k = 1; k < name.size(); ++k) rests.push_back(name.substr(k));
    }
    auto ends = [&](const std::string& after) {
      for (const auto& rest : rests)
        if ((rest.empty() || !rule.refuses(after, rest)) && !rule.refuses(followed(rule, {rest}, after), "<|message|>"))
          return true;
      return false;
    };
    std::map<std::string, std::string> reached = {{"", ""}};  // the rule's state, and the reply's text to it
    std::vector<std::string> layer = {""};
    std::string stuck, misread;
    for (int depth = 0; depth <= 3; ++depth) {
      std::vector<std::string> next;
      for (const std::string& after : layer) {
        const std::string& text = reached[after];
        if (after.rfind("<|message|>", 0) == 0) continue;  // a message's text: the header ended
        if (!ends(after) && stuck.empty()) stuck = text;
        if (!rule.refuses(after, "<|message|>")) {  // the parser reads what may end here as final's or a call
          const Reply got = read("<|channel|>analysis<|message|>Cut<|end|>" + text +
                                     "<|message|>{\"location\": \"Paris\"}<|call|>",
                                 1, tools ? &kTools : nullptr);
          const bool final = got.calls.empty() && channel_of(text) == "final";
          if ((got.reasoning != "Cut" || !(final || (tools && got.calls.size() == 1))) && misread.empty())
            misread = text;
        }
        if (depth == 3) continue;
        for (const auto& t : pieces) {
          if (rule.refuses(after, t)) continue;
          const std::string n = followed(rule, {t}, after);
          if (reached.emplace(n, text + t).second) next.push_back(n);
        }
      }
      layer = std::move(next);
    }
    check(stuck.empty() && misread.empty(),
          std::string(tools ? "tools offered" : "no tools") + ", the budget spent: " + std::to_string(reached.size()) +
              " states reached, every header among them able to end, each that may end read as final's or a call" +
              (stuck.empty() ? "" : "; stuck: \"" + stuck + "\"") +
              (misread.empty() ? "" : "; misread: \"" + misread + "\""));
  }
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  same_at_every_step("analysis then final",
                     "<|channel|>analysis<|message|>The user greets. Reply.<|end|>"
                     "<|start|>assistant<|channel|>final<|message|>Hello! <b>Hi</b><|return|>",
                     {"The user greets. Reply.", "Hello! <b>Hi</b>", {}});
  interfaces::ToolCall call;
  call.name = "get_weather";
  call.arguments = ojson::parse(R"({"location": "Tokyo"})");
  same_at_every_step("analysis then a tool call",
                     "<|channel|>analysis<|message|>Need the weather.<|end|>"
                     "<|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>"
                     "{\"location\": \"Tokyo\"}<|call|>",
                     {"Need the weather.", "", {call}});
  same_at_every_step("a preamble on commentary, then final",
                     "<|channel|>commentary<|message|>Checking.<|end|><|start|>assistant<|channel|>final<|message|>"
                     "Done.<|return|>",
                     {"", "Checking.Done.", {}});
  same_at_every_step("a call without tools given: its body as text",
                     "<|channel|>commentary to=functions.get_weather<|message|>{\"location\": \"x\"}<|call|>",
                     {"", "{\"location\": \"x\"}", {}}, nullptr);
  same_at_every_step("a reply cut short inside final", "<|channel|>final<|message|>Partial ans",
                     {"", "Partial ans", {}});
  same_at_every_step("a reply cut short inside the next message's header: the header left out",
                     "<|channel|>final<|message|>Answer.<|end|><|start|>assistant<|channel|>fin", {"", "Answer.", {}});
  same_at_every_step("text that is no harmony", "just words <|end|>", {"", "just words ", {}});

  // A generation prompt that leaves an analysis message open: the reply starts in its body.
  const std::string open_analysis = "<|start|>assistant<|channel|>analysis<|message|>";
  check(harmony_opens_reasoning(open_analysis) && !harmony_opens_reasoning("<|start|>assistant") &&
            !harmony_opens_reasoning("<|start|>assistant<|channel|>final<|message|>") &&
            !harmony_opens_reasoning(open_analysis + "Done.<|end|><|start|>assistant") &&
            !harmony_opens_reasoning("<|start|>assistant<|channel|>analysis to=python code<|message|>") &&
            !harmony_opens_reasoning("<|start|>assistant to=functions.get_weather<|channel|>analysis<|message|>"),
        "a generation prompt opens reasoning where it ends inside an analysis message (gpt-oss's own ends at "
        "<|start|>assistant; a call on analysis, its recipient in the channel or the role, is no thinking)");
  same_at_every_step("from inside an analysis message the prompt opened",
                     "Weigh it.<|end|><|start|>assistant<|channel|>final<|message|>Yes.<|return|>",
                     {"Weigh it.", "Yes.", {}}, &kTools, true);
  same_at_every_step("from inside an analysis message, cut short", "Still weig", {"Still weig", "", {}}, &kTools, true);

  // The reply a thinking budget closes: its thinking up to the close, then the model's own next message, a tool call
  // (its recipient after the channel, or in the role) or the final channel's answer, read as any reply's.  What a
  // spent budget refuses: analysis after <|channel|>; commentary there too with no tools, else a commentary header
  // ended right after its channel, with no recipient.
  std::string open, close;
  harmony_thinking_markers(&open, &close);
  check(open == "<|start|>assistant<|channel|>analysis<|message|>" && close == "<|end|>",
        "thinking markers: an analysis message's header from its <|start|>assistant and its <|end|>");
  // A spent budget's rule against the parser: after the budget's <|end|>, each header and its message as the model
  // writes them; the rule lets the header end (<|message|>, and the < that begins to spell it) exactly where the
  // parser reads the message as the final channel's text or as the call, with tools offered and without.
  struct Form {
    std::string header;
    bool final, call;  // the parser reads final's text, or the call (with tools)
  };
  const std::vector<Form> forms = {
      {"<|start|>assistant<|channel|>final", true, false},
      {"<|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json", false, true},
      {"<|start|>assistant<|channel|>commentary to=functions.get_weather json", false, true},
      {"<|start|>assistant<|channel|>commentary to=functions.get_weather", false, true},
      {"<|start|>assistant to=functions.get_weather<|channel|>commentary", false, true},
      {"<|start|>assistant to=functions.get_weather<|channel|>commentary json", false, true},
      {"<|start|>assistant to=functions.get_weather<|channel|>commentary<|constrain|>json", false, true},
      {"<|start|>assistant to=functions.get_weather", false, true},
      {"<|start|>assistant<|channel|>commentary json", false, false},
      {"<|start|>assistant<|channel|>commentary<|constrain|>json", false, false},
      {"<|start|>assistant<|channel|>commentary ", false, false},
      {"<|start|>assistant<|channel|>commentary", false, false},
      {"<|start|>assistant", false, false},
      {"<|start|>assistant<|channel|>commentary to=user", false, false},
      {"<|start|>assistant<|channel|>finally", false, false}};
  for (bool tools : {false, true}) {
    const interfaces::SpentBudget& rule = *harmony_spent_budget(tools);
    for (const Form& f : forms) {
      const Reply got = read(f.header + "<|message|>{\"location\": \"Paris\"}<|call|>", 1, tools ? &kTools : nullptr);
      const bool call = got.calls.size() == 1 && got.content.empty(), text = got.calls.empty() && !got.content.empty();
      const bool ends = (f.final || (f.call && tools));
      check(call == (f.call && tools) && text == !(f.call && tools) &&
                rule.refuses(f.header, "<|message|>") == !ends && rule.refuses(f.header, "<") == !ends,
            std::string(tools ? "tools offered" : "no tools") + ", the budget spent, \"" + f.header +
                "\": the parser reads " + (call ? "the call" : "text") + ", the rule " +
                (ends ? "lets it end" : "refuses its end"));
    }
    const std::string channel = "<|start|>assistant<|channel|>";
    check(rule.refuses(channel, "analysis") && rule.refuses(channel, "a") &&
              rule.refuses("<|start|>assistant to=functions.get_weather<|channel|>", "anal") &&
              rule.refuses(channel, "commentary") == !tools && !rule.refuses(channel, "final") &&
              !rule.refuses("<|message|>Fine", "analysis"),
          std::string("  ") + (tools ? "tools offered" : "no tools") + ": analysis refused as a header's channel" +
              (tools ? "" : ", commentary too") + ", final not; a message's text free");
  }
  spent_channel_words();
  spent_recipients();
  spent_stops();
  spent_state_bounded();
  spent_headers_can_end();
  const std::string role = "<|start|>assistant";  // gpt-oss's generation prompt: the header's start
  interfaces::ToolCall paris;
  paris.name = "get_weather";
  paris.arguments = ojson::parse(R"({"location": "Paris"})");
  same_at_every_step("a reply whose analysis a thinking budget closed, then the model's tool call",
                     open.substr(role.size()) + "The user asks wh" + close +
                         "<|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json"
                         "<|message|>{\"location\": \"Paris\"}<|call|>",
                     {"The user asks wh", "", {paris}});
  same_at_every_step("a reply whose analysis a thinking budget closed, then a call with its recipient in the role",
                     open.substr(role.size()) + "The user asks wh" + close +
                         "<|start|>assistant to=functions.get_weather<|channel|>commentary json<|message|>"
                         "{\"location\": \"Paris\"}<|call|>",
                     {"The user asks wh", "", {paris}});
  same_at_every_step("closed by a budget from inside the analysis the prompt opened, then the final channel",
                     "Count th" + close + "<|start|>assistant<|channel|>final<|message|>Three.",
                     {"Count th", "Three.", {}}, &kTools, true);
  check(is_harmony_template("{{- '<|start|>' + role + '<|channel|>final<|message|>' + content + '<|end|>' }}"),
        "a template with harmony's control tokens is harmony's");
  check(!is_harmony_template("<|im_start|>{{ role }}<|im_end|>"), "ChatML is not harmony");
  return flyx::test::finish("harmony_format_test");
}
