// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The structural tag (XGrammar's JSON) a reply in a tag syntax must match.
// The shape follows XGrammar's own builders for these
// families (its Python get_model_structural_tag: "qwen_3_5" for XML calls,
// "qwen_3" for JSON calls): an optional thinking block, then free text that
// turns into a call at the call's opening, each call to a declared tool with
// arguments that fit its schema.
#include <utility>

#include "models/formats/tags.h"

namespace flyx::models::formats {
namespace {

ojson any_text(const TagSyntax& s, const char* extra_exclude = nullptr) {
  ojson t = {{"type", "any_text"}};
  ojson ex = s.thinking ? ojson::array({s.think_open, s.think_close}) : ojson::array();
  if (extra_exclude && *extra_exclude) ex.push_back(extra_exclude);
  t["excludes"] = std::move(ex);
  return t;
}

// The thinking block: the rest of one the prompt opened, else an optional whole one.
// Compact templates (Qwen4) emit content or a tool call directly after </think> without forcing "\n\n"; a syntax
// whose block's end nothing follows (think_after empty: Gemma 4) has no separator at all.
ojson thinking(const TagSyntax& s, bool in_reasoning) {
  ojson block = ojson::array({ojson{{"type", "tag"}, {"begin", in_reasoning ? "" : s.think_open},
                                    {"content", any_text(s)}, {"end", s.think_close}}});
  if (s.compact_think) block.push_back(ojson{{"type", "regex"}, {"pattern", "\\n*"}});
  else if (*s.think_after) block.push_back(ojson{{"type", "const_string"}, {"value", s.think_after}});
  ojson seq = {{"type", "sequence"}, {"elements", std::move(block)}};
  if (in_reasoning) return seq;
  return {{"type", "optional"}, {"content", seq}};
}

// The arguments' schema: the tool's parameters; anything when it opts out of strictness.
ojson arguments_schema(const ojson& fn) {
  if (fn.contains("strict") && fn["strict"].is_boolean() && !fn["strict"].get<bool>()) return {{"type", "object"}};
  for (const char* key : {"parameters", "input_schema"})
    if (fn.contains(key) && (fn[key].is_object() || fn[key].is_boolean())) return fn[key];
  return {{"type", "object"}};
}

ojson call_tag(const CallSyntax& w, const ojson& fn) {
  std::string name = fn.contains("name") && fn["name"].is_string() ? fn["name"].get<std::string>() : "";
  if (std::string_view(w.style) == "json") {
    const std::string dumped = ojson(name).dump(-1, ' ', false, ojson::error_handler_t::replace);
    if (dumped.size() >= 2) name = dumped.substr(1, dumped.size() - 2);
  }
  return {{"type", "tag"},
          {"begin", std::string(w.begin_prefix) + name + w.begin_suffix},
          {"content", {{"type", "json_schema"}, {"json_schema", arguments_schema(fn)}, {"style", w.style}}},
          {"end", w.end}};
}

}  // namespace

std::string reply_grammar(const TagSyntax& syntax, const std::vector<ojson>& tools,
                          const interfaces::ReplyRules& rules, bool in_reasoning) {
  using Rules = interfaces::ReplyRules;
  const bool calls = syntax.written && !tools.empty() && rules.tools != Rules::kNone;
  auto json_answer = [&] { return ojson{{"type", "json_schema"}, {"json_schema", rules.schema}, {"style", "json"}}; };
  ojson answer;
  if (calls) {
    const CallSyntax& w = *syntax.written;
    ojson tags = ojson::array();
    for (const auto& t : tools) {
      const ojson* fn = function_of(t);
      const std::string fname =
          fn && fn->contains("name") && (*fn)["name"].is_string() ? (*fn)["name"].get<std::string>() : "";
      if (!fn || (rules.tools == Rules::kForced && fname != rules.forced)) continue;
      tags.push_back(call_tag(w, *fn));
    }
    // None of the tools a call can name (none of them a function): a call required or forced has nothing to hold the
    // reply to; under tool_choice auto the reply is held as without tools (a JSON answer where one is asked).
    if (tags.empty()) return rules.tools == Rules::kAuto ? reply_grammar(syntax, {}, rules, in_reasoning) : "";
    if (rules.tools == Rules::kForced) {
      answer = tags[0];  // exactly the one call
    } else if (rules.json) {
      // A structured answer cannot contain free-form text around a tool call.
      ojson calls_only;
      if (syntax.compact_think && rules.parallel) {
        ojson one = tags.size() == 1 ? tags[0] : ojson{{"type", "or"}, {"elements", std::move(tags)}};
        ojson sep = {{"type", "regex"}, {"pattern", "\\n*"}};
        ojson more = {{"type", "star"}, {"content", {{"type", "sequence"}, {"elements", ojson::array({sep, one})}}}};
        calls_only = {{"type", "sequence"}, {"elements", ojson::array({std::move(one), std::move(more)})}};
      } else {
        // Between two calls: the newline the tag formats' templates write there; nothing in a syntax that writes no
        // separator of its own (think_after empty: Gemma 4, whose template writes <tool_call|><|tool_call>), where a
        // newline asked for would hold a second call off the model's own way of writing it.
        calls_only = {{"type", "tags_with_separator"}, {"tags", std::move(tags)},
                      {"separator", syntax.compact_think || !*syntax.think_after ? "" : "\n"},
                      {"at_least_one", true}, {"stop_after_first", !rules.parallel}};
      }
      if (rules.tools == Rules::kAuto)
        answer = {{"type", "or"}, {"elements", ojson::array({json_answer(), std::move(calls_only)})}};
      else
        answer = std::move(calls_only);
    } else {
      // Use sequence/any_text/tag rather than triggered_tags so tool-call delimiters work whether <tool_call> is an
      // ordinary byte string (Qwen3.5) or a special atomic token (Qwen4).
      ojson one = tags.size() == 1 ? tags[0] : ojson{{"type", "or"}, {"elements", std::move(tags)}};
      ojson text = any_text(syntax, w.trigger);
      ojson call_then_text = {{"type", "sequence"}, {"elements", ojson::array({one, text})}};
      if (rules.tools == Rules::kRequired) {
        if (!rules.parallel) {
          answer = std::move(one);
        } else {
          ojson tail = {{"type", "star"}, {"content", call_then_text}};
          answer = {{"type", "sequence"}, {"elements", ojson::array({std::move(call_then_text), std::move(tail)})}};
        }
      } else if (!rules.parallel) {
        ojson opt_call = {{"type", "optional"}, {"content", std::move(one)}};
        answer = {{"type", "sequence"}, {"elements", ojson::array({std::move(text), std::move(opt_call)})}};
      } else {
        ojson more = {{"type", "star"}, {"content", std::move(call_then_text)}};
        answer = {{"type", "sequence"}, {"elements", ojson::array({std::move(text), std::move(more)})}};
      }
    }
  } else if (rules.json) {
    answer = json_answer();
  } else {
    return "";
  }
  // A thinking block where the request left thinking on, or where the prompt opened one (it is closed first).  Off,
  // the prompt closed an empty one: a block allowed here, a model that thinks by default opens it again and may never
  // come to the answer (Qwen3-8B with a json_schema answer thought until max_tokens ran out).
  const bool think = syntax.thinking && (rules.thinking || in_reasoning);
  ojson format = think
                     ? ojson{{"type", "sequence"}, {"elements", ojson::array({thinking(syntax, in_reasoning), answer})}}
                     : answer;
  return ojson{{"type", "structural_tag"}, {"format", format}}.dump(-1, ' ', false, ojson::error_handler_t::replace);
}

}  // namespace flyx::models::formats
