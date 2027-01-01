// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/request.h"

#include <algorithm>
#include <cmath>
#include <memory>

#include "core/exec/image_prompt.h"
#include "core/os/os.h"
#include "core/render/chat_json.h"

namespace flyx {
namespace {

// A chat request's reply rules as its format gets them: the API's, and whether the request thinks.
ReplyRules reply_rules(const Request& rq) {
  ReplyRules rules = rq.rules;
  rules.thinking = rq.chat_options.enable_thinking;
  return rules;
}

// The request's own fault.
bool refuse(const std::string& why, PreparedRequest* out, std::string* err) {
  out->invalid = true;
  *err = why;
  return false;
}

// The prompt's tokens and the places in it worth a checkpoint.
bool read_prompt(const Engine& e, const Session& s, const Request& rq, const RenderedChat& rc, PreparedRequest* out,
                 std::string* err) {
  GenerateRequest& gen = out->gen;
  if (!rq.chat && !rq.tokens.empty()) {
    gen.prompt = rq.tokens;
  } else if (!rc.images.empty()) {
    return prepare_image_prompt(e, s, rc, out, err);
  } else {
    gen.prompt = s.tokenize(rc.text, &rc.literal, &out->tokenized);
    gen.prompt_encoding = {true, rc.literal};
  }
  gen.checkpoints = token_positions(e.tokenizer(), gen.prompt, rc.boundaries);
  gen.cache_prefixes = token_positions(e.tokenizer(), gen.prompt, rc.cache_prefixes);
  if (rc.system_end) gen.system_end = token_positions(e.tokenizer(), gen.prompt, {rc.system_end}).front();
  return true;
}

// The continuations to score, given as tokens or as texts that follow the prompt's.
bool read_score(const Engine& e, const Request& rq, const RenderedChat& rc, PreparedRequest* out, std::string* err) {
  GenerateRequest& gen = out->gen;
  auto spec = std::make_shared<ScoreSpec>(*rq.score);
  if (!rq.score_text_continuations.empty()) spec->continuations.clear();
  const std::vector<TextSpan>* literal = rc.text.empty() ? nullptr : &rc.literal;
  for (const std::string& text : rq.score_text_continuations)
    spec->continuations.push_back(tokenize_continuation(e.tokenizer(), rc.text, gen.prompt, literal, text));
  std::string why;
  if (!validate_score_spec(*spec, e.model().desc().vocab, int32_t(gen.prompt.size()), e.options().max_ctx, &why))
    return refuse(why, out, err);
  gen.score = std::move(spec);
  return true;
}

// What is wrong with the log probabilities asked for; empty: nothing.
std::string logprobs_refused(const GenerateRequest& gen) {
  if (gen.top_logprobs < 0 || gen.top_logprobs > FLYX_MAX_TOP_LOGPROBS)
    return "top_logprobs must be between 0 and " + std::to_string(FLYX_MAX_TOP_LOGPROBS);
  if (gen.top_logprobs > 0 && !gen.logprobs) return "top_logprobs requires logprobs=true";
  const auto on = [](float v) { return std::isfinite(v) && v > 0.f; };
  if (!gen.prefill_only && gen.logprobs && (on(gen.sampling.accept_min_p) || on(gen.sampling.accept_typical)))
    return "logprobs cannot be combined with accept_min_p or accept_typical";
  return "";
}

bool call_required(const ReplyRules& rules) {
  return rules.tools == ReplyRules::kRequired || rules.tools == ReplyRules::kForced;
}

// What is wrong with the reply asked for, whatever the format can constrain; empty: nothing.  The API readers refuse
// the same before a request is queued (in rules_from_openai's order: the forced function first); this refuses it for
// the C API's requests too.
std::string rules_refused(const Request& rq) {
  const bool call = call_required(rq.rules);
  if (rq.rules.tools == ReplyRules::kForced && !has_tool(rq.tools, rq.rules.forced))
    return "tool_choice names the function '" + rq.rules.forced + "', which is not among the tools";
  if (call && rq.tools.empty()) return "tool_choice requires a tool call, but no tools are given";
  if (call && !has_function(rq.tools))
    return "tool_choice requires a tool call, but none of the tools is a function";
  if (call && rq.rules.json) return "a tool call required by tool_choice cannot be combined with a JSON answer";
  return "";
}

// Why there is no grammar for what the request needs: the format writes none (harmony's replies), or a call is
// required of tools none of which a reply in it can call (a name its calls cannot hold), or forced to such a one.
std::string not_constrained(const ChatTemplate& chat, const ReplyRules& rules) {
  if (!chat.writes_reply_grammars())
    return rules.json ? "this model's reply format cannot constrain a JSON answer"
                      : "this model's reply format cannot constrain a required tool call";
  if (rules.tools == ReplyRules::kForced)
    return "tool_choice names the function '" + rules.forced + "', which this model's reply format cannot call";
  return "none of the tools can be called in this model's reply format";
}

// The grammar the reply must match: tool calls in the format's syntax with arguments that fit their schemas,
// tool_choice, a JSON answer (core/grammar).
bool make_grammar(Engine& e, const Request& rq, const RenderedChat& rc, PreparedRequest* out, std::string* err) {
  const bool must = call_required(rq.rules) || rq.rules.json;
  const std::string tag = e.chat().reply_grammar(rq.tools, reply_rules(rq), rc);
  if (tag.empty()) return !must || refuse(not_constrained(e.chat(), rq.rules), out, err);
  const double start = os::now_ms();
  std::string why;
  out->grammar = e.grammar().matcher(tag, &why, &out->grammar_cached);
  out->grammar_ms = os::now_ms() - start;
  out->gen.grammar = out->grammar.get();
  if (out->grammar) return true;
  if (!must) {
    out->unconstrained = why;
    return true;
  }
  out->invalid = e.grammar().ready();  // the compiler is there: what it was given is at fault
  *err = why;
  return false;
}

// A thinking budget: the format's markers as the model's tokenizer writes them, special tokens read (Inkling-2's
// and harmony's are control tokens), so that what is counted and written is the model's own, never a number fixed
// here; and what a spent budget refuses, made at load (Engine::thinking_refusals), as the reply's parser reads it:
// whether the reply may call tools (the request offers some).
void take_thinking_budget(const Engine& e, const Request& rq, const RenderedChat& rc, GenerateRequest* gen) {
  std::string open, close;
  if (rq.thinking_budget < 0 || !e.chat().thinking_markers(&open, &close)) return;
  const auto tokens = [&](const std::string& text) {
    const std::vector<TextSpan> all = {{0, text.size()}};
    return e.tokenizer().encode(text, &all);
  };
  gen->thinking_budget = rq.thinking_budget;
  gen->thinking_open = tokens(open);
  gen->thinking_close = tokens(close);
  gen->thinking_inside = rc.in_reasoning;
  gen->thinking_refusals = e.thinking_refusals(rq.rules.tools != ReplyRules::kNone && !rq.tools.empty());
}

}  // namespace

bool render_request(const ChatTemplate& chat, const Tokenizer& tok, const Request& rq, RenderedChat* out,
                    std::string* err, bool branch_points) {
  *out = {};
  if (rq.chat) {
    // Thinking asked of a format whose replies have none: refused as tools are where the format has no tool calls
    // (ChatTemplate::render), before anything runs.
    std::string open, close;
    if (rq.thinking_required && chat.ok() && !chat.thinking_markers(&open, &close))
      return *err = std::string("thinking: this model's chat template has no thinking markers this build reads (") +
                    chat.format() + "): thinking cannot be enabled",
             false;
    if (chat.render(rq.messages, rq.tools, rq.chat_options, out, err, branch_points, rq.cache_points)) return true;
    if (!rq.join_leading_system || !rq.cache_points.empty() || rq.messages.size() < 2 ||
        rq.messages[0].role != "system" || rq.messages[1].role != "system") return false;
    // Some templates accept only one system message. Preserve the order of its instructions and leave later turns alone.
    std::vector<ChatMessage> messages{rq.messages.front()};
    auto next = rq.messages.begin() + 1;
    for (; next != rq.messages.end() && next->role == "system"; ++next) {
      if (!messages.front().parts.empty() || !next->parts.empty()) {
        if (messages.front().parts.empty() && !messages.front().content.empty()) {
          messages.front().parts.push_back(interfaces::ContentPart::make_text(messages.front().content));
          messages.front().content.clear();
        }
        messages.front().parts.push_back(interfaces::ContentPart::make_text("\n\n"));
        if (!next->parts.empty()) {
          messages.front().parts.insert(messages.front().parts.end(), next->parts.begin(), next->parts.end());
        } else if (!next->content.empty()) {
          messages.front().parts.push_back(interfaces::ContentPart::make_text(next->content));
        }
      } else {
        messages.front().content += "\n\n";
        messages.front().content += next->content;
      }
    }
    messages.insert(messages.end(), next, rq.messages.end());
    std::string retry_error;
    if (!chat.render(messages, rq.tools, rq.chat_options, out, &retry_error, branch_points)) return false;
    err->clear();
    return true;
  }
  if (!rq.tokens.empty()) return true;
  if (rq.text.empty()) return *err = "empty prompt", false;
  // The prefix as text, as a template writes its <s>: a session's history (decoded text) then continues it.  Each
  // token in a span of its own, so that a longer special token cannot take it together with the caller's text.
  for (int32_t id : tok.prefix()) {
    const size_t at = out->text.size();
    out->text += tok.token_bytes(id);
    out->literal.push_back({at, out->text.size()});
  }
  const size_t at = out->text.size();
  out->text += rq.text;
  out->literal.push_back({at, out->text.size()});
  out->conversation_end = out->text.size();
  return true;
}

bool prepare_request(Engine& e, const Session& s, const Request& rq, const RenderedChat& rc, PreparedRequest* out,
                     std::string* err) {
  *out = {};
  out->gen = rq.gen;
  GenerateRequest& gen = out->gen;
  // Bench --prompts per-request controls: plumbing from Request into the single forced-width / prefix-reuse path.
  gen.prefill_chunk_override = rq.prefill_chunk_override;
  gen.uniform_decode_experts = rq.uniform_decode_experts;
  gen.prefix_reuse = rq.prefix_reuse;
  if (!read_prompt(e, s, rq, rc, out, err)) return false;
  // A question: keep the checkpoint where it ends through the tool calls that follow.
  if (rq.chat && !rq.messages.empty() && rq.messages.back().role == "user" && !gen.checkpoints.empty())
    gen.keep_checkpoint = gen.checkpoints.back();
  if (rq.capture || rq.score || !rq.tokens.empty())
    for (const int32_t id : gen.prompt)
      if (const int32_t vocab = e.model().desc().vocab; id < 0 || id >= vocab)
        return refuse("prompt token " + std::to_string(id) + " out of range [0, " + std::to_string(vocab) + ")", out,
                      err);
  if (rq.capture || rq.score) {  // a prompt read for what it shows, without a reply
    gen.prefill_only = true;
    if (rq.score && !rq.capture) return read_score(e, rq, rc, out, err);
    std::string why;
    return ActivationCapturePlan::build(e.model(), *rq.capture, int32_t(gen.prompt.size()), &gen.capture, &why) ||
           refuse(why, out, err);
  }
  if (const std::string why = logprobs_refused(gen); !why.empty()) return refuse(why, out, err);
  if (!rq.chat || gen.prefill_only) return true;

  // A thinking budget of 0: refused before anything is made ready, for every API's chat request (the server's, the C
  // API's and the CLI's come this way) and whether the format has thinking markers or not.  Generation::start refuses
  // it in a GenerateRequest given to generate() without this step.
  if (rq.thinking_budget == 0) return refuse(kZeroThinkingBudget, out, err);
  if (const std::string why = rules_refused(rq); !why.empty()) return refuse(why, out, err);
  if (!make_grammar(e, rq, rc, out, err)) return false;
  take_thinking_budget(e, rq, rc, &gen);
  if (rq.split_output)
    out->parser = e.chat().parser(rc, rq.rules.tools == ReplyRules::kNone ? nullptr : &rq.tools);
  return true;
}

GrammarWarmup warm_request(Engine& e, const Request& rq, const RenderedChat& rc) {
  if (!rq.chat) return {};
  const std::string tag = e.chat().reply_grammar(rq.tools, reply_rules(rq), rc);
  if (tag.empty()) return {};
  const double start = os::now_ms();
  GrammarWarmup warm;
  std::string why;
  Grammar& grammar = e.grammar();
  auto matcher = grammar.matcher(tag, &why, &warm.cached);
  warm.ms = os::now_ms() - start;
  // A prefill-only job is already running. Build the opening state's masks alongside its prompt
  // so a follow-up reusing the entire prefix can sample immediately.
  if (rq.gen.prefill_only && matcher) {
    std::vector<uint32_t> bits(grammar.words());
    matcher->allowed(bits.data());
  }
  return warm;
}

}  // namespace flyx
