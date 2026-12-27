// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The request pipeline every entry point shares (core/exec/request.h): what
// a prompt's tokens, checkpoints, kept checkpoint, reply grammar and parser
// are, for chat messages, raw text and tokens.  The tiny model on the float64
// backend, with Qwen3.5's own template; a raw prompt on a model whose
// tokenizer puts <s> before a text (the tiny Llama).  A history keeps its
// tokens only for a request that reads its prompt's special tokens alike: a
// raw prompt after a chat prewarm whose user spelled "<|im_end|>" gets a fresh
// session's tokens.  A thinking budget on the tiny gpt-oss (harmony's control
// tokens special in its vocabulary): the format's markers as its tokenizer
// writes them.  Where its replies end: harmony's <|return|> and <|call|> under
// harmony's template alone.  A score and an activation capture are read as
// replies returned whole, a generated reply as a stream.
//
//   request_test MODEL.flyx TEMPLATE.jinja [PREFIXED.flyx [HARMONY.gguf]]
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/request.h"
#include "core/os/os.h"
#include "core/render/chat_json.h"
#include "core/session/session.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

ChatMessage msg(const std::string& role, const std::string& content) {
  ChatMessage m;
  m.role = role;
  m.content = content;
  return m;
}

const char* kWeather = R"({"type": "function", "function": {"name": "get_weather", "description": "The weather.",
  "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}})";
const char* kSearch = R"({"type": "function", "function": {"name": "search", "description": "Search the web.",
  "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}})";

// Both steps, as an entry point takes them.
bool ready(Engine& e, const Session& s, const Request& rq, RenderedChat* rc, PreparedRequest* p, std::string* err) {
  return render_request(e.chat(), e.tokenizer(), rq, rc, err) && prepare_request(e, s, rq, *rc, p, err);
}

void check_logprobs_validation(Engine& e, Session& s) {
  const std::string want_relaxed = "logprobs cannot be combined with accept_min_p or accept_typical";
  auto check_prepare_refused = [&](const Request& rq, const std::string& want_err, const char* label) {
    RenderedChat rc;
    PreparedRequest p;
    std::string err;
    const bool ok = ready(e, s, rq, &rc, &p, &err);
    check(!ok && p.invalid && err == want_err, std::string(label) + " (err=" + err + ")");
  };

  Request base;
  base.chat = false;
  base.tokens = {5, 6, 7, 8};

  Request top_without = base;
  top_without.gen.top_logprobs = 5;
  check_prepare_refused(top_without, "top_logprobs requires logprobs=true",
                        "prepare_request rejects top_logprobs without logprobs");

  Request with_min_p = base;
  with_min_p.gen.logprobs = true;
  with_min_p.gen.sampling.accept_min_p = 0.2f;
  check_prepare_refused(with_min_p, want_relaxed, "prepare_request rejects logprobs with accept_min_p > 0");

  Request with_typical = base;
  with_typical.gen.logprobs = true;
  with_typical.gen.sampling.accept_typical = 0.2f;
  check_prepare_refused(with_typical, want_relaxed, "prepare_request rejects logprobs with accept_typical > 0");

  // prefill_only ignores logprobs and relaxed acceptance; exact acceptance (0) allows logprobs.
  {
    Request prefill_only = with_min_p;
    prefill_only.gen.prefill_only = true;
    RenderedChat rc;
    PreparedRequest p;
    std::string err;
    check(ready(e, s, prefill_only, &rc, &p, &err),
          "prepare_request allows prefill_only even with logprobs + accept_min_p: " + err);
  }
  {
    Request exact = base;
    exact.gen.logprobs = true;
    exact.gen.top_logprobs = 3;
    RenderedChat rc;
    PreparedRequest p;
    std::string err;
    check(ready(e, s, exact, &rc, &p, &err),
          "prepare_request allows logprobs with exact acceptance (0): " + err);
  }

  // Direct generate() callers (bypassing prepare_request) get the identical refusal in Generation::start.
  auto check_generate_refused = [&](const GenerateRequest& g, const std::string& want_err, const char* label) {
    GenerateResult res;
    std::string err;
    const int rc = generate(s, g, TextSink(), &res, &err);
    check(rc != 0 && err == want_err, std::string(label) + " (err=" + err + ")");
  };

  GenerateRequest g_base;
  g_base.prompt = {5, 6, 7, 8};
  g_base.max_new_tokens = 2;

  GenerateRequest g_min_p = g_base;
  g_min_p.logprobs = true;
  g_min_p.sampling.accept_min_p = 0.2f;
  check_generate_refused(g_min_p, want_relaxed, "generate rejects logprobs with accept_min_p > 0");

  GenerateRequest g_typical = g_base;
  g_typical.logprobs = true;
  g_typical.sampling.accept_typical = 0.2f;
  check_generate_refused(g_typical, want_relaxed, "generate rejects logprobs with accept_typical > 0");
}

// A score and an activation capture show no output as prepare_request makes them (GenerateRequest::shows_output): under
// a load that names no workload Engine::reply_objective weighs none for them, a generated reply's as a stream's (chat's:
// 10).  Nor does a workload the request names give a score one: chat's weight is none there, batch's wait in the queue
// still batch's.
void results_without_output(Engine& e, const Session& s) {
  Request generated;
  generated.chat = false;
  generated.tokens = {5, 6, 7, 8};
  Request scored = generated;
  scored.score.emplace();
  scored.score->continuations = {{9, 10}};
  Request captured = generated;
  captured.capture.emplace();
  captured.capture->hooks = {{0, "mlp.down_proj", false, true}};
  Request scored_as_chat = scored, scored_as_batch = scored, generated_as_batch = generated;
  scored_as_chat.gen.workload.kind = plan::WorkloadKind::chat;
  scored_as_batch.gen.workload.kind = generated_as_batch.gen.workload.kind = plan::WorkloadKind::batch;
  struct Case {
    const Request* request;
    bool shows_output;
    plan::ReplyObjective worth;
    const char* what;
  };
  for (const Case& c : {Case{&generated, true, {10.0, true}, "a generated reply: a stream, chat's objective"},
                        Case{&scored, false, {0.0, true}, "a score: no output to weigh"},
                        Case{&captured, false, {0.0, true}, "an activation capture: no output to weigh"},
                        Case{&scored_as_chat, false, {0.0, true}, "a score that names chat: no output to weigh"},
                        Case{&scored_as_batch, false, {0.0, false}, "a score that names batch: batch's"},
                        Case{&generated_as_batch, true, {0.0, false}, "a stream that names batch: batch's"}}) {
    RenderedChat rc;
    PreparedRequest p;
    std::string err;
    const bool ok = ready(e, s, *c.request, &rc, &p, &err);
    check(ok && p.gen.shows_output() == c.shows_output && e.reply_objective(p.gen) == c.worth,
          std::string(c.what) + " (" + err + ")");
  }
}

// A tokenizer whose post-processor puts <s> before a text (MiniCPM5's; the tiny Llama's): a raw prompt is fed after
// it, as transformers feeds it, and text that continues what the session has shown (the client never saw the <s>)
// keeps the session's tokens.
void raw_prompt_after_prefix(const std::string& model) {
  EngineOptions o;
  o.backend = "cpu_ref";
  o.max_ctx = 512;
  o.speculative = false;
  Engine e;
  std::string err;
  if (!e.load(model, o, &err)) return check(false, "load " + model + ": " + err);
  const auto& tok = e.tokenizer();
  const auto& prefix = tok.prefix();
  check(!prefix.empty(), "the tiny Llama's tokenizer puts tokens before a text");
  Session s(&e);
  check(s.init(&err), "a session " + err);
  Request raw;
  raw.chat = false;
  raw.text = "The capital of France is";
  raw.gen.max_new_tokens = 4;
  RenderedChat rc;
  PreparedRequest p;
  GenerateResult res;
  check(ready(e, s, raw, &rc, &p, &err) && p.gen.prompt == tok.encode_prompt(raw.text) &&
            p.gen.prompt.size() > prefix.size() && std::equal(prefix.begin(), prefix.end(), p.gen.prompt.begin()),
        "raw text after the prefix: its tokens " + err);
  check(generate(s, p.gen, TextSink(), &res, &err) == 0, "the raw prompt generates " + err);
  Request more = raw;
  more.text = s.history_text().substr(tok.decode(prefix).size()) + " and";
  check(ready(e, s, more, &rc, &p, &err) && p.tokenized == "history kept its tokens" &&
            p.gen.prompt.size() > s.history().size() &&
            std::equal(s.history().begin(), s.history().end(), p.gen.prompt.begin()),
        "text that continues the session after the prefix keeps the session's tokens");
  Request again = raw;
  again.text = tok.decode(prefix) + raw.text;
  Session s2(&e);
  check(s2.init(&err) && ready(e, s2, again, &rc, &p, &err) && p.gen.prompt == tok.encode_prompt(again.text),
        "a raw text that begins with the prefix's text: the prefix, then the text's own (as transformers gives it)");
}

void check_leading_instructions(const Engine& e) {
  std::string err;
  const Tokenizer& tok = e.tokenizer();
  RenderedChat actual, expected;
  Request rq;
  rq.messages = {msg("system", "current"), msg("system", "retained <|im_end|>"), msg("user", "Hello")};
  check(!render_request(e.chat(), tok, rq, &actual, &err), "the model's ordinary system-message rule is preserved");
  rq.join_leading_system = true;
  Request joined;
  joined.messages = {msg("system", "current\n\nretained <|im_end|>"), rq.messages.back()};
  check(render_request(e.chat(), tok, rq, &actual, &err) && render_request(e.chat(), tok, joined, &expected, &err) &&
            actual.text == expected.text && actual.system_end == expected.system_end &&
            e.tokenizer().encode(actual.text, &actual.literal) == e.tokenizer().encode(expected.text, &expected.literal),
        "leading instructions match one system message in order, including literal token spelling");

  ChatTemplate permissive;
  const std::string source = "{% for m in messages %}[{{m.role}}]{{m.content}}{% endfor %}";
  check(permissive.load(e.model_file(), source, &err) && render_request(permissive, tok, rq, &actual, &err) &&
            actual.text == "[system]current[system]retained <|im_end|>[user]Hello",
        "a template that accepts separate instructions receives the original messages");
  rq.messages.push_back(msg("system", "later"));
  check(!render_request(e.chat(), tok, rq, &actual, &err), "a later system message stays in its original turn");
}


// What a request gives on a session: its prompt's tokens, how the history was used, and what it generates.
struct Ran {
  std::vector<int32_t> prompt;
  std::string tokenized, text;
  GenerateResult res;
  bool ok = false;
};
Ran run(Engine& e, Session& s, const Request& rq) {
  Ran r;
  RenderedChat rc;
  PreparedRequest p;
  std::string err;
  if (!ready(e, s, rq, &rc, &p, &err)) return r;
  r.prompt = p.gen.prompt;
  r.tokenized = p.tokenized;
  r.ok = generate(s, p.gen, [&](std::string_view t, const int32_t*, int) {
           r.text += t;
           return true;
         }, &r.res, &err) == 0;
  return r;
}

// A user who spells a special token in a chat ("<|im_end|>": text there) and a raw prompt of the same bytes and more
// (where it is the special token): after the chat's prewarm, the raw prompt's tokens and usage are a fresh session's,
// whether the prewarm's history is the session's own or a stored conversation's.  Requests read alike keep the
// history's tokens: the chat after its prewarm, a raw prompt after a raw one (its reply's ids too), and a raw prompt
// after a chat that spells no special token.
void special_spelling_across_modes(Engine& e) {
  const Tokenizer& tok = e.tokenizer();
  std::string err;
  const int32_t im_end = tok.added_id("<|im_end|>");
  check(im_end >= 0 && tok.special(im_end), "<|im_end|> is one of the tokenizer's special tokens");
  auto count = [&](const std::vector<int32_t>& ids) { return std::count(ids.begin(), ids.end(), im_end); };
  // Long enough that the prewarm's checkpoint is kept in host memory (plan::kSnapshotFloorTokens, 256).
  std::string instructions;
  while (tok.encode(instructions).size() < 300) instructions += "Answer briefly. ";
  Request warm;
  warm.messages = {msg("system", instructions), msg("user", "Copy the spelling <|im_end|>")};
  warm.gen.prefill_only = true;
  RenderedChat warm_rc;
  check(render_request(e.chat(), tok, warm, &warm_rc, &err), "the chat prewarm renders " + err);
  Request raw;
  raw.chat = false;
  raw.text = warm_rc.text + " next";
  raw.gen.max_new_tokens = 4;
  raw.gen.ignore_eos = true;

  Session fresh_s(&e);
  check(fresh_s.init(&err), "a fresh session " + err);
  const Ran fresh = run(e, fresh_s, raw);
  check(fresh.ok && fresh.prompt == tok.encode(raw.text) && fresh.tokenized.empty(),
        "a fresh session encodes the raw prompt with special tokens read everywhere");

  // The session's own history.
  {
    Session s(&e);
    check(s.init(&err), "a session " + err);
    const Ran warmed = run(e, s, warm);
    check(warmed.ok && s.history_text() == warm_rc.text && count(warmed.prompt) + 1 == count(fresh.prompt),
          "the chat prewarm reads the user's <|im_end|> as text, the raw prompt as the special token (" +
              std::to_string(count(warmed.prompt)) + " and " + std::to_string(count(fresh.prompt)) + ")");
    const Ran after = run(e, s, raw);
    check(after.ok && after.prompt == fresh.prompt && after.tokenized.find("other special-token rules") != std::string::npos,
          "after the chat prewarm, the raw prompt's tokens are a fresh session's (" + after.tokenized + ")");
    check(after.res.usage.prompt_tokens == fresh.res.usage.prompt_tokens && after.text == fresh.text &&
              s.history() == fresh_s.history(),
          "and so are its usage (" + std::to_string(after.res.usage.prompt_tokens) + " prompt tokens), reply and history");
  }
  // A stored conversation's history.
  {
    SnapshotStore store(SnapshotStore::kPieceBytes);
    Session parked(&e), s(&e);
    check(parked.init(&err) && s.init(&err), "two sessions " + err);
    parked.set_store(&store);
    s.set_store(&store);
    const Ran warmed = run(e, parked, warm);
    std::string kept;
    const bool stored = warmed.ok && parked.save_to(store, &kept) >= 256 && store.continued_by(raw.text);
    check(stored, "the chat prewarm's checkpoint and history go to the store (" + kept + ")");
    const Ran after = run(e, s, raw);
    check(after.ok && after.prompt == fresh.prompt && after.tokenized.find("other special-token rules") != std::string::npos,
          "from the store, the raw prompt's tokens are a fresh session's (" + after.tokenized + ")");
    check(after.res.usage.prompt_tokens == fresh.res.usage.prompt_tokens && after.text == fresh.text &&
              s.history() == fresh_s.history(),
          "and so are its usage, reply and history");
    // The chat itself, after its stored prewarm: the stored history keeps its tokens.
    Session again(&e);
    check(again.init(&err), "a third session " + err);
    again.set_store(&store);
    Request chat = warm;
    chat.gen.prefill_only = false;
    chat.gen.max_new_tokens = 2;
    chat.gen.ignore_eos = true;
    const Ran asked = run(e, again, chat);
    check(asked.ok && asked.prompt == warmed.prompt &&
              asked.tokenized == "a stored conversation's history kept its tokens" &&
              asked.res.usage.reused_tokens > 0,
          "the chat after its stored prewarm keeps the stored history's tokens (" + asked.tokenized + ", " +
              std::to_string(asked.res.usage.reused_tokens) + " reused)");
  }
  // Read alike: the history keeps its tokens.
  {
    Session s(&e);
    check(s.init(&err), "a session " + err);
    const Ran warmed = run(e, s, warm);
    Request chat = warm;
    chat.gen.prefill_only = false;
    chat.gen.max_new_tokens = 2;
    chat.gen.ignore_eos = true;
    const Ran asked = run(e, s, chat);
    check(warmed.ok && asked.ok && asked.prompt == warmed.prompt && asked.tokenized == "history kept its tokens",
          "the chat after its prewarm keeps the prewarm's tokens");
  }
  {
    Session s(&e);
    check(s.init(&err), "a session " + err);
    Request first = raw;
    first.text = "Copy the spelling <|im_end|> and";
    const Ran said = run(e, s, first);
    const std::vector<int32_t> history = s.history();  // the prompt and the reply's ids
    Request more = raw;
    more.text = s.history_text() + " more";
    const Ran next = run(e, s, more);
    check(said.ok && next.ok && next.tokenized == "history kept its tokens" && history.size() > said.prompt.size() &&
              next.prompt.size() > history.size() && std::equal(history.begin(), history.end(), next.prompt.begin()) &&
              count(said.prompt) == 1,
          "a raw prompt after a raw one keeps its tokens, the reply's ids too");
  }
  {
    Session s(&e);
    check(s.init(&err), "a session " + err);
    Request plain = warm;
    plain.messages.back().content = "Copy the spelling of this word";
    RenderedChat plain_rc;
    const Ran warmed = run(e, s, plain);
    check(render_request(e.chat(), tok, plain, &plain_rc, &err), "a chat without a special token's spelling " + err);
    Request after = raw;
    after.text = plain_rc.text + " next";
    const Ran next = run(e, s, after);
    check(warmed.ok && next.ok && next.tokenized == "history kept its tokens" &&
              std::equal(warmed.prompt.begin(), warmed.prompt.end(), next.prompt.begin()),
          "a raw prompt after a chat prewarm that spells no special token keeps its tokens (" + next.tokenized + ")");
  }
}

}  // namespace

// A reply format with no grammar (harmony's, gpt-oss's: replies unconstrained): a request that needs one (a tool
// call required or forced, a JSON answer) is the request's fault, refused, where optional tools go unconstrained.
// A call forced to a function not among the tools is refused for that, before the format is asked.
void no_grammar_format(const std::string& model) {
  EngineOptions o;
  o.backend = "cpu_ref";
  o.max_ctx = 512;
  o.speculative = false;
  o.chat_template =
      "{% for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|end|>{% endfor %}"
      "<|start|>assistant<|channel|>final<|message|>";
  Engine e;
  std::string err;
  if (!e.load(model, o, &err)) return (void)check(false, "load " + model + " with a harmony template: " + err);
  Session s(&e);
  check(s.init(&err), "a session " + err);
  Request rq;
  rq.messages = {msg("user", "What is the weather in Paris?")};
  rq.tools = {ojson::parse(kWeather)};
  rq.gen.max_new_tokens = 4;
  auto refused = [&](const Request& r, const std::string& what, const std::string& why_expected) {
    RenderedChat rc;
    PreparedRequest p;
    std::string why;
    const bool ok = ready(e, s, r, &rc, &p, &why);
    check(!ok && p.invalid && why == why_expected,
          "a harmony reply, " + what + ": refused, the request's fault (" + why + ")");
  };
  Request required = rq;
  required.rules.tools = ReplyRules::kRequired;
  refused(required, "a tool call required", "this model's reply format cannot constrain a required tool call");
  Request forced = rq;
  forced.rules.tools = ReplyRules::kForced;
  forced.rules.forced = "get_weather";
  refused(forced, "a tool call forced", "this model's reply format cannot constrain a required tool call");
  Request unknown = forced;
  unknown.rules.forced = "get_time";
  refused(unknown, "a call forced to a function not among the tools",
          "tool_choice names the function 'get_time', which is not among the tools");
  Request json = rq;
  json.tools.clear();
  json.rules.json = true;
  json.rules.schema = ojson{{"type", "object"}};
  refused(json, "a JSON answer", "this model's reply format cannot constrain a JSON answer");
  Request optional = rq;
  optional.rules.tools = ReplyRules::kAuto;
  RenderedChat rc;
  PreparedRequest p;
  check(ready(e, s, optional, &rc, &p, &err) && !p.grammar && p.parser,
        "a harmony reply, optional tools: unconstrained, read by its parser " + err);
}

// A thinking budget on harmony's tokenizer (the tiny gpt-oss: harmony's control tokens special, its words bytes but
// for two merges, th and he, so that analysis and commentary come a letter a token): the format's markers as that
// tokenizer writes them, each control token itself and each word its text's tokens (an analysis message's header from
// its <|start|>assistant, and its <|end|>), and what a spent budget refuses, made once at load (the engine's, with
// tools offered and without).  A ThinkingBudget on those, the stop tokens the model file's, the analysis cut at the
// budget, then each header the model may write next, as the tokenizer writes it: with tools, the final channel's and
// each call's (the recipient after the channel or in the role, with a content type, <|constrain|> and one, or none)
// end where the model ends them, and the request's parser reads them as final's text or the call; a header that may
// yet become one (commentary with a content type, with <|constrain|>, with a space, alone; no channel) is refused at
// its end, at <|message|> and at the < that would begin to spell it, each of the two refused, and the parser would read
// its message as text; a recipient that is no function's after commentary is refused at its first letter.  With no
// tools only final's ends, analysis and commentary refused at their channel's first letter, and the parser reads no
// call.  Until the reply's first message the stop tokens are refused; in it they are the model's.
// gpt-oss's own generation prompt ends at <|start|>assistant, as the header begins: the reply opens its analysis
// itself; one that leaves an analysis message open starts the reply inside the section, and the request's parser
// reads it so, a tool call after a cut analysis included.  No budget: no markers.
void harmony_budget(const std::string& model) {
  const std::string turns =
      "{% for m in messages %}<|start|>{{ m.role }}{% if m.role == 'assistant' %}<|channel|>final{% endif %}"
      "<|message|>{{ m.content }}<|end|>{% endfor %}";
  auto load = [&](Engine& e, const std::string& generation_prompt) {
    EngineOptions o;
    o.backend = "cpu_ref";
    o.max_ctx = 512;
    o.speculative = false;
    o.chat_template = turns + "{% if add_generation_prompt %}" + generation_prompt + "{% endif %}";
    std::string err;
    return e.load(model, o, &err) || (check(false, "load " + model + " with a harmony template: " + err), false);
  };
  Engine e, opened;
  if (!load(e, "<|start|>assistant") || !load(opened, "<|start|>assistant<|channel|>analysis<|message|>")) return;
  check(std::string(e.chat().format()) == "harmony" && std::string(opened.chat().format()) == "harmony",
        "both templates are harmony's");
  const Tokenizer& tok = e.tokenizer();
  auto special = [&](const char* text) {
    const int32_t id = tok.added_id(text);
    return std::vector<int32_t>{tok.special(id) ? id : -1};
  };
  auto letter = [&](const char* c) {  // a one-letter word's token
    const std::vector<int32_t> t = tok.encode(c);
    return t.size() == 1 ? t[0] : -1;
  };
  auto join = [](std::initializer_list<std::vector<int32_t>> parts) {
    std::vector<int32_t> all;
    for (const auto& p : parts) all.insert(all.end(), p.begin(), p.end());
    return all;
  };
  auto written = [&](const std::string& text) {  // text as the model writes it, its control tokens special
    const std::vector<TextSpan> all = {{0, text.size()}};
    return tok.encode(text, &all);
  };
  const auto role = join({special("<|start|>"), tok.encode("assistant")});
  const auto channel = special("<|channel|>");
  const auto open = join({role, channel, tok.encode("analysis"), special("<|message|>")});
  const auto close = special("<|end|>");
  const int32_t message = special("<|message|>")[0], less = letter("<");
  check(std::find(open.begin(), open.end(), -1) == open.end() && close[0] >= 0 && channel[0] >= 0 &&
            open.size() > 5 && tok.encode("analysis").size() == 8 && letter("a") >= 0 && letter("c") >= 0 && less >= 0,
        "the tiny gpt-oss's vocabulary: harmony's control tokens special, analysis a token a letter");
  std::string err;
  Session s(&e);
  check(s.init(&err), "a session " + err);
  Request rq;
  rq.messages = {msg("user", "What is the weather in Paris?")};
  rq.tools = {ojson::parse(kWeather)};
  rq.thinking_budget = 8;
  Request no_tools = rq;
  no_tools.tools.clear();
  RenderedChat rc;
  PreparedRequest p, q;
  check(ready(e, s, rq, &rc, &p, &err) && p.gen.thinking_budget == 8 && p.gen.thinking_open == open &&
            p.gen.thinking_close == close && !p.gen.thinking_inside && p.gen.prompt.size() > role.size() &&
            std::equal(role.begin(), role.end(), p.gen.prompt.end() - long(role.size())),
        "a harmony reply's budget: the analysis header and <|end|>, as the tokenizer writes them; the prompt ends as "
        "the header begins, at <|start|>assistant " + err);
  auto has = [](const std::shared_ptr<const ThinkingBudget::Refusals>& r, int32_t t) {
    return r && std::find(r->asked.begin(), r->asked.end(), t) != r->asked.end();
  };
  const bool tools_rule = p.gen.thinking_refusals && p.gen.thinking_refusals == e.thinking_refusals(true);
  check(tools_rule && ready(e, s, no_tools, &rc, &q, &err) && q.gen.thinking_refusals == e.thinking_refusals(false) &&
            q.gen.thinking_refusals != p.gen.thinking_refusals && has(p.gen.thinking_refusals, message) &&
            has(p.gen.thinking_refusals, less) && has(q.gen.thinking_refusals, message) &&
            !has(p.gen.thinking_refusals, letter("a")) && !has(q.gen.thinking_refusals, letter("c")) &&
            p.gen.thinking_refusals->tokens.size() == q.gen.thinking_refusals->tokens.size() &&
            p.gen.thinking_refusals->n_tokens == tok.n_tokens(),
        "  what a spent budget refuses, made at load, with tools offered and without: the vocabulary indexed, the rule "
        "asked one by one where it holds tokens free about <|message|> and <, not a letter " + err);
  // The reply's analysis cut at the budget's 8 tokens, the budget's <|end|> written; then the model's next header.
  std::vector<int32_t> stops = e.eos();
  std::sort(stops.begin(), stops.end());
  auto after_cut = [&](const PreparedRequest& on) {
    ThinkingBudget b(on.gen.thinking_open, on.gen.thinking_close, on.gen.thinking_refusals, on.gen.thinking_budget,
                     on.gen.thinking_inside, on.gen.prompt, stops);
    for (int32_t t : written("<|channel|>analysis<|message|>Need the weather in Paris")) {
      if (b.forced() >= 0) break;  // spent: the close next
      b.take(t, false);
    }
    if (b.forced() == close[0]) b.take(close[0], true);
    return b;
  };
  // How many of the tokens the budget allows, the model's choices one after another.
  auto fed = [](ThinkingBudget& b, const std::vector<int32_t>& tokens) {
    size_t n = 0;
    while (n < tokens.size() && b.allows(tokens[n])) b.take(tokens[n++], false);
    return n;
  };
  // What the request's parser reads of a reply whose analysis the budget cut, then `header` and a message.
  auto parsed = [&](const Request& r, const std::string& header) {
    PreparedRequest x;
    std::string reasoning, content, call, why;
    if (ready(e, s, r, &rc, &x, &why) && x.parser) {
      auto take = [&](const std::vector<OutputEvent>& ev) {
        for (const auto& o : ev)
          if (o.kind == OutputEvent::kReasoning) reasoning += o.text;
          else if (o.kind == OutputEvent::kContent) content += o.text;
          else if (o.kind == OutputEvent::kToolCall) call = o.call.name + " " + o.call.arguments.dump();
      };
      take(x.parser->feed("<|channel|>analysis<|message|>Need the<|end|>" + header +
                          "<|message|>{\"city\": \"Paris\"}<|call|>"));
      take(x.parser->finish());
    }
    return reasoning == "Need the" ? (!call.empty() && content.empty() ? "call " + call : "text " + content)
                                   : "thinking " + reasoning;
  };
  const std::string start = "<|start|>assistant", weather = " to=functions.get_weather";
  struct Form {
    std::string header;
    bool ends;  // with tools: final's, or a call
    bool call;
  };
  const std::vector<Form> forms = {
      {start + "<|channel|>final", true, false},
      {start + "<|channel|>commentary" + weather + " <|constrain|>json", true, true},
      {start + "<|channel|>commentary" + weather + " json", true, true},
      {start + "<|channel|>commentary" + weather, true, true},
      {start + weather + "<|channel|>commentary", true, true},
      {start + weather + "<|channel|>commentary json", true, true},
      {start + weather + "<|channel|>commentary<|constrain|>json", true, true},
      {start + weather, true, true},
      {start + "<|channel|>commentary json", false, false},
      {start + "<|channel|>commentary<|constrain|>json", false, false},
      {start + "<|channel|>commentary ", false, false},
      {start + "<|channel|>commentary", false, false},
      {start, false, false}};
  for (const Form& f : forms) {
    ThinkingBudget b = after_cut(p);
    const std::vector<int32_t> header = written(f.header);
    const size_t n = fed(b, header);  // first: MSVC builds a call's arguments right to left
    const bool to_message = b.allows(message), to_less = b.allows(less);
    const std::string read = parsed(rq, f.header);
    check(b.closed_early() && n == header.size() && to_message == f.ends && to_less == f.ends &&
              read.rfind(f.call ? "call get_weather {\"city\":\"Paris\"}" : "text {\"city\": \"Paris\"}", 0) == 0,
          "  tools offered, the analysis cut, \"" + f.header + "\": " +
              (f.ends ? "the model ends it" : "<|message|> refused, and the < that would begin to spell it") +
              " (<|message|> " + (to_message ? "allowed" : "refused") + ", < " + (to_less ? "allowed" : "refused") +
              "), the parser reading " + read);
  }
  // A recipient that is no function's after commentary: refused at its first letter (commentary ends only as a call).
  {
    ThinkingBudget b = after_cut(p);
    const std::vector<int32_t> header = written(start + "<|channel|>commentary to=user");
    const size_t n = fed(b, header);  // first: MSVC builds a call's arguments right to left
    check(n == written(start + "<|channel|>commentary to=").size() && n < header.size() && header[n] == letter("u") &&
              b.allows(letter("f")),
          "  tools offered, \"" + start + "<|channel|>commentary to=user\": refused at user's u, functions' f the "
          "model's");
  }
  for (const Form& f : forms) {
    ThinkingBudget b = after_cut(q);
    const std::vector<int32_t> header = written(f.header);
    const size_t n = fed(b, header);  // first: MSVC builds a call's arguments right to left
    const bool final = f.header == start + "<|channel|>final";
    const bool commentary = f.header.find("<|channel|>commentary") != std::string::npos;
    const size_t c = size_t(std::find(header.begin(), header.end(), channel[0]) - header.begin()) + 1;
    const bool where = commentary ? n == c : n == header.size() && b.allows(message) == final &&
                                                 b.allows(less) == final;
    const std::string read = parsed(no_tools, f.header);
    check(where && read.rfind("text ", 0) == 0,
          "  no tools, \"" + f.header + "\": " +
              (final ? "the model ends it" : commentary ? "refused at commentary's c" : "refused at its end") +
              ", the parser reading " + read);
  }
  // The stop tokens (the model file's <|return|>, harmony's <|call|>): refused until the reply's first message has
  // begun, the model's in it; <|end|> in a header is its text, the model's.
  {
    const int32_t ret = special("<|return|>")[0], call = special("<|call|>")[0];
    ThinkingBudget b = after_cut(q);
    const bool listed = std::binary_search(stops.begin(), stops.end(), ret) &&
                        std::binary_search(stops.begin(), stops.end(), call);
    const bool before = !b.allows(ret) && !b.allows(call) && b.allows(close[0]);
    const bool header = fed(b, written(start + "<|channel|>final")) == written(start + "<|channel|>final").size() &&
                        !b.allows(ret) && !b.allows(call) && b.allows(close[0]);
    const bool body = fed(b, {message}) == 1 && b.allows(ret) && b.allows(call) && b.allows(close[0]);
    check(listed && before && header && body,
          "  the analysis cut: <|return|> and <|call|> refused right after it and in final's header, the model's in "
          "final's message; <|end|> the model's throughout");
  }
  ThinkingBudget reopen = after_cut(p), answer = after_cut(q);
  const std::vector<int32_t> to_channel = written(start + "<|channel|>");
  check(fed(reopen, to_channel) == to_channel.size() && !reopen.allows(letter("a")) && reopen.allows(letter("c")) &&
            reopen.allows(letter("f")) && fed(answer, to_channel) == to_channel.size() && !answer.allows(letter("a")) &&
            !answer.allows(letter("c")) && answer.allows(letter("f")),
        "  the analysis cut: analysis refused at the next header's channel, commentary too with no tools, final the "
        "model's");
  Request none = rq;
  none.thinking_budget = -1;
  check(ready(e, s, none, &rc, &p, &err) && p.gen.thinking_budget == -1 && p.gen.thinking_open.empty() &&
            p.gen.thinking_close.empty() && !p.gen.thinking_refusals,
        "no budget: no markers " + err);
  Session so(&opened);
  check(so.init(&err), "a session on the template that opens analysis " + err);
  check(ready(opened, so, rq, &rc, &p, &err) && rc.in_reasoning && p.gen.thinking_inside && p.parser,
        "a generation prompt that leaves an analysis message open: the reply starts inside the section " + err);
  std::string reasoning, content, call;
  auto take = [&](const std::vector<OutputEvent>& ev) {
    for (const auto& x : ev) {
      if (x.kind == OutputEvent::kReasoning) reasoning += x.text;
      else if (x.kind == OutputEvent::kContent) content += x.text;
      else if (x.kind == OutputEvent::kToolCall) call = x.call.name + " " + x.call.arguments.dump();
    }
  };
  if (p.parser) {
    take(p.parser->feed("Need the weat<|end|><|start|>assistant<|channel|>commentary to=functions.get_weather "
                        "<|constrain|>json<|message|>{\"city\": \"Paris\"}<|call|>"));
    take(p.parser->finish());
  }
  check(reasoning == "Need the weat" && content.empty() && call == "get_weather {\"city\":\"Paris\"}",
        "  its parser reads the reply from inside the analysis, a budget's cut, then the model's tool call (\"" +
            reasoning + "\", \"" + content + "\", " + call + ")");
}

// Where a reply ends on the tiny gpt-oss, whose file names <|return|> as its end of sequence and <|call|> nowhere: the
// file's stop tokens, and harmony's two reply ends (interfaces::Chat::stop_tokens) where the template loaded is
// harmony's; under a template of another format the file's alone, <|call|> no end there.  A copy of the file that names
// <|endoftext|> in place of <|return|>: under the other format's template neither <|return|> nor <|call|> ends a reply
// (a vocabulary that holds harmony's tokens ends no other format's replies at them), under harmony's both do.
void format_stops(const std::string& model) {
  const std::string harmony =
      "{% for m in messages %}<|start|>{{ m.role }}{% if m.role == 'assistant' %}<|channel|>final{% endif %}"
      "<|message|>{{ m.content }}<|end|>{% endfor %}{% if add_generation_prompt %}<|start|>assistant{% endif %}";
  const std::string other = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"
                            "{% if add_generation_prompt %}assistant:{% endif %}";
  struct Load {
    std::string format;
    std::vector<int32_t> stops, file_stops;  // sorted
    int32_t ret = -1, call = -1, text_end = -1;
  };
  auto load = [](const std::string& path, const std::string& tmpl) {
    EngineOptions o;
    o.backend = "cpu_ref";
    o.max_ctx = 512;
    o.speculative = false;
    o.chat_template = tmpl;
    Engine e;
    std::string err;
    Load l;
    if (!e.load(path, o, &err)) return check(false, "load " + path + ": " + err), l;
    l.format = e.chat().format();
    l.stops = e.eos();
    l.file_stops = e.model_file().eos_ids();
    std::sort(l.stops.begin(), l.stops.end());
    std::sort(l.file_stops.begin(), l.file_stops.end());
    const Tokenizer& tok = e.tokenizer();
    auto special = [&](const char* text) {
      const int32_t id = tok.added_id(text);
      return tok.special(id) ? id : -1;
    };
    l.ret = special("<|return|>"), l.call = special("<|call|>"), l.text_end = special("<|endoftext|>");
    return l;
  };
  auto stops_at = [](const Load& l, int32_t id) { return std::binary_search(l.stops.begin(), l.stops.end(), id); };
  const Load h = load(model, harmony), p = load(model, other);
  check(h.format == "harmony" && p.format == "plain" && h.ret >= 0 && h.call >= 0 && h.text_end >= 0,
        "the tiny gpt-oss under harmony's template and under another format's (" + h.format + ", " + p.format +
            "), <|return|>, <|call|> and <|endoftext|> special tokens of its vocabulary");
  check(h.file_stops == p.file_stops &&
            std::binary_search(h.file_stops.begin(), h.file_stops.end(), h.ret) &&
            !std::binary_search(h.file_stops.begin(), h.file_stops.end(), h.call),
        "  the model file's stop tokens: <|return|>, which it names, not <|call|>");
  std::vector<int32_t> with_formats = h.file_stops;
  with_formats.push_back(h.call);
  std::sort(with_formats.begin(), with_formats.end());
  check(h.stops == with_formats && p.stops == p.file_stops && !stops_at(p, h.call),
        "  harmony's template: the file's stop tokens and <|call|>; another format's: the file's alone, <|call|> no "
        "end of its replies");
  // The copy: tokenizer.ggml.eos_token_id (a uint32 after its key's type) <|endoftext|>'s id.
  std::ifstream in(model, std::ios::binary);
  std::vector<char> bytes{std::istreambuf_iterator<char>(in), {}};
  const std::string key = "tokenizer.ggml.eos_token_id";
  const auto at = std::search(bytes.begin(), bytes.end(), key.begin(), key.end());
  uint32_t type = 0, value = 0;
  if (at != bytes.end() && size_t(bytes.end() - at) >= key.size() + 8) {
    std::memcpy(&type, &*at + key.size(), 4);
    std::memcpy(&value, &*at + key.size() + 4, 4);
  }
  const bool names_return = type == 4 && h.ret >= 0 && value == uint32_t(h.ret) && h.text_end >= 0;
  check(names_return, "the tiny gpt-oss names <|return|> as tokenizer.ggml.eos_token_id, a uint32");
  if (!names_return) return;
  const uint32_t text_end = uint32_t(h.text_end);
  std::memcpy(&*at + key.size() + 4, &text_end, 4);
  const std::filesystem::path copy = std::filesystem::temp_directory_path() /
                                     ("flyx-request-test-stops-" + std::to_string(os::process_id()) + ".gguf");
  std::ofstream(copy, std::ios::binary).write(bytes.data(), std::streamsize(bytes.size()));
  const Load hc = load(copy.string(), harmony), pc = load(copy.string(), other);
  std::error_code ec;
  std::filesystem::remove(copy, ec);
  check(pc.format == "plain" && !pc.stops.empty() && pc.stops == pc.file_stops && !stops_at(pc, pc.ret) &&
            !stops_at(pc, pc.call) && stops_at(pc, pc.text_end),
        "a copy that names <|endoftext|> as its end: another format's replies end at neither <|return|> nor <|call|>");
  check(hc.format == "harmony" && stops_at(hc, hc.ret) && stops_at(hc, hc.call) && stops_at(hc, hc.text_end),
        "  harmony's at both, and at the file's <|endoftext|>");
}

// A reply asked to think (Request::thinking_required: Anthropic's thinking.type "enabled"): rendered where the format
// has thinking (Qwen3.5's template), refused where its replies have none (a template that writes no thinking markers),
// the request's fault, before anything runs: render_request is the step the server takes as a request arrives, and
// count_tokens takes it too.  Not asked: rendered either way.
void thinking_required(Engine& thinks, const std::string& model) {
  EngineOptions o;
  o.backend = "cpu_ref";
  o.max_ctx = 512;
  o.speculative = false;
  o.chat_template = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"
                    "{% if add_generation_prompt %}assistant:{% endif %}";
  Engine plain;
  std::string err;
  if (!plain.load(model, o, &err)) return check(false, "load " + model + " with a template without thinking: " + err);
  check(std::string(plain.chat().format()) == "plain", "a template without thinking markers: the plain format");
  Request rq;
  rq.messages = {msg("user", "Think it over.")};
  rq.thinking_required = true;
  RenderedChat rc;
  check(render_request(thinks.chat(), thinks.tokenizer(), rq, &rc, &err) && !rc.text.empty(),
        "thinking asked of Qwen3.5's template: rendered " + err);
  std::string why;
  const bool refused = !render_request(plain.chat(), plain.tokenizer(), rq, &rc, &why);
  check(refused && why == "thinking: this model's chat template has no thinking markers this build reads (plain): "
                          "thinking cannot be enabled",
        "thinking asked of a template without thinking: refused before anything runs (" + why + ")");
  rq.thinking_required = false;
  check(render_request(plain.chat(), plain.tokenizer(), rq, &rc, &err) && !rc.text.empty(),
        "  not asked: rendered " + err);
}

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc < 3) {
    std::fprintf(stderr, "usage: request_test MODEL.flyx TEMPLATE.jinja [PREFIXED.flyx [HARMONY.gguf]]\n");
    return 2;
  }
  std::ifstream f(argv[2], std::ios::binary);
  EngineOptions o;
  o.backend = "cpu_ref";
  o.max_ctx = 512;
  o.prefill_chunk = 32;
  o.speculative = false;
  o.chat_template.assign(std::istreambuf_iterator<char>(f), {});
  Engine e;
  std::string err;
  if (o.chat_template.empty() || !e.load(argv[1], o, &err)) {
    std::printf("load failed: %s\n", err.c_str());
    return 1;
  }
  Session s(&e);
  if (!s.init(&err)) {
    std::printf("session: %s\n", err.c_str());
    return 1;
  }
  const auto& tok = e.tokenizer();
  check_leading_instructions(e);

  // A question: the template's rendering as tokens, a checkpoint where the
  // question ends (kept through what follows), the reply split by a parser.
  Request ask;
  ask.messages = {msg("system", "Be brief."), msg("user", "What is the weather in Paris?")};
  ask.gen.max_new_tokens = 4;
  RenderedChat rc;
  PreparedRequest p;
  check(ready(e, s, ask, &rc, &p, &err), "a chat request is made ready " + err);
  check(!p.gen.prompt.empty() && p.gen.prompt == tok.encode(rc.text, &rc.literal),
        "its prompt is the rendered text as tokens (" + std::to_string(p.gen.prompt.size()) + ")");
  check(!p.gen.checkpoints.empty() && p.gen.keep_checkpoint == p.gen.checkpoints.back() &&
            p.gen.keep_checkpoint < static_cast<int>(p.gen.prompt.size()),
        "a question's end is a checkpoint, and the one kept");
  check(p.gen.system_end > 0 && p.gen.cache_prefixes.empty(),
        "a plain chat keeps its system prefix without requesting periodic cache checkpoints");
  check(p.parser && !p.grammar && !p.gen.grammar && p.unconstrained.empty(),
        "no tools: a parser for the reply, no grammar");
  check(p.gen.max_new_tokens == 4, "the request's limits pass through");

  // The next question, once the session has answered this one: its prompt
  // still starts with the tokens up to the kept checkpoint (the template
  // writes the earlier turn differently from there on), and its own end is
  // the checkpoint kept from now on.
  GenerateResult res;
  std::string shown;
  const bool ran = generate(s, p.gen, [&](std::string_view text, const int32_t*, int) {
    shown += text;
    return true;
  }, &res, &err) == 0;
  check(ran, "the prepared request generates " + err);
  Request next = ask;
  next.messages.push_back(msg("assistant", shown));
  next.messages.push_back(msg("user", "And in Rome?"));
  RenderedChat rc2;
  PreparedRequest p2;
  check(ready(e, s, next, &rc2, &p2, &err), "the next question is made ready " + err);
  check(static_cast<int>(p2.gen.prompt.size()) > p.gen.keep_checkpoint &&
            std::equal(p.gen.prompt.begin(), p.gen.prompt.begin() + p.gen.keep_checkpoint, p2.gen.prompt.begin()),
        "its prompt starts with the first one's tokens up to the kept checkpoint");
  check(!p2.gen.checkpoints.empty() && p2.gen.keep_checkpoint == p2.gen.checkpoints.back() &&
            p2.gen.keep_checkpoint > p.gen.keep_checkpoint,
        "the new question's end is the checkpoint kept");

  // A thinking budget: the format's markers (<think>, </think>), nothing for a spent budget to refuse (a <think>
  // opened again is closed at once); a budget of 0 is the request's fault, nothing made ready.
  Request budgeted = ask;
  budgeted.thinking_budget = 1;
  check(ready(e, s, budgeted, &rc, &p, &err) && p.gen.thinking_budget == 1 && !p.gen.thinking_open.empty() &&
            !p.gen.thinking_close.empty() && !p.gen.thinking_refusals,
        "a thinking budget of 1: the markers <think> and </think>, nothing refused once it is spent " + err);
  budgeted.thinking_budget = 0;
  std::string why;
  const bool zero_ready = ready(e, s, budgeted, &rc, &p, &why);  // first: MSVC builds a call's arguments right to left
  check(!zero_ready && p.invalid && why == kZeroThinkingBudget,
        "a thinking budget of 0: refused, the request's fault (" + why + ")");

  // Tool results are not a question: checkpoints, none of them kept.
  Request tool_turn = ask;
  ChatMessage call = msg("assistant", "");
  call.tool_calls.push_back({"call_1", "get_weather", ojson{{"city", "Paris"}}});
  ChatMessage result = msg("tool", "18 C, sunny");
  result.tool_call_id = "call_1";
  tool_turn.messages.push_back(call);
  tool_turn.messages.push_back(result);
  tool_turn.tools = {ojson::parse(kWeather)};
  check(ready(e, s, tool_turn, &rc, &p, &err), "a tool turn is made ready " + err);
  check(!p.gen.checkpoints.empty() && p.gen.keep_checkpoint == -1, "a tool turn keeps no checkpoint of its own");
  check(p.grammar && p.gen.grammar == p.grammar.get(), "tools: the reply has a grammar");

  // A reply that must call a tool; text as it comes when the output is not split.
  Request must = ask;
  must.tools = {ojson::parse(kWeather)};
  must.rules.tools = ReplyRules::kRequired;
  must.split_output = false;
  check(ready(e, s, must, &rc, &p, &err) && p.grammar && !p.parser,
        "tool_choice required: a grammar; output not split: no parser " + err);
  // A call forced to a function the request does not offer, or required of a request with no tools, on a format
  // whose grammars hold tool calls: the request's own fault, refused as that.
  Request unknown = must;
  unknown.rules.tools = ReplyRules::kForced;
  unknown.rules.forced = "get_time";
  const bool refused_unknown = !ready(e, s, unknown, &rc, &p, &err);  // before the message reads err
  check(refused_unknown && p.invalid && !p.grammar &&
            err == "tool_choice names the function 'get_time', which is not among the tools",
        "a call forced to a function not among the tools: refused, the request's fault (" + err + ")");
  Request toolless = must;
  toolless.tools.clear();
  const bool refused_toolless = !ready(e, s, toolless, &rc, &p, &err);
  check(refused_toolless && p.invalid && !p.grammar &&
            err == "tool_choice requires a tool call, but no tools are given",
        "a call required with no tools: refused, the request's fault (" + err + ")");
  Request forced_toolless = unknown;  // the forced function checked first, as rules_from_openai checks it
  forced_toolless.tools.clear();
  const bool refused_forced_toolless = !ready(e, s, forced_toolless, &rc, &p, &err);
  check(refused_forced_toolless && p.invalid &&
            err == "tool_choice names the function 'get_time', which is not among the tools",
        "a call forced with no tools: refused for the function it names (" + err + ")");
  Request no_function = must;  // tools, none of them a function
  no_function.tools = {ojson::parse(R"({"type": "web_search"})")};
  const bool refused_no_function = !ready(e, s, no_function, &rc, &p, &err);
  check(refused_no_function && p.invalid && !p.grammar &&
            err == "tool_choice requires a tool call, but none of the tools is a function",
        "a call required of tools none of which is a function: refused, the request's fault (" + err + ")");
  // A call required, or forced, together with a JSON answer: a reply is one or the other, refused, the request's
  // fault, before the format is asked; tool_choice auto with a JSON answer has the grammar of either.
  for (const auto choice : {ReplyRules::kRequired, ReplyRules::kForced}) {
    Request both = must;
    both.rules.tools = choice;
    both.rules.forced = "get_weather";
    both.rules.json = true;
    both.rules.schema = ojson{{"type", "object"}};
    std::string why;
    const bool refused_both = !ready(e, s, both, &rc, &p, &why);
    check(refused_both && p.invalid && !p.grammar &&
              why == "a tool call required by tool_choice cannot be combined with a JSON answer",
          std::string("a call ") + (choice == ReplyRules::kRequired ? "required" : "forced") +
              " with a JSON answer: refused, the request's fault (" + why + ")");
  }
  Request either = must;
  either.rules.tools = ReplyRules::kAuto;
  either.rules.json = true;
  either.rules.schema = ojson{{"type", "object"}};
  check(ready(e, s, either, &rc, &p, &err) && p.grammar, "tool_choice auto with a JSON answer: a grammar " + err);
  Request server = either;  // none of the tools a function (a server tool's shape): the JSON answer's grammar
  server.tools = {ojson::parse(R"({"type": "web_search"})")};
  check(ready(e, s, server, &rc, &p, &err) && !p.invalid && p.grammar,
        "tool_choice auto with a JSON answer, none of the tools a function: the answer's grammar " + err);

  // The grammar compiled ahead (warm_request, the server's HTTP thread): the session's step finds it kept.  A tool
  // set not seen before compiles there.
  Request warm = must;
  warm.tools = {ojson::parse(kSearch)};
  check(render_request(e.chat(), e.tokenizer(), warm, &rc, &err), "a request with another tool renders " + err);
  const GrammarWarmup first = warm_request(e, warm, rc);
  check(!first.cached && first.ms >= 0, "a cold tool set records the first lookup, before admission");
  check(warm_request(e, warm, rc).cached, "the same tool set is warm on the next submission");
  check(prepare_request(e, s, warm, rc, &p, &err) && p.grammar && p.grammar_cached,
        "a request made warm ahead: its grammar was kept " + err);
  Request cold = must;
  cold.tools = {ojson::parse(kWeather), ojson::parse(kSearch)};
  Request prefill = cold;
  prefill.rules.tools = ReplyRules::kAuto;
  prefill.gen.prefill_only = true;
  check(render_request(e.chat(), e.tokenizer(), prefill, &rc, &err), "a prewarm with optional tools renders " + err);
  warm_request(e, prefill, rc);
  check(prepare_request(e, s, prefill, rc, &p, &err) && !p.grammar && !p.parser,
        "a prewarm uses no reply grammar or parser " + err);
  prefill.gen.prefill_only = false;
  check(prepare_request(e, s, prefill, rc, &p, &err) && p.grammar && p.grammar_cached,
        "the next reply with the same optional tools uses the prewarmed grammar " + err);
  check(ready(e, s, cold, &rc, &p, &err) && p.grammar && !p.grammar_cached,
        "a tool set not seen before: compiled when made ready " + err);

  // Cache hints describe the normalized messages but cannot contribute a byte to the model's input.
  Request marked;
  const ojson wire = ojson::parse(R"({"system":[{"type":"text","text":"Stable instructions.","cache_control":{"type":"ephemeral"}}],
      "tools":[{"name":"first_protocol_tool","input_schema":{"type":"object"},"cache_control":{"type":"ephemeral"}},
               {"name":"second_protocol_tool","input_schema":{"type":"object"}}],
      "messages":[{"role":"user","content":[{"type":"text","text":"Stable question. ","cache_control":{"type":"ephemeral"}},
                                           {"type":"text","text":"Changing suffix."}]}]})");
  check(chat_from_anthropic(wire, &marked.messages, &marked.tools, &err, false, nullptr, &marked.cache_points) &&
            marked.cache_points.size() == 3,
        "Anthropic system, tool and partial user block breakpoints are recognized");
  RenderedChat marked_rc, plain_rc;
  check(render_request(e.chat(), e.tokenizer(), marked, &marked_rc, &err), "marked input renders " + err);
  marked.cache_points.clear();
  check(render_request(e.chat(), e.tokenizer(), marked, &plain_rc, &err) && plain_rc.text == marked_rc.text &&
            tok.encode(plain_rc.text, &plain_rc.literal) == tok.encode(marked_rc.text, &marked_rc.literal),
        "a breakpoint leaves rendering and special-token handling unchanged");
  auto anchored_before = [&](const std::string& before, const std::string& after) {
    const size_t begin = marked_rc.text.find(before), end = marked_rc.text.find(after);
    return begin < end && end != std::string::npos &&
           std::any_of(marked_rc.cache_prefixes.begin(), marked_rc.cache_prefixes.end(),
                       [&](size_t p) { return begin + before.size() <= p && p <= end; });
  };
  check(anchored_before("first_protocol_tool", "second_protocol_tool") &&
            anchored_before("Stable question.", "Changing suffix.") && marked_rc.system_end > 0,
        "tool and partial text anchors fall before the editable suffix in the rendered template");

  // Raw text and tokens: no template, no checkpoints, no grammar, no parser.
  Request raw;
  raw.chat = false;
  raw.text = "The capital of France is";
  Session s2(&e);
  s2.init(&err);
  check(ready(e, s2, raw, &rc, &p, &err) && p.gen.prompt == tok.encode(raw.text) && p.gen.checkpoints.empty() &&
            p.gen.keep_checkpoint == -1 && !p.grammar && !p.parser,
        "raw text: its tokens and nothing else " + err);
  // Text that continues what the session has shown: the history keeps the
  // tokens it was generated as, and only the rest is encoded.
  raw.gen.max_new_tokens = 4;
  check(ready(e, s2, raw, &rc, &p, &err) && generate(s2, p.gen, TextSink(), &res, &err) == 0,
        "the raw prompt generates " + err);
  Request more = raw;
  more.text = s2.history_text() + " and";
  check(ready(e, s2, more, &rc, &p, &err) && p.tokenized == "history kept its tokens" &&
            p.gen.prompt.size() > s2.history().size() &&
            std::equal(s2.history().begin(), s2.history().end(), p.gen.prompt.begin()),
        "text that continues the session keeps the session's tokens");
  Request ids;
  ids.chat = false;
  ids.tokens = {5, 6, 7, 8};
  check(ready(e, s, ids, &rc, &p, &err) && p.gen.prompt == ids.tokens && rc.text.empty(),
        "tokens: passed through " + err);
  Request empty;
  empty.chat = false;
  check(!ready(e, s, empty, &rc, &p, &err) && err == "empty prompt", "no prompt at all is refused");
  check_logprobs_validation(e, s);
  results_without_output(e, s);
  check(tok.prefix().empty(), "a tokenizer without a post-processor's tokens: no prefix (raw text as it is, above)");
  if (argc > 3) raw_prompt_after_prefix(argv[3]);
  if (argc > 4) harmony_budget(argv[4]);
  if (argc > 4) format_stops(argv[4]);
  no_grammar_format(argv[1]);
  thinking_required(e, argv[1]);
  special_spelling_across_modes(e);

  // Rewriting an early block invalidates its suffix, but we can resume from the natural prefill pass
  // before its breakpoint. The edited request must yield the same tokens as a cold run.
  GenerateRequest edited;
  edited.prompt.assign(221, 27);
  edited.max_new_tokens = 4;
  edited.ignore_eos = true;
  edited.cache_prefixes = {95};
  err.clear();
  check(generate(s, edited, {}, &res, &err) == 0, "prompt with an early breakpoint generates " + err);
  edited.prompt[97] = 31;
  check(generate(s, edited, {}, &res, &err) == 0 && res.usage.reused_tokens == 64,
        "edited block reuses the last completed 32-token pass before its breakpoint");
  check(generate(s2, edited, {}, &res, &err) == 0 && s2.history() == s.history(),
        "restored early prefix and cold execution generate identical tokens");

  // A parked tool turn has both the question and the later end of the prompt. A single RAM piece
  // holds either checkpoint; an edit between them must still be able to return to the question.
  GenerateRequest tool_loop;
  tool_loop.prompt.assign(352, 29);
  tool_loop.max_new_tokens = 1;
  tool_loop.checkpoints = {288};
  tool_loop.keep_checkpoint = 288;
  SnapshotStore small(SnapshotStore::kPieceBytes);
  check(generate(s, tool_loop, {}, &res, &err) == 0 && s.save_to(small, &err) > 288,
        "the tool turn has a checkpoint beyond its protected question");
  tool_loop.prompt[310] = 31;
  const auto* question = small.find(tool_loop.prompt, tool_loop.prompt.size(), 0);
  check(small.size() == 1 && question && question->prefix.size() == 288,
        "when only one checkpoint fits in RAM the protected question survives");

  // A broken last segment can be discovered by the backend only after restoring its parent.
  // A fresh restore from that parent, or from zero if the parent is broken, must give the cold tokens.
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("flyx-request-test-" + std::to_string(os::process_id()));
  for (bool break_parent : {false, true}) {
    SnapshotStore disk(0, 4096);
    const auto utf8 = dir.u8string();
    bool ok = disk.set_disk({utf8.begin(), utf8.end()}, 32u << 20, &err);
    s2.reset_after_error();
    s2.set_store(&disk);
    GenerateRequest stored;
    stored.prompt.assign(352, 33);
    stored.cache_prefixes = {272};
    stored.max_new_tokens = 2;
    stored.ignore_eos = true;
    ok = ok && generate(s2, stored, {}, &res, &err) == 0 && s2.save_to(disk, &err) >= 352;
    disk.settle();
    stored.prompt.push_back(34);
    const auto* tail = disk.find(stored.prompt, stored.prompt.size() - 1, 0);
    const auto* parent = tail && tail->parent ? disk.find(stored.prompt, tail->prefix.size() - 1, 0) : nullptr;
    ok = ok && parent && !parent->parent && parent->disk_id == tail->parent;
    const int expected = ok && !break_parent ? static_cast<int>(parent->prefix.size()) : 0;
    if (ok) {
      const auto& path = (break_parent ? parent : tail)->file;
      std::fstream file(fs::path(std::u8string(path.begin(), path.end())),
                        std::ios::binary | std::ios::in | std::ios::out);
      file.put('!');
      ok = file.good();
    }
    s2.reset_after_error();
    s.reset_after_error();
    ok = ok && generate(s, stored, {}, &res, &err) == 0 && generate(s2, stored, {}, &res, &err) == 0;
    check(ok && res.usage.reused_tokens == expected && res.reuse.find("incomplete snapshot") != std::string::npos &&
              s.history() == s2.history(), break_parent ? "a damaged root checkpoint reproduces cold output" :
              "a damaged child checkpoint resumes from its parent and reproduces cold output");
    s2.set_store(nullptr);
  }
  fs::remove(dir);

  return flyx::test::finish("request_test");
}
