// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// flyx run and flyx chat: one reply, and a conversation.
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <utility>
#include <vector>

#include "apps/common/numbers.h"
#include "apps/common/sampling_defaults.h"
#include "apps/flyx-cli/commands.h"
#include "core/os/path.h"

namespace flyx::cli {
namespace {

// What the reply cost, on stderr.
void report(const Engine& e, const GenerateResult& res) {
  const flyx_usage& u = res.usage;
  // The tokens the model chose, its stop token among them (GenerateResult::output_tokens): the first with the prefill,
  // the others from the rounds, which the rate and the tokens a round count, as the server's request log does.
  const int out = res.output_tokens();
  const double tps = apps::decode_rate(out, u.decode_ms);
  double acc = u.rounds && out > 1 ? double(out - 1) / u.rounds : 0;
  // Which drafter drafted how many rounds, when there are several, and the lookup rounds.
  std::string by;
  if (e.model().drafters() > 1)
    for (size_t d = 0; d < res.drafter_rounds.size(); ++d)
      by += std::string(by.empty() ? " | " : ", ") + e.model().drafter_name(int(d)) + " " +
            std::to_string(res.drafter_rounds[d]);
  if (res.lookup_rounds > 0) by += std::string(by.empty() ? " | " : ", ") + "lookup " + std::to_string(res.lookup_rounds);
  std::fprintf(stderr,
               "\n[prompt %d (reused %d) | prefill %.1f ms | %d tokens in %.1f ms = %.1f tok/s | %d rounds, %.2f "
               "tokens/round, %.1f drafts/round%s | finish %d]\n",
               u.prompt_tokens, u.reused_tokens, u.prefill_ms, out, u.decode_ms, tps, u.rounds, acc,
               u.rounds ? double(u.drafted) / u.rounds : 0.0, by.c_str(), u.finish_reason);
}

// The user's message of `flyx run --image`: the images, then the prompt.
bool message_with_images(const Args& a, ChatMessage* m, std::string* err) {
  *m = msg("user", a.prompt);
  for (const std::string& path : a.images) {
    interfaces::ImageInput image;
    if (!vision::load_image_file(path, &image, err)) return false;
    m->parts.push_back(
        interfaces::ContentPart::make_image(std::make_shared<const interfaces::ImageInput>(std::move(image))));
  }
  if (!a.prompt.empty()) m->parts.push_back(interfaces::ContentPart::make_text(a.prompt));
  return true;
}

// --rounds FILE: every result the device gave, a JSON line each.  `which`: the round each was (Engine::round_name's
// index; -1 a lookup round, -2 the prefill).
int write_rounds(const Engine& e, const std::vector<flyx_round_result>& trace, const std::vector<int>& which,
                 const std::string& file) {
  std::ofstream f(os::to_path(file));
  for (size_t k = 0; k < trace.size(); ++k) {
    const flyx_round_result& r = trace[k];
    const int w = k < which.size() ? which[k] : -3;
    const std::string round = w >= 0 ? e.round_name(size_t(w)) : w == -1 ? "lookup" : w == -2 ? "prefill" : "?";
    nlohmann::json row{{"position", r.position}, {"tokens", r.n_tokens}, {"drafts", r.n_drafts},
                       {"accepted", r.n_accepted}, {"round", round}};
    const int nc = std::min(r.n_drafts, FLYX_MAX_ROWS);
    if (nc > 0 && r.draft_prob[0] > 0.f) {
      row["prob"] = std::vector<float>(r.draft_prob, r.draft_prob + nc);
      row["margin"] = std::vector<float>(r.draft_margin, r.draft_margin + nc);
    }
    f << row.dump() << "\n";
  }
  return f ? 0 : fail("cannot write " + file);
}

// A reply printed as it comes, and kept as the next turn's history needs it: thinking apart from the answer.
class ShownReply {
 public:
  void show(const std::vector<OutputEvent>& events) {
    for (const OutputEvent& ev : events) {
      const bool reasoning = ev.kind == OutputEvent::kReasoning;
      if (!reasoning && ev.kind != OutputEvent::kContent) continue;  // no tools are offered here
      if (thinking_ && !reasoning) print("\n</think>\n\n");
      thinking_ = reasoning;
      if (reasoning) reply_.reasoning = reply_.reasoning.value_or("") + ev.text;
      else reply_.content += ev.text;
      print(ev.text);
    }
  }
  const ChatMessage& message() const { return reply_; }

 private:
  ChatMessage reply_ = msg("assistant", "");
  bool thinking_ = false;
};

}  // namespace

int cmd_run(const Args& a) {
  std::string err;
  Request rq;
  rq.chat = a.chat || !a.images.empty();
  rq.split_output = false;  // the reply as the model wrote it, thinking included
  if (rq.chat) {
    ChatMessage user = msg("user", a.prompt);
    if (!a.images.empty() && !message_with_images(a, &user, &err)) return fail(err);
    rq.messages = {std::move(user)};
  } else {
    rq.text = a.prompt;
  }
  rq.chat_options = a.chat_options;
  rq.gen.max_new_tokens = a.n;
  rq.gen.ignore_eos = a.ignore_eos;
  rq.gen.sampling = a.sampling;

  auto e = load(a);
  Session s(e.get());
  if (!s.init(&err)) return fail(err);
  PreparedRequest p = prepare(*e, s, rq, false);
  p.gen.on_prefill = prefill_progress();
  const TextSink sink = [](std::string_view text, const int32_t*, int) { return print(text), true; };
  std::vector<flyx_round_result> trace;
  std::vector<int> which;
  if (!a.rounds.empty()) s.trace = &trace, s.trace_rounds = &which;
  GenerateResult res;
  if (generate(s, p.gen, sink, &res, &err) != 0) return fail(err);
  s.trace = nullptr;
  s.trace_rounds = nullptr;
  report(*e, res);
  return a.rounds.empty() ? 0 : write_rounds(*e, trace, which, a.rounds);
}

int cmd_chat(const Args& a) {
  auto e = load(a);
  const auto defaults = apps::sampling_defaults(e->model_file().header(), a.sampling_overrides);
  std::fprintf(stderr, "sampling_defaults %s\n", defaults.log_text().c_str());
  const auto mode = a.chat_options.enable_thinking ? apps::SamplingMode::Thinking : apps::SamplingMode::NonThinking;
  Request rq;
  rq.chat_options = a.chat_options;
  rq.gen.max_new_tokens = a.n;
  rq.gen.sampling = defaults.get(mode).params();
  a.sampling_overrides.apply_controls(&rq.gen.sampling);
  Session s(e.get());
  std::string err, line;
  if (!s.init(&err)) return fail(err);
  std::fprintf(stderr, "(empty line to quit)\n");
  while (std::fprintf(stdout, "\n> "), std::fflush(stdout), std::getline(std::cin, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) break;
    rq.messages.push_back(msg("user", line));
    PreparedRequest p = prepare(*e, s, rq, true);
    p.gen.on_prefill = prefill_progress();
    ShownReply reply;
    const TextSink sink = [&](std::string_view text, const int32_t*, int) {
      if (p.parser) reply.show(p.parser->feed(text));
      else reply.show({{OutputEvent::kContent, std::string(text), {}}});
      return true;
    };
    GenerateResult res;
    if (generate(s, p.gen, sink, &res, &err) != 0) return fail(err);
    if (p.parser) reply.show(p.parser->finish());
    report(*e, res);
    rq.messages.push_back(reply.message());
  }
  return 0;
}

}  // namespace flyx::cli
