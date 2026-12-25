// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The chat side of a model file (core/interfaces/chat.h): its template, and the
// chat format that template belongs to. The
// template is the single source: a file converted before this existed, or a
// template given at load, is recognised the same way.
//   * A template that is byte for byte one a family's renderer is written
//     for: that family (its renderer and its replies).
//   * Otherwise the replies are recognised from the template's own text, the
//     way llama.cpp recognises chat formats (docs/prior-art.md), and the
//     Jinja engine renders.
#include <string>

#include "core/interfaces/chat.h"
#include "core/modelfile/modelfile.h"
#include "models/formats/family.h"
#include "models/formats/gemma4.h"
#include "models/formats/harmony.h"
#include "models/formats/inkling2.h"
#include "models/formats/mistral.h"
#include "models/formats/muse_glimmer.h"
#include "models/formats/parse_util.h"
#include "models/formats/qwen35.h"
#include "models/formats/tags.h"

namespace flyx::models::formats {
namespace {

// The formats with a renderer of their own.
const Family* const kFamilies[] = {&kQwen35};

// Text as generated, nothing held back or renamed.
class PlainParser : public interfaces::OutputParser {
 public:
  std::vector<OutputEvent> feed(std::string_view text) override {
    if (text.empty()) return {};
    return {{OutputEvent::kContent, std::string(text), {}}};
  }
  std::vector<OutputEvent> finish() override { return {}; }
  int tool_calls() const override { return 0; }
};

class Chat : public interfaces::Chat {
 public:
  Chat(std::string source, ojson tokens) : source_(std::move(source)), tokens_(std::move(tokens)) {
    const uint64_t hash = fnv1a64(source_);
    for (const Family* f : kFamilies)
      if (f->template_size == source_.size() && f->template_hash == hash) family_ = f;
    if (family_) {
      format_ = family_->name;
      syntax_ = family_->replies;
      return;
    }
    if (is_inkling2_template(source_)) {
      format_ = "inkling2";
      inkling2_ = true;
      inkling2_tools_ = has(source_, "<|content_invoke_tool_json|>");
      return;
    }
    if (is_harmony_template(source_)) {  // gpt-oss: tools are messages to functions.NAME
      format_ = "harmony";
      harmony_ = true;
      return;
    }
    if (is_muse_glimmer_template(source_)) {  // Muse Glimmer: messages to self, commentary, user or a tool
      format_ = "muse_glimmer";
      muse_ = true;
      return;
    }
    if (is_gemma4_template(source_)) {  // Gemma 4: <|channel>thought..<channel|>, <|tool_call>call:NAME{..}<tool_call|>
      format_ = "gemma4";
      gemma4_ = true;
      syntax_ = kGemma4Syntax;
      return;
    }
    if (is_mistral_template(source_)) {  // Mistral's: [THINK]..[/THINK], [TOOL_CALLS]NAME[ARGS]{..}
      format_ = "mistral";
      mistral_ = true;
      syntax_ = kMistralSyntax;
      return;
    }
    // Tool calls written as XML: Qwen3.5, Qwen3-Coder (llama.cpp's test, chat.cpp "Qwen3-Coder").
    if (has(source_, "<tool_call>") && has(source_, "<function=") && has(source_, "<parameter=")) {
      format_ = "qwen3_coder";
      syntax_.calls = read_xml_call;
      syntax_.written = &kXmlCallSyntax;
    } else if (has(source_, "<tool_call>") && has(source_, "</tool_call>")) {  // JSON calls: Qwen3, Qwen2.5
      format_ = "hermes";
      syntax_.calls = read_json_call;
      syntax_.written = &kJsonCallSyntax;
    }
    syntax_.thinking = has(source_, "<think>") && has(source_, "</think>");
  }

  const std::string& template_source() const override { return source_; }
  const ojson& template_tokens() const override { return tokens_; }
  const char* format() const override { return format_; }
  bool reads_tool_calls() const override {
    return harmony_ || muse_ || gemma4_ || mistral_ || (inkling2_ ? inkling2_tools_ : (syntax_.calls != nullptr));
  }

  bool opens_reasoning(std::string_view gen) const override {
    if (harmony_) return harmony_opens_reasoning(gen);
    if (muse_) return muse_glimmer_opens_reasoning(gen);
    if (inkling2_ || mistral_ || !syntax_.thinking) return false;  // Mistral's model opens its thinking itself
    size_t open = gen.rfind(syntax_.think_open);
    return open != std::string_view::npos && gen.find(syntax_.think_close, open) == std::string_view::npos;
  }

  std::unique_ptr<interfaces::OutputParser> parser(bool in_reasoning, const std::vector<ojson>* tools) const override {
    if (inkling2_) return make_inkling2_parser(inkling2_tools_ ? tools : nullptr);
    if (harmony_) return make_harmony_parser(in_reasoning, tools);
    if (muse_) return make_muse_glimmer_parser(in_reasoning, tools);
    if (gemma4_) return make_gemma4_parser(in_reasoning, tools);
    if (mistral_) return make_mistral_parser(in_reasoning, tools);
    TagSyntax s = syntax_;
    if (!tools || tools->empty()) s.calls = nullptr;
    if (!s.thinking && !s.calls) return std::make_unique<PlainParser>();
    return std::make_unique<TaggedParser>(s, in_reasoning, tools);
  }

  std::string reply_grammar(const std::vector<ojson>& tools, const interfaces::ReplyRules& rules,
                            bool in_reasoning) const override {
    if (inkling2_) return inkling2_reply_grammar(inkling2_tools_ ? tools : std::vector<ojson>{}, rules);
    if (harmony_ || muse_) return {};  // no reply grammar for their messages yet: replies unconstrained
    return formats::reply_grammar(syntax_, tools, rules, in_reasoning);
  }
  bool writes_reply_grammars() const override { return !harmony_ && !muse_; }

  // The tags a tagged format writes replies with.  Where the vocabulary marks one special (Qwen4's tokenizer marks
  // <think>, </think>, <tool_call> and </tool_call> so; Qwen3.x's are ordinary text, and so are Gemma 4's marks in
  // llama.cpp's GGUF files and python/convert's) the engine takes it as a reply marker (Engine::grammar keeps the
  // special ones): a grammar writes such a tag as its token, never spelled out.
  std::vector<std::string> reply_tokens() const override {
    if (inkling2_) return inkling2_reply_tokens();
    if (harmony_) return harmony_reply_tokens();
    if (muse_) return muse_glimmer_reply_tokens();
    if (gemma4_) return gemma4_reply_tokens();  // its own marks: <think> and <tool_call> are no marks of its replies
    if (mistral_) return mistral_reply_tokens();
    std::vector<std::string> tags;
    if (syntax_.thinking) tags = {"<think>", "</think>"};
    if (syntax_.calls) tags.insert(tags.end(), {"<tool_call>", "</tool_call>"});
    return tags;
  }

  // Harmony's two reply ends; every other format ends at the model file's stop tokens alone.
  std::vector<std::string> stop_tokens() const override {
    return harmony_ ? harmony_stop_tokens() : std::vector<std::string>{};
  }

  bool thinking_markers(std::string* open, std::string* close) const override {
    if (inkling2_) return *open = "<|content_thinking|>", *close = "<|end_message|>", true;
    if (harmony_) return harmony_thinking_markers(open, close), true;
    if (muse_) return muse_glimmer_thinking_markers(open, close), true;
    if (!syntax_.thinking) return false;
    return *open = syntax_.think_open, *close = syntax_.think_close, true;
  }

  const interfaces::SpentBudget* spent_budget(bool calls) const override {
    return harmony_ ? harmony_spent_budget(calls) : nullptr;
  }

  // Inkling-2's template has no enable_thinking: it writes a thinking effort, 0.9 unless told (reasoning_effort),
  // and "none" is its word for no thinking.  Muse Glimmer's has none either: it writes a reasoning strength, xhigh
  // unless told, and low is its least (its replies still think, briefly).  Mistral's has none either, and no effort
  // that turns thinking off: its least (low) rather than its default (high).
  ojson option_variables(const interfaces::ChatOptions& opt) const override {
    if (inkling2_ && !opt.enable_thinking) return {{"reasoning_effort", "none"}};
    if (muse_ && !opt.enable_thinking) return {{"reasoning_effort", "low"}};
    if (mistral_ && !opt.enable_thinking) return {{"reasoning_effort", kMistralThinkingOffEffort}};
    return ojson::object();
  }

  const char* thinking_key() const override { return harmony_ ? "thinking" : nullptr; }
  // Gemma 4's and Mistral's templates add a turn's thinking to a string, which blocks are not, and Muse Glimmer's
  // prints it as one; any other is given them as they came.
  bool thinking_as_text() const override { return gemma4_ || muse_ || mistral_; }

  void observe_no_think_prompt(std::string_view gen) override {
    if (!family_ && !inkling2_ && syntax_.thinking && gen.ends_with("<think></think>")) syntax_.compact_think = true;
  }

  bool native() const override { return family_ != nullptr; }
  bool render(std::span<const ChatMessage> msgs, const std::vector<ojson>& tools, const ChatOptions& opt,
              bool generation_prompt, RenderedChat* out, std::string* err) const override {
    if (!family_) return interfaces::Chat::render(msgs, tools, opt, generation_prompt, out, err);
    return family_->render(msgs, tools, opt, generation_prompt, out, err);
  }

 private:
  std::string source_;
  ojson tokens_;
  const Family* family_ = nullptr;
  const char* format_ = "plain";
  bool inkling2_ = false;
  bool inkling2_tools_ = false;
  bool harmony_ = false;
  bool muse_ = false;
  bool gemma4_ = false;   // syntax_ is kGemma4Syntax; its own parser reads the replies
  bool mistral_ = false;  // syntax_ is kMistralSyntax; its own parser reads the replies
  TagSyntax syntax_{.thinking = false};  // the tag formats' (set above); Inkling-2's, harmony's and Muse's are no tags
};

}  // namespace

uint64_t fnv1a64(std::string_view s) {
  uint64_t h = 1469598103934665603ull;
  for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
  return h;
}

}  // namespace flyx::models::formats

namespace flyx::interfaces {

std::unique_ptr<Chat> open_chat(const ModelFile& file, const std::string& template_override, std::string* err) {
  std::string source = template_override;
  if (source.empty()) source = std::string(file.blob("chat_template.jinja"));
  if (source.empty()) {
    // Some makers ship none and render chats in code (Qwen4's Qwen4Tokenizer.apply_chat_template): no template here.
    *err = "the model file has no chat template: give one with --chat-template FILE (a Jinja template)";
    return nullptr;
  }
  // The special tokens a template may print by name ({{ bos_token }}); files
  // converted before these were recorded have none.
  ojson tokens = ojson::object();
  const auto& h = file.header();
  if (h.contains("chat") && h["chat"].is_object())
    for (const char* k : {"bos_token", "eos_token"})
      if (h["chat"].contains(k) && h["chat"][k].is_string()) tokens[k] = h["chat"][k].get<std::string>();
  return std::make_unique<models::formats::Chat>(std::move(source), std::move(tokens));
}

}  // namespace flyx::interfaces
