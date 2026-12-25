// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/request.h"

#include <algorithm>
#include <cmath>
#include <memory>

#include "core/os/os.h"
#include "core/render/chat_json.h"

namespace flyx {
namespace {

struct ByteTokSeg {
  size_t byte_begin = 0, byte_end = 0;
  int32_t tok_begin = 0, tok_end = 0;
  bool is_media = false;
};

std::vector<int32_t> map_byte_offsets(const Tokenizer& tok, const std::vector<int32_t>& prompt,
                                      const std::vector<ByteTokSeg>& segs, const std::vector<size_t>& offsets) {
  std::vector<int32_t> out;
  out.reserve(offsets.size());
  for (size_t off : offsets) {
    int32_t mapped = static_cast<int32_t>(prompt.size());
    for (const auto& seg : segs) {
      if (off < seg.byte_begin) {
        mapped = seg.tok_begin;
        break;
      }
      if (off >= seg.byte_end) continue;
      if (seg.is_media) {
        mapped = off == seg.byte_begin ? seg.tok_begin : seg.tok_end;
      } else {
        size_t b = seg.byte_begin;
        mapped = seg.tok_end;
        for (int32_t t = seg.tok_begin; t < seg.tok_end; ++t) {
          if (b >= off) {
            mapped = t;
            break;
          }
          b += tok.token_bytes(prompt[size_t(t)]).size();
        }
      }
      break;
    }
    out.push_back(mapped);
  }
  return out;
}

std::vector<TextSpan> clip_literal(const std::vector<TextSpan>& lit, size_t begin, size_t end) {
  std::vector<TextSpan> out;
  for (const auto& sp : lit) {
    if (sp.end <= begin) continue;
    if (sp.begin >= end) break;
    out.push_back({std::max(sp.begin, begin) - begin, std::min(sp.end, end) - begin});
  }
  return out;
}

interfaces::MediaSpan media_span(const vision::CachedVision& cv, int32_t token_pos, const interfaces::ImageInput& img) {
  interfaces::MediaSpan span;
  span.token_pos = token_pos;
  span.n_tokens = static_cast<int32_t>(cv.tokens.size());
  span.sha256 = img.sha256;
  for (int i = 0; i < 3 && size_t(i) < cv.grid_thw.size(); ++i) span.grid_thw[i] = cv.grid_thw[size_t(i)];
  span.n_embeds = cv.n_embeds;
  span.embed_offsets = cv.embed_offsets;
  return span;
}

void append_media_embeds(const vision::CachedVision& cv, int32_t token_pos, const interfaces::ImageInput& img,
                         GenerateRequest* gen) {
  gen->media_spans.push_back(media_span(cv, token_pos, img));
  gen->prompt_embeds.insert(gen->prompt_embeds.end(), cv.embeds.begin(), cv.embeds.end());
  if (cv.embed_offsets.empty()) {
    for (int32_t j = 0; j < cv.n_embeds; ++j) gen->prompt_embed_rows.push_back(token_pos + j);
  } else {
    for (int32_t off : cv.embed_offsets) gen->prompt_embed_rows.push_back(token_pos + off);
  }
}

bool prepare_multimodal_prompt(Engine& e, const Session& s, const RenderedChat& rc, PreparedRequest* out,
                               std::string* err) {
  if (!e.has_vision()) {
    out->invalid = true;
    *err = "this model has no vision encoder loaded (pass --mmproj <mmproj.gguf>)";
    return false;
  }
  const size_t n_imgs = rc.images.size();
  for (const auto& ri : rc.images)
    if (!ri.image) {
      out->invalid = true;
      *err = "missing image data in multimodal message";
      return false;
    }
  std::vector<int> budgets(n_imgs);
  for (size_t i = 0; i < n_imgs; ++i) budgets[i] = e.image_token_budget(rc.images[i].image->detail, n_imgs);

  // An image the session's state holds (its history's, as far as the state reaches; the same bytes and detail) is not
  // encoded: it stands in the prompt as the history has it (its tokens, rows and grid), its embeddings encoded only
  // where a prefill reaches it (GenerateRequest::held_images, Generation).  So a conversation whose images outgrow the
  // vision cache is not encoded again at every turn, whatever its template renders.
  const auto& himgs = s.history_images();
  const auto& hmed = s.history_media();
  const auto& htok = s.history();
  size_t in_state = 0;
  if (himgs.size() == hmed.size()) {
    const size_t live = s.common_prefix(htok, &hmed);
    while (in_state < hmed.size() && size_t(hmed[in_state].token_pos) + size_t(hmed[in_state].n_tokens) <= live)
      ++in_state;
  }
  std::vector<std::shared_ptr<const vision::CachedVision>> encoded(n_imgs);
  std::vector<bool> held(n_imgs, false);
  for (size_t i = 0; i < n_imgs; ++i) {
    const interfaces::ImageInput& img = *rc.images[i].image;
    for (size_t k = 0; k < in_state; ++k) {
      if (!himgs[k].image || himgs[k].image->sha256 != img.sha256 || himgs[k].image->detail != img.detail) continue;
      const auto& ms = hmed[k];
      auto cv = std::make_shared<vision::CachedVision>();
      cv->tokens.assign(htok.begin() + ms.token_pos, htok.begin() + ms.token_pos + ms.n_tokens);
      cv->embed_offsets = ms.embed_offsets;
      cv->n_embeds = ms.n_embeds;
      cv->full_embeds = e.image_full_embeds(img, budgets[i], ms.n_embeds);
      cv->grid_thw.assign(ms.grid_thw, ms.grid_thw + 3);
      encoded[i] = std::move(cv);
      held[i] = true;
      break;
    }
  }
  auto encode = [&](size_t i) {
    bool client_err = true;
    held[i] = false;
    if (e.encode_image(*rc.images[i].image, budgets[i], &encoded[i], err, &client_err)) return true;
    out->invalid = client_err;
    return false;
  };
  for (size_t i = 0; i < n_imgs; ++i)
    if (!held[i] && !encode(i)) return false;

  GenerateRequest& gen = out->gen;
  const Tokenizer& tok = e.tokenizer();
  std::vector<ByteTokSeg> segs;
  auto add_image = [&](size_t i, int32_t token_pos) {
    const auto& ri = rc.images[i];
    if (!held[i]) return append_media_embeds(*encoded[i], token_pos, *ri.image, &gen);
    gen.media_spans.push_back(media_span(*encoded[i], token_pos, *ri.image));
    gen.held_images.push_back({gen.media_spans.size() - 1, ri.image, budgets[i]});
  };

  bool exact_offsets = true;
  for (const auto& ri : rc.images)
    if (ri.byte_offset == std::string::npos || ri.byte_end == std::string::npos || ri.byte_end < ri.byte_offset ||
        ri.byte_end > rc.text.size())
      exact_offsets = false;

  // The prompt with the images as they stand: a held image the session's state does not hold in its place in this
  // prompt (text before it that changed) is encoded, and the prompt built again, so that a prefill reaches a held
  // image only where the state is gone after this.
  auto build = [&]() -> bool {
    gen.prompt.clear();
    gen.media_spans.clear();
    gen.prompt_embeds.clear();
    gen.prompt_embed_rows.clear();
    gen.held_images.clear();
    segs.clear();
    out->tokenized.clear();
    if (exact_offsets) {
      // Reuse session history tokens when rc continues history_text_ with matching leading images.
      size_t start_byte = 0;
      size_t start_img = 0;
      const auto& htext = s.history_text();
      bool reuse_history = !htext.empty() && rc.text.size() >= htext.size() &&
                           rc.text.compare(0, htext.size(), htext) == 0 && himgs.size() <= n_imgs &&
                           hmed.size() == himgs.size() &&
                           (himgs.size() == n_imgs || rc.images[himgs.size()].byte_offset >= htext.size());
      for (size_t k = 0; reuse_history && k < himgs.size(); ++k) {
        const auto &ha = himgs[k], &rb = rc.images[k];
        if (!ha.image || !rb.image || ha.byte_offset != rb.byte_offset || ha.byte_end != rb.byte_end ||
            ha.image->sha256 != rb.image->sha256 || ha.image->detail != rb.image->detail ||
            hmed[k].n_tokens != static_cast<int32_t>(encoded[k]->tokens.size()) ||
            hmed[k].n_embeds != encoded[k]->n_embeds)
          reuse_history = false;
      }
      if (reuse_history) {
        gen.prompt = s.history();
        out->tokenized = "history kept its tokens";
        size_t bcur = 0;
        int32_t tcur = 0;
        for (size_t k = 0; k < himgs.size(); ++k) {
          const auto& ri = rc.images[k];
          const auto& ms = hmed[k];
          if (ri.byte_offset > bcur || ms.token_pos > tcur)
            segs.push_back({bcur, ri.byte_offset, tcur, ms.token_pos, false});
          segs.push_back({ri.byte_offset, ri.byte_end, ms.token_pos, ms.token_pos + ms.n_tokens, true});
          add_image(k, ms.token_pos);
          bcur = ri.byte_end;
          tcur = ms.token_pos + ms.n_tokens;
        }
        const int32_t hist_toks = static_cast<int32_t>(gen.prompt.size());
        if (htext.size() > bcur || hist_toks > tcur) segs.push_back({bcur, htext.size(), tcur, hist_toks, false});
        start_byte = htext.size();
        start_img = himgs.size();
      } else if (!htext.empty()) {
        out->tokenized = "history text changed: re-encoded";
      }

      size_t bcur = start_byte;
      for (size_t k = start_img; k < n_imgs; ++k) {
        const auto& ri = rc.images[k];
        if (ri.byte_offset < bcur) {
          out->invalid = true;
          *err = "overlapping image placeholder offsets";
          return false;
        }
        if (ri.byte_offset > bcur) {
          const int32_t t0 = static_cast<int32_t>(gen.prompt.size());
          const auto lit = clip_literal(rc.literal, bcur, ri.byte_offset);
          auto ids = tok.encode(std::string_view(rc.text).substr(bcur, ri.byte_offset - bcur), &lit);
          gen.prompt.insert(gen.prompt.end(), ids.begin(), ids.end());
          segs.push_back({bcur, ri.byte_offset, t0, static_cast<int32_t>(gen.prompt.size()), false});
        }
        const int32_t t0 = static_cast<int32_t>(gen.prompt.size());
        gen.prompt.insert(gen.prompt.end(), encoded[k]->tokens.begin(), encoded[k]->tokens.end());
        const int32_t t1 = static_cast<int32_t>(gen.prompt.size());
        segs.push_back({ri.byte_offset, ri.byte_end, t0, t1, true});
        add_image(k, t0);
        bcur = ri.byte_end;
      }
      if (bcur < rc.text.size()) {
        const int32_t t0 = static_cast<int32_t>(gen.prompt.size());
        const auto lit = clip_literal(rc.literal, bcur, rc.text.size());
        auto ids = tok.encode(std::string_view(rc.text).substr(bcur), &lit);
        gen.prompt.insert(gen.prompt.end(), ids.begin(), ids.end());
        segs.push_back({bcur, rc.text.size(), t0, static_cast<int32_t>(gen.prompt.size()), false});
      }
    } else {
      // Non-native Jinja template fallback: match occurrences of the adapter's literal placeholder token ID.
      const int32_t ph = e.model().vision()->placeholder_token();
      const auto base = tok.encode(rc.text, &rc.literal);
      size_t found = 0;
      for (int32_t id : base)
        if (id == ph) ++found;
      if (found != n_imgs) {
        out->invalid = true;
        *err = "chat template emitted " + std::to_string(found) + " image placeholders for " + std::to_string(n_imgs) +
               " images";
        return false;
      }
      size_t bcur = 0;
      size_t img_i = 0;
      int32_t seg_t0 = 0;
      size_t seg_b0 = 0;
      for (int32_t id : base) {
        const size_t tb = tok.token_bytes(id).size();
        if (id == ph) {
          const int32_t cur_t = static_cast<int32_t>(gen.prompt.size());
          if (cur_t > seg_t0 || bcur > seg_b0) segs.push_back({seg_b0, bcur, seg_t0, cur_t, false});
          const auto& cv = *encoded[img_i];
          gen.prompt.insert(gen.prompt.end(), cv.tokens.begin(), cv.tokens.end());
          const int32_t end_t = static_cast<int32_t>(gen.prompt.size());
          segs.push_back({bcur, bcur + tb, cur_t, end_t, true});
          add_image(img_i, cur_t);
          ++img_i;
          bcur += tb;
          seg_b0 = bcur;
          seg_t0 = end_t;
        } else {
          gen.prompt.push_back(id);
          bcur += tb;
        }
      }
      if (static_cast<int32_t>(gen.prompt.size()) > seg_t0 || bcur > seg_b0)
        segs.push_back({seg_b0, bcur, seg_t0, static_cast<int32_t>(gen.prompt.size()), false});
    }
    return true;
  };
  for (;;) {
    if (!build()) return false;
    const size_t reach = s.common_prefix(gen.prompt, &gen.media_spans);
    bool again = false;
    for (const auto& h : gen.held_images) {
      const auto& ms = gen.media_spans[h.span];  // the spans follow the images: its index is the image's
      if (size_t(ms.token_pos) + size_t(ms.n_tokens) <= reach) continue;
      if (!encode(h.span)) return false;
      again = true;
    }
    if (!again) break;
  }
  ImageRows& im = out->images;
  for (const auto& cv : encoded) {
    ++im.images;
    im.rows += cv->n_embeds;
    im.full_rows += std::max(cv->full_embeds, cv->n_embeds);
    im.capped += cv->n_embeds < cv->full_embeds;
  }

  gen.checkpoints = map_byte_offsets(tok, gen.prompt, segs, rc.boundaries);
  gen.cache_prefixes = map_byte_offsets(tok, gen.prompt, segs, rc.cache_prefixes);
  if (rc.system_end) gen.system_end = map_byte_offsets(tok, gen.prompt, segs, {rc.system_end}).front();

  auto pp = e.model().vision()->build_positions(gen.prompt, gen.media_spans);
  gen.has_mrope = pp.is_3d;
  gen.pos_3d = std::move(pp.pos_3d);
  gen.pos_rope_deltas = std::move(pp.pos_rope_deltas);
  gen.rope_delta = pp.rope_delta;
  gen.rendered_text = rc.text;
  gen.rendered_images = rc.images;
  return true;
}

// A chat request's reply rules as its format gets them: the API's, and whether the request thinks.
ReplyRules reply_rules(const Request& rq) {
  ReplyRules rules = rq.rules;
  rules.thinking = rq.chat_options.enable_thinking;
  return rules;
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
  if (!rq.chat && !rq.tokens.empty()) {
    gen.prompt = rq.tokens;
    gen.checkpoints = token_positions(e.tokenizer(), gen.prompt, rc.boundaries);
    gen.cache_prefixes = token_positions(e.tokenizer(), gen.prompt, rc.cache_prefixes);
    if (rc.system_end) gen.system_end = token_positions(e.tokenizer(), gen.prompt, {rc.system_end}).front();
  } else if (!rc.images.empty()) {
    if (!prepare_multimodal_prompt(e, s, rc, out, err)) return false;
  } else {
    gen.prompt = s.tokenize(rc.text, &rc.literal, &out->tokenized);
    gen.prompt_encoding = {true, rc.literal};
    gen.checkpoints = token_positions(e.tokenizer(), gen.prompt, rc.boundaries);
    gen.cache_prefixes = token_positions(e.tokenizer(), gen.prompt, rc.cache_prefixes);
    if (rc.system_end) gen.system_end = token_positions(e.tokenizer(), gen.prompt, {rc.system_end}).front();
  }
  // A question: keep the checkpoint where it ends through the tool calls that follow.
  if (rq.chat && !rq.messages.empty() && rq.messages.back().role == "user" && !gen.checkpoints.empty())
    gen.keep_checkpoint = gen.checkpoints.back();
  if (rq.capture) {
    const int32_t vocab = e.model().desc().vocab;
    for (int32_t id : gen.prompt) {
      if (id < 0 || id >= vocab) {
        out->invalid = true;
        *err = "prompt token " + std::to_string(id) + " out of range [0, " + std::to_string(vocab) + ")";
        return false;
      }
    }
    if (!ActivationCapturePlan::build(e.model(), *rq.capture, static_cast<int32_t>(gen.prompt.size()), &gen.capture,
                                      err)) {
      out->invalid = true;
      return false;
    }
    gen.prefill_only = true;
    return true;
  }
  if (rq.score) {
    const int32_t vocab = e.model().desc().vocab;
    for (int32_t id : gen.prompt) {
      if (id < 0 || id >= vocab) {
        out->invalid = true;
        *err = "prompt token " + std::to_string(id) + " out of range [0, " + std::to_string(vocab) + ")";
        return false;
      }
    }
    auto spec = std::make_shared<ScoreSpec>(*rq.score);
    if (!rq.score_text_continuations.empty()) {
      spec->continuations.clear();
      spec->continuations.reserve(rq.score_text_continuations.size());
      const std::vector<TextSpan>* lit = rc.text.empty() ? nullptr : &rc.literal;
      for (const std::string& cont : rq.score_text_continuations) {
        spec->continuations.push_back(tokenize_continuation(e.tokenizer(), rc.text, gen.prompt, lit, cont));
      }
    }
    if (!validate_score_spec(*spec, vocab, static_cast<int32_t>(gen.prompt.size()), e.options().max_ctx, err)) {
      out->invalid = true;
      return false;
    }
    gen.score = std::move(spec);
    gen.prefill_only = true;
    return true;
  }
  if (gen.top_logprobs < 0 || gen.top_logprobs > FLYX_MAX_TOP_LOGPROBS) {
    out->invalid = true;
    *err = "top_logprobs must be between 0 and " + std::to_string(FLYX_MAX_TOP_LOGPROBS);
    return false;
  }
  if (gen.top_logprobs > 0 && !gen.logprobs) {
    out->invalid = true;
    *err = "top_logprobs requires logprobs=true";
    return false;
  }
  if (!gen.prefill_only && gen.logprobs &&
      ((std::isfinite(gen.sampling.accept_min_p) && gen.sampling.accept_min_p > 0.f) ||
       (std::isfinite(gen.sampling.accept_typical) && gen.sampling.accept_typical > 0.f))) {
    out->invalid = true;
    *err = "logprobs cannot be combined with accept_min_p or accept_typical";
    return false;
  }
  if (!rq.chat || gen.prefill_only) return true;
  // A thinking budget of 0: the request's fault, refused before anything is made ready, for every API's chat request
  // (the server's, the C API's and the CLI's come this way) and whether the format has thinking markers or not.
  // Generation::start refuses it in a GenerateRequest given to generate() without this step.
  if (rq.thinking_budget == 0) return out->invalid = true, *err = kZeroThinkingBudget, false;

  // A tool call required of a request with no function among its tools, or forced to a function not among them: the
  // request's own fault, whatever the format can constrain (in rules_from_openai's order: the forced function first).
  // The API readers refuse both before a request is queued; this refuses them for the C API's requests too.
  const bool call = rq.rules.tools == ReplyRules::kRequired || rq.rules.tools == ReplyRules::kForced;
  if (rq.rules.tools == ReplyRules::kForced && !has_tool(rq.tools, rq.rules.forced)) {
    out->invalid = true;
    return *err = "tool_choice names the function '" + rq.rules.forced + "', which is not among the tools", false;
  }
  if (call && !has_function(rq.tools)) {
    out->invalid = true;
    return *err = rq.tools.empty() ? "tool_choice requires a tool call, but no tools are given"
                                   : "tool_choice requires a tool call, but none of the tools is a function",
           false;
  }
  // A call required and a JSON answer: a reply is one or the other (the API readers refuse the two together, in their
  // names for them), refused here before any format is asked, whether its grammars hold tool calls or not.
  if (call && rq.rules.json) {
    out->invalid = true;
    return *err = "a tool call required by tool_choice cannot be combined with a JSON answer", false;
  }
  // The grammar the reply must match: tool calls in the format's syntax with
  // arguments that fit their schemas, tool_choice, a JSON answer (core/grammar).
  const std::string tag = e.chat().reply_grammar(rq.tools, reply_rules(rq), rc);
  const bool must = call || rq.rules.json;
  // No grammar for what the request needs: the format writes none (harmony's replies), or a call is required of tools
  // none of which a reply in it can call (a name its calls cannot hold), forced to one it cannot call.
  if (tag.empty() && must) {
    out->invalid = true;
    if (e.chat().writes_reply_grammars())
      return *err = rq.rules.tools == ReplyRules::kForced
                        ? "tool_choice names the function '" + rq.rules.forced +
                              "', which this model's reply format cannot call"
                        : std::string("none of the tools can be called in this model's reply format"),
             false;
    return *err = rq.rules.json ? "this model's reply format cannot constrain a JSON answer"
                                : "this model's reply format cannot constrain a required tool call",
           false;
  }
  if (!tag.empty()) {
    const double t0 = os::now_ms();
    std::string why;
    out->grammar = e.grammar().matcher(tag, &why, &out->grammar_cached);
    out->grammar_ms = os::now_ms() - t0;
    if (!out->grammar) {
      if (must) {
        out->invalid = e.grammar().ready();  // the compiler is there: what it was given is at fault
        return *err = why, false;
      }
      out->unconstrained = why;
    }
  }
  gen.grammar = out->grammar.get();
  // A thinking budget: the format's markers as the model's tokenizer writes them, special tokens read (Inkling-2's
  // and harmony's are control tokens), so that what is counted and written is the model's own, never a number fixed
  // here; and what a spent budget refuses, made at load (Engine::thinking_refusals), as the reply's parser reads it:
  // whether the reply may call tools (the request offers some).
  std::string open, close;
  if (rq.thinking_budget >= 0 && e.chat().thinking_markers(&open, &close)) {
    auto tokens = [&](const std::string& text) {
      const std::vector<TextSpan> all = {{0, text.size()}};
      return e.tokenizer().encode(text, &all);
    };
    gen.thinking_budget = rq.thinking_budget;
    gen.thinking_open = tokens(open);
    gen.thinking_close = tokens(close);
    gen.thinking_inside = rc.in_reasoning;
    gen.thinking_refusals = e.thinking_refusals(rq.rules.tools != ReplyRules::kNone && !rq.tools.empty());
  }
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
