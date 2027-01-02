// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The C API (include/flyx/flyx.h) over Engine and Session.
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "core/exec/capi_internal.h"
#include "core/exec/engine.h"
#include "core/exec/request.h"
#include "core/session/session.h"
#include "core/render/chat_json.h"

namespace {

void set_err(flyx_error* err, const char* msg) {
  if (err) std::snprintf(err->message, sizeof(err->message), "%s", msg ? msg : "");
}

int fail_err(flyx_error* err, const char* msg) {
  set_err(err, msg);
  return -1;
}

void append_lines(const char* text, std::vector<std::string>* out) {
  for (const char* p = text; p && *p;) {  // one path a line
    const char* end = std::strchr(p, '\n');
    const size_t n = end ? size_t(end - p) : std::strlen(p);
    if (n > 0) out->emplace_back(p, n);
    p = end ? end + 1 : p + n;
  }
}

template <class T>
T* copy_array(const T* src, size_t n) {
  if (n == 0) return nullptr;
  auto* dst = new T[n];
  std::memcpy(dst, src, n * sizeof(T));
  return dst;
}

template <class Fn>
int run_capi(flyx_error* err, Fn&& fn) {
  try {
    std::string msg;
    if (fn(&msg)) return 0;
    return fail_err(err, msg.c_str());
  } catch (const std::exception& ex) {
    return fail_err(err, ex.what());
  } catch (...) {
    return fail_err(err, "internal error");
  }
}

// A choice of objective as flyx_load_options and flyx_request give it (NULL: not given), refused in the words the
// server's read_workload uses for the same fields.
bool read_workload_choice(const char* kind, const double* weight, flyx::plan::WorkloadChoice* out, std::string* msg) {
  using namespace flyx;
  plan::WorkloadChoice read;
  if (kind) {
    plan::WorkloadKind parsed;
    if (!plan::parse_workload_kind(kind, &parsed)) return *msg = plan::kWorkloadKindRefusal, false;
    read.kind = parsed;
  }
  if (weight) {
    if (!plan::valid_first_output_weight(*weight)) return *msg = plan::kFirstOutputWeightRefusal, false;
    read.first_output_weight = *weight;
  }
  *out = read;
  return true;
}

}  // namespace

namespace flyx {

bool build_capi_request(flyx_session* s, const flyx_request* req, Request* out, std::string* msg) {
  Request& rq = *out;
  rq = Request{};
  rq.chat = false;
  rq.label = "api";
  rq.gen.max_new_tokens = req->max_new_tokens;
  rq.gen.ignore_eos = req->ignore_eos != 0;
  rq.gen.sampling = {req->temperature, req->top_p, req->top_k, req->seed, req->presence_penalty,
                     req->frequency_penalty};
  rq.gen.logprobs = req->logprobs != 0;
  rq.gen.top_logprobs = req->top_logprobs;
  if (req->top_logprobs < 0 || req->top_logprobs > FLYX_MAX_TOP_LOGPROBS)
    return *msg = "top_logprobs must be between 0 and " + std::to_string(FLYX_MAX_TOP_LOGPROBS), false;
  if (req->top_logprobs > 0 && !rq.gen.logprobs) return *msg = "top_logprobs requires logprobs != 0", false;
  if (req->n_stop < 0) return *msg = "n_stop must be non-negative", false;
  for (int i = 0; i < req->n_stop; ++i)
    if (req->stop && req->stop[i]) rq.gen.stop.push_back(req->stop[i]);
  if (!read_workload_choice(req->workload, req->first_output_weight, &rq.gen.workload, msg)) return false;
  rq.gen.streams = req->whole_reply == 0;

  std::vector<ojson>& tools = rq.tools;
  ReplyRules& rules = rq.rules;
  if (req->tokens) {
    if (req->n_tokens < 0) return *msg = "n_tokens must be non-negative", false;
    rq.tokens.assign(req->tokens, req->tokens + req->n_tokens);
  } else if (req->messages || req->messages_json) {
    rq.chat = true;
    rq.split_output = req->split_output != 0;
    rq.chat_options.enable_thinking = req->enable_thinking != 0;
    std::vector<ChatMessage>& msgs = rq.messages;
    if (req->messages_json) {
      ojson j = interfaces::parse_json(req->messages_json);
      document::Options docs;
      docs.vision = s->engine->has_vision();  // a scanned PDF page as its image for a model that reads images
      if (j.is_discarded() || !messages_from_openai(j, &msgs, msg, docs)) {
        if (j.is_discarded()) *msg = "messages_json is not valid JSON";
        return false;
      }
    } else {
      if (req->n_messages < 0) return *msg = "n_messages must be non-negative", false;
      for (int i = 0; i < req->n_messages; ++i) {
        const auto& m = req->messages[i];
        ChatMessage cm{m.role ? m.role : "", m.content ? m.content : "", std::nullopt, {}, ""};
        if (m.reasoning) cm.reasoning = m.reasoning;
        msgs.push_back(std::move(cm));
      }
    }
    if (req->tools_json) {
      ojson j = interfaces::parse_json(req->tools_json);
      if (j.is_discarded() || !tools_from_openai(j, &tools, msg)) {
        if (j.is_discarded()) *msg = "tools_json is not valid JSON";
        return false;
      }
    }
    ojson fields = ojson::object();
    const std::pair<const char*, const char*> rule_fields[] = {{"tool_choice", req->tool_choice_json},
                                                               {"response_format", req->response_format_json}};
    for (const auto& [name, text] : rule_fields) {
      if (!text) continue;
      fields[name] = interfaces::parse_json(text);
      if (fields[name].is_discarded()) return *msg = std::string(name) + "_json is not valid JSON", false;
    }
    if (req->single_tool_call) fields["parallel_tool_calls"] = false;
    if (!rules_from_openai(fields, tools, &rules, msg)) return false;
    if (rules.tools == ReplyRules::kNone) tools.clear();
  } else if (req->text) {
    rq.text = req->text;
  }
  return true;
}

}  // namespace flyx

namespace {

template <class Configure, class Execute>
int run_capi_request(flyx_session* s, const flyx_request* req, flyx_usage* usage, flyx_error* err,
                     Configure&& configure, Execute&& execute) {
  return run_capi(err, [&](std::string* msg) -> bool {
    flyx::Request rq;
    if (!flyx::build_capi_request(s, req, &rq, msg) || !configure(&rq, msg)) return false;
    flyx::RenderedChat rc;
    flyx::PreparedRequest prepared;
    if (!flyx::render_request(s->engine->chat(), s->engine->tokenizer(), rq, &rc, msg) ||
        !flyx::prepare_request(*s->engine, *s->s, rq, rc, &prepared, msg))
      return false;
    flyx::GenerateResult res;
    if (!execute(&prepared, &res, msg)) return false;
    if (usage) *usage = res.usage;
    return true;
  });
}

}  // namespace

extern "C" {

uint32_t flyx_api_version(void) { return FLYX_API_VERSION; }

flyx_engine* flyx_load(const char* path, const flyx_load_options* opts, flyx_error* err) {
  if (!path || !*path) {
    set_err(err, "model path is null or empty");
    return nullptr;
  }
  flyx_engine* out = nullptr;
  if (run_capi(err, [&](std::string* msg) -> bool {
        auto e = std::make_unique<flyx_engine>();
        flyx::EngineOptions o;
        if (opts) {
          if (opts->max_ctx > 0) o.max_ctx = opts->max_ctx, o.ctx_given = true;
          if (opts->max_ctx == -1) o.ctx_max = o.ctx_given = true;  // --ctx max
          if (opts->backend) o.backend = opts->backend;
          if (opts->backend_dir) o.backend_dir = opts->backend_dir;
          o.speculative = opts->speculative != 0;
          o.verbose = opts->verbose;
          if (opts->drafter) o.drafter = opts->drafter;
          if (opts->width > 0) o.width = opts->width;
          if (opts->prefill_chunk > 0) o.prefill_chunk = opts->prefill_chunk;
          if (opts->kv == FLYX_KV_DEFAULT || opts->kv == FLYX_KV_FP8 || opts->kv == FLYX_KV_16 ||
              opts->kv == FLYX_KV_NVFP4) {
            o.kv = opts->kv;
          } else {
            return *msg = "kv: unknown value " + std::to_string(opts->kv), false;
          }
          if (opts->auto_level == FLYX_AUTO_AGGRESSIVE) {
            o.auto_level = flyx::plan::AutoLevel::kAggressive;
          } else if (opts->auto_level != FLYX_AUTO_DEFAULT) {
            return *msg = "auto_level: unknown value " + std::to_string(opts->auto_level), false;
          }
          if (opts->backend_options) o.backend_options = opts->backend_options;
          if (opts->activations) o.activations = opts->activations;
          if (opts->chat_template) o.chat_template = opts->chat_template;
          append_lines(opts->drafter_file, &o.drafter_files);
          append_lines(opts->shard_file, &o.shards);
          if (opts->mmproj_file && *opts->mmproj_file) o.mmproj_file = opts->mmproj_file;
          if (opts->no_vision) o.vision = false;
          if (opts->vision_device && *opts->vision_device) o.vision_device = opts->vision_device;
          if (opts->vision_quant && *opts->vision_quant) o.vision_quant = opts->vision_quant;
          if (opts->vision_max_tokens < 0) return *msg = "vision_max_tokens must be non-negative", false;
          if (opts->vision_max_tokens > 0) o.vision_max_tokens = opts->vision_max_tokens;
          if (opts->resource_plan_file && *opts->resource_plan_file) o.resource_plan_file = opts->resource_plan_file;
          if (!read_workload_choice(opts->workload, opts->first_output_weight, &o.workload, msg)) return false;
        }
        if (!e->e->load(path, o, msg)) return false;
        out = e.release();
        return true;
      }) != 0)
    return nullptr;
  return out;
}

void flyx_unload(flyx_engine* e) {
  try {
    delete e;
  } catch (...) {
  }
}

const char* flyx_backend_name(const flyx_engine* e) {
  if (!e || !e->e) return "";
  try {
    return e->e->backend_name().c_str();
  } catch (...) {
    return "";
  }
}

flyx_session* flyx_session_new(flyx_engine* e) {
  if (!e || !e->e) return nullptr;
  try {
    auto s = std::make_unique<flyx_session>(flyx_session{e->e, std::make_unique<flyx::Session>(e->e.get())});
    std::string msg;
    if (!s->s->init(&msg)) return nullptr;
    return s.release();
  } catch (...) {
    return nullptr;
  }
}

void flyx_session_free(flyx_session* s) {
  try {
    delete s;
  } catch (...) {
  }
}

void flyx_cancel(flyx_session* s) {
  if (!s || !s->s) return;
  try {
    s->s->cancel();
  } catch (...) {
  }
}

int flyx_generate(flyx_session* s, const flyx_request* req, flyx_event_fn cb, void* user,
                  flyx_usage* usage, flyx_error* err) {
  if (!s || !s->s || !s->engine || !req) return fail_err(err, "null session or request");
  return run_capi_request(
      s, req, usage, err, [](flyx::Request*, std::string*) { return true; },
      [&](flyx::PreparedRequest* prepared_p, flyx::GenerateResult* res, std::string* msg) -> bool {
        using namespace flyx;
        PreparedRequest& prepared = *prepared_p;
        OutputParser* parser = prepared.parser.get();
        bool stop_cb = false;
        std::vector<flyx_token_logprob> cur_lps;
        ContentLogprobAligner lp_aligner;
        if (prepared.gen.logprobs) {
          prepared.gen.on_logprobs = [&](std::string_view text, const int32_t* toks, const flyx_token_logprob* lps,
                                         int n) {
            if (parser) {
              lp_aligner.feed(s->engine->tokenizer(), text, toks, lps, n);
            } else if (lps && n > 0) {
              cur_lps.assign(lps, lps + n);
            } else {
              cur_lps.clear();
            }
          };
        }
        auto send = [&](int kind, const std::string& text, const int32_t* toks, int n, const flyx_token_logprob* lps) {
          if (!cb || stop_cb) return;
          flyx_event ev{kind, text.c_str(), text.size(), toks, n, nullptr, lps};
          if (cb(&ev, user) != 0) stop_cb = true;
        };
        auto send_parsed = [&](const std::vector<OutputEvent>& evs) {
          for (size_t idx = 0; idx < evs.size(); ++idx) {
            const auto& e = evs[idx];
            if (e.kind == OutputEvent::kReasoning) {
              if (prepared.gen.logprobs) (void)lp_aligner.match_slice(e.text, /*collect=*/false);
              send(FLYX_EVENT_REASONING, e.text, nullptr, 0, nullptr);
            } else if (e.kind == OutputEvent::kContent) {
              if (prepared.gen.logprobs) {
                const auto matched = lp_aligner.match_slice(e.text, /*collect=*/true);
                std::vector<int32_t> ids;
                std::vector<flyx_token_logprob> lps;
                ids.reserve(matched.size());
                lps.reserve(matched.size());
                for (const auto& m : matched) {
                  ids.push_back(m.token_id);
                  lps.push_back(m.lp);
                }
                send(FLYX_EVENT_TEXT, e.text, ids.empty() ? nullptr : ids.data(), static_cast<int>(ids.size()),
                     lps.empty() ? nullptr : lps.data());
              } else {
                send(FLYX_EVENT_TEXT, e.text, nullptr, 0, nullptr);
              }
            } else if (e.kind == OutputEvent::kToolCallStart) {
              if (prepared.gen.logprobs && !e.call.name.empty())
                (void)lp_aligner.match_slice(e.call.name, /*collect=*/false);
            } else if (e.kind == OutputEvent::kToolCallDelta) {
              if (prepared.gen.logprobs && !e.text.empty()) (void)lp_aligner.match_slice(e.text, /*collect=*/false);
            } else if (e.kind == OutputEvent::kToolCall) {
              if (prepared.gen.logprobs) {
                std::string_view next_slice;
                for (size_t j = idx + 1; j < evs.size(); ++j) {
                  if ((evs[j].kind == OutputEvent::kContent || evs[j].kind == OutputEvent::kReasoning) &&
                      !evs[j].text.empty()) {
                    next_slice = evs[j].text;
                    break;
                  }
                }
                if (next_slice.empty()) lp_aligner.skip_to_end();
                else lp_aligner.skip_before_tail(next_slice);
              }
              send(FLYX_EVENT_TOOL_CALL,
                   ojson{{"name", e.call.name}, {"arguments", e.call.arguments}}.dump(-1, ' ', false,
                                                                                      ojson::error_handler_t::replace),
                   nullptr, 0, nullptr);
            }
          }
        };
        TextSink sink = [&](std::string_view text, const int32_t* toks, int n) {
          if (parser) {
            send_parsed(parser->feed(text));
          } else {
            const flyx_token_logprob* lps =
                (prepared.gen.logprobs && n > 0 && cur_lps.size() >= size_t(n)) ? cur_lps.data() : nullptr;
            send(FLYX_EVENT_TEXT, std::string(text), toks, n, lps);
            cur_lps.clear();
          }
          return !stop_cb;
        };
        if (generate(*s->s, prepared.gen, sink, res, msg) != 0) return false;
        if (parser) send_parsed(parser->finish());
        if (cb) {
          flyx_event ev{FLYX_EVENT_DONE, nullptr, 0, nullptr, 0, &res->usage, nullptr};
          cb(&ev, user);
        }
        return true;
      });
}

int flyx_capture_activations(flyx_session* s, const flyx_request* req, const flyx_capture_req* cap,
                             flyx_capture_result** out, flyx_usage* usage, flyx_error* err) {
  if (out) *out = nullptr;
  if (!s || !s->s || !s->engine || !req || !cap || !out)
    return fail_err(err, "null session, request, capture spec, or output pointer");
  if (cap->n_hooks <= 0 || !cap->hooks)
    return fail_err(err, "activation capture requires at least one hook");
  if (cap->n_positions < 0 || (cap->n_positions > 0 && !cap->positions))
    return fail_err(err, "invalid capture positions array");
  return run_capi_request(
      s, req, usage, err,
      [&](flyx::Request* rq, std::string* msg) -> bool {
        flyx::ActivationCaptureSpec spec;
        spec.no_prefix_reuse = cap->no_prefix_reuse != 0;
        spec.hooks.reserve(static_cast<size_t>(cap->n_hooks));
        for (int32_t i = 0; i < cap->n_hooks; ++i) {
          const flyx_capture_hook& h = cap->hooks[i];
          if (!h.proj || !*h.proj) return *msg = "capture hook projection name is null or empty", false;
          spec.hooks.push_back({h.layer, h.proj, h.want_in != 0, h.want_out != 0});
        }
        if (cap->n_positions > 0) spec.positions.assign(cap->positions, cap->positions + cap->n_positions);
        rq->capture = std::move(spec);
        return true;
      },
      [&](flyx::PreparedRequest* prepared, flyx::GenerateResult* res, std::string* msg) -> bool {
        if (flyx::generate(*s->s, prepared->gen, {}, res, msg) != 0) return false;
        if (!res->capture) return *msg = "internal error: activation capture produced no result", false;
        const flyx::ActivationCaptureResult cap_res =
            res->capture->to_result(res->usage.prompt_tokens, res->usage.reused_tokens);
        auto result = std::unique_ptr<flyx_capture_result, decltype(&flyx_capture_result_free)>(
            new flyx_capture_result{}, &flyx_capture_result_free);
        result->prompt_tokens = cap_res.prompt_tokens;
        result->reused_tokens = cap_res.reused_tokens;
        const size_t n_pos = cap_res.positions.size();
        result->n_positions = static_cast<int32_t>(n_pos);
        result->positions = copy_array(cap_res.positions.data(), n_pos);
        const size_t n_t = cap_res.tensors.size();
        result->n_tensors = static_cast<int32_t>(n_t);
        if (n_t > 0) {
          auto* tensors = new flyx_capture_tensor[n_t]{};
          result->tensors = tensors;
          for (size_t i = 0; i < n_t; ++i) {
            const flyx::CapturedTensor& src = cap_res.tensors[i];
            tensors[i].name = copy_array(src.name.c_str(), src.name.size() + 1);
            tensors[i].rows = src.rows;
            tensors[i].cols = src.cols;
            tensors[i].data = copy_array(src.data.data(), src.data.size());
          }
        }
        *out = result.release();
        return true;
      });
}

void flyx_capture_result_free(flyx_capture_result* r) {
  if (!r) return;
  if (r->tensors) {
    for (int32_t i = 0; i < r->n_tensors; ++i) {
      delete[] r->tensors[i].name;
      delete[] r->tensors[i].data;
    }
    delete[] r->tensors;
  }
  delete[] r->positions;
  delete r;
}

int flyx_score(flyx_session* s, const flyx_request* prompt_req, const flyx_score_req* score_req,
               flyx_score_result** out, flyx_usage* usage, flyx_error* err) {
  if (out) *out = nullptr;
  if (!s || !s->s || !s->engine || !prompt_req || !score_req || !out)
    return fail_err(err, "null session, prompt_req, score_req, or output pointer");
  const bool has_text = score_req->continuation != nullptr;
  const bool has_toks = score_req->continuation_tokens != nullptr;
  if (has_text == has_toks)
    return fail_err(err, "score_req must specify exactly one of continuation or continuation_tokens");
  if (has_toks && score_req->n_continuation_tokens <= 0)
    return fail_err(err, "n_continuation_tokens must be positive");
  if (score_req->top_logprobs < 0 || score_req->top_logprobs > FLYX_MAX_TOP_LOGPROBS) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "top_logprobs must be between 0 and %d", FLYX_MAX_TOP_LOGPROBS);
    return fail_err(err, buf);
  }
  return run_capi_request(
      s, prompt_req, usage, err,
      [&](flyx::Request* rq, std::string*) -> bool {
        flyx::ScoreSpec spec;
        spec.top_logprobs = score_req->top_logprobs;
        spec.no_prefix_reuse = score_req->no_prefix_reuse != 0;
        if (has_toks) {
          spec.continuations.emplace_back(score_req->continuation_tokens,
                                          score_req->continuation_tokens + score_req->n_continuation_tokens);
        } else {
          rq->score_text_continuations.emplace_back(score_req->continuation);
        }
        rq->score = std::move(spec);
        return true;
      },
      [&](flyx::PreparedRequest* prepared, flyx::GenerateResult* res, std::string* msg) -> bool {
        if (flyx::generate(*s->s, prepared->gen, {}, res, msg) != 0) return false;
        if (!res->score || res->score->results.empty())
          return *msg = "internal error: score produced no result", false;
        const flyx::ScoreResult& sr = *res->score;
        const flyx::ScoreContinuationResult& cr = sr.results[0];
        auto result = std::unique_ptr<flyx_score_result, decltype(&flyx_score_result_free)>(
            new flyx_score_result{}, &flyx_score_result_free);
        const size_t n = cr.tokens.size();
        result->n_tokens = static_cast<int32_t>(n);
        result->prompt_tokens = sr.prompt_tokens;
        result->reused_tokens = sr.cached_tokens;
        result->sum_logprob = cr.sum_logprob;
        result->mean_logprob = cr.mean_logprob;
        if (n > 0) {
          auto ids = std::make_unique<int32_t[]>(n);
          auto lps = std::make_unique<flyx_token_logprob[]>(n);
          for (size_t i = 0; i < n; ++i) {
            ids[i] = cr.tokens[i].token_id;
            lps[i] = cr.tokens[i].lp;
          }
          result->token_ids = ids.release();
          result->logprobs = lps.release();
        }
        *out = result.release();
        return true;
      });
}

void flyx_score_result_free(flyx_score_result* r) {
  if (!r) return;
  delete[] r->token_ids;
  delete[] r->logprobs;
  delete r;
}

int32_t flyx_tokenize(flyx_engine* e, const char* text, int32_t* out, int32_t cap) {
  if (!e || !e->e || !text || cap < 0) return -1;
  try {
    auto ids = e->e->tokenizer().encode_prompt(text);
    if (out && cap > 0) {
      for (int32_t i = 0; i < static_cast<int32_t>(ids.size()) && i < cap; ++i) out[i] = ids[i];
    }
    return static_cast<int32_t>(ids.size());
  } catch (...) {
    return -1;
  }
}

}  // extern "C"
