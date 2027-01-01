/* Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
 *
 * Public C API.  One engine per loaded model; sessions keep conversation
 * state on the device so a follow-up request only pays for its new tokens.
 */
#ifndef FLYX_H
#define FLYX_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#if defined(FLYX_BUILDING)
#define FLYX_API __declspec(dllexport)
#else
#define FLYX_API __declspec(dllimport)
#endif
#else
#define FLYX_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* The version of this API: one number, raised with every change to a struct's
 * layout or a function's signature here (a field added, moved or retyped
 * counts: the structs carry no size of their own).  A binding that mirrors
 * the structs (python/flyx/__init__.py) carries the number it was written
 * for and refuses a library that answers another, rather than reading a
 * struct laid out differently from the one it writes. */
#define FLYX_API_VERSION 10u  /* 10: added workload and first_output_weight to flyx_load_options and flyx_request,
                                  whole_reply to flyx_request (9: auto_level; 8: logprobs/top_logprobs and flyx_score /
                                  flyx_score_result_free; 7: flyx_capture_activations; 6: FLYX_KV_NVFP4;
                                  5: resource_plan_file) */
FLYX_API uint32_t flyx_api_version(void);

typedef struct flyx_engine flyx_engine;
typedef struct flyx_session flyx_session;

typedef struct {
  char message[512];
} flyx_error;

/* flyx_load_options.kv */
#define FLYX_KV_DEFAULT 0
#define FLYX_KV_FP8 1
#define FLYX_KV_16 2
/* 4-bit K/V (E2M1, an E4M3 scale per 16 values, a float row factor per head);
 * refused where the kernels lack it. */
#define FLYX_KV_NVFP4 3

/* flyx_load_options.auto_level: how much precision the settings left at their
 * default may give for speed or context (docs/models.md, Automatic settings). */
#define FLYX_AUTO_DEFAULT 0    /* only what was verified on the model at the context */
#define FLYX_AUTO_AGGRESSIVE 1 /* a small loss measured on the architecture */

typedef struct {
  int32_t max_ctx;          /* exact tokens per session. 0 and -1 select the largest length that fits,
                               bounded by the training context when the model declares one. */
  const char* backend;      /* "cuda", "cpu_ref" or NULL to pick the best available */
  const char* backend_dir;  /* where backend libraries live; NULL = next to the executable */
  int32_t speculative;      /* use the model's drafters (default 1) */
  int32_t verbose;
  const char* drafter;      /* "mtp" | "dflash2" | "dflash" | "dspark" | "dspine" | "eagle4" | "all" (chosen
                               every round; EAGLE-4 in MTP's place) |
                               "none" | NULL = the drafter files' drafters and the model file's MTP layer, else its
                               block drafter (DFlash2, DFlash, DSpark, DSpine or EAGLE-4); on "cuda" a block drafter
                               only where it costs the model no room on the GPU and the model has no MTP layer, or
                               where its rounds pay for it, its and the model's without it both measured; the MTP
                               layer beside it only where its measured rounds pay for it too (auto_level); "cpu_ref"
                               keeps every drafter nobody named */
  int32_t width;            /* drafts per round; 0 = choose each round (default) */
  int32_t prefill_chunk;    /* requested prefill width in rows, 0 = plan each prompt automatically */
  int32_t kv;               /* the K/V cache: FLYX_KV_DEFAULT (0: chosen at load as auto_level allows, from the model's
                               default: NVFP4 on Muse Glimmer 1.5 global layers, FP8 on other architectures whose
                               kernels support FP8 K/V, binary16 on Gemma 4), FLYX_KV_FP8 (e4m3, a scale per position
                               and head: half the memory), FLYX_KV_NVFP4 (4-bit K/V, about 0.58x FP8's bytes) or
                               FLYX_KV_16 (binary16, llama.cpp's) */
  const char* backend_options; /* "key=value,..." for the backend (see its documentation); NULL = none */
  const char* activations;  /* PREFILL[/DECODE], the inputs of prefill passes then of rounds (DECODE = PREFILL where
                               left out); NULL = as each weight's file has it. "q8": GGML blocks in 8 bits (their
                               default, llama.cpp's); "bf16", "mxfp8", "mxfp8/q8": MXFP4 weights (gpt-oss's experts)
                               as vLLM, as SGLang, or SGLang's prefill with llama.cpp's rounds; "nvfp4/bf16" (or
                               "nvfp4"): NVFP4 weights' NVFP4 prefill whatever the file says; "exact": every format's
                               own rounding everywhere. Other weights as without the word; a backend that cannot
                               compute a mode refuses the model (docs/models.md, Precision) */
  const char* chat_template; /* a Jinja chat template's source, used instead of the model file's; NULL = the file's */
  const char* drafter_file; /* drafters in files of their own: a GGUF holding the MTP layer, Gemma 4's assistant (its
                               directory or its GGUF), or a block drafter's file (python/convert --draft alone);
                               several separated by newlines; NULL = none */
  const char* mmproj_file;  /* multimodal projector / vision encoder companion GGUF (e.g. mmproj-BF16.gguf); NULL = none */
  int32_t no_vision;        /* 1 = skip loading any vision encoder even if present in the model or companion */
  const char* vision_device; /* "disk" | "host" | "gpu" | "auto" (NULL = disk: 0 VRAM, 0 locked host RAM) */
  const char* vision_quant;  /* "q8" | "exact" | "nvfp4" (NULL = q8: Q8_0 on float vision linears) */
  int32_t vision_max_tokens; /* per-image merged visual token cap (0 = auto by context size) */
  const char* shard_file;    /* more files of a GGUF model (--shard), several separated by newlines: one of its split's
                                files from another directory, or an extra shard such as llama.cpp's PLE-only GGUF
                                beside its PLE-less one; NULL = none */
  const char* resource_plan_file; /* optional hand-written JSON resource plan (--resource-plan-file); NULL = auto */
  int32_t auto_level;        /* FLYX_AUTO_DEFAULT (0) or FLYX_AUTO_AGGRESSIVE */
  /* The load's choice of what a reply's time is worth (--workload, --first-output-weight; docs/server.md, "The
   * reply's objective"), which a request's own (flyx_request) overrides. workload: "auto" | "chat" | "agent" |
   * "batch". first_output_weight: what the time until a reply's first output weighs beside its whole time, from 0 to
   * 1e6, read during the call. NULL: not given. Any other value fails the load. */
  const char* workload;
  const double* first_output_weight;
} flyx_load_options;

typedef struct {
  const char* role;         /* "system" | "user" | "assistant" */
  const char* content;
  const char* reasoning;    /* assistant thinking, may be NULL */
} flyx_message;

typedef struct {
  /* Exactly one input: token ids, chat messages (structs or OpenAI-style
   * JSON), or raw text. */
  const int32_t* tokens;
  int32_t n_tokens;
  const flyx_message* messages;
  int32_t n_messages;
  const char* text;
  int32_t enable_thinking;  /* chat only: 1 = model thinks first (template default) */
  int32_t max_new_tokens;   /* 0 = until a stop token or the context is full */
  float temperature;        /* 0 = greedy */
  int32_t ignore_eos;
  float top_p;              /* 0 or 1 = off */
  int32_t top_k;            /* 0 = off */
  uint64_t seed;            /* sampling noise; 0 = random */
  const char* const* stop;  /* stop strings: output ends before the first one */
  int32_t n_stop;
  /* OpenAI chat format as JSON text, instead of `messages`: an array of
   * {"role", "content", "reasoning_content", "tool_calls", "tool_call_id"}. */
  const char* messages_json;
  const char* tools_json;   /* chat only: JSON array of tool definitions (OpenAI format) */
  /* chat only: 1 = deliver thinking as REASONING events and tool calls as
   * TOOL_CALL events; TEXT events then carry only the answer. */
  int32_t split_output;
  /* chat only, OpenAI format as JSON text, NULL = the default ("auto", plain
   * text): tool_choice ("auto", "none", "required" or {"type": "function",
   * "function": {"name": ...}}) and response_format ({"type": "json_object"}
   * or {"type": "json_schema", "json_schema": {"schema": {...}}}). Tool calls
   * are held to their tools' schemas and a JSON answer to its schema; a
   * tool_choice that requires a call ("required" or a function) together with
   * a JSON response_format is refused. */
  const char* tool_choice_json;
  const char* response_format_json;
  int32_t single_tool_call;  /* chat only: 1 = at most one tool call per reply */
  /* What a token already chosen in this reply loses from its logit (the
   * OpenAI definition; 0 = off): once, and per time it was chosen. */
  float presence_penalty;
  float frequency_penalty;
  /* Per-token log-probabilities (API version 8): logprobs != 0 attaches exact
   * log_softmax for each emitted token (and up to top_logprobs in
   * 0..FLYX_MAX_TOP_LOGPROBS top alternatives) on FLYX_EVENT_TEXT events. */
  int32_t logprobs;
  int32_t top_logprobs;
  /* This reply's own choice: workload and first_output_weight as flyx_load_options takes them (NULL: not given; any
   * other value fails the call). The first given of this request's weight, its workload, the load's weight and the
   * load's workload holds. whole_reply != 0: the caller reads the reply only once it is whole, so auto weighs it as
   * an agent's, not a chat's; on_event gets its events all the same. flyx_score and flyx_capture_activations show
   * no output: a first output weighs 0 there whatever these say. */
  const char* workload;
  const double* first_output_weight;
  int32_t whole_reply;
} flyx_request;

#ifndef FLYX_TOKEN_LOGPROB_DEFINED
#define FLYX_TOKEN_LOGPROB_DEFINED
#define FLYX_MAX_TOP_LOGPROBS 20
typedef struct {
  float logprob;                            /* exact log_softmax of chosen/target token */
  int32_t n_top;                            /* 0..FLYX_MAX_TOP_LOGPROBS */
  int32_t top_ids[FLYX_MAX_TOP_LOGPROBS];   /* sorted descending by logprob, ties broken by lower token id */
  float top_logprobs[FLYX_MAX_TOP_LOGPROBS];
} flyx_token_logprob;
#endif /* FLYX_TOKEN_LOGPROB_DEFINED */

typedef enum {
  FLYX_EVENT_TEXT = 1,       /* decoded text (complete UTF-8) and the tokens behind it */
  FLYX_EVENT_DONE = 2,
  FLYX_EVENT_REASONING = 3,  /* split_output: thinking text */
  FLYX_EVENT_TOOL_CALL = 4   /* split_output: {"name": ..., "arguments": {...}} as JSON text */
} flyx_event_kind;

typedef enum {
  FLYX_FINISH_STOP = 1,  /* stop token */
  FLYX_FINISH_LENGTH = 2,
  FLYX_FINISH_CANCEL = 3,
  FLYX_FINISH_ERROR = 4
} flyx_finish_reason;

typedef struct {
  int32_t prompt_tokens;    /* tokens in the request */
  int32_t reused_tokens;    /* of those, already in the session state */
  int32_t new_tokens;       /* tokens generated */
  int32_t rounds;           /* decode rounds */
  int32_t accepted_drafts;
  int32_t drafted;          /* drafts verified (sum of round widths) */
  double prefill_ms, decode_ms;
  int32_t finish_reason;    /* flyx_finish_reason */
} flyx_usage;
/* finish_reason is FLYX_FINISH_STOP for stop tokens and stop strings;
 * a reply that ends in tool calls also finishes with FLYX_FINISH_STOP. */

typedef struct {
  int32_t kind;             /* flyx_event_kind */
  const char* text;
  size_t text_len;
  const int32_t* tokens;
  int32_t n_tokens;
  const flyx_usage* usage;             /* DONE only */
  const flyx_token_logprob* logprobs;  /* [n_tokens] when req->logprobs != 0 on TEXT events, else NULL */
} flyx_event;

/* Return non-zero to cancel the generation. */
typedef int (*flyx_event_fn)(const flyx_event* ev, void* user);

FLYX_API flyx_engine* flyx_load(const char* path, const flyx_load_options* opts, flyx_error* err);
/* Release this handle once calls using it have returned. Each existing session keeps
 * the model loaded and can continue generating until that session is freed. */
FLYX_API void flyx_unload(flyx_engine* engine);
FLYX_API const char* flyx_backend_name(const flyx_engine* engine);

/* Returns NULL if the session cannot be allocated. */
FLYX_API flyx_session* flyx_session_new(flyx_engine* engine);
/* Release once all calls using this session, including flyx_generate and flyx_cancel, have returned. */
FLYX_API void flyx_session_free(flyx_session* s);
/* Blocks until the generation ends; events arrive on the calling thread.
 * Sessions of one engine may generate on several threads at once; a session
 * serves one generation at a time. */
FLYX_API int flyx_generate(flyx_session* s, const flyx_request* req, flyx_event_fn on_event, void* user,
                     flyx_usage* usage, flyx_error* err);
/* Safe from any thread. */
FLYX_API void flyx_cancel(flyx_session* s);

/* Prefill-only intermediate activation readout (API version 7). */
typedef struct {
  int32_t layer;    /* target decoder layer index [0, n_layers) */
  const char* proj; /* canonical name (e.g. "gdn.out", "attn.o", "mlp.down") or HF alias (e.g. "linear_attn.out_proj") */
  int32_t want_in;  /* 0 or 1 */
  int32_t want_out; /* 0 or 1 */
} flyx_capture_hook;

typedef struct {
  const flyx_capture_hook* hooks;
  int32_t n_hooks;
  const int32_t* positions; /* prompt token positions; negative indices resolve from n_tokens (NULL/0 = [-1]) */
  int32_t n_positions;
  int32_t no_prefix_reuse;  /* 1 = force fresh prefill from position 0; 0 = allow prefix reuse up to min(positions) */
} flyx_capture_req;

typedef struct {
  const char* name;  /* e.g. "layers.0.gdn.out.in", "layers.3.attn.o.out" */
  int32_t rows;      /* n_positions */
  int32_t cols;      /* feature dimension */
  const float* data; /* row-major float32 [rows * cols], valid until flyx_capture_result_free */
} flyx_capture_tensor;

typedef struct {
  const flyx_capture_tensor* tensors;
  int32_t n_tensors;
  int32_t prompt_tokens;
  int32_t reused_tokens;
  const int32_t* positions; /* resolved sorted ascending unique non-negative prompt positions */
  int32_t n_positions;
} flyx_capture_result;

/* Prefill `req` on `s` and read back intermediate activations specified by `cap` without decoding new tokens.
 * Returns 0 on success with `*out` owned by the caller (release via flyx_capture_result_free). */
FLYX_API int flyx_capture_activations(flyx_session* s, const flyx_request* req, const flyx_capture_req* cap,
                                      flyx_capture_result** out, flyx_usage* usage, flyx_error* err);
FLYX_API void flyx_capture_result_free(flyx_capture_result* r);

/* Teacher-forcing continuation scoring (API version 8). */
typedef struct {
  /* Exactly one continuation input: UTF-8 text or explicit token IDs. */
  const char* continuation;             /* UTF-8 continuation text (NULL when continuation_tokens is set) */
  const int32_t* continuation_tokens;   /* explicit continuation token IDs (NULL when continuation is set) */
  int32_t n_continuation_tokens;        /* > 0 when continuation_tokens is set */
  int32_t top_logprobs;                 /* 0 = target logprob only; 1..FLYX_MAX_TOP_LOGPROBS = also top-K */
  int32_t no_prefix_reuse;              /* 1 = force fresh prefill from pos 0; 0 = allow prefix reuse */
} flyx_score_req;

typedef struct {
  int32_t n_tokens;                     /* number of scored continuation tokens */
  int32_t prompt_tokens;                /* prompt token count */
  int32_t reused_tokens;                /* prompt tokens reused from session/cache */
  double sum_logprob;                   /* sum of target token logprobs */
  double mean_logprob;                  /* sum_logprob / n_tokens (0.0 if n_tokens == 0) */
  const int32_t* token_ids;             /* [n_tokens] scored continuation token IDs */
  const flyx_token_logprob* logprobs;   /* [n_tokens] exact per-token logprobs, valid until flyx_score_result_free */
} flyx_score_result;

/* Teacher-force `score_req`'s continuation after `prompt_req` on `s` without decoding new tokens.
 * Returns 0 on success with `*out` owned by the caller (release via flyx_score_result_free). */
FLYX_API int flyx_score(flyx_session* s, const flyx_request* prompt_req, const flyx_score_req* score_req,
                        flyx_score_result** out, flyx_usage* usage, flyx_error* err);
FLYX_API void flyx_score_result_free(flyx_score_result* r);

/* Tokenizer access: the tokens flyx_generate feeds for `text` as a raw prompt (the tokenizer's prefix first, such
   as MiniCPM5's <s>; special tokens read everywhere). Returns the number of tokens (may exceed cap; call again). */
FLYX_API int32_t flyx_tokenize(flyx_engine* e, const char* text, int32_t* out, int32_t cap);

#ifdef __cplusplus
}
#endif
#endif /* FLYX_H */
