// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Generation: one request running on one session, advanced a step at a time.
//
// A step is one unit of work on the device: a prefill pass launched, or
// rounds launched and one result handled.  Whoever owns the GPU thread calls
// advance() until it says done, and may advance other generations in between
// (core/exec/scheduler): what a generation has done and what it does next is
// in this object, not on a call stack.  Asked not to wait, advance() does
// only what the device is ready for, so the thread can turn to another
// generation while the device works for this one.
//
//   start        checks the request, brings the session to the longest usable
//                prefix of the prompt
//   prefill      a pass per step, cut at the checkpoint positions; the last
//                pass also chooses the first token
//   first token  read, checked against the grammar, shown; the prompt's
//                checkpoint taken
//   rounds       launched as the session's RoundChooser names them, two in
//                flight; each result recorded, checked, shown.  A token the
//                grammar rejects: the rounds behind it are read, the state is
//                rolled back and the token is chosen again under the mask
//   done         held-back text shown, the session's history set
//
// The tokens a generation produces depend on its request and its session
// only, never on what else runs between its steps.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/prefill_passes.h"
#include "core/exec/reply_text.h"
#include "core/exec/telemetry.h"
#include "core/exec/thinking_budget.h"
#include "core/session/session.h"
#include "core/speculation/chooser.h"
#include "flyx/backend_abi.h"
#include "flyx/flyx.h"

namespace flyx {

// A conversation's disk and prompt-prefix anchors: a checkpoint at the first pass start of each run of this many
// tokens (Generation::prefill).
inline constexpr int kAnchorTokens = 10 * 1024;

class GrammarMatcher;

struct SamplingParams {
  float temperature = 0;     // 0 = greedy
  float top_p = 1;
  int top_k = 0;
  uint64_t seed = 0;
  // What a token already chosen in this reply loses from its logit: once
  // (presence), and per time it was chosen (frequency).  0 = off.  The choice
  // stays exact under speculation (ops/sampling/sampling.h).
  float presence_penalty = 0;
  float frequency_penalty = 0;
  // Relaxed acceptance of drafts (flyx_gen_params; lossy: then speculation changes the output).  0 = off.
  float accept_min_p = 0;    // a draft within this fraction of the top token's probability is accepted
  float accept_typical = 0;  // Medusa's typical acceptance: probability above min(eps, sqrt(eps) exp(-entropy))
};

struct GenerateRequest {
  std::vector<int32_t> prompt;            // the whole conversation, as tokens
  PromptEncoding prompt_encoding;         // how its text was read (prepare_request); unknown for given tokens
  std::vector<int32_t> checkpoints;       // prompt positions worth a checkpoint (message boundaries)
  std::vector<int32_t> cache_prefixes;    // explicit client cache breakpoints in ascending order
  int32_t system_end = 0;                 // system instructions and tools precede the first user
  int max_new_tokens = 0;                 // 0 = until a stop or the context is full
  bool prefill_only = false;              // prepare the prompt's reusable state without choosing an output token
  bool park_previous = false;             // another conversation is giving up this slot
  int share_system_prefix = -1;           // last client-marked system boundary another resident slot can use
  bool ignore_eos = false;
  SamplingParams sampling;
  std::vector<std::string> stop;          // stop strings: generation ends before the first one
  std::vector<int32_t> stop_tokens;       // extra stop tokens (besides the model's end-of-sequence)
  const std::atomic<bool>* cancel = nullptr;  // set from another thread to stop (also between prefill passes)
  // The grammar the reply must match (core/grammar), or null.  Checked token
  // by token; a token it rejects is chosen again with its mask.
  GrammarMatcher* grammar = nullptr;
  // Tests: mask every round's first token, one round in flight.  On an engine
  // without a drafter this is constrained decoding by its definition, which
  // the checked path must reproduce exactly.
  bool grammar_reference = false;
  // The most tokens the reply thinks (Anthropic's thinking.budget_tokens; -1: no limit): its thinking sections, the
  // format's markers as tokens (thinking_open, thinking_close: prepare_request), are closed once it is spent
  // (core/exec/thinking_budget.h); thinking_inside: the prompt leaves a section open.
  int thinking_budget = -1;
  std::vector<int32_t> thinking_open, thinking_close;
  bool thinking_inside = false;
  // A prompt position whose checkpoint is kept through later requests (-1:
  // none): the end of the latest user message.  A new question makes the
  // template drop the thinking of the turns since that message, so the next
  // question's prompt differs from the session right after it.
  int32_t keep_checkpoint = -1;
  // Monitoring: called as the prompt goes to the device with the tokens done
  // (the first call: those reused) and the prompt's length.
  std::function<void(int done, int total)> on_prefill;
  // Monitoring: called as each round is read, with the drafts it verified (its width) and the ones accepted.
  std::function<void(int drafted, int accepted)> on_round;
  // Optional multimodal prefill payload (empty for text-only requests).
  std::vector<interfaces::MediaSpan> media_spans;
  std::vector<float> prompt_embeds;          // [prompt_embed_rows.size() * hidden], row-major
  std::vector<int32_t> prompt_embed_rows;    // sorted ascending absolute token indices in `prompt`
  std::vector<int32_t> pos_3d;               // optional [prompt.size() * 3] = (t, h, w) per token
  std::vector<int32_t> pos_rope_deltas;      // optional [prompt.size() + 1] decode rope_delta per boundary
  int32_t rope_delta = 0;                    // scalar decode offset after prompt when has_mrope
  bool has_mrope = false;
  std::string rendered_text;                 // unexpanded template text (for multimodal history_text_)
  std::vector<interfaces::RenderedImage> rendered_images;  // for multimodal PrefixCache routing
};

struct GenerateResult {
  flyx_usage usage{};
  std::string stop_string;                // the stop string that ended the generation, if any
  int32_t stop_token = -1;                // the stop token that ended it, if any
  // The tokens the model chose: the reply's, and the stop token that ended it (a round chose that one too).  The
  // first comes with the prompt's prefill, every other from a round: decode_rate and tokens a round count those.
  int output_tokens() const { return usage.new_tokens + (stop_token >= 0 ? 1 : 0); }
  std::string reuse;                      // how the prompt prefix was reused, or why it was not
  // Its prompt's images: what the GPU's memory left them (Engine::encode_image), which a reply whose image was
  // capped gives in its usage (PreparedRequest::images; the scheduler sets it as the request finishes).
  ImageRows images;
  // The plan it ran on (Engine::plan_facts: the epoch, resident experts, the session's layout) and what its boundary
  // decided (Engine::plan_boundary: kept, why, or moved from and to).
  Engine::PlanFacts plan;
  std::string plan_note;
  std::string parked;                     // checkpoints kept when this request displaced a conversation
  int grammar_fixes = 0;                  // tokens the grammar rejected and that were chosen again
  int lookup_rounds = 0;                  // rounds whose drafts were looked up in the sequence
  int lookup_accepted = 0;                // their drafts accepted
  std::vector<int> drafter_rounds;        // rounds each drafter drafted (Model::drafter_name), by number
  int adaptive_rounds = 0;                // rounds launched on a drafter's adaptive plan (its stop rule's rounds)
  // Rounds of each of the engine's rounds to choose from (Engine::widths(), round_name()), and the drafts they
  // accepted: what the speculation controller chose (lookup rounds apart).
  std::vector<int> round_choices, round_accepted;
};

// The longest prompt a context of max_ctx positions takes (flyx_room keeps a round's room after it), and what a
// request whose prompt is longer is told.
inline int prompt_limit(int max_ctx) { return max_ctx - FLYX_MAX_ROWS; }
// Immutable sequence capacity for a prepared request, including rows the backend may verify past its last output.
int request_capacity(const Engine& engine, const GenerateRequest& request);
std::string prompt_too_long(size_t tokens, int max_ctx);

class Generation {
 public:
  // `req` (and the grammar and cancel flag it points to) must outlive the
  // generation.  sink may be empty.  The session is in use until the
  // generation is destroyed.
  Generation(Session* s, const GenerateRequest& req, TextSink sink);
  ~Generation();
  Generation(const Generation&) = delete;
  Generation& operator=(const Generation&) = delete;

  enum class Progress { kWorked, kBusy, kDone };
  // The next unit of work.  wait: wait for the device when the unit needs it.
  // Without it, only what does not have to wait is done: kBusy when the
  // device is still working for this generation and there is nothing else to do.
  Progress advance(bool wait);
  bool done() const { return phase_ == Phase::kDone; }
  // Once done: it ended as a reply (how: result().usage.finish_reason), or
  // failed with error().
  bool failed() const { return failed_; }
  const std::string& error() const { return error_; }
  const GenerateResult& result() const { return result_; }
  Session* session() const { return s_; }

  // ---- rounds of several sessions -----------------------------------------
  // Batched, a generation does not launch its rounds: the scheduler asks each for the rounds it
  // could launch now (round_candidates: the chooser's, its state unchanged), picks one each and
  // which go out together (core/speculation/batch_schedule.h), has each take its pick
  // (commit_round: its plan and parameters), launches them together (launch_batch) and tells
  // each (launched, or launch_failed).  Reading the results stays the generation's.  A tree
  // runs alone; DV's warm-up (no tree) may go out beside other sessions' warm-ups, its canvas
  // pass a sequence at a time (the backend's).  DV does not draft while batched, so only a
  // --cycle that names its warm-up batches it: plain rounds of several sessions read the
  // weights once for all of them.
  struct NextRound {
    flyx_plan* plan = nullptr;
    flyx_gen_params g{};  // its mask and given drafts point into this generation, valid until it advances
    RoundChoice round{};
    int rows = 0;
  };
  void set_batched(bool on) {
    batched_ = on;
    s_->rounds().batched(on);
  }
  // Whether this generation has the device to itself (the scheduler's only one running): only then does the clock
  // between its reads tell what its rounds cost (Engine::round_costs).  A generation run alone is (generate()).  Either
  // way past a change, the next round read is not timed: the other's work may still be on the device when it runs.
  void set_alone(bool on) {
    if (on != alone_) read_ms_ = 0;
    alone_ = on;
  }
  // In the round phase with its reply going on: it will want rounds (round_ready: one now).
  bool in_rounds() const { return phase_ == Phase::kRounds && launching_; }
  bool round_ready() const;
  // Rounds launched and not yet read, and rounds read since it began; ran: the device has run the oldest one (or, with
  // none in flight, all it was given).
  int in_flight() const { return in_flight_; }
  long rounds_read() const { return rounds_read_; }
  bool ran() const { return device_ready(); }
  // Its prompt's passes go to the device (the device has one to run, or is about to); first_token_due: the last one
  // has gone, the reply's first token not yet read (its rounds begin once it is).
  bool prefilling() const { return phase_ == Phase::kPrefill || phase_ == Phase::kFinishPrefill; }
  bool first_token_due() const { return phase_ == Phase::kFinishPrefill && !req_.prefill_only; }
  // False: no round to launch now (not in the round phase, its reply over, or its rounds in flight at the limit).
  bool next_round(NextRound* out);
  // Candidate rounds for joint batch scheduling (core/speculation/batch_schedule.h); does not advance chooser state.
  // Follow with commit_round() for the selected candidate before launching.
  bool round_candidates(std::vector<RoundCandidate>* out);
  void commit_round(const RoundChoice& choice, NextRound* out);
  void launched(const NextRound& r) {
    launch_ms_[in_flight_] = kUntimed;  // batched: the time between reads is the batch's
    launch_at_[in_flight_] = 0;
    launch_idle_[in_flight_] = false;
    launch_epoch_[in_flight_] = 0;
    launched_[in_flight_++] = r.round;
    result_.adaptive_rounds += r.g.stop_policy != nullptr;  // prepare_round gives one with the adaptive plan only
  }
  void launch_failed(const std::string& why) { fail("launch: " + why, true); }

 private:
  enum class Phase { kStart, kAdmission, kPrefill, kFinishPrefill, kRounds, kDone };

  bool start();
  bool admit(bool wait);
  // The prompt's passes from `from` (cuts_, passes_) and where a later step reads the state they leave (reads_):
  // the first such read past `from`.
  int plan(int from);
  // The first read past `at`, a position before the prompt's end: reads_ ends at it (plan_reads).
  int read_past(int at) const;
  // The checkpoints a pass takes at its start besides the one due from the pass before: an anchor for a prefix a
  // cache keeps, the last pass's start for a prompt asked again, and (tail_pass: where it may be) a round tail's.
  Session::Anchor anchor_at(const PrefillPass& p) const;
  bool before_last(const PrefillPass& p) const;
  bool tail_pass(const PrefillPass& p) const;
  bool prefill(bool wait);
  bool finish_prefill();
  bool checkpoint_prompt_end();
  // How a fresh prefill of the prompt, under this request's boundaries, ends its passes (no last pass for an
  // alignment above 1 or passes of a round's rows: no round tails there).
  FreshPasses fresh_passes() const;
  // The passes' split from `from` (prefill_passes.h): the session's passes, or its prefill loan's, at cuts_.
  PassCuts pass_cuts(int from) const;
  // reads_ for passes_.
  void plan_reads();
  bool round(bool wait, bool* busy);
  long ran_as(const RoundChoice& was, const flyx_round_result& r) const;
  bool finish_up();
  // The next call that waits for the device would not wait.
  bool device_ready() const;
  // The request is over with an error; reset: the device state is unknown (the rounds in flight read first, the
  // session reset).
  bool fail(std::string msg, bool reset);
  bool cancelled() const;
  bool penalized() const { return g_.presence_penalty != 0.f || g_.frequency_penalty != 0.f; }
  void prepare_round(const RoundChoice& round, bool masked, flyx_gen_params* params, flyx_plan** plan);
  bool launch(const RoundChoice& round, bool masked);
  // The index of the first token of `r` the grammar or the thinking budget rejects, or -1; the tokens before it
  // advance both.
  int rejected(const flyx_round_result& r);
  // Whether a token is constrained: a grammar, or a thinking budget (fill_mask then gives the tokens allowed).
  bool constrained() const { return (req_.grammar || thinking_.active()) && !grammar_over_; }
  // mask_: the tokens the grammar allows, and of them only the one the thinking budget forces when it forces one.
  void fill_mask();
  // Counts and shows a result's tokens up to a stop; false when the reply has ended.
  bool deliver(const flyx_round_result& r);
  // Token `bad` of `r` does not fit the grammar or the thinking budget: show what came before it,
  // undo the rest and choose it again under the mask.
  bool choose_again(const flyx_round_result& r, int bad);

  Session* s_;
  Engine* e_;
  const flyx_backend_api* api_;
  const GenerateRequest& req_;
  bool request_started_ = false;
  // The plan chooser's shadow (Engine::plan_shadow): its counters at the request's start, the prompt's passes.
  PlanShadow::Begin shadow_;
  bool shadowed_ = false;
  uint64_t shadow_epoch_ = 0;
  int shadow_passes_ = 0;
  void shadow_begin(int reused);
  void shadow_end();
  ReplyText reply_;
  GenerateResult result_;
  std::string error_;
  bool failed_ = false;
  Phase phase_ = Phase::kStart;

  flyx_gen_params g_{};
  std::vector<uint32_t> mask_;     // the tokens the grammar and the thinking budget allow, for a launch that needs them
  ThinkingBudget thinking_;        // GenerateRequest::thinking_budget
  int n_ = 0;                      // prompt tokens
  int max_new_ = 0;
  double started_ms_ = 0, decoding_ms_ = 0;
  // Engine::generation_epoch() at started_ms_: where it moved by the first token, another generation of the engine
  // began or ended during the prefill (finish_prefill).
  uint64_t prefill_epoch_ = 0;
  // prefill
  std::vector<int> cuts_;          // prompt positions where a pass ends and a checkpoint is taken
  size_t cut_ = 0;
  std::vector<PrefillPass> passes_;  // the prompt's passes (prefill_passes)
  size_t pass_ = 0;                // the next one
  std::vector<int> reads_;         // where a later step reads their state (prefill_reads), ascending: n_ the last
  int from_ = 0;                   // where the passes start (plan)
  int told_ = 0, reach_ = 0;       // the last pass that may leave something out: its read and reach (prefill_reads)
  bool live_ok_ = false;           // the live state serves this prompt's reads (start(): Session::prepare's live)
  int pos_ = 0;                    // prompt tokens given to the device
  int keep_ = -1;                  // the cut whose checkpoint is kept
  bool ends_at_boundary_ = false;  // a requested checkpoint is the prompt's end: the last pass's start is kept for it
  bool checkpoint_due_ = false;    // the pass in flight ends at a cut, or crosses one: its checkpoint, once it has run
  int crossed_cut_ = -1;           // when >= 0, the intra-pass cut that checkpoint_due_ will capture
  bool due_keep_ = false;          // that checkpoint is the kept one (keep_)
  bool end_keep_ = false;          // the last pass crossed keep_, or keep_ is the prompt's end: the checkpoint after
                                   // the first token is the kept one
  bool replayed_first_ = false;    // prompt was reused whole; first token came from replay_head instead of prefill
  bool prefill_loaned_ = false;    // this generation used a temporary wide prefill loan
  FreshPasses fresh_;              // fresh_passes()
  int tail_start_ = -1;            // the last pass computed as a round: where its round tail starts, the prompt's
                                   // restore point in place of its end (-1: none; Session::round_tail)
  // reply
  int emitted_ = 0;                // tokens counted against max_new
  int finish_ = 0;                 // flyx_finish_reason once the reply has ended
  // rounds
  bool every_ = false;             // GenerateRequest::grammar_reference
  bool grammar_over_ = false;      // the reply took a stop token the request goes on past (ignore_eos): nothing
                                   // after it is checked, by the grammar or the thinking budget
  bool launching_ = false;
  int64_t next_disk_stage_ = 0;    // next accepted position at which to stage generated KV (0: no disk tier)
  bool stage_due_ = false;         // drain outstanding rounds before reading their state
  bool batched_ = false;           // the scheduler launches its rounds (round_candidates, commit_round)
  int in_flight_ = 0;
  long rounds_read_ = 0;
  RoundChoice launched_[FLYX_MAX_IN_FLIGHT];  // the rounds in flight, oldest first
  // ... when each was launched (os::now_ms; kUntimed: never timed, the device not this generation's alone), the
  // context it was launched at and whether none was in flight then; when the last round was read (0: none since the
  // rounds began or the device was last shared); alone: set_alone().
  static constexpr double kUntimed = 1e300;
  double launch_ms_[FLYX_MAX_IN_FLIGHT] = {};
  int launch_at_[FLYX_MAX_IN_FLIGHT] = {};
  bool launch_idle_[FLYX_MAX_IN_FLIGHT] = {};
  uint64_t launch_epoch_[FLYX_MAX_IN_FLIGHT] = {};  // Engine::generation_epoch() at its launch
  double read_ms_ = 0;
  bool alone_ = true;
};

// Runs a request to its end on the calling thread (the C API, the command
// line, tests).  0, or -1 with *err.
int generate(Session& s, const GenerateRequest& req, const TextSink& sink, GenerateResult* result, std::string* err);

// Whether a prompt can run on the engine at all (not empty, fits the context, every token in the vocabulary), else
// why not: what a generation checks as it starts, for a caller that checks many prompts before running any.
bool prompt_runs(const Engine& e, const std::vector<int32_t>& prompt, std::string* why);

}  // namespace flyx
