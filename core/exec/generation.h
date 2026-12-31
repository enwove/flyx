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
//   rounds       launched as the session's RoundChooser names them, one or
//                two in flight (in_flight_limit); each result recorded,
//                checked, shown.  A token the grammar or the thinking budget
//                rejects: the rounds behind it are read, the state is rolled
//                back and the token is chosen again under the mask
//   done         held-back text shown, the session's history set
//
// The tokens a generation produces depend on its request and its session
// only, never on what else runs between its steps.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "core/exec/activations.h"
#include "core/exec/engine.h"
#include "core/exec/execution_loop.h"
#include "core/exec/prefill_checkpoints.h"
#include "core/exec/reply_text.h"
#include "core/exec/score.h"
#include "core/exec/telemetry.h"
#include "core/exec/thinking_budget.h"
#include "core/os/os.h"
#include "core/session/session.h"
#include "core/speculation/chooser.h"
#include "flyx/backend_abi.h"
#include "flyx/flyx.h"

namespace flyx {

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
  int32_t system_end = 0;                 // the template's preamble, instructions and tools precede the first user
  int max_new_tokens = 0;                 // 0 = until a stop or the context is full
  bool prefill_only = false;              // prepare the prompt's reusable state without choosing an output token
  bool park_previous = false;             // another conversation is giving up this slot
  int share_system_prefix = -1;           // last client-marked system boundary another resident slot can use
  bool ignore_eos = false;
  bool stream_token_ids = false;  // deliver IDs immediately even when their text needs more bytes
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
  // format's markers as tokens (thinking_open, thinking_close: prepare_request), are closed once it is spent, and from
  // then on what thinking_refusals refuses is refused (harmony's: what would not make the reply its final message or a
  // tool call; Engine::thinking_refusals), the stop tokens too where it says the reply may not end yet
  // (core/exec/thinking_budget.h); thinking_inside: the prompt leaves a section open.  At least 1 (0 is refused): the
  // first token, which the prompt's last pass chooses, is never the budget's to refuse.
  int thinking_budget = -1;
  std::vector<int32_t> thinking_open, thinking_close;
  std::shared_ptr<const ThinkingBudget::Refusals> thinking_refusals;
  bool thinking_inside = false;
  // A prompt position whose checkpoint is kept through later requests (-1:
  // none): the end of the latest user message.  A new question makes the
  // template drop the thinking of the turns since that message, so the next
  // question's prompt differs from the session right after it.
  int32_t keep_checkpoint = -1;
  // Bench override for this request only. Zero keeps the load's prefill width.
  int prefill_chunk_override = 0;
  bool uniform_decode_experts = false;
  // Bench --prompts per-request prefix reuse (default true): false prefills from token 0, skipping prefix-cache
  // lookup/reuse for this request (Session::prepare with allow_reuse=false).
  bool prefix_reuse = true;
  // Learn and inject dynamic token-signature checkpoints on recurring mid-prompt divergences (default true).
  bool divergence_checkpoints = true;
  // Monitoring: called as the prompt goes to the device with the tokens done
  // (the first call: those reused) and the prompt's length.
  std::function<void(int done, int total)> on_prefill;
  // Monitoring: called as each round is read, with the drafts it verified (its width) and the ones accepted.
  std::function<void(int drafted, int accepted)> on_round;
  // Every round read, with its numbers for a measurement (flyx bench): rows verified (1 + drafts), drafts accepted,
  // tokens emitted, the round plan chosen (-1: a lookup round), the clock's cost of the round (0 where it tells
  // none), and the time since the previous round was read (the first: since the rounds began).
  struct RoundDetail {
    int rows = 0, drafted = 0, accepted = 0, tokens = 0, round = 0;
    double took_ms = 0, interval_ms = 0;
  };
  std::function<void(const RoundDetail&)> on_round_detail;
  // Whether the client has been shown the reply's first output (the scheduler's: its first reasoning, content or tool
  // event; null: the first text the reply published).  Until then a round launched, behind another or with none in
  // flight, is weighed by when it brings that output (UnifiedPlanner::in_flight_limit, plan::first_output_round).
  std::function<bool()> shown;
  // What the request says of its reply's worth to whoever reads it: its own choice of objective (the server's, from
  // "workload" and "first_output_weight"; the C API's, from flyx_request's; none: the load's holds), and whether the
  // reply is streamed to its reader.  A reply the command line generates is, its tokens handed on as they come; the
  // server's as the request asks, and the C API's unless flyx_request::whole_reply says the caller takes it whole (the
  // binding's when a call passes no callback).  plan::reply_objective resolves the two against the load's choice, once a
  // request (Scheduler::submit; Engine::reply_objective for a reply without a scheduler).
  plan::WorkloadChoice workload;
  bool streams = true;
  // Whether it shows a reply at all: a prompt only prepared or scored, or captured from, gives none, and how it is read
  // does not matter.
  bool shows_output() const { return !prefill_only && !score; }
  // Optional multimodal prefill payload (empty for text-only requests).
  std::vector<interfaces::MediaSpan> media_spans;
  std::vector<float> prompt_embeds;          // [prompt_embed_rows.size() * hidden], row-major
  std::vector<int32_t> prompt_embed_rows;    // sorted ascending absolute token indices in `prompt`
  // The prompt's images the session's state held as it was prepared (prepare_request): their spans are in media_spans,
  // their rows not in prompt_embeds; a prefill that reaches one encodes it (Generation).
  struct HeldImage {
    size_t span = 0;  // its index in media_spans
    std::shared_ptr<const interfaces::ImageInput> image;
    int budget = 0;   // its token budget (Engine::image_token_budget)
  };
  std::vector<HeldImage> held_images;
  std::vector<int32_t> pos_3d;               // optional [prompt.size() * 3] = (t, h, w) per token
  std::vector<int32_t> pos_rope_deltas;      // optional [prompt.size() + 1] decode rope_delta per boundary
  int32_t rope_delta = 0;                    // scalar decode offset after prompt when has_mrope
  bool has_mrope = false;
  std::string rendered_text;                 // unexpanded template text (for multimodal history_text_)
  std::vector<interfaces::RenderedImage> rendered_images;  // for multimodal PrefixCache routing
  // Optional prefill-only intermediate activation readout plan (null = disabled, zero overhead).
  std::shared_ptr<ActivationCapturePlan> capture;
  // Per-token log-probabilities during generation (false = disabled, zero overhead).
  bool logprobs = false;
  int top_logprobs = 0;       // 0..FLYX_MAX_TOP_LOGPROBS (requires logprobs == true)
  LogprobSink on_logprobs;    // invoked alongside TextSink for each published slice when logprobs == true
  // Optional teacher-forcing scoring specification (prefill-only; null = disabled, zero overhead).
  std::shared_ptr<ScoreSpec> score;
};

struct GenerateResult {
  flyx_usage usage{};
  double plan_ms = 0.0;  // wall time spent choosing the prefill plan, included in usage.prefill_ms
  std::string stop_string;                // the stop string that ended the generation, if any
  int32_t stop_token = -1;                // the stop token that ended it, if any
  // The tokens the model chose: the reply's, and the stop token that ended it (a round chose that one too).  The
  // first comes with the prompt's prefill, every other from a round: decode_rate and tokens a round count those.
  int output_tokens() const { return usage.new_tokens + (stop_token >= 0 ? 1 : 0); }
  std::string reuse;                      // how the prompt prefix was reused, or why it was not
  // Its prompt's images: what the GPU's memory left them (Engine::encode_image), which a reply whose image was
  // capped gives in its usage (PreparedRequest::images; the scheduler sets it as the request finishes).
  ImageRows images;
  // The plan it ran on (Engine::plan_facts: the epoch, resident experts, the session's layout).
  Engine::PlanFacts plan;
  std::string parked;                     // checkpoints kept when this request displaced a conversation
  int grammar_fixes = 0;                  // tokens the grammar rejected and that were chosen again
  // Tokens the thinking budget refused (the model's choice where only its closing marker's next token may come, or a
  // choice it refuses once it is spent: harmony's, a header's channel other than final's or a call's, a header that
  // would end where it begins neither, the reply's end before either) and that were chosen again under its mask.  The
  // budget's marker tokens chosen under the mask from the start are not among them.
  int thinking_fixes = 0;
  int lookup_rounds = 0;                  // rounds whose drafts were looked up in the sequence
  int lookup_accepted = 0;                // their drafts accepted
  int rounds_behind = 0;                  // rounds launched with another of the reply's in flight
  std::vector<int> drafter_rounds;        // rounds each drafter drafted (Model::drafter_name), by number
  int adaptive_rounds = 0;                // rounds launched on a drafter's adaptive plan (its stop rule's rounds)
  // Rounds of each of the engine's rounds to choose from (Engine::widths(), round_name()), and the drafts they
  // accepted: what the speculation controller chose (lookup rounds apart).
  std::vector<int> round_choices, round_accepted;
  // Populated after host canonicalization when GenerateRequest::capture was active.
  std::shared_ptr<const ActivationCapturePlan> capture;
  // Populated when GenerateRequest::logprobs was true (one entry per published output token).
  std::vector<TokenLogprobEntry> token_logprobs;
  // Populated when GenerateRequest::score was active.
  std::optional<ScoreResult> score;
};

// The longest prompt a context of max_ctx positions takes (flyx_room keeps a round's room after it), and what a
// request whose prompt is longer is told.
inline int prompt_limit(int max_ctx) { return max_ctx - FLYX_MAX_ROWS; }
// Logical token end for page admission. Prefill-only work stops at the prompt.
int request_kv_end(const Engine& engine, const GenerateRequest& request);
// Immutable sequence capacity for a prepared request, including rows the backend may verify past its last output.
int request_capacity(const Engine& engine, const GenerateRequest& request);
std::string prompt_too_long(size_t tokens, int max_ctx);
// What a request whose thinking budget is 0 is told (GenerateRequest::thinking_budget).
inline constexpr const char* kZeroThinkingBudget = "a thinking budget is at least 1 token";

// The backend's launch of a round of `seqs`, by `launch`.
struct RoundLaunch {
  int rc = 0;
  exec::DeviceClock::Job job;  // shared by every member of a successful launch
  bool captured = false;  // a capture held the host, even if the graph did not fit
  double paced_ms = 0.0;  // what it took keeping pace with the device: none of a capture
};
RoundLaunch launch_round_of(const Engine& engine, flyx_seq* const* seqs, size_t n,
                            const std::function<int()>& launch);

class Generation {
 public:
  // `req` (and the grammar and cancel flag it points to) must outlive the
  // generation.  sink may be empty.  The session is in use until the
  // generation is destroyed.
  // `objective`: what the reply's time is worth, resolved with the request (the scheduler's jobs'); else here
  // (Engine::reply_objective).
  Generation(Session* s, const GenerateRequest& req, const plan::ReplyObjective& objective, TextSink sink);
  Generation(Session* s, const GenerateRequest& req, TextSink sink);
  ~Generation();
  // Fresh text prompt, no checkpoints. Solve through the same pass split as prefill without launching it.
  static exec::PreparedStep preview_prefill(Engine& engine, int rows, exec::PrefillPreview& preview);
  Generation(const Generation&) = delete;
  Generation& operator=(const Generation&) = delete;

  enum class Progress { kWorked, kBusy, kDone };
  // The next unit of work.  wait: wait for the device when the unit needs it.
  // Without it, only what does not have to wait is done: kBusy when the
  // device is still working for this generation and there is nothing else to do.
  Progress advance(bool wait);
  bool done() const { return phase_ == Phase::kDone; }
  // Once done: it ended as a reply (how: result().usage.finish_reason), or
  // failed with error().  oom() is true when the failure came from backend
  // device or host memory exhaustion (FLYX_ERR_OOM / FLYX_ERR_HOST_OOM).
  bool failed() const { return failed_; }
  bool oom() const { return oom_; }
  const std::string& error() const { return error_; }
  const GenerateResult& result() const { return result_; }
  Session* session() const { return s_; }

  // ---- rounds of several sessions -----------------------------------------
  // Batched, a generation does not launch its rounds: the scheduler asks each for the rounds it
  // could launch now (round_candidates: the chooser's, its state unchanged), picks one each and
  // which go out together (UnifiedPlanner::plan_batches), has each take its pick
  // (commit_round: its plan and parameters), launches them together (launch_batch) and tells
  // each (launched, or launch_failed).  Reading the results stays the generation's.  A tree
  // runs alone: plain rounds of several sessions read the weights once for all of them.
  struct NextRound {
    flyx_plan* plan = nullptr;
    flyx_gen_params g{};  // its mask and given drafts point into this generation, valid until it advances
    RoundChoice round{};
    int rows = 0;
  };
  void set_batched(bool on) {
    if (on != batched_) decide_anew();
    batched_ = on;
    s_->rounds().batched(on);
  }
  // Batched: the host's turn between the scheduler's launches (plan::HostTurn::ms; 0: none timed), and what a
  // millisecond of the other sessions whose rounds go out in step costs (their ms_weight): a round this generation
  // holds back holds back theirs.
  void set_in_step(double turn_ms, double others_weight) {
    host_turn_ms_ = turn_ms;
    in_step_weight_ = others_weight;
  }
  double ms_weight() const { return objective_.ms_weight(shown()); }
  // Whether this generation has the device to itself (the scheduler's only one running): only then does the clock
  // between its reads tell what its rounds cost (Engine::round_costs).  A generation run alone is (generate()).  Either
  // way past a change, the next round read is not timed: the other's work may still be on the device when it runs.
  void set_alone(bool on) {
    if (on != alone_) untime_round();
    alone_ = on;
  }
  // The scheduler worked beside the rounds in flight (the next conversation's session made ahead), sharing the host and
  // the driver with them: the round read next tells no cost.
  void untime_round() {
    read_ms_ = 0;
    for (auto& pending : launched_) pending.began_ms = 0;
    decide_anew();
  }
  // In the round phase with its reply going on: it will want rounds (round_ready: one now).
  bool in_rounds() const { return phase_ == Phase::kRounds && launching_; }
  bool round_ready() const;
  // Rounds that may be in flight together now: with none, one; with one, two where the reply's objective prices the
  // second below nothing (UnifiedPlanner::in_flight_limit), decided once a launch and a read.
  int in_flight_limit() const;
  // The client has been shown the reply's first output (GenerateRequest::shown).
  bool shown() const;
  // Rounds launched and not yet read.
  int in_flight() const { return in_flight_; }
  // The next call that waits for the device would not wait.
  bool device_ready();
  // Publish this generation's decode home at its live position (UnifiedExecutionLoop::prepare_step on a 1-row decode
  // work; a home already active publishes nothing): after the prompt, at a K/V bucket crossing or a mid-decode
  // rebalance, and before each Scheduler batch.  True with nothing to publish off the unified loop.
  bool ensure_decode_home(std::string* err = nullptr, bool* oom = nullptr,
                          std::optional<plan::PromptTransfers> prompt = {});
  // Steady batched decode fast path for Scheduler::launch_rounds(): borrows the session's active decode home without
  // snapshotting or copying UnifiedPlan when phase=1, within the current decode bucket, no rebalance is due, and the
  // session's binding is active; falls back to full ensure_decode_home() whenever re-publication is needed.
  bool ensure_batch_decode_home(std::string* err = nullptr, bool* oom = nullptr);
  bool unified_active() const { return unified_active_; }
  // Candidate rounds for joint batch scheduling (UnifiedPlanner::plan_batches); does not advance chooser state.
  // Follow with commit_round() for the selected candidate before launching (room: its plan::ScheduledRound's).
  bool round_candidates(std::vector<RoundCandidate>* out);
  void commit_round(const RoundChoice& choice, NextRound* out, int room);
  void launched(const NextRound& r, const RoundLaunch& call) {
    if (in_flight_ > 0) e_->device_clock().kept_pace(&launched_[0].job, call.job, call.paced_ms);
    result_.rounds_behind += in_flight_ > 0;
    launched_[in_flight_++] = {r.round, call.job};  // the time between reads is the batch's
    decide_anew();
    result_.adaptive_rounds += r.g.stop_policy != nullptr;  // prepare_round gives one with the adaptive plan only
  }
  void launch_failed(const std::string& why, bool oom = false) { fail("launch: " + why, true, oom); }

 private:
  enum class Phase { kStart, kAdmission, kPrefill, kFinishPrefill, kRounds, kDone };

  bool start();
  // Its steps: what the request may not ask, the rounds' parameters (g_, its stops, the thinking budget, the mask).
  bool check_request();
  bool set_parameters();
  bool admit(bool wait);
  // The session's state brought to the prompt's longest reusable prefix, the held images past it encoded again.
  bool reuse_state(bool allow_replay, bool allow_divergence, int* reused);
  // The first token chosen from the state at the prompt's end, the whole prompt reused; *replayed false: the backend
  // keeps none there, and nothing was touched.
  bool replay_prompt_end(bool* replayed);
  // Where the prompt's passes from `reused` take checkpoints (ckpts_), and so where they are cut.
  void place_checkpoints(int reused);
  bool prefill();
  bool finish_prefill();
  // The routes of the prompt's rows learned, and the decode home for what follows it.
  bool settle_after_prompt();
  // Takes them of the state at pos_, in their order; false where one the prompt needs was not taken.
  bool take_checkpoints(const std::vector<CheckpointTake>& takes, bool* oom = nullptr);
  bool checkpoint_prompt_end(bool* oom = nullptr);
  // The prompt's images as the session takes them (null: none).
  const std::vector<interfaces::MediaSpan>* media() const {
    return req_.media_spans.empty() ? nullptr : &req_.media_spans;
  }
  // How a fresh prefill of the prompt, under this request's boundaries, ends its passes (no last pass for an
  // alignment above 1 or passes of a round's rows: no round tails there).
  plan::FreshPasses fresh_passes() const;
  const flyx_seq_limits& prefill_limits();
  // The pass width asked for (the request's, else the load's --prefill-chunk) at the backend's alignment; 0: none.
  int explicit_chunk() const;
  // Asks the backend to read ahead the token tables of the prompt's rows from `pos` (input_prep.h: beat 2), once for a
  // position: as the request is admitted, then as each later pass starts, before its planning.
  void read_ahead(int pos);
  // prefill_ex, told the device's clock.
  int launch_pass(flyx_plan* plan, const flyx_prefill_input& in, const flyx_gen_params* sample);
  // What prefill_ex takes for `pass`: its tokens, the image rows inside it (their indices in *embed_rows, which must
  // outlive the call) and its positions.  kept_at: where the backend keeps a state inside it (-1: nowhere).
  flyx_prefill_input prefill_input(const plan::PrefillPass& pass, int kept_at, std::vector<int32_t>* embed_rows) const;
  // The held images (GenerateRequest::held_images) a prefill from `from` reaches, encoded: their rows with the
  // request's, by position, in held_rows_ and held_embeds_.  false (failed) where one does not encode as the session
  // holds it.
  bool encode_held(int from);
  // The rounds' phase starts, the prompt's token delivered; more: the reply goes on past it.
  void begin_rounds(bool more);
  bool round(bool wait, bool* busy);
  // The round plan of drafter `drafter`'s chain of `drafts` drafts (-1: none).
  long chain_plan(int drafter, int drafts) const;
  // A round in flight, as the device's clock knows it: the context at launch, whether none was in flight then,
  // and Engine::generation_epoch() there.
  struct LaunchedRound {
    RoundChoice round;
    exec::DeviceClock::Job job;
    int at = 0;
    bool idle = false;
    uint64_t epoch = 0;
    // When it began on the device (0: unknown): at launch, or, launched behind another, as that one ended,
    // by its price until read and then by the time between reads. A launch may have held back the read itself.
    double began_ms = 0;
  };
  // A round read, and what the clock says of it.
  struct ReadRound {
    flyx_round_result r{};
    flyx_token_logprob logprobs[FLYX_MAX_WIDE_ROWS]{};
    LaunchedRound was;
    std::optional<double> device_ms;
    long ran = -1;           // the round plan whose work it did (ran_as), a lookup round's its width's index
    double took_ms = 0.0;    // 0: the clock tells none.  The fixed rounds' costs learn it, and the chooser holds a
                             // drafter's adaptive rounds to plain decoding by it (RoundChooser::result)
    double interval_ms = 0;  // since the round read before it
  };
  // round()'s steps.  Before a launch, with none in flight: the reply's state staged for the disk, and the decode home
  // moved where one is due.
  void stage_reply();
  bool settle_next_home();
  // The oldest round read: its cost learned, the reply's counts, the chooser told, and whether the next round needs
  // another decode home.
  bool read_round(ReadRound* out);
  bool learn_cost(const ReadRound& read);
  void count_round(const ReadRound& read);
  void tell_chooser(const ReadRound& read, bool costs_learned);
  void check_home();
  long ran_as(const RoundChoice& was, const flyx_round_result& r) const;
  bool finish_up();
  // The request is over with an error; reset: the device state is unknown; oom: backend memory exhaustion.
  bool fail(std::string msg, bool reset, bool oom = false);
  // ... a backend call's, which returned `rc`: what the backend says of it, `otherwise` where it says nothing.
  bool refused(const char* call, int rc, const char* otherwise = "failed");
  // The request is over as it should be.  False, as fail().
  bool ended(int finish_reason);
  // The prompt and what the client saw of the reply become the session's conversation (Session::publish).
  void keep_conversation(const std::vector<int32_t>& reply, size_t published, int32_t stop_token);
  bool cancelled() const;
  // The penalties, where the request has any, count these `n` tokens as the reply's.
  bool penalize(const int32_t* reply, int n);
  // The lookup rounds' index of the prompt, made while its last pass runs.
  void warm_lookup();
  // masked: the round's first token is chosen under the mask (fill_mask); again: that token is chosen again, the
  // model's choice there refused.  An adaptive choice the session's device cannot stop now (masked, or the backend's
  // seq_stops_on_device says no) is launched as the fixed round it names, and *round says so (adaptive false, its
  // plan's width).
  void prepare_round(RoundChoice* round, bool masked, bool again, flyx_gen_params* params, flyx_plan** plan);
  bool launch(RoundChoice round, bool masked, bool again);
  // Tells the chooser which drafters' adaptive rounds the session's device stops now (Engine::drafter_stops_on_device):
  // before every choice, as a session's graphs or its K/V's home may change between rounds.
  void sync_device_stops();
  // The index of the first token of `r` the grammar or the thinking budget rejects, or -1; the tokens before it
  // advance both.  again: r's first token was chosen again (choose_again), the model's choice there refused.
  int rejected(const flyx_round_result& r, bool again);
  // Whether a token is constrained: a grammar, or a thinking budget (fill_mask then gives the tokens allowed).
  bool constrained() const { return (req_.grammar || thinking_.active()) && !grammar_over_; }
  // mask_: the tokens the grammar allows, and of them only the one the thinking budget forces where it writes that
  // token whatever the model would choose (ThinkingBudget::imposed), or where the token is chosen again (again: the
  // model's choice refused; where the budget is just spent, the close's next token then comes in its place, and where
  // it refuses a choice, every token but those it refuses there).
  void fill_mask(bool again);
  // Counts and shows a result's tokens up to a stop; false when the reply has ended.
  bool read_round_logprobs(const flyx_round_result& r, flyx_token_logprob* lps);
  bool deliver(const flyx_round_result& r, const flyx_token_logprob* lps = nullptr);
  // Token `bad` of `r` does not fit the grammar or the thinking budget: show what came before it,
  // undo the rest and choose it again under the mask.
  bool choose_again(const flyx_round_result& r, int bad, const flyx_token_logprob* lps = nullptr);
  // Teacher-forcing continuation scoring (called from finish_prefill when req_.score != nullptr).
  bool require_decode_home(const char* fallback_err = nullptr, std::optional<plan::PromptTransfers> prompt = {});
  bool prepare_score_chunk(int begin, int end, const char* unified_err,
                           std::unique_lock<std::recursive_mutex>* resource_lock, flyx_plan** pass_plan,
                           int* chunk_rows);
  bool run_score();
  bool score_continuation(size_t k, std::vector<flyx_token_logprob>* lps);
  // A later continuation's first token: from the state at the prompt's end where the backend holds it, else that end
  // run again.
  bool score_first_token(int32_t target, flyx_token_logprob* out);
  // The log-probability of `target` after the state at the prompt's end; *scored false: the backend holds none.
  bool score_head(int32_t target, flyx_token_logprob* out, bool* scored);
  bool rewind_prompt(bool allow_replay, int* pos);
  bool run_score_prompt_tail(int start_pos, int32_t target_id, int top_k, flyx_token_logprob* out_lp);
  bool run_score_continuation(const std::vector<int32_t>& cont, int top_k, flyx_token_logprob* out_lps,
                              bool return_to_decode);

  Session* s_;
  Engine* e_;
  const flyx_backend_api* api_;
  const GenerateRequest& req_;
  const plan::ReplyObjective objective_;
  // The prompt's embedding rows with the held images' a prefill reaches (encode_held), where held_from_ names one.
  std::vector<int32_t> held_rows_;
  std::vector<float> held_embeds_;
  size_t held_from_ = SIZE_MAX;  // the first held image encoded (SIZE_MAX: none)
  bool request_started_ = false;
  ReplyText reply_;
  GenerateResult result_;
  std::string error_;
  bool failed_ = false;
  bool oom_ = false;
  Phase phase_ = Phase::kStart;

  flyx_gen_params g_{};
  flyx_tree_calibration tree_cal_{};  // a tree round's calibration as launched (flyx_gen_params::tree_calibration)
  std::vector<uint32_t> mask_;     // the tokens the grammar and the thinking budget allow, for a launch that needs them
  ThinkingBudget thinking_;        // GenerateRequest::thinking_budget
  int n_ = 0;                      // prompt tokens
  int max_new_ = 0;
  double started_ms_ = 0, decoding_ms_ = 0;
  // prefill
  std::optional<flyx_seq_limits> prefill_limits_;
  PrefillCheckpoints ckpts_;       // which checkpoints the prompt's passes take, and where
  std::optional<plan::PrefillPass> ran_;  // the last pass submitted (none: the state is the reused one)
  exec::DeviceClock::Pass pass_;          // ... as the device's clock knows it
  int pos_ = 0;                    // prompt tokens given to the device
  int read_ahead_pos_ = -1;        // where read_ahead was last asked from (-1: nowhere)
  plan::PrefillPassSchedule prefill_schedule_;  // the prompt's passes (prefill_passes.h) and the next one
  int saved_prefill_chunk_ = 0;  // A positive width must be restored on completion, failure or destruction.
  void restore_forced_width();
  plan::FreshPasses fresh_;        // fresh_passes()
  int tail_start_ = -1;            // the last pass computed as a round: where its round tail starts, the prompt's
                                   // restore point in place of its end (-1: none; Session::round_tail)
  // reply
  int emitted_ = 0;                // tokens counted against max_new
  plan::DecodedMix read_;          // the round read last, as the planner is told it (UnifiedPlanner::round_read)
  bool memory_moved_ = false;      // other programs took device memory or gave it back before or during decoding
  int finish_ = 0;                 // flyx_finish_reason once the reply has ended
  flyx_token_logprob score_first_lp_{};
  bool score_first_ready_ = false;
  // rounds
  bool every_ = false;             // GenerateRequest::grammar_reference
  bool grammar_over_ = false;      // the reply took a stop token the request goes on past (ignore_eos): nothing
                                   // after it is checked, by the grammar or the thinking budget
  bool launching_ = false;
  bool again_ = false;             // the oldest round in flight is choose_again's: its first token chosen again
  int64_t next_disk_stage_ = 0;    // next accepted position at which to stage generated KV (0: no disk tier)
  bool stage_due_ = false;         // drain outstanding rounds before reading their state
  bool batched_ = false;           // the scheduler launches its rounds (round_candidates, commit_round)
  int in_flight_ = 0;
  LaunchedRound launched_[FLYX_MAX_IN_FLIGHT];  // the rounds in flight, oldest first
  // When the last round was read (0: none since the rounds began or the device was last shared); alone: set_alone().
  double read_ms_ = 0;
  double trace_read_ms_ = 0;  // last read timestamp for on_round_detail interval_ms (not cleared when untiming)
  bool alone_ = true;
  // A round behind the one in flight (in_flight_limit).
  double tokens_until_shown_ = 1;   // the tokens a reply has given when its first output is shown, the load's mean
                                    // (UnifiedPlanner::reply_estimates) as this one's rounds began
  double host_turn_ms_ = 0, in_step_weight_ = 0;  // set_in_step
  double turn_from_ms_ = 0;         // the last read, where the host's time since is its turn (0: other work since)
  mutable int behind_limit_ = 0;    // the planner's choice, kept until the next launch or read (0: not asked since)
  int decide_behind() const;
  // The next launch follows other work than a read, or other sessions: no turn to time, the choice made again.
  void decide_anew() {
    turn_from_ms_ = 0;
    behind_limit_ = 0;
  }
  // How far off the first output is and what it weighs, for the rounds launched meanwhile.
  plan::FirstOutputWait first_output_wait() const;

  // Unified execution loop state (core/exec/execution_loop.h):
  // Runs every prompt pass and decode/speculative round through UnifiedPlanner -> PlanAllocator -> async feedback.
  exec::UnifiedExecutionLoop unified_loop_;
  bool unified_active_ = false;
  plan::UnifiedPlan unified_prefill_plan_{};  // the latest solve for the remaining prompt (replaced on a recompute)
  plan::HandPlanShape unified_prefill_pass_shape_{};  // the shape the current pass was prepared and lowered with
  // The pass in flight, for its sample (end_prefill_timing).
  struct TimedPass {
    int64_t pos = 0;
    int rows = 0;
    double began_ms = 0.0;
  };
  std::optional<TimedPass> timed_pass_;
  // The latest prompt solve's pass where it was one whole pass, so that the solve priced exactly what it bound: that
  // pass's in-place reads (its walk's, as the bytes the mapped rate moves in their time:
  // plan::mapped_equivalent_host_read_bytes) are the pass's when it is timed.
  struct SolvedPass {
    int64_t pos = 0;
    int rows = 0;
    double host_read_bytes = 0.0;
  };
  std::optional<SolvedPass> solved_pass_;
  int64_t unified_decode_replan_at_ = -1;
  int64_t unified_decode_bucket_pos_ = 0;
  bool unified_replan_due_ = false;
  // After each round's tokens: the reply's first output, once shown, is told the planner
  // (UnifiedPlanner::note_first_shown), and a decode home of its own is asked for where the planner has the layouts
  // weighed within the reply (UnifiedPlanner::weighing_due).
  void note_shown();
  bool ended() const;  // the reply decodes no more
  bool shown_noted_ = false;
  bool move_waits_ = false;        // the last weighing's move, for the first output to be shown
  bool rehome_for_move_ = false;   // the replan due is for that weighing alone
  // This prompt's pass ran on the bound decode layout (unified_bound_prefill_pass): nothing was solved or published for
  // it, and the decode home after it keeps that layout where it still serves the rounds (ensure_decode_home).
  std::optional<plan::PromptTransfers> bound_prompt_;
  plan::HeatCheckLedger heat_ledger_;  // the mid-decode heat check's (UnifiedPlanner::heat_check_due)
  // A WorkBatch at this session's own capacity where it carries a bound K/V geometry (unified_session_capacity.h),
  // else the engine's global: every unified step of this generation (prefill, continuation, decode, rebalance) asks
  // through here, so the session's layout is the one place its manifests are sized for.
  plan::WorkBatch unified_work_batch(int rows, int64_t pos_begin, bool is_decode_round) const;
  // Bind the unified loop to this session's K/V geometry and capacity from pos_begin (where
  // Engine::unified_loop_available).  Every request that reaches a pass, a replayed head or a round binds before it:
  // the backend's bound plan may be another session's, even when its geometry and capacity are identical.
  void unified_bind_session(int pos_begin);
  void forget_round_times();  // the rounds' costs learned so far, where no other generation learns them
  void check_heat_rebalance();
  // The pass from pos_ and the plan it runs on.  With resource plans (unified_active_) the remaining prompt is solved
  // once, each pass published before it runs, and solved again only where another session's publish came between or
  // the allocator refused the pass; without, its passes have the session's own width and run on the load's plan.
  // False: failed.
  bool next_prefill_pass(plan::PrefillPass* out, flyx_plan** pass_plan);
  // Without: nothing to solve or publish, the passes split by the rules a solved width is.
  bool next_load_pass(plan::PrefillPass* out, flyx_plan** pass_plan);
  // With: the remaining prompt solved and its first pass bound, prefill_schedule_ at that pass.  Refused: why, and in
  // `again` whether another solve may do better.
  exec::PreparedExecution solve_prompt(bool* again);
  // The backend's plan for a pass bound with `shape`, lowered where none is held.  Null: failed (fail()'s `reset`).
  flyx_plan* lowered_pass(const plan::HandPlanShape& shape, bool reset);
  // The prompt's remainder as one pass on the bound decode layout, nothing solved or published: where the session holds
  // its workspace (seq_limits' bound_rows), the rules every pass is cut by leave it one pass (PrefillPassSplit), the
  // permanent prefill plan runs its rows and the planner keeps that layout for it
  // (UnifiedExecutionLoop::prompt_on_bound_decode).  The schedule then holds that pass.  False: solve as any prompt, or
  // failed (failed_: the pass's plan refused).
  bool unified_bound_prefill_pass(plan::PrefillPass* out, flyx_plan** pass_plan);
  void log_bound_pass(int rows) const;
  // The schedule's next pass's bind, compiled while the pass before it runs (PlanAllocator::compile_ahead); the pass
  // holds the CompilingAhead inside resource_plan_mu, so the compile is joined before that lock is let go.
  exec::PlanAllocator::CompilingAhead compile_next_pass_ahead();
  // What decides where the remaining prompt's passes end, besides their planned shape.
  plan::PrefillPassInputs prefill_pass_inputs() const;
  plan::PrefillPassLimitsReader pass_limits_reader();
  exec::PreparedStep plan_remaining_prefill(exec::PrefillPreview* preview = nullptr);
  // The timed pass in flight has run (prefill_schedule_'s next one starts, or its token was read): its sample.
  void end_prefill_timing();
  void unified_record_prefill_metrics(int rows, int64_t pos_begin, double elapsed_ms);
  void unified_record_decode_metrics(int rows, int64_t pos_begin, double elapsed_ms);
};

// Tells the generations whose rounds go out in step the host's turn between their launches and the others' time each
// holds back with its own (Generation::set_in_step).
void weigh_in_step(const std::vector<Generation*>& in_step, const plan::HostTurn& turn);

// Runs a request to its end on the calling thread (the C API, the command
// line, tests).  0, or -1 with *err.
int generate(Session& s, const GenerateRequest& req, const TextSink& sink, GenerateResult* result, std::string* err);

// The unified loop's SessionBinding for `s` from pos_begin: the K/V geometry its sequence was made with (on the unified
// manifest load alone, else none: the static sizing) and the capacity that geometry was sized for.  What a Generation
// binds its loop to, so a session's manifests are sized in this one place whoever asks.
interfaces::SessionBinding unified_session_binding(Engine& e, const Session& s, int pos_begin);

// Whether a prompt can run on the engine at all (not empty, fits the context, every token in the vocabulary), else
// why not: what a generation checks as it starts, for a caller that checks many prompts before running any.
bool prompt_runs(const Engine& e, const std::vector<int32_t>& prompt, std::string* why);

}  // namespace flyx
