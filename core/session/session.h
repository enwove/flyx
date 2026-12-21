// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Session: one conversation's state.  The device state and the tokens behind
// it, how a new prompt reuses it (prepare: continue, roll back, restore a
// checkpoint), its checkpoints, what the client saw of the last reply, and
// what the session has learned about its drafts.
//
// A session holds state and the rules for reusing it; it does not run
// anything.  A Generation (core/exec/generation.h) moves the state forward,
// through the calls under "the state, as a generation moves it".
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/exec/engine.h"
#include "core/interfaces/resource_manifest.h"
#include "core/resources/ledger.h"
#include "core/session/ckpt_value.h"
#include "core/session/divergence.h"
#include "core/session/store.h"
#include "core/speculation/chooser.h"
#include "flyx/backend_abi.h"

namespace flyx {

struct SnapshotRates;

// How a fresh prefill of a prompt, under its request's boundaries, ends its passes (Session::round_tail).
struct FreshPasses {
  int cut = 0;    // its last boundary, where its last passes start (0: none)
  int last = -1;  // where its last pass starts (-1: no round tails, at an alignment above 1 or passes of a round's
                  // rows)
  // Where its passes longer than a round's rows end: at the prompt's end `n`, or where a last pass of a round's rows or
  // fewer starts.
  int64_t long_end(int64_t n) const { return last >= 0 && n - last <= FLYX_MAX_ROWS ? last : n; }
};

class Session {
 public:
  explicit Session(Engine* e) : e_(e) {}
  ~Session();
  // The one session of a caller of its own, its decode rounds recorded (commit).
  bool init(std::string* err) {
    if (!init(e_->full_session(), err)) return false;
    while (commit(0, 0)) {}
    return true;
  }
  // kBackendOom: the device refused a session its ledger had room for (FLYX_ERR_OOM); kHostOom: the backend refused
  // the session's page-locked host memory (FLYX_ERR_HOST_OOM), for a request the same (a session at rest released for
  // it, else 503), but no reason for fewer experts on the device.  kBudget: the reservation of the requested (OWNER)
  // bill was refused (another reservation won the room a pre-check saw; the caller waits for it).  kOffBudget: the
  // reservation of the build's own OFF bill was refused (the paged slots are held, or the layout names OFF): that
  // bill, not the requested OWNER bill, is what no room was had for, and *refused_bill carries it.
  enum class InitFailure { kError, kBudget, kOffBudget, kBackendOom, kHostOom };
  // A request's advice where the backend refused a session the admission had room for (kBackendOom, kHostOom):
  // closing other programs gives memory they hold back, and where it does not (Windows kept refusing the process after
  // the other program had freed its memory), only a restart did.
  static constexpr const char* kRefusedAdvice =
      "If this keeps happening after other programs close, restart flyx (with a shorter --ctx if it happens again).";
  // refused_bill (where given): on failure, the bill last tried (the OFF bill where failure is kOffBudget).
  bool init(const plan::SessionPlan& plan, std::string* err, InitFailure* failure = nullptr,
            plan::SessionPlan* refused_bill = nullptr);
  int capacity() const { return plan_.layout.max_ctx; }
  // The rows a prefill pass of this session takes at most: the engine's passes, no wider than its sequence was made
  // for (a request's plan widens them for the sessions made after it: Engine::plan_move).
  int pass_rows() const;
  int seq_rows() const { return seq_rows_; }  // the engine's prefill rows when its sequence was made (0: none)
  const flyx_seq_size& bytes() const { return plan_.size; }
  Engine* engine() const { return e_; }
  uint64_t plan_session_id() const { return plan_session_id_; }
  // Null where init failed (the engine had no room for the session, or seq_new failed) or was not called; a
  // generation on such a session fails with init_error() (empty: init was not called).
  flyx_seq* seq() { return seq_; }
  const std::string& init_error() const { return init_error_; }
  const plan::SessionPlan& plan() const { return plan_; }
  // The K/V geometry the backend gave this session's sequence (ABI 113 seq_kv_geometry: its capacity and each target
  // cache's home), read once where the unified path made the sequence and frozen with it, for every manifest of the
  // session to size its caches alike (interfaces::SessionBinding::kv_geometry).  Null: no sequence, one the old path
  // made, a load that is not the unified manifest load, or a backend that states none (the static sizing).  Never
  // asked of the backend after the sequence is made.
  const std::shared_ptr<const interfaces::SessionKvGeometry>& kv_geometry() const { return kv_geometry_; }
  // Named sessions all use FLYX_PAGED_KV_SESSION. Zero is the uninitialized layout.
  int32_t paged_kv() const { return paged_kv_; }
  // True for every session whose sequence bound any paged objects.
  bool paged_owner() const { return paged_owner_; }

  // ---- the same state in another layout (a request's plan, Engine::plan_move) ----------------
  struct Relayout {
    bool moved = false;   // the session is on the new layout (false: still on its old one, or on none)
    uint64_t bytes = 0;   // the state's snapshot: these bytes went to host memory and came back
    double ms = 0;        // the whole move, the sequences' release and creation among it
    int from = 0, at = 0; // the state's position before, and after (the latest a fresh prefill reproduces)
  };
  // Moves this session's state to a sequence of layout `to`: a checkpoint of the state saved to host memory, the
  // sequence and its leases released, one of `to` created, the snapshot loaded into it.  Where positions and copies
  // are placed never changes their bits (snapshots load across placements, `to` keeping the caches' formats and the
  // AUTO switch), so what follows is the same as without the move.  The session's other checkpoints go (their slots
  // were the old sequence's).  Only between rounds with nothing in flight on the sequence.  next: the prompt about
  // to run, whose token at the state's end is the snapshot's next input.  false with *err: `to` was refused, or its
  // sequence takes no snapshot of the state (the session back on its old layout, its state there: out->moved false,
  // seq() set); seq() null where neither layout could be created again.
  bool relayout(const plan::SessionPlan& to, const std::vector<int32_t>& next, Relayout* out, std::string* err);
  // relayout in two halves, for a caller that changes what the device holds in between (Engine's request plans):
  // detach saves the state to host memory and releases the sequence and its leases (false: nothing changed, the
  // session where it was); attach creates the sequence of `to` and loads the state.  Between them the session has no
  // sequence.  attach refused (false, seq() null: `to` could not be created, or takes no snapshot of the state) leaves
  // the state parked and the session's history as it was, for another layout (*failure: kBackendOom where the device
  // refused a sequence its ledger had room for, kHostOom where the host's page-locked memory was refused); abandon
  // gives them up where none can be made.  detach is save_state then release_sequence: between those the session keeps
  // its sequence and serves on it as before (only the slot the save used is forgotten), the parked state then dropped.
  struct Parked {
    static constexpr uint64_t kPiece = SnapshotStore::kPieceBytes;
    std::vector<HostBuffer> pieces;
    std::vector<void*> at_piece;
    uint64_t bytes = 0;     // the state's snapshot (0: nothing to keep)
    int from = 0, at = 0;   // the state's position, and the checkpoint's
    plan::SessionPlan plan; // the plan it left
    double t0 = 0;
  };
  // host_room: the host memory the state may take; a checkpoint larger than it is refused before any of it is
  // allocated (the session keeps its sequence).
  bool detach(Parked* out, std::string* err, uint64_t host_room = UINT64_MAX);
  bool save_state(Parked* out, std::string* err, uint64_t host_room = UINT64_MAX);
  void release_sequence();
  bool attach(const plan::SessionPlan& to, Parked& parked, const std::vector<int32_t>& next, Relayout* out,
              std::string* err, InitFailure* failure = nullptr);
  void abandon(Parked& parked);

  // ---- the unified path's admission (init) -------------------------------------------------
  // A sequence there is leased at the exact bill of the build it gets, never at a bill saved before (the loaded
  // sessions' is the first session's, the slots' owner's; a session after it builds in its own memory, at another).
  // The calls an admission makes, apart from the engine so that a test drives them over a scripted backend: quote and
  // reserve run under the admission lock (Engine::session_mu_), make outside it, release under it or not.
  using KvGeometry = std::shared_ptr<const interfaces::SessionKvGeometry>;
  struct AdmissionPorts {
    virtual ~AdmissionPorts() = default;
    // The requested layout built in paged_kv (FLYX_PAGED_KV_OWNER or _OFF): its bill and frozen K/V geometry (false
    // with *err: refused).
    virtual bool quote(int32_t paged_kv, plan::SessionPlan* bill, KvGeometry* geometry, std::string* err) = 0;
    // The bill's leases taken (false with *err and nothing taken: the budget has no room for it), and given back.
    virtual bool reserve(const plan::SessionPlan& bill, std::string* err) = 0;
    virtual void release(const plan::SessionPlan& bill) = 0;
    // seq_new_in of the bill's layout: its return, *out set only where it made the sequence.
    virtual int make(const plan::SessionPlan& bill, flyx_seq** out) = 0;
  };
  struct Admitted {
    flyx_seq* seq = nullptr;  // the sequence made, its bill leased (null: none made and nothing leased)
    plan::SessionPlan plan;   // its bill (the last tried where none was made)
    KvGeometry geometry;      // its geometry (null where none was made)
    int32_t paged_kv = FLYX_PAGED_KV_LIVE;  // the mode of that bill
    int rc = 0;               // the last make's return: nonzero where a build refused (0: one made, or none tried)
    InitFailure failure = InitFailure::kError;  // none made: kBudget/kOffBudget the reservation (plan its bill), else by rc
    std::string err;          // where none was made before a make failed: why (a make's failure: rc alone)
  };
  // owner_first: an OWNER build quoted, leased and made first, and where the slots refuse it busy (nothing made, the
  // only refusal retried), its lease given back and an OFF build quoted, leased and made once.  Where the budget has
  // no room for the OWNER bill but an OFF bill asks less of some memory, that OFF bill is admitted instead (the slots
  // may be held already: an OWNER build would be refused busy, the session would take OFF's), once.  !owner_first:
  // OFF alone.  `admission` is held on entry and released on return.
  static Admitted admit(AdmissionPorts& ports, std::unique_lock<std::recursive_mutex>& admission, bool owner_first);

  // ---- what a new prompt can keep of this session ----------------------------------------
  // Tokens for `text` (a whole rendered conversation).  Where the text
  // continues this session's published history (else that of a conversation
  // whose checkpoints are in the store), the history keeps its tokens and only
  // the rest is encoded: re-encoding a reply can split it into other tokens
  // than the ones generated, which would end the reusable prefix early.  Only
  // where `literal` reads the history's prompt as it was read (PromptEncoding);
  // else the whole text is encoded, as for a session without a history.
  // literal: where special tokens are read (RenderedChat::literal); null: everywhere.
  std::vector<int32_t> tokenize(const std::string& text, const std::vector<TextSpan>* literal = nullptr,
                                std::string* how = nullptr) const;
  // Common prefix of `prompt` (with optional multimodal spans) and the tokens this session has seen.
  size_t common_prefix(const std::vector<int32_t>& prompt,
                       const std::vector<interfaces::MediaSpan>* media = nullptr) const;
  // The last request's prompt and what the client saw of its reply.
  const std::vector<int32_t>& history() const { return history_; }
  const std::string& history_text() const { return history_text_; }
  const std::vector<interfaces::MediaSpan>& history_media() const { return history_media_; }
  const std::vector<interfaces::RenderedImage>& history_images() const { return history_images_; }
  const std::vector<interfaces::MediaSpan>& media() const { return media_; }
  size_t resident_tokens() const { return tokens_.size(); }

  // ---- the state, as a generation moves it ------------------------------------------------
  // Brings the device state to the longest usable prefix of `prompt`: the
  // live state, a rollback inside the last rounds, the newest checkpoint at
  // or before the common prefix, a snapshot in the store (set_store) that
  // holds more of it than those, else nothing.  Returns the number of prompt
  // tokens in the state, or -1 with *err; *how says which it was.  fresh: how a fresh prefill of `prompt` under the
  // request's own boundaries ends its passes (round_tail; none: not known).  allow_reuse false (bench --prompts
  // "prefix_reuse": false): skips all prefix-cache lookup/reuse (live state, checkpoints, stored snapshots,
  // replay_head) and prefills from token 0; the device is rewound there first.
  int prepare(const std::vector<int32_t>& prompt, std::string* how, std::string* err,
              const std::vector<interfaces::MediaSpan>* media = nullptr, bool allow_replay = true,
              FreshPasses fresh = {}, bool allow_reuse = true, bool allow_divergence = true);
  // Explicit message boundaries of the prompt currently admitted on this session (for distinguishing
  // mid-prompt divergences from ordinary message-boundary edits on the following turn).
  void set_prompt_boundaries(const std::vector<int32_t>& checkpoints, int32_t system_end);
  // The rows of the first of passes, each of more than a round's rows and at most `chunk`, that prefill `rows` rows:
  // as many as it can take while the rest still go in such passes, 0 where no such passes can (numerics.md: K).
  static int first_long_pass(int64_t rows, int chunk);
  // How many of the prompt's first tokens a request that gets this session is sure not to run again.
  int resumes_at(const std::vector<int32_t>& prompt, const std::vector<interfaces::MediaSpan>& media) const;
  // Save a displaced conversation while preserving the incoming prompt's best stored checkpoint.
  void park_for(const std::vector<int32_t>& prompt, std::string* why,
                const std::vector<interfaces::MediaSpan>* media = nullptr);
  // Snapshots in host memory this session loads from (null: none).
  void set_store(SnapshotStore* store) {
    if (store_ != store) disk_tip_ = 0;
    store_ = store;
  }
  // Optional shared divergence-signature table and checkpoint hit-rate stats for a session group (PrefixCache).
  // When null (standalone Session), falls back to the session's own private instances.
  void set_divergence_table(DivergenceTable* table) { divergence_ = table ? table : &own_divergence_; }
  void set_ckpt_value_stats(CkptValueStats* stats) { ckpt_stats_ = stats ? stats : &own_ckpt_stats_; }
  DivergenceTable& divergence_signatures() { return *divergence_; }
  const DivergenceTable& divergence_signatures() const { return *divergence_; }
  CkptValueStats& ckpt_value_stats() { return *ckpt_stats_; }
  const CkptValueStats& ckpt_value_stats() const { return *ckpt_stats_; }
  bool disk_cache() const { return store_ && store_->disk_enabled(); }
  uint64_t snapshot_store_reserved() const { return store_ ? store_->reserved() : 0; }
  // Before the session goes to another conversation: its checkpoints worth
  // keeping, into `store` (the one kept through tool turns, and the newest),
  // those of its current tokens only.  Returns how many tokens the longest
  // holds (0: none); *why says what was kept or why not.
  int save_to(SnapshotStore& store, std::string* why, const SnapshotStore::Entry* restore = nullptr);
  // The device time (ms) of giving this conversation's state up and taking it up again: its newest checkpoint's way
  // to host memory and back where `kept` (a store takes it) and it is one save_to keeps, at the rates the planner
  // prices a decode round with, and `row_ms` for each token past it, or for all of them, in the prompt pass that runs
  // for the next message anyway.  nullopt where a rate is missing.
  std::optional<double> round_trip_ms(bool kept, double row_ms) const;
  // Whether save_to keeps checkpoint c: of the tokens the session holds now, and worth its snapshot at `rates`
  // (snapshot_worth.h).
  bool saves(int c, const SnapshotRates& rates) const;
  // One step of getting, before its first request, what a prompt of `positions` tokens with `checkpoints` checkpoints
  // and its reply's rounds need in the session (backend_abi.h: seq_commit).  True while there is more to get.
  bool commit(int positions, int checkpoints);
  // A new conversation shares these instructions. Offer its canonical system checkpoint
  // to the other slot through the configured cache, leaving this conversation resident.
  void share_system_checkpoint(const SnapshotStore::Entry* restore);
  // Prefill brought the state to prompt[0, pos).
  void advanced(const std::vector<int32_t>& prompt, int pos,
                const std::vector<interfaces::MediaSpan>* media = nullptr);
  // A ring entry: its tokens follow the sequence, the state holds r.position tokens.  round: the round it was
  // (Engine::round_name's index; -1 a lookup round, -2 a prefill's first token, -3 not known), for trace_rounds.
  void record(const flyx_round_result& r, int round = -3);
  // The device state was rewound to `pos` tokens; token `pos` is its next input.
  void rolled_back(int pos);
  // A prefill pass brought the state from `from` to `to` tokens (Generation, after each pass).
  void prefilled(int from, int to);
  // The state's first canonical() tokens are what a fresh prefill gives them, as far as the passes since the prompt's
  // start or a restore point say (numerics.md: K): a pass of a round's rows or fewer computes as a round where the
  // engine's passes are longer, and a round's rows after a prompt are a reply's, so neither moves it on.
  int canonical() const { return canon_; }
  // A checkpoint of the state at prompt[0, pos) (or at the last position before
  // it that a fresh prefill reproduces exactly).  keep: it stays until another is kept.
  // Staging captures only the committed KV growth from generated tokens. A later canonical prefill checkpoint
  // may reference those pages on this execution lineage; its decode-time recurrent state is never a restore point.
  enum class Anchor { None, Prefix, System, Staging };
  // A marked system prefix can also be shared through spare RAM while this request is active.
  // Returns true when the backend captured the checkpoint.
  bool take_checkpoint(const std::vector<int32_t>& prompt, int pos, bool keep, Anchor anchor = Anchor::None,
                       bool share = false, const std::vector<interfaces::MediaSpan>* media = nullptr,
                       CkptKind kind = CkptKind::kOther);
  // The position of the restore point conversations of the same instructions share (Anchor::System), -1 with none.
  int system_checkpoint() const;
  // Valid local checkpoints currently held in this session's slots as (position, kind) pairs.
  std::vector<std::pair<int, CkptKind>> checkpoints() const;
  // If a local checkpoint already holds prompt[0, pos) (and a prompt-end pre-head vector when `require_head`),
  // refresh its recency/keep state without copying device state again.  One that ends a round tail serves only a
  // prompt of pos tokens; keeping it keeps the checkpoint at the tail's start, where there is one.
  bool touch_checkpoint(const std::vector<int32_t>& prompt, int pos, bool keep, bool require_head = false,
                        const std::vector<interfaces::MediaSpan>* media = nullptr);
  // The state's prompt ends in rows [from, to) computed as rounds (numerics.md: K), from a state at `from` a fresh
  // prefill reproduces (canonical() == from), where a fresh prefill of a longer prompt gives them a longer pass's
  // bits.  The state there, and a checkpoint taken there (never kept nor stored), serve only a prompt of `to` tokens,
  // or one whose fresh prefill computes those rows as one round's pass from `from` too (its last pass, starting there:
  // fresh_last == from, and of a round's rows or fewer).  Another, longer prompt that leaves the state at `to`
  // resumes at `from` or before it: a checkpoint, a stored snapshot, a rollback there, or the start.
  void round_tail(int from, int to) {
    tail_from_ = from;
    tail_to_ = to;
  }
  int tail_from() const { return tail_from_; }
  int tail_to() const { return tail_to_; }
  // The state is unknown after a device error: start over next time.
  void reset_after_error();
  // The reply ended.  What the client saw of it (the first `published` of
  // `reply`, and the stop token when all of it was shown) becomes, after the
  // prompt, the history the next request is compared with.  encoding: how the
  // prompt's text was read (null: not known, as for a prompt given as tokens).
  void publish(const std::vector<int32_t>& prompt, const std::vector<int32_t>& reply, size_t published,
               int32_t stop_token, const std::vector<interfaces::MediaSpan>* media = nullptr,
               const std::string* rendered_text = nullptr,
               const std::vector<interfaces::RenderedImage>* rendered_images = nullptr,
               const PromptEncoding* encoding = nullptr);
  // Every token the state has seen or emitted; the last one is its next input.
  const std::vector<int32_t>& tokens() const { return tokens_; }
  int state_pos() const { return state_pos_; }
  RoundChooser& rounds() { return rounds_; }

  // A generation is running on this session: it is not handed to another
  // request (PrefixCache) until that one ends.
  bool in_use() const { return in_use_; }
  void set_in_use(bool on) { in_use_ = on; }

  // A request to stop the generation running on this session.  Any thread.
  void cancel() { cancel_.store(true); }
  bool cancel_requested() const { return cancel_.load(); }
  void clear_cancel() { cancel_.store(false); }

  // Testing hook: every ring entry, when set; with trace_rounds, the round each was (record()'s `round`); with
  // trace_ms, when each was recorded (os::now_ms()).
  std::vector<flyx_round_result>* trace = nullptr;
  std::vector<int>* trace_rounds = nullptr;
  std::vector<double>* trace_ms = nullptr;

 private:
  struct EngineAdmission;  // AdmissionPorts over this session's engine (session.cpp)
  // init on the unified path (Engine::unified_loop_available): admit, then the sequence, bill, geometry and owner count
  // the session keeps.  `admission` held on entry.
  bool init_unified(const plan::SessionPlan& requested, int rows, std::unique_lock<std::recursive_mutex>& admission,
                    std::string* err, InitFailure* failure, plan::SessionPlan* refused_bill = nullptr);
  // Why a build seq_new_in refused with rc failed, said once (a memory refusal logged with what held the memory);
  // *failure by rc.
  std::string build_refusal(int rc, InitFailure* failure) const;
  // Right after each seq_free of seq_: the slots the sequence held are free (the engine counts one owner less, after
  // the backend gave them back, never before) and its geometry goes with it.
  void sequence_freed();
  // The slot a new checkpoint takes: an empty one, else the least recently used one neither kept nor the system's;
  // -1 where all are.
  int checkpoint_slot() const;
  void share_checkpoint(int slot, bool spare_only, const SnapshotStore::Entry* restore = nullptr);
  // Slot and position of the longest local checkpoint the prompt can resume; {-1, 0} when none matches.  One kept
  // inside a longer prefill pass only where more than a round's rows follow it (kept_state_serves) and those run as a
  // fresh prefill's (runs_as_fresh), as a stored snapshot load_snapshot gives.  `restart`: only checkpoints a restart
  // serves (restart_serves).
  std::pair<int, int> checkpoint_for(const std::vector<int32_t>& prompt, int limit,
                                     const std::vector<interfaces::MediaSpan>& media, bool require_head = false,
                                     const FreshPasses& fresh = {}, bool restart = false) const;
  // As checkpoint_for, the fallback after a failed read too.
  std::optional<int> load_snapshot(const std::vector<int32_t>& prompt, int limit, int floor,
                                   const std::vector<interfaces::MediaSpan>& media, std::string* how,
                                   std::string* err, bool require_head, const FreshPasses& fresh, bool restart,
                                   bool observe_divergence);
  void observe_divergence(const std::vector<int32_t>& prompt, const std::vector<interfaces::MediaSpan>& pm,
                          const std::vector<int32_t>& prev_tokens, size_t prev_prompt_len,
                          const std::vector<interfaces::MediaSpan>& prev_media,
                          const std::vector<int32_t>& prev_boundaries, int32_t prev_sys_end,
                          bool check_local_ckpts) const;
  struct Ckpt;
  void drop(Ckpt& ck);  // given up, here and in the backend
  void drop_checkpoints();
  void cut_checkpoints(int pos);
  void clear_live_state();
  void clear_history();
  // The state, its tokens and checkpoints gone: the session as new (a fresh prefill).
  void forget_state();
  void release_leases(const flyx_seq_size& size);
  // Whether the state at `to`, a round tail from `from` (-1: none), serves a prompt of n tokens whose fresh prefill
  // starts its last pass at fresh_last (round_tail).
  static bool tail_serves(int from, int to, size_t n, int fresh_last);
  // Whether the passes from `pos` compute a prompt of n tokens as its fresh prefill does: as far as that runs in passes
  // longer than a round's rows (FreshPasses::long_end), they can be too, each of a chunk's rows or fewer
  // (first_long_pass; Generation::prefill()).
  bool runs_as_fresh(int pos, size_t n, const FreshPasses& fresh) const;
  // Whether a restart of a round tail's rows at `pos`, from a state a fresh prefill reproduces, serves a prompt of n
  // tokens: where that prompt's fresh prefill ends in a pass longer than a round's rows, as it does (runs_as_fresh).
  // Where it ends in a round's rows, from any `pos`: a recurrent state goes back to no other near it, and the prompt
  // would run from the start.
  bool restart_serves(int pos, size_t n, const FreshPasses& fresh) const;
  // Where a rewind goes inside the state's prompt for a prompt of n tokens that has its first `shared`: the latest
  // position at or before that from which the rest runs as a fresh prefill's (runs_as_fresh; numerics.md: K), outside
  // any image.
  int rewind_target(int shared, size_t n, const FreshPasses& fresh,
                    const std::vector<interfaces::MediaSpan>& media) const;
  // After a restore of checkpoint c: the state's canonical prefix and round tail are the checkpoint's.
  void restored(int c);

  inline static std::atomic<uint64_t> next_plan_session_id_{1};
  uint64_t plan_session_id_ = next_plan_session_id_.fetch_add(1, std::memory_order_relaxed);
  Engine* e_;
  flyx_seq* seq_ = nullptr;
  int seq_rows_ = 0;  // the engine's prefill rows when seq_ was made (0: none made)
  std::string init_error_;        // why init failed
  std::vector<int32_t> tokens_;   // every token this session's state has seen or emitted
  std::vector<interfaces::MediaSpan> media_;  // media spans within tokens_
  int state_pos_ = 0;             // tokens processed into the device state
  int prompt_len_ = 0;            // prompt tokens at the front of tokens_ (excludes decoded reply tokens)
  std::vector<int32_t> prev_checkpoints_;  // explicit message boundaries of the previous prompt
  int32_t prev_system_end_ = 0;
  int tail_from_ = -1, tail_to_ = -1;  // the state's round tail (round_tail); -1: none
  int canon_ = 0;                 // canonical()
  int pass_from_ = 0, pass_to_ = 0;  // the last prefill pass (prefilled())
  std::vector<int32_t> history_;  // prompt + published output of the last generation
  std::string history_text_;      // its text (unexpanded template text + reply for multimodal)
  PromptEncoding history_encoding_;  // how its prompt was read
  std::vector<interfaces::MediaSpan> history_media_;
  std::vector<interfaces::RenderedImage> history_images_;
  std::atomic<bool> cancel_{false};
  bool in_use_ = false;
  bool needs_reset_ = false;  // device rewind(0) failed after an error; retry before next prepare
  RoundChooser rounds_;  // which round next; what the session has learned about its drafts
  plan::SessionPlan plan_;
  Lease lease_, host_lease_, pageable_lease_;
  KvGeometry kv_geometry_;                 // kv_geometry()
  int32_t paged_kv_ = FLYX_PAGED_KV_LIVE;  // paged_kv()
  bool paged_owner_ = false;               // paged_owner()
  SnapshotStore* store_ = nullptr;
  DivergenceTable own_divergence_;
  CkptValueStats own_ckpt_stats_;
  DivergenceTable* divergence_ = &own_divergence_;
  CkptValueStats* ckpt_stats_ = &own_ckpt_stats_;
  uint64_t disk_tip_ = 0;       // latest capture on this sequence's still-unchanged execution path
  struct Ckpt {
    bool valid = false;
    std::vector<int32_t> prefix;  // tokens [0, pos)
    std::vector<interfaces::MediaSpan> media;  // media spans within [0, pos)
    uint64_t stamp = 0;
    bool keep = false;            // not replaced until another is kept (GenerateRequest::keep_checkpoint)
    bool system = false;          // restore point shared by different branches near the start
    bool has_head = false;        // checkpoint holds the prompt-end pre-head hidden vector for replay_head
    int tail_from = -1;           // >= 0: it ends a round tail [tail_from, pos) (round_tail): for a prompt of pos tokens
    int canon = 0;                // the state's canonical() when it was taken, at most pos
    bool in_pass = false;         // kept inside a longer prefill pass, its rows past it that pass's (kept_state_serves)
    CkptKind kind = CkptKind::kOther;
    bool ever_hit = false;        // true once this slot has served at least one restore
  } ck_[FLYX_CHECKPOINTS];
  uint64_t ck_clock_ = 0;
};

}  // namespace flyx
