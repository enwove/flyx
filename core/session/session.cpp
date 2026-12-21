// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/session/session.h"

#include <algorithm>

#include "core/exec/seq_geometry.h"
#include "core/os/log.h"
#include "core/os/os.h"
#include "core/plan/step_work.h"
#include "core/session/snapshot_worth.h"
#include "core/vision/media_span.h"

namespace flyx {

Session::~Session() {
  if (seq_) {
    e_->api()->seq_free(seq_);
    sequence_freed();
    release_leases(plan_.size);
  }
}

void Session::release_leases(const flyx_seq_size& size) {
  std::lock_guard lock(e_->session_mu_);
  e_->release_mapped(size.host_mapped);
  pageable_lease_.release();
  host_lease_.release();
  lease_.release();
}

void Session::sequence_freed() {
  kv_geometry_.reset();
  // A relayout rebuilds the VAs. Never reuse a compiled plan for the preceding incarnation.
  plan_session_id_ = next_plan_session_id_.fetch_add(1, std::memory_order_relaxed);
  if (paged_owner_) {
    paged_owner_ = false;
    e_->note_paged_owner(false);
  }
}

std::string Session::build_refusal(int rc, InitFailure* failure) const {
  const char* detail = e_->api()->last_error();
  std::string seq_err = detail && *detail ? detail : "backend allocation failed";
  if (seq_err.starts_with("seq_new: ")) seq_err.erase(0, 9);  // the backend's own: said once, below
  if (rc == FLYX_ERR_OOM || rc == FLYX_ERR_HOST_OOM) {
    if (failure) *failure = rc == FLYX_ERR_OOM ? InitFailure::kBackendOom : InitFailure::kHostOom;
    // Which memory the device was short of when it refused: the process's page-locked memory beside its cap (at the
    // cap, the process's own pins fill it), and the device's free memory beside its floor (Windows' budget for the
    // process among it).
    uint64_t pinned = 0, cap = 0;
    const std::string pins = e_->host_pinned(&pinned, &cap)
                                 ? gb(pinned) + " held of " + (cap ? gb(cap) : std::string("no cap"))
                                 : std::string("not known");
    flyx_memory_info mi{};
    const std::string device =
        e_->api()->memory && e_->api()->memory(e_->bmodel(), &mi) == 0 && mi.total
            ? gb(mi.free) + " free of " + gb(mi.total) + ", " + gb(mi.process) + " this process's, floor " +
                  gb(mi.reserve_floor)
            : std::string("not known");
    log::warn("flyx: a session refused for memory (%s): page-locked host memory %s; GPU %s", seq_err.c_str(),
              pins.c_str(), device.c_str());
    return "seq_new: " + seq_err + ". " + kRefusedAdvice;
  }
  if (failure) *failure = InitFailure::kError;
  return "seq_new: " + seq_err;
}

bool Session::init(const plan::SessionPlan& requested, std::string* err, InitFailure* failure,
                   plan::SessionPlan* refused_bill) {
  if (failure) *failure = InitFailure::kError;
  if (seq_) return *err = "session already initialized", false;
  auto refused = [&](std::string why) {
    init_error_ = why;
    *err = std::move(why);
    return false;
  };
  std::unique_lock admission_lock(e_->session_mu_);
  if (e_->unified_loop_available())
    return init_unified(requested, e_->prefill_chunk(), admission_lock, err, failure, refused_bill);
  std::string why;
  // Returning to the old pass width can leave wider backend buffers. Reprice any bill saved before lowering.
  plan::SessionPlan plan = requested;
  if (plan.sizing_epoch != e_->session_bill_epoch_ && !e_->session_plan(requested.layout, &plan, &why))
    return refused(std::move(why));
  const int rows = e_->prefill_chunk();
  if (!e_->reserve_session(plan, &lease_, &host_lease_, &pageable_lease_, &why)) {
    if (failure) *failure = InitFailure::kBudget;
    if (refused_bill) *refused_bill = plan;
    return refused(std::move(why));
  }
  const auto hk_before = e_->host_keep().begin(plan);
  struct PendingAllocation {  // reserve_session counted the lease in flight: the build lands it, made or refused
    exec::CommittedSessions& sessions;
    ~PendingAllocation() { sessions.build_ended(); }
  } pending{e_->sessions_};
  admission_lock.unlock();
  if (const int rc = e_->api()->seq_new_in(e_->bmodel(), &plan.layout, &seq_); rc != 0) {
    release_leases(plan.size);
    if (refused_bill) *refused_bill = plan;
    return refused(build_refusal(rc, failure));
  }
  if (hk_before) e_->host_keep().allocated(plan, *hk_before, snapshot_store_reserved());
  plan_ = plan;
  seq_rows_ = rows;
  init_error_.clear();
  return true;
}

namespace {

// Whether `off` asks less than `owner` of some memory a reservation counts (Engine::reserve_session: the device part,
// its unpaged part, host memory, its part not mapped for the device only): where it asks no less of any, a budget that
// refused `owner` refuses it too.
bool asks_less_somewhere(const flyx_seq_size& off, const flyx_seq_size& owner) {
  auto unmapped = [](const flyx_seq_size& s) { return s.host - std::min(s.host, s.host_mapped); };
  return off.device < owner.device || off.unpaged_device < owner.unpaged_device || off.host < owner.host ||
         unmapped(off) < unmapped(owner);
}

// A unified session's bill as the engine's loaded view has it (Engine::load's as_loaded_session) where the build binds
// the paged K/V slots: the device part outside the paged pool, what such a session leases (plan::session_device_bill),
// and the requested plan's K/V tiers (the resource plan's, which a dry build does not see).  Every other field is the
// quote's own: its host bytes, which the leases take, and ABI 113's capacity and homes, which the transform never
// touched.  Linear demand buffers also use pool pages even when the session binds no manifest slots.
flyx_seq_size loaded_view(flyx_seq_size quote, const flyx_seq_size& requested) {
  if (!quote.paged) {
    if (quote.demand_device) quote.device = plan::session_device_bill(quote, true);
    return quote;
  }
  if (quote.unpaged_device > 0) quote.device = quote.unpaged_device;
  quote.device_positions = requested.device_positions;
  quote.copies = requested.copies;
  quote.strata_from = requested.strata_from;
  return quote;
}

}  // namespace

Session::Admitted Session::admit(AdmissionPorts& ports, std::unique_lock<std::recursive_mutex>& admission,
                                 bool owner_first) {
  struct Unlocked {
    std::unique_lock<std::recursive_mutex>& lock;
    ~Unlocked() {
      if (lock.owns_lock()) lock.unlock();
    }
  } unlocked_on_return{admission};
  if (!admission.owns_lock()) admission.lock();
  Admitted a;
  auto refuse = [&](InitFailure failure, std::string why) {
    a.failure = failure;
    a.err = std::move(why);
    return a;
  };
  int32_t mode = owner_first ? FLYX_PAGED_KV_SESSION : FLYX_PAGED_KV_OFF;
  plan::SessionPlan bill;
  KvGeometry geometry;
  std::string why;
  if (!ports.quote(mode, &bill, &geometry, &why)) return refuse(InitFailure::kError, std::move(why));
  a.plan = bill;
  a.paged_kv = mode;
  bool readmitted = false;
  if (!ports.reserve(bill, &why)) {
    if (bill.layout.session_id) return refuse(InitFailure::kBudget, std::move(why));
    // An OFF build's own bill refused: kOffBudget at OFF's bill (a.plan), not the requested bill's concurrent loss.
    if (mode != FLYX_PAGED_KV_OWNER) return refuse(InitFailure::kOffBudget, std::move(why));
    plan::SessionPlan off;
    KvGeometry off_geometry;
    std::string off_why;
    if (!ports.quote(FLYX_PAGED_KV_OFF, &off, &off_geometry, &off_why) ||
        !asks_less_somewhere(off.size, bill.size))
      return refuse(InitFailure::kBudget, std::move(why));
    a.plan = off;
    a.paged_kv = FLYX_PAGED_KV_OFF;
    if (!ports.reserve(off, &off_why)) return refuse(InitFailure::kOffBudget, std::move(off_why));
    mode = FLYX_PAGED_KV_OFF;
    bill = std::move(off);
    geometry = std::move(off_geometry);
    readmitted = true;
  }
  admission.unlock();
  flyx_seq* seq = nullptr;
  int rc = ports.make(bill, &seq);
  if (!bill.layout.session_id && rc == FLYX_ERR_BUSY && mode == FLYX_PAGED_KV_OWNER && !seq && !readmitted) {
    // The slots are held (an owner, or another build in flight) and nothing was made: the owner's lease goes back, and
    // the session is quoted and admitted once more as what it now builds, OFF (which no claim refuses).
    admission.lock();
    ports.release(bill);
    plan::SessionPlan off;
    KvGeometry off_geometry;
    if (!ports.quote(FLYX_PAGED_KV_OFF, &off, &off_geometry, &why)) return refuse(InitFailure::kError, std::move(why));
    a.plan = off;
    a.paged_kv = FLYX_PAGED_KV_OFF;
    if (!ports.reserve(off, &why)) return refuse(InitFailure::kOffBudget, std::move(why));
    admission.unlock();
    mode = FLYX_PAGED_KV_OFF;
    bill = std::move(off);
    geometry = std::move(off_geometry);
    seq = nullptr;
    rc = ports.make(bill, &seq);
  }
  a.rc = rc;
  if (rc != 0) {
    // Nothing made (a sequence a refusing build wrote is not the session's: no such call makes one), nothing kept.
    ports.release(bill);
    a.failure = rc == FLYX_ERR_OOM        ? InitFailure::kBackendOom
                : rc == FLYX_ERR_HOST_OOM ? InitFailure::kHostOom
                                          : InitFailure::kError;
    return a;
  }
  a.seq = seq;
  a.geometry = std::move(geometry);
  return a;
}

// AdmissionPorts over the session's engine and backend: the quote ABI 113's (seq_kv_geometry, under the admission
// lock as Engine::session_plan's seq_size), the leases the session's own (Engine::reserve_session), the build seq_new_in.
// A lease is counted in flight (exec::CommittedSessions) from the moment reserve_session
// takes it until its build made the sequence, or until the lease went back where none was made (as the old path's:
// never a lease counted made that no build made).
struct Session::EngineAdmission final : AdmissionPorts {
  Session& s;
  Engine& e;
  const plan::SessionPlan& requested;
  std::optional<os::HostMemory> host_keep_before;
  bool in_flight = false;
  EngineAdmission(Session& session, const plan::SessionPlan& req) : s(session), e(*session.e_), requested(req) {}
  ~EngineAdmission() override { landed(); }
  EngineAdmission(const EngineAdmission&) = delete;
  EngineAdmission& operator=(const EngineAdmission&) = delete;

  void landed() {
    if (in_flight) e.sessions_.build_ended();
    in_flight = false;
  }
  bool quote(int32_t paged_kv, plan::SessionPlan* bill, KvGeometry* geometry, std::string* err) override {
    *bill = {};
    bill->layout = requested.layout;
    bill->layout.paged_kv = paged_kv;
    bill->layout.session_id = s.plan_session_id();
    bill->sizing_epoch = e.session_bill_epoch_;
    flyx_seq_size size{};
    if (e.unified_manifest_load() && seq_kv_geometry_available(e.api())) {
      std::string why;
      if (!query_seq_geometry(e.api(), e.bmodel(), bill->layout, &size, geometry, &why))
        return *err = std::move(why), false;
    } else if (e.api()->seq_size(e.bmodel(), &bill->layout, &size) != 0) {
      // The static sizing: a load that is not the unified manifest load (its manifests keep the static sizing, so
      // the session carries no bound geometry), or a backend without the optional geometry.  Its bill alone.
      const char* detail = e.api()->last_error();
      return *err = std::string("seq_size: ") + (detail && *detail ? detail : "refused"), false;
    } else {
      geometry->reset();
    }
    bill->size = loaded_view(size, requested.size);
    return true;
  }
  bool reserve(const plan::SessionPlan& bill, std::string* err) override {
    // In flight from the lease on (reserve_session counts it), as the old path's: a replan meanwhile keeps the pass
    // width the bill was quoted at, and a budget reading the counts sees the lease pending.
    if (!e.reserve_session(bill, &s.lease_, &s.host_lease_, &s.pageable_lease_, err)) return false;
    in_flight = true;
    host_keep_before = e.host_keep().begin(bill);
    return true;
  }
  void release(const plan::SessionPlan& bill) override {
    s.release_leases(bill.size);
    landed();
  }
  int make(const plan::SessionPlan& bill, flyx_seq** out) override {
    const int rc = e.api()->seq_new_in(e.bmodel(), &bill.layout, out);
    if (rc == 0) {
      // The slots' owner is counted once its build is made and before it stops counting in flight, so that no budget
      // reading the counts finds it made but not the owner; only a build that bound the slots is one.
      if (bill.layout.paged_kv == FLYX_PAGED_KV_OWNER && bill.size.paged) {
        s.paged_owner_ = true;
        e.note_paged_owner(true);
      }
      landed();
      if (host_keep_before) e.host_keep().allocated(bill, *host_keep_before, s.snapshot_store_reserved());
    }
    host_keep_before.reset();
    return rc;
  }
};

bool Session::init_unified(const plan::SessionPlan& requested, int rows,
                           std::unique_lock<std::recursive_mutex>& admission, std::string* err, InitFailure* failure,
                           plan::SessionPlan* refused_bill) {
  // Every live session owns a namespace in the model's page pool. No second quote or private fallback.
  EngineAdmission ports(*this, requested);
  Admitted a = admit(ports, admission, true);
  if (!a.seq) {
    if (failure) *failure = a.failure;
    if (refused_bill) *refused_bill = a.plan;
    std::string why = a.rc != 0 ? build_refusal(a.rc, failure) : std::move(a.err);
    init_error_ = why;
    *err = std::move(why);
    return false;
  }
  // The owner count was taken where the build was made (EngineAdmission::make), and goes with the sequence
  // (sequence_freed).
  seq_ = a.seq;
  plan_ = std::move(a.plan);
  kv_geometry_ = std::move(a.geometry);
  paged_kv_ = a.paged_kv;
  seq_rows_ = rows;
  init_error_.clear();
  return true;
}

int Session::pass_rows() const {
  return seq_rows_ > 0 ? std::min(seq_rows_, e_->prefill_chunk()) : e_->prefill_chunk();
}

bool Session::detach(Parked* out, std::string* err, uint64_t host_room) {
  if (!save_state(out, err, host_room)) return false;
  release_sequence();
  return true;
}

bool Session::save_state(Parked* out, std::string* err, uint64_t host_room) {
  *out = {};
  out->from = out->at = state_pos_;
  out->plan = plan_;
  out->t0 = os::now_ms();
  if (!seq_) return *err = "relayout: the session has no sequence", false;
  const auto* api = e_->api();
  auto backend_error = [&](const char* what) {
    const char* detail = api->last_error();
    return std::string("relayout: ") + what + (detail && *detail ? std::string(": ") + detail : std::string());
  };
  // The state as bytes, through a checkpoint of it.  Any slot will do: every checkpoint goes with the old sequence.
  if (state_pos_ > 0 && !needs_reset_) {
    const int slot = std::max(0, checkpoint_slot());
    ck_[slot] = {};
    const int at = api->checkpoint(seq_, slot);
    if (at < 0 || at > state_pos_) return *err = backend_error("checkpoint"), false;
    if (at > 0 && vision::inside_media_span(media_, at))
      return *err = "relayout: the state's latest exact position is inside an image", false;
    if (at > 0) {
      uint64_t bytes = 0;
      if (api->snapshot_bytes(seq_, slot, 0, &bytes) != 0) return *err = backend_error("snapshot_bytes"), false;
      // The whole checkpoint (recurrent state, window K/V and all), not the K/V a plan priced it at.  Refused here, the
      // slot's older checkpoint is gone (its record cleared above, the backend's slot written over): the session
      // decodes on without it.
      if (bytes > host_room)
        return *err = "relayout: the state's checkpoint (" + gb(bytes) + ") does not fit in the host memory free (" +
                      gb(host_room) + ")",
               false;
      for (uint64_t off = 0; off < bytes; off += Parked::kPiece) {
        out->pieces.emplace_back(api, std::min(Parked::kPiece, bytes - off));
        if (!out->pieces.back().get()) {
          *out = {};
          return *err = "relayout: no host memory for the state's " + gb(bytes), false;
        }
        out->at_piece.push_back(out->pieces.back().get());
      }
      const flyx_host_pieces dst{out->at_piece.data(), static_cast<int32_t>(out->at_piece.size()), 0, Parked::kPiece};
      if (api->snapshot_save(seq_, slot, 0, &dst, bytes) != at) {
        *out = {};
        return *err = backend_error("snapshot_save"), false;
      }
      out->bytes = bytes;
    }
    out->at = at;
  } else {
    out->at = 0;
  }
  return true;
}

void Session::release_sequence() {
  if (!seq_) return;
  // The sequence and its leases go: the next layout may need their room.
  e_->api()->seq_free(seq_);
  seq_ = nullptr;
  sequence_freed();
  release_leases(plan_.size);
  init_error_ = "the session is between layouts";
}

bool Session::attach(const plan::SessionPlan& to, Parked& parked, const std::vector<int32_t>& next, Relayout* out,
                     std::string* err, InitFailure* failure) {
  *out = {};
  out->from = out->at = parked.from;
  if (failure) *failure = InitFailure::kError;
  if (seq_) return *err = "relayout: the session already has a sequence", false;
  const auto* api = e_->api();
  std::string refused;
  if (!init(to, &refused, failure)) {
    // Nothing placed: the state stays parked, and the session's history with it, for another layout.
    out->ms = os::now_ms() - parked.t0;
    return *err = "relayout: " + refused, false;
  }
  needs_reset_ = false;
  int pos = 0;
  if (parked.at > 0) {
    const size_t at = size_t(parked.at);
    const int32_t anchor = at < tokens_.size() ? tokens_[at] : at < next.size() ? next[at] : 0;
    const flyx_host_pieces src{parked.at_piece.data(), static_cast<int32_t>(parked.at_piece.size()), 0, Parked::kPiece};
    pos = api->snapshot_load(seq_, &src, parked.bytes, anchor);
    if (pos != parked.at) {
      // The state does not load on `to` (a snapshot binds the caches' formats and the rows exact attention computed:
      // a layout that adds or drops a copy, or moves the switch, takes none).  `to` is given up as a refused layout
      // is, the state kept parked for another one (the layout it left loads it): a move that lost a long state cost
      // its whole prefill again (a 40K-token conversation's next turn, 14 s).
      const char* detail = api->last_error();
      const std::string why =
          pos < 0 ? std::string("relayout: snapshot_load") + (detail && *detail ? std::string(": ") + detail : "")
                  : "relayout: the state came back at another position";
      release_sequence();
      out->ms = os::now_ms() - parked.t0;
      return *err = why + " (the state kept for another layout)", false;
    }
  }
  out->moved = true;
  // The new sequence holds the state at `pos` and no checkpoint.  Its bits are the old sequence's there, so the round
  // tail, the canonical prefix and the disk lineage up to `pos` still hold.
  drop_checkpoints();
  if (pos == 0) {
    forget_state();
  } else {
    cut_checkpoints(pos);
    state_pos_ = pos;
    prompt_len_ = std::min(prompt_len_, pos);
    if (tokens_.size() > size_t(pos) + 1) tokens_.resize(size_t(pos) + 1);
    media_ = vision::slice_media_prefix(media_, size_t(pos));
    rounds_.cut(tokens_.size());
  }
  out->bytes = parked.bytes;
  out->at = pos;
  out->ms = os::now_ms() - parked.t0;
  parked = {};
  return true;
}

void Session::abandon(Parked& parked) {
  if (seq_) return;
  // Nothing of the conversation stays: a history kept here matched its next turn to this session, which the prefix
  // cache handed back by its capacity to fail ("the session has no sequence"), turn after turn.  No plan either: no
  // capacity, no bytes, no room it would free (PrefixCache::acquire releases it).
  forget_state();
  clear_history();
  plan_ = {};
  init_error_ = "the session's state was given up: no layout could be made for it";
  parked = {};
}

void Session::clear_live_state() {
  state_pos_ = 0;
  prompt_len_ = 0;
  prev_checkpoints_.clear();
  prev_system_end_ = 0;
  tokens_.clear();
  media_.clear();
  rounds_.forget();
  cut_checkpoints(0);
}

void Session::clear_history() {
  history_.clear();
  history_text_.clear();
  history_encoding_ = {};
  history_media_.clear();
  history_images_.clear();
}

void Session::forget_state() {
  state_pos_ = 0;
  prompt_len_ = 0;
  prev_checkpoints_.clear();
  prev_system_end_ = 0;
  tokens_.clear();
  media_.clear();
  rounds_.forget();
  drop_checkpoints();
  tail_from_ = tail_to_ = -1;
  canon_ = 0;
  disk_tip_ = 0;
}

bool Session::relayout(const plan::SessionPlan& to, const std::vector<int32_t>& next, Relayout* out,
                       std::string* err) {
  Parked parked;
  if (!detach(&parked, err)) {
    *out = {};
    out->from = out->at = state_pos_;
    return false;
  }
  if (attach(to, parked, next, out, err)) return true;
  if (seq_) return false;
  // `to` refused: the layout the session left, its state loaded there; else none, and the state forgotten.
  const std::string refused = *err;
  const plan::SessionPlan back = parked.plan;
  std::string again;
  Relayout r;
  const bool kept = attach(back, parked, next, &r, &again);
  if (!seq_) {
    abandon(parked);
    return *err = refused + "; the old layout could not be created again: " + again, false;
  }
  *out = r;
  out->moved = false;
  *err = refused + (kept ? " (kept the old layout)" : "; " + again);
  return false;
}

namespace {

// `literal` (null: everywhere) within the first `bytes` of a text: where an encoding of those bytes reads special
// tokens.
std::vector<TextSpan> spans_within(const std::vector<TextSpan>* literal, size_t bytes) {
  std::vector<TextSpan> out;
  if (!literal) {
    if (bytes) out.push_back({0, bytes});
    return out;
  }
  for (const TextSpan& s : *literal)
    if (s.begin < std::min(s.end, bytes)) out.push_back({s.begin, std::min(s.end, bytes)});
  return out;
}

// Whether `tokens` (a history's) begin with what `text` read with `literal` gives for the history's prompt: that
// prompt was read under the same rules, or under rules that differ only where no special token is spelled (encoding
// it again says so; also where how it was read is not known).
bool read_alike(const Tokenizer& tok, const std::vector<int32_t>& tokens, const PromptEncoding& was,
                std::string_view text, const std::vector<TextSpan>* literal) {
  if (was.bytes > text.size() || was.tokens > tokens.size()) return false;
  const std::vector<TextSpan> now = spans_within(literal, was.bytes);
  auto same = [](const TextSpan& a, const TextSpan& b) { return a.begin == b.begin && a.end == b.end; };
  if (was.known && std::equal(was.literal.begin(), was.literal.end(), now.begin(), now.end(), same)) return true;
  const std::vector<int32_t> again = tok.encode(text.substr(0, was.bytes), &now);
  return again.size() == was.tokens && std::equal(again.begin(), again.end(), tokens.begin());
}

}  // namespace

size_t Session::common_prefix(const std::vector<int32_t>& prompt,
                              const std::vector<interfaces::MediaSpan>* media) const {
  static const std::vector<interfaces::MediaSpan> kEmptyMedia;
  return vision::media_prefix_match(tokens_, media_, prompt, media ? *media : kEmptyMedia);
}

std::vector<int32_t> Session::tokenize(const std::string& text, const std::vector<TextSpan>* literal,
                                       std::string* how) const {
  const auto& tok = e_->tokenizer();
  // A history whose text this one continues keeps its tokens: this session's, else that of a conversation whose
  // checkpoints are in the store (so they still match). Text-only histories only; multimodal requests use
  // prepare_request()'s media-aware path.  And only where this text's rules read the history's prompt alike: a chat
  // template reads no special token in what a user wrote and a raw prompt reads them everywhere, so after a chat
  // prewarm a raw prompt of the same bytes is encoded as it would be in a fresh session.  A reply's tokens are kept
  // for the text they give: the history's own prompt again is its tokens alone, whatever followed without any.
  const std::vector<int32_t>* kept = nullptr;
  size_t h = 0, n_kept = 0;
  bool other_rules = false;
  auto keep = [&](const std::vector<int32_t>& tokens, const std::string& history_text, const PromptEncoding& was,
                  const char* said) {
    if (!read_alike(tok, tokens, was, text, literal)) {
      other_rules = true;
      return;
    }
    kept = &tokens;
    h = history_text.size();
    n_kept = text.size() == was.bytes ? was.tokens : tokens.size();
    if (how) *how = said;
  };
  if (history_media_.empty() && !history_text_.empty() && text.starts_with(history_text_)) {
    keep(history_, history_text_, history_encoding_, "history kept its tokens");
  } else if (const SnapshotStore::History* st = store_ ? store_->continued_by(text) : nullptr) {
    keep(st->tokens, st->text, st->encoding, "a stored conversation's history kept its tokens");
  }
  if (kept) {
    std::vector<int32_t> ids(kept->begin(), kept->begin() + static_cast<std::ptrdiff_t>(n_kept));
    std::vector<TextSpan> tail_literal;  // the spans past the history, shifted to the tail
    if (literal)
      for (const auto& s : *literal)
        if (s.end > h) tail_literal.push_back({s.begin > h ? s.begin - h : 0, s.end - h});
    auto tail = tok.encode(std::string_view(text).substr(h), literal ? &tail_literal : nullptr);
    ids.insert(ids.end(), tail.begin(), tail.end());
    return ids;
  }
  if (how)
    *how = other_rules            ? "the history's prompt was read under other special-token rules: re-encoded"
           : history_text_.empty() ? ""
                                   : "history text changed: re-encoded";
  return tok.encode(text, literal);
}

void Session::reset_after_error() {
  // The state is unknown after a failure: reset to 0 now, or retry on the next prepare() if rewind fails.
  needs_reset_ = e_->api()->rewind(seq_, 0, 0) != 1;
  clear_live_state();
  clear_history();
}

void Session::drop(Ckpt& ck) {
  if (ck.valid && seq_ && e_->api()->checkpoint_drop) e_->api()->checkpoint_drop(seq_, static_cast<int32_t>(&ck - ck_));
  ck = {};
}

void Session::drop_checkpoints() {
  for (auto& ck : ck_) drop(ck);
}

void Session::cut_checkpoints(int pos) {
  for (auto& ck : ck_)
    if (ck.valid && ck.prefix.size() > static_cast<size_t>(pos)) drop(ck);
  // A position inside a round tail keeps the tail's rows before it; at or before its start, none.
  if (pos <= tail_from_) tail_from_ = tail_to_ = -1;
  else if (pos < tail_to_) tail_to_ = pos;
  canon_ = std::min(canon_, pos);
  if (disk_tip_) disk_tip_ = store_->ancestor(disk_tip_, static_cast<size_t>(pos));
}

bool Session::tail_serves(int from, int to, size_t n, int fresh_last) {
  if (from < 0 || n == size_t(to)) return true;
  // A fresh prefill's last pass, of a round's rows or fewer, computes the tail's rows as the state's own passes did
  // where it starts at the tail's start.
  return n > size_t(to) && fresh_last == from && int64_t(n) - from <= FLYX_MAX_ROWS;
}

int Session::first_long_pass(int64_t rows, int chunk) {
  // k passes of least to chunk rows each hold k * least to k * chunk rows.  The fewest that can hold `rows`,
  // k = ceil(rows / chunk), hold them where k * least <= rows (more passes need more rows); the first then takes all
  // but the least the other k - 1 need, up to a chunk.
  const int64_t least = FLYX_MAX_ROWS + 1, k = chunk > 0 ? (rows + chunk - 1) / chunk : 0;
  if (rows < least || chunk < least || k * least > rows) return 0;
  return static_cast<int>(std::min<int64_t>(chunk, rows - (k - 1) * least));
}

bool Session::runs_as_fresh(int pos, size_t n, const FreshPasses& fresh) const {
  // From before the fresh prefill's last boundary, the passes past it are its own.
  const int64_t long_end = fresh.long_end(int64_t(n));
  return fresh.last < 0 || pos < fresh.cut || pos >= long_end || first_long_pass(long_end - pos, pass_rows()) > 0;
}

bool Session::restart_serves(int pos, size_t n, const FreshPasses& fresh) const {
  return int64_t(n) - fresh.last <= FLYX_MAX_ROWS || runs_as_fresh(pos, n, fresh);
}

int Session::rewind_target(int shared, size_t n, const FreshPasses& fresh,
                           const std::vector<interfaces::MediaSpan>& media) const {
  if (fresh.last < 0) return shared;
  int to = shared;
  // If a fresh prefill computes [fresh.last, n) in round class (<= FLYX_MAX_ROWS), do not reuse Class K rows inside it.
  if (int64_t(n) - fresh.last <= FLYX_MAX_ROWS && canon_ > fresh.last && to > fresh.last)
    to = fresh.last;
  while (to > 0 && (!runs_as_fresh(to, n, fresh) || vision::inside_media_span(media, to))) --to;
  return to;
}

void Session::prefilled(int from, int to) {
  // A pass of a round's rows or fewer moves it on only where every pass is one (a fresh prefill's too).
  if (canon_ == from && (to - from > FLYX_MAX_ROWS || e_->prefill_chunk() <= FLYX_MAX_ROWS)) canon_ = to;
  pass_from_ = from;
  pass_to_ = to;
}

void Session::restored(int c) {
  const int pos = static_cast<int>(ck_[c].prefix.size());
  tail_from_ = ck_[c].tail_from;
  tail_to_ = tail_from_ >= 0 ? pos : -1;
  canon_ = ck_[c].canon;
}

void Session::set_prompt_boundaries(const std::vector<int32_t>& checkpoints, int32_t system_end) {
  prev_checkpoints_ = checkpoints;
  prev_system_end_ = system_end;
}

void Session::advanced(const std::vector<int32_t>& prompt, int pos,
                       const std::vector<interfaces::MediaSpan>* media) {
  tokens_.assign(prompt.begin(), prompt.begin() + pos);
  if (media) media_ = vision::slice_media_prefix(*media, size_t(pos));
  else media_.clear();
  state_pos_ = pos;
  prompt_len_ = pos;
}

void Session::record(const flyx_round_result& r, int round) {
  if (trace) trace->push_back(r);
  if (trace && trace_rounds) trace_rounds->push_back(round);
  if (trace && trace_ms) trace_ms->push_back(os::now_ms());
  tokens_.insert(tokens_.end(), r.tokens, r.tokens + r.n_tokens);
  state_pos_ = r.position;
}

void Session::rolled_back(int pos) {
  tokens_.resize(size_t(pos) + 1);
  media_ = vision::slice_media_prefix(media_, size_t(pos));
  rounds_.cut(tokens_.size());
  state_pos_ = pos;
  prompt_len_ = std::min(prompt_len_, pos);
  cut_checkpoints(pos);
}

void Session::publish(const std::vector<int32_t>& prompt, const std::vector<int32_t>& reply, size_t published,
                      int32_t stop_token, const std::vector<interfaces::MediaSpan>* media,
                      const std::string* rendered_text,
                      const std::vector<interfaces::RenderedImage>* rendered_images, const PromptEncoding* encoding) {
  history_ = prompt;
  size_t prompt_bytes = 0;
  for (int32_t id : prompt) prompt_bytes += e_->tokenizer().token_bytes(id).size();
  history_encoding_ = {};
  if (encoding && encoding->known) history_encoding_ = {true, spans_within(&encoding->literal, prompt_bytes)};
  history_encoding_.bytes = prompt_bytes;
  history_encoding_.tokens = prompt.size();
  history_.insert(history_.end(), reply.begin(), reply.begin() + static_cast<std::ptrdiff_t>(published));
  if (stop_token >= 0 && published == reply.size()) history_.push_back(stop_token);
  if (media && !media->empty()) {
    history_media_ = *media;
    if (rendered_text && !rendered_text->empty()) {
      std::vector<int32_t> tail(reply.begin(), reply.begin() + static_cast<std::ptrdiff_t>(published));
      if (stop_token >= 0 && published == reply.size()) tail.push_back(stop_token);
      history_text_ = *rendered_text + e_->tokenizer().decode(tail);
    } else {
      history_text_ = e_->tokenizer().decode(history_);
    }
    if (rendered_images) history_images_ = *rendered_images;
    else history_images_.clear();
  } else {
    history_media_.clear();
    history_images_.clear();
    history_text_ = e_->tokenizer().decode(history_);
  }
}

std::vector<std::pair<int, CkptKind>> Session::checkpoints() const {
  std::vector<std::pair<int, CkptKind>> out;
  for (int c = 0; c < FLYX_CHECKPOINTS; ++c) {
    if (ck_[c].valid) out.emplace_back(static_cast<int>(ck_[c].prefix.size()), ck_[c].kind);
  }
  return out;
}

int Session::checkpoint_slot() const {
  int slot = -1;
  double slot_score = 0.0;
  const CkptValueStats& stats = *ckpt_stats_;
  for (int c = 0; c < FLYX_CHECKPOINTS; ++c) {
    if (ck_[c].keep || ck_[c].system) continue;
    if (!ck_[c].valid) return c;
    // Equal-size local slots: score by tokens_saved * hit_rate(kind), discounting round-tail
    // checkpoints which serve only exact-length repeats, with LRU tie-breaking.
    double score = CkptValueStats::score(ck_[c].prefix.size(), stats.hit_rate(ck_[c].kind));
    if (ck_[c].tail_from >= 0) score *= 0.25;
    if (slot < 0 || score < slot_score || (score == slot_score && ck_[c].stamp < ck_[slot].stamp)) {
      slot = c;
      slot_score = score;
    }
  }
  return slot;
}

bool Session::take_checkpoint(const std::vector<int32_t>& prompt, int pos, bool keep, Anchor anchor, bool share,
                              const std::vector<interfaces::MediaSpan>* media, CkptKind kind) {
  const auto& pm = media ? *media : media_;
  // An empty slot, else the lowest-value evictable one; kept and system checkpoints stay.
  const int slot = checkpoint_slot();
  if (slot < 0) return false;
  // The backend may keep an earlier position (a chunk boundary a fresh prefill reproduces exactly).
  const auto* api = e_->api();
  const int at = api->checkpoint(seq_, slot);
  if (at < 0 || at > pos || vision::inside_media_span(pm, at)) {
    ck_[slot] = {};
    return false;
  }
  // The end of a round tail: for the same prompt again only, never the kept one nor one to store (the kept one is
  // the tail's start, where there is a checkpoint).
  const int tail_from = at > 0 && at == tail_to_ ? tail_from_ : -1;
  if (tail_from >= 0) {
    if (keep && tail_from > 0) touch_checkpoint(prompt, tail_from, true, false, media);
    keep = share = false;
    anchor = Anchor::None;
  }
  CkptKind eff_kind = kind;
  if (tail_from >= 0) eff_kind = CkptKind::kPromptEnd;
  else if (anchor == Anchor::System) eff_kind = CkptKind::kSystem;
  else if (eff_kind == CkptKind::kOther && (keep || anchor == Anchor::Prefix)) eff_kind = CkptKind::kMessage;
  if (keep)
    for (auto& c : ck_) c.keep = false;
  if (anchor == Anchor::System)
    for (auto& c : ck_) c.system = false;
  const bool has_head = anchor != Anchor::Staging && api->replay_head != nullptr && at > 0 &&
                        api->replay_head(e_->prefill_plan(), seq_, nullptr) == at;
  // The backend's state at a position inside the last pass, of more than a round's rows, that ran on past it
  // (checkpoint()): the rows after it took that pass's bits, which a restart of a round's rows or fewer from it
  // does not give (kept_state_serves).  The same state where a pass ended (the same bits, numerics.md: K) is marked so
  // too, here and in the store, whichever came first.
  bool in_pass = at < pos && pos == pass_to_ && pass_from_ < at && pass_to_ - pass_from_ > FLYX_MAX_ROWS;
  for (const auto& c : ck_)
    in_pass = in_pass || (c.valid && c.in_pass && c.prefix.size() == size_t(at) &&
                          std::equal(c.prefix.begin(), c.prefix.end(), prompt.begin()));
  ck_[slot] = {true, {prompt.begin(), prompt.begin() + at}, vision::slice_media_prefix(pm, size_t(at)),
               ++ck_clock_, keep, anchor == Anchor::System, has_head, tail_from, std::min(canon_, at), in_pass,
               eff_kind, false};
  if (anchor != Anchor::Staging && at > 0) ckpt_stats_->note_created(eff_kind);
  if (in_pass)
    for (auto& c : ck_)
      if (c.valid && c.prefix == ck_[slot].prefix) c.in_pass = true;
  if (anchor != Anchor::None && disk_cache() && at > 0) {
    std::string why;
    store_->put(api, seq_, slot, ck_[slot].prefix, &why,
                {.disk_tip = &disk_tip_, .staging_only = anchor == Anchor::Staging, .has_head = has_head,
                 .in_pass = in_pass, .media = &ck_[slot].media, .kind = eff_kind});
  } else if (share) {
    share_checkpoint(slot, true);
  }
  if (anchor == Anchor::Staging) drop(ck_[slot]);
  return true;
}

int Session::system_checkpoint() const {
  for (const Ckpt& c : ck_)
    if (c.valid && c.system) return static_cast<int>(c.prefix.size());
  return -1;
}

bool Session::touch_checkpoint(const std::vector<int32_t>& prompt, int pos, bool keep, bool require_head,
                               const std::vector<interfaces::MediaSpan>* media) {
  const auto& pm = media ? *media : media_;
  for (int c = 0; c < FLYX_CHECKPOINTS; ++c) {
    if (!ck_[c].valid || static_cast<int>(ck_[c].prefix.size()) != pos) continue;
    if ((require_head && !ck_[c].has_head) || !tail_serves(ck_[c].tail_from, pos, prompt.size(), -1)) continue;
    if (!vision::media_prefix_equal(ck_[c].prefix, ck_[c].media, prompt, pm)) continue;
    ck_[c].stamp = ++ck_clock_;
    if (keep && ck_[c].tail_from > 0) {
      touch_checkpoint(prompt, ck_[c].tail_from, true, false, media);  // the tail's start is the kept one
    } else if (keep && !ck_[c].keep && ck_[c].tail_from < 0) {
      for (auto& o : ck_) o.keep = false;
      ck_[c].keep = true;
    }
    return true;
  }
  return false;
}

namespace {
// The device's measured rates for snapshots below the floor (snapshot_worth.h), read where passes, solves and the
// calibration that moves them hold `mu`: unpriced while another thread holds it, so the floor alone decides then.
SnapshotRates snapshot_rates_now(std::recursive_mutex& mu, const plan::HardwareSpeeds& speeds, int pass_rows) {
  std::unique_lock lock(mu, std::try_to_lock);
  return lock.owns_lock() ? measured_snapshot_rates(speeds, pass_rows) : SnapshotRates{};
}

// The FLOPs of recomputing a checkpoint's `tokens` from the prompt's start (0 without the model's work: not priced).
double recompute_flops(const plan::ExactStepWorkModel* work, size_t tokens) {
  return work && work->valid() ? work->prefill_pass_flops(int(tokens), 0) : 0.0;
}
}  // namespace

bool Session::commit(int positions, int checkpoints) {
  const auto* api = e_->api();
  return api->seq_commit && api->seq_commit(seq_, positions, checkpoints) > 0;
}

void Session::share_system_checkpoint(const SnapshotStore::Entry* restore) {
  if (in_use_) return;
  for (int slot = 0; slot < FLYX_CHECKPOINTS; ++slot)
    if (ck_[slot].valid && ck_[slot].system) {
      share_checkpoint(slot, false, restore);
      return;
    }
}

void Session::share_checkpoint(int slot, bool spare_only, const SnapshotStore::Entry* restore) {
  if (!store_ || !store_->budget() || disk_cache()) return;  // disk anchors were saved during prefill
  const auto& prefix = ck_[slot].prefix;
  const auto& media = ck_[slot].media;
  const size_t n = prefix.size();
  const bool has_head = ck_[slot].has_head;
  // Below the floor only measured rates keep a snapshot (none on cpu_ref or an uncalibrated device: it is not kept).
  const bool past_floor = n >= kSnapshotFloorTokens;
  const SnapshotRates rates =
      past_floor ? SnapshotRates{}
                 : snapshot_rates_now(e_->resource_plan_mu(), e_->hardware_speeds_, e_->prefill_chunk());
  if (n == 0 || (!past_floor && !rates.priced()) || store_->find(prefix, n, n - 1, &media, has_head)) return;
  uint64_t bytes = 0;
  if ((spare_only || !past_floor) && e_->api()->snapshot_bytes(seq_, slot, 0, &bytes) != 0) return;
  if (!past_floor && !snapshot_worth(n, recompute_flops(e_->step_work_model(), n), bytes, rates)) return;
  if (spare_only && !store_->fits_without_eviction(bytes)) return;
  std::string why;
  store_->put(e_->api(), seq_, slot, prefix, &why,
              {.has_head = has_head, .in_pass = ck_[slot].in_pass, .restore = restore, .media = &media,
               .kind = ck_[slot].kind});
}

bool Session::saves(int c, const SnapshotRates& rates) const {
  const Ckpt& k = ck_[c];
  if (!k.valid || k.tail_from >= 0 || !vision::media_prefix_equal(k.prefix, k.media, tokens_, media_)) return false;
  const size_t n = k.prefix.size();
  if (n >= kSnapshotFloorTokens) return true;
  uint64_t bytes = 0;
  return rates.priced() && seq_ && e_->api()->snapshot_bytes(seq_, c, 0, &bytes) == 0 &&
         snapshot_worth(n, recompute_flops(e_->step_work_model(), n), bytes, rates);
}

std::optional<double> Session::round_trip_ms(bool kept, double row_ms) const {
  std::unique_lock lock(e_->resource_plan_mu(), std::try_to_lock);
  if (!lock.owns_lock()) return std::nullopt;
  const SnapshotRates rates = planned_snapshot_rates(e_->hardware_speeds_, e_->prefill_chunk()),
                      measured = measured_snapshot_rates(e_->hardware_speeds_, e_->prefill_chunk());
  lock.unlock();
  if (!rates.priced() || !(row_ms > 0.0)) return std::nullopt;
  int newest = -1;
  for (int c = 0; c < FLYX_CHECKPOINTS && kept; ++c)
    if (saves(c, measured) && (newest < 0 || ck_[c].prefix.size() > ck_[newest].prefix.size())) newest = c;
  uint64_t bytes = 0;
  if (newest >= 0 && e_->api()->snapshot_bytes(seq_, newest, 0, &bytes) != 0) return std::nullopt;
  const size_t held = newest >= 0 ? ck_[newest].prefix.size() : 0;
  return double(bytes) / rates.save_bytes_per_ms + double(bytes) / rates.load_bytes_per_ms +
         double(tokens_.size() - held) * row_ms;
}

int Session::save_to(SnapshotStore& store, std::string* why, const SnapshotStore::Entry* restore) {
  // The checkpoints of the tokens this session holds now: the one kept through tool turns, the latest
  // divergence-signature checkpoint (if distinct), and the newest.  Each worth its snapshot (snapshot_worth.h).
  const SnapshotRates rates = snapshot_rates_now(e_->resource_plan_mu(), e_->hardware_speeds_, e_->prefill_chunk());
  int kept = -1, divergence = -1, newest = -1;
  for (int c = 0; c < FLYX_CHECKPOINTS; ++c) {
    if (!saves(c, rates)) continue;
    if (ck_[c].keep) kept = c;
    if (ck_[c].kind == CkptKind::kDivergence &&
        (divergence < 0 || ck_[c].prefix.size() > ck_[divergence].prefix.size()))
      divergence = c;
    if (newest < 0 || ck_[c].prefix.size() > ck_[newest].prefix.size()) newest = c;
  }
  int longest = 0;
  uint64_t current_tip = store_ == &store ? disk_tip_ : 0;
  why->clear();
  if (newest < 0) return 0;
  // All saved checkpoints describe the same conversation when this session gives up its slot.
  auto history = history_text_.empty()
                     ? nullptr
                     : std::make_shared<const SnapshotStore::History>(
                           SnapshotStore::History{history_, history_text_, history_media_, history_images_,
                                                  history_encoding_, prev_checkpoints_, prev_system_end_});
  // Disk ranges build from the earlier checkpoints forward; in RAM insert lowest-priority first so the
  // protected question (and divergence checkpoint when two fit) survives a tight budget.
  std::vector<int> slots;
  const bool disk = store.disk_enabled();
  auto add_slot = [&](int c) {
    if (c >= 0 && std::find(slots.begin(), slots.end(), c) == slots.end()) slots.push_back(c);
  };
  if (disk) {
    add_slot(kept);
    add_slot(divergence);
    add_slot(newest);
    std::sort(slots.begin(), slots.end(),
              [&](int a, int b) { return ck_[a].prefix.size() < ck_[b].prefix.size(); });
  } else {
    add_slot(newest);
    add_slot(divergence);
    add_slot(kept);
  }
  for (int c : slots) {
    std::string w;
    bool on_disk = false;
    uint64_t tip = current_tip ? store.ancestor(current_tip, ck_[c].prefix.size()) : 0;
    const bool ok = store.put(e_->api(), seq_, c, ck_[c].prefix, &w,
                              {.history = history, .on_disk = &on_disk, .disk_tip = &tip, .has_head = ck_[c].has_head,
                               .in_pass = ck_[c].in_pass, .restore = restore, .media = &ck_[c].media,
                               .kind = ck_[c].kind});
    if (ok && (c == newest || !current_tip)) current_tip = tip;
    if (ok) longest = std::max(longest, static_cast<int>(ck_[c].prefix.size()));
    *why += (why->empty() ? "" : "; ") + (ok ? "kept " + std::to_string(ck_[c].prefix.size()) + " tokens " +
                                                   (on_disk ? "on disk" : "in host memory")
                                             : "not kept: " + w);
  }
  if (store_ == &store) disk_tip_ = current_tip;
  return longest;
}

void Session::observe_divergence(const std::vector<int32_t>& prompt, const std::vector<interfaces::MediaSpan>& pm,
                                 const std::vector<int32_t>& prev_tokens, size_t prev_prompt_len,
                                 const std::vector<interfaces::MediaSpan>& prev_media,
                                 const std::vector<int32_t>& prev_boundaries, int32_t prev_sys_end,
                                 bool check_local_ckpts) const {
  if (prev_prompt_len == 0 || prev_tokens.empty()) return;
  const size_t prev_end = std::min(prev_prompt_len, prev_tokens.size());
  const size_t d = vision::media_prefix_match(prev_tokens, prev_media, prompt, pm);
  if (d < DivergenceTable::kMinDivergencePos || d >= prompt.size() || d + DivergenceTable::kSigLen > prev_end) return;
  auto overlaps_media = [](const std::vector<interfaces::MediaSpan>& ms, size_t pos, size_t len) {
    for (const auto& s : ms) {
      const size_t sb = size_t(s.token_pos), se = sb + size_t(s.n_tokens);
      if (pos < se && pos + len > sb) return true;
    }
    return false;
  };
  if (overlaps_media(prev_media, d, DivergenceTable::kSigLen) || overlaps_media(pm, d, DivergenceTable::kSigLen)) return;
  // Diverging at an explicit message boundary of the previous prompt is a normal turn edit/branch, not mid-message.
  if (prev_sys_end > 0 && d == size_t(prev_sys_end)) return;
  if (std::find(prev_boundaries.begin(), prev_boundaries.end(), static_cast<int32_t>(d)) != prev_boundaries.end())
    return;
  const int32_t* sig = prev_tokens.data() + d;
  const bool known = divergence_->contains(sig);
  if (!known && check_local_ckpts) {
    for (int c = 0; c < FLYX_CHECKPOINTS; ++c) {
      if (ck_[c].valid && ck_[c].kind != CkptKind::kDivergence && ck_[c].prefix.size() == d) return;
    }
  }
  divergence_->record(sig);
}

// A matching snapshot's restored position, or no value if none was tried. An incomplete read can already have
// changed the sequence, so rewind it to zero before trying a shorter snapshot or starting a fresh prefill.
std::optional<int> Session::load_snapshot(const std::vector<int32_t>& prompt, int limit, int floor,
                                         const std::vector<interfaces::MediaSpan>& media, std::string* how,
                                         std::string* err, bool require_head, const FreshPasses& fresh, bool restart,
                                         bool observe_div) {
  if (!store_ || limit <= floor) return std::nullopt;
  // The longest snapshot in (lo, hi] that serves the prompt, the first one tried and any fallback after a failed read
  // alike.
  auto serving = [&](size_t hi, size_t lo, bool head) {
    const SnapshotStore::Entry* got = store_->find(prompt, hi, lo, &media, head);
    auto serves = [&](int pos) {
      return (!restart || restart_serves(pos, prompt.size(), fresh)) &&
             (!got->in_pass || runs_as_fresh(pos, prompt.size(), fresh));
    };
    while (got && !serves(static_cast<int>(got->prefix.size())))
      got = store_->find(prompt, got->prefix.size() - 1, lo, &media, head);
    return got;
  };
  const SnapshotStore::Entry* e = serving(size_t(limit), size_t(floor), require_head);
  if (!e) return std::nullopt;
  std::string first_failure;
  int pos = 0;
  bool from_disk = false;
  while (e) {
    size_t failed_end = e->prefix.size();
    pos = static_cast<int>(e->prefix.size());
    from_disk = e->disk_id || !e->file.empty();
    std::string why;
    const int32_t anchor = size_t(pos) < prompt.size() ? prompt[size_t(pos)] : 0;
    if (store_->load(e_->api(), seq_, *e, anchor, &why, &failed_end) == pos) break;
    if (why.empty()) why = "the restored position did not match its checkpoint";
    if (first_failure.empty()) first_failure = why;
    clear_live_state();
    if (e_->api()->rewind(seq_, 0, prompt.front()) != 1) {
      needs_reset_ = true;
      *err = "rewinding after an incomplete snapshot: " + why;
      return -1;
    }
    needs_reset_ = false;
    // Any fallback shorter than prompt.size() must prefill the tail, so it does not require a saved head vector.
    const size_t retry_limit = failed_end ? std::min(failed_end - 1, prompt.size() - 1) : 0;
    e = retry_limit ? serving(retry_limit, 0, false) : nullptr;
  }
  if (!e) {
    *how = "recomputed from the start after an incomplete snapshot: " + first_failure;
    return 0;
  }
  if (observe_div && e->history && e->history->encoding.tokens > 0) {
    observe_divergence(prompt, media, e->history->tokens, e->history->encoding.tokens, e->history->media,
                       e->history->checkpoints, e->history->system_end, /*check_local_ckpts=*/false);
  }
  // Positional storage is now the restored sequence's, even where a discarded sequence happened to have
  // identical tokens. Its old recurrent checkpoints must not be paired with these new bytes.
  drop_checkpoints();
  tail_from_ = tail_to_ = -1;
  canon_ = pos;  // a stored snapshot is a checkpoint (store.h)
  disk_tip_ = e->disk_id;
  state_pos_ = pos;
  prompt_len_ = pos;
  if (e->history) {
    prev_checkpoints_ = e->history->checkpoints;
    prev_system_end_ = e->history->system_end;
  } else {
    prev_checkpoints_.clear();
    prev_system_end_ = 0;
  }
  tokens_.assign(prompt.begin(), prompt.begin() + pos);
  media_ = e->media;
  rounds_.forget();
  *how = "loaded a snapshot from " + std::string(from_disk ? "disk" : "host memory") + " at token " +
         std::to_string(pos);
  if (!first_failure.empty()) *how += " after an incomplete snapshot: " + first_failure;
  return pos;
}

std::pair<int, int> Session::checkpoint_for(const std::vector<int32_t>& prompt, int limit,
                                            const std::vector<interfaces::MediaSpan>& media, bool require_head,
                                            const FreshPasses& fresh, bool restart) const {
  int best = -1, best_pos = 0;
  for (int c = 0; c < FLYX_CHECKPOINTS; ++c) {
    const auto& ck = ck_[c];
    const int pos = static_cast<int>(ck.prefix.size());
    if (!ck.valid || pos <= 0 || (require_head && !ck.has_head) || pos > limit || pos < best_pos ||
        !kept_state_serves(ck.in_pass, size_t(pos), prompt.size()) ||
        !tail_serves(ck.tail_from, pos, prompt.size(), fresh.last) ||
        (ck.in_pass && !runs_as_fresh(pos, prompt.size(), fresh)) ||
        (restart && !restart_serves(pos, prompt.size(), fresh)))
      continue;
    if (pos == best_pos && best >= 0 && (!ck.has_head || ck_[best].has_head)) continue;
    if (vision::media_prefix_equal(ck.prefix, ck.media, prompt, media)) {
      best = c;
      best_pos = pos;
    }
  }
  return {best, best_pos};
}

int Session::resumes_at(const std::vector<int32_t>& prompt, const std::vector<interfaces::MediaSpan>& media) const {
  // A deep edit may be outside the backend's rewind window. Until prepare tries it, only the matching
  // local checkpoint is guaranteed to survive.
  const int shared = static_cast<int>(std::min(prompt.size() - 1, common_prefix(prompt, &media)));
  return state_pos_ <= shared ? state_pos_ : checkpoint_for(prompt, shared, media).second;
}

void Session::park_for(const std::vector<int32_t>& prompt, std::string* why,
                       const std::vector<interfaces::MediaSpan>* media) {
  if (!store_ || prompt.empty()) return;
  static const std::vector<interfaces::MediaSpan> kEmptyMedia;
  const auto& pm = media ? *media : kEmptyMedia;
  const SnapshotStore::Entry* restore = nullptr;
  if (e_->api()->replay_head)
    restore = store_->find(prompt, prompt.size(), prompt.size() - 1, &pm, /*require_head=*/true);
  // Parking must leave a stored snapshot available that holds more of the prompt than this session does.
  if (!restore) restore = store_->find(prompt, prompt.size() - 1, resumes_at(prompt, pm), &pm);
  save_to(*store_, why, restore);
}

// Bring the device state to the longest usable prefix of `prompt`.  Returns
// the number of prompt tokens already in the state, or -1.
int Session::prepare(const std::vector<int32_t>& prompt, std::string* how, std::string* err,
                     const std::vector<interfaces::MediaSpan>* media, bool allow_replay, FreshPasses fresh,
                     bool allow_reuse, bool allow_divergence) {
  static const std::vector<interfaces::MediaSpan> kEmptyMedia;
  const auto& pm = media ? *media : kEmptyMedia;
  const auto* api = e_->api();
  if (!allow_reuse) {
    // Bench --prompts "prefix_reuse": false: no prefix-cache lookup/reuse for this request.  The device goes back
    // to token 0 and all reusable state is forgotten, so the prompt prefills from the start even when it repeats
    // the session's own history, a checkpoint, or a stored snapshot.  History (for tokenize) is kept: the prompt
    // was already tokenized, and the reply will publish anew.
    if (seq_ && state_pos_ > 0 && !prompt.empty()) {
      if (api->rewind(seq_, 0, prompt.front()) < 0) {
        *err = std::string("rewind: ") + (api->last_error() ? api->last_error() : "rewind failed");
        return -1;
      }
    }
    forget_state();
    *how = "prefix reuse disabled for this request: recomputed from the start";
    return 0;
  }
  if (needs_reset_) {
    if (api->rewind(seq_, 0, prompt.front()) != 1) {
      *err = std::string("rewind: ") + (api->last_error() ? api->last_error() : "failed to reset sequence");
      return -1;
    }
    needs_reset_ = false;
  }
  const int n = static_cast<int>(prompt.size());
  const int shared = static_cast<int>(common_prefix(prompt, &pm));
  const bool observe_div = allow_divergence && allow_replay;
  if (observe_div) {
    divergence_->advance_turn();
    observe_divergence(prompt, pm, tokens_, static_cast<size_t>(prompt_len_), media_, prev_checkpoints_,
                       prev_system_end_, /*check_local_ckpts=*/true);
  }
  // A prompt that shares rows of the state's round tail prefills them again, from its start, unless it is that tail's
  // own prompt again or its fresh prefill computes them as one round's pass from there too.  Where its fresh prefill
  // ends in a pass longer than a round's rows, from where its passes can all be so too (restart_serves): the latest
  // such state at or before the tail's start, a checkpoint, or a stored snapshot of any length.
  const bool tail_kept =
      (shared == tail_to_ && n == tail_to_) || (fresh.last == tail_from_ && n - tail_from_ <= FLYX_MAX_ROWS);
  const bool tail_again = tail_to_ > 0 && shared > tail_from_ && shared <= tail_to_ && !tail_kept;
  int common = shared;
  if (tail_again)
    for (common = tail_from_; common > 0 && !restart_serves(common, prompt.size(), fresh);) --common;
  const bool can_replay = allow_replay && api->replay_head != nullptr && n > 0;
  auto head_ready = [&]() { return can_replay && api->replay_head(e_->prefill_plan(), seq_, nullptr) == n; };
  auto rewind_failed = [&]() {
    needs_reset_ = true;
    clear_live_state();
    *err = std::string("rewind: ") + (api->last_error() ? api->last_error() : "rewind failed");
    return -1;
  };
  auto sync_prefix = [&](int pos) {
    tokens_.resize(size_t(pos));
    media_ = vision::slice_media_prefix(pm, size_t(pos));
    prompt_len_ = std::min(prompt_len_, pos);
    rounds_.cut(tokens_.size());
  };
  bool device_reset = false;

  // Exact repeated-prompt fast path: reuse the prompt-end state at `n` and let Generation::start() replay the head
  // under the new request's sampling/grammar settings instead of re-running the final prefill pass.
  if (can_replay) {
    // 1. Live state already at prompt end with matching pre-head vector (e.g., after prefill_only).
    if (common == n && state_pos_ == n && head_ready()) {
      sync_prefix(n);
      *how = "reused the live prompt-end state at token " + std::to_string(n);
      return n;
    }
    // 2. Rollback inside the recent rounds to prompt end when the live sequence still holds its pre-head vector.
    if (common == n && state_pos_ > n && head_ready()) {
      const int r = api->rewind(seq_, n, 0);
      if (r < 0) return rewind_failed();
      if (r == 1) {
        state_pos_ = n;
        cut_checkpoints(n);
        sync_prefix(n);
        if (head_ready()) {
          *how = "rolled back to prompt end at token " + std::to_string(n);
          return n;
        }
      } else {
        state_pos_ = 0;
        device_reset = true;
      }
    }
    // 3. Local prompt-end checkpoint with saved pre-head vector (outside the rollback window, or after a restore).
    const auto [head_slot, head_pos] = checkpoint_for(prompt, n, pm, /*require_head=*/true);
    if (head_slot >= 0 && head_pos == n && api->restore(seq_, head_slot, 0) == n) {
      if (head_ready()) {
        state_pos_ = n;
        prompt_len_ = n;
        ck_[head_slot].stamp = ++ck_clock_;
        if (!ck_[head_slot].ever_hit) {
          ck_[head_slot].ever_hit = true;
          ckpt_stats_->note_hit(ck_[head_slot].kind);
        }
        tokens_.assign(prompt.begin(), prompt.end());
        media_ = vision::slice_media_prefix(pm, size_t(n));
        cut_checkpoints(n);
        restored(head_slot);
        rounds_.cut(tokens_.size());
        *how = "restored the prompt-end checkpoint at token " + std::to_string(n);
        return n;
      }
      if (api->rewind(seq_, 0, prompt.front()) != 1) return rewind_failed();
      state_pos_ = 0;
      device_reset = true;
    }
    // 4. Stored snapshot (host memory or disk) at prompt end with saved pre-head vector.
    if (auto got =
            load_snapshot(prompt, n, n - 1, pm, how, err, /*require_head=*/true, fresh, tail_again, observe_div)) {
      if (*got < 0) return -1;
      if (*got == n && head_ready()) return n;
      if (*got < n) return *got;
      if (api->rewind(seq_, 0, prompt.front()) != 1) return rewind_failed();
      state_pos_ = 0;
      device_reset = true;
    }
  }

  const int L = std::min(common, n - 1);  // the last prompt token must run to produce the first output
  if (!device_reset && state_pos_ <= L) {
    // A stored snapshot may hold more of the prompt than the live state (any of it but the last token).
    if (auto got = load_snapshot(prompt, n - 1, state_pos_, pm, how, err, false, fresh, tail_again, observe_div))
      return *got;
    *how = state_pos_ == 0 ? (tokens_.empty() ? "cold start" : "nothing reusable") : "continued the live state";
    sync_prefix(state_pos_);
    return state_pos_;
  }
  const std::string at = " (prompt differs from the session at token " + std::to_string(shared) + ")";
  if (!device_reset) {
    // Inside the last reply as far as the prompt goes with it (the last rounds, or a state that is K/V by position
    // alone); inside the prompt before it, which only the latter holds, where a fresh prefill's passes can follow.
    const int to = L < prompt_len_ ? rewind_target(L, prompt.size(), fresh, pm) : L;
    const int r = api->rewind(seq_, to, prompt[to]);
    if (r < 0) return rewind_failed();
    if (r == 1 && (to > 0 || L == 0)) {
      state_pos_ = to;
      cut_checkpoints(to);
      sync_prefix(to);
      // A stored snapshot may hold more of the prompt than the session shares with it (another conversation's).
      if (auto got = load_snapshot(prompt, n - 1, to, pm, how, err, false, fresh, tail_again, observe_div)) {
        if (*got > 0) *how += at;
        return *got;
      }
      *how = "rolled back to token " + std::to_string(to) + at;
      return to;
    }
  }
  // Outside the rollback window: newest usable checkpoint, else from scratch.
  const auto [best, best_pos] = checkpoint_for(prompt, L, pm, false, fresh, tail_again);
  state_pos_ = 0;
  // A stored snapshot may hold more of the prompt than any checkpoint here.
  if (auto got = load_snapshot(prompt, n - 1, best_pos, pm, how, err, false, fresh, tail_again, observe_div)) {
    if (*got > 0) *how += at;
    return *got;
  }
  const bool from_checkpoint = best >= 0 && api->restore(seq_, best, prompt[best_pos]) == best_pos;
  if (from_checkpoint) {
    state_pos_ = best_pos;
    ck_[best].stamp = ++ck_clock_;
    if (!ck_[best].ever_hit) {
      ck_[best].ever_hit = true;
      ckpt_stats_->note_hit(ck_[best].kind);
    }
    *how = "restored the checkpoint at token " + std::to_string(best_pos) + at;
  } else {
    *how = "recomputed from the start" + at + ", no checkpoint at or before it";
  }
  prompt_len_ = state_pos_;
  tokens_.assign(prompt.begin(), prompt.begin() + state_pos_);
  media_ = vision::slice_media_prefix(pm, size_t(state_pos_));
  cut_checkpoints(state_pos_);
  if (from_checkpoint) restored(best);
  rounds_.cut(tokens_.size());
  return state_pos_;
}

}  // namespace flyx
