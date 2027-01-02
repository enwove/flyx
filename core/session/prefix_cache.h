// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Resident sessions for clients that do not name one (OpenAI / Anthropic
// HTTP APIs): a request goes to the session whose history it continues
// furthest; a request that continues none gets a new session.  When all
// slots are taken it takes the place of a sibling (a conversation it shares
// a real prefix with: the same system prompt and tools), else of the least
// recently used. Among equally close siblings, it reuses the oldest idle slot.
//
// Several requests can run at once, each on its own session.  A request
// that continues a session, or would take a sibling's place, waits while
// that session is running another request: it is not given a session that
// fits it less, and no other resident conversation is pushed out for it to
// run sooner.  A request with no such tie takes an idle session.
//
// With a SnapshotStore, a session that takes another
// conversation keeps its own one's checkpoints there first, and every
// session loads from it a snapshot that holds more of a prompt than it does.
//
// A request can name its session (Request::session_key, from a client's
// session header): each slot remembers the key of the request it last ran.
// Such a request continues the best of its own key's slots that its prompt
// continues, before any other; it continues another key's slot only where it
// extends that slot's whole history and the slot is idle (a conversation the
// client resent under a new key), so two sessions with the same prompt so far
// never take each other's slot or wait for it.  When it needs a slot and all
// are taken, it takes its own key's idle slot that shares its prefix, else the
// least recently used slot of other keys (or of none), its own key's other
// slots last; it never waits for a busy sibling.  A request without a key
// chooses as before, whatever keys the slots hold.  Parked checkpoints are
// found by their tokens (one snapshot per prefix), so a session's own is the
// one that holds the most of its prompt.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/interfaces/chat.h"
#include "core/session/session.h"

namespace flyx {

class PrefixCache {
 public:
  PrefixCache(Engine* e, int max_sessions, SnapshotStore* store = nullptr, uint64_t cache_credit = 0)
      : e_(e), max_(max_sessions < 1 ? 1 : max_sessions), store_(store),
        cache_limit_(store ? store->budget() : 0), cache_credit_(cache_credit) {}

  struct Choice {
    std::string reason;
    int id = 0;
    uint64_t assignment = 0;  // identifies this use of the slot until it goes to another request
    int sibling = 0, share = 0;  // related resident slots, when this conversation has no continuation
    int place = 0;               // make_way: the slot a new conversation takes over from the one at rest there
    bool busy = false;
    bool pressure = false;
    // Null from acquire because the backend refused the session's memory (Session::InitFailure::kBackendOom or
    // kHostOom) with no session at rest left to release for it: the machine's state, not the request's or the
    // server's fault.
    bool refused_memory = false;
    // With pressure: the session's bill (device, host) and what could be had for it (free, and the sessions at rest).
    uint64_t need_device = 0, need_host = 0, room_device = 0, room_host = 0;
    // The conversation the request comes for, by how recently a request came for each of `ranked` (1: the last one's;
    // 0: it begins a new one), also where its state has left its slot: what plan::ConversationReturns counts.
    int came_for = 0, ranked = 0;
    uint64_t last_used = 0;  // that conversation's last use (0: a new one)
    // Set before acquire: the request gives no reply (GenerateRequest::shows_output), it prepares its prompt.
    bool prepares = false;
    // The request goes on with a prompt that the last request of all only prepared: one arrival, the two of them.
    bool goes_on = false;
    bool park = false;  // save the displaced conversation once the incoming prompt is known
    std::string key;    // the request's session key (empty: none), as history() was given it
    // Where a request with a key went: a slot its key last ran (continued, grown or reused), another key's slot
    // whose whole history it continues, or any other (a new slot, or one that ran another key or none).
    enum class Keyed { kNone, kOwn, kAdopted, kOther } keyed = Keyed::kNone;
  };
  // Find the history to tokenize against without allocating or changing the assignment of a sequence.
  // session_key: the request's (Request::session_key; empty: none).
  Session* history(const interfaces::RenderedChat& prompt, Choice* choice, uint64_t resume_assignment = 0,
                   const std::string& session_key = {}) const;
  Session* acquire(const plan::SessionPlan& plan, const std::vector<int32_t>& prompt,
                   const std::vector<interfaces::MediaSpan>& media, Choice* choice, std::string* err);
  // A session made ahead of the new conversation that takes it: at the server's load, so that the GPU memory the load's
  // plan counted for it is held from then on, not left for another program to take before the first request; and while
  // a conversation's reply runs, so that the next one's first token does not wait for it.  The new conversation takes
  // it as its own: as it is where the request fits in it, else grown into a larger one as a conversation's own session
  // is (acquire: the new one made first, then this one released).  One at a time, in a free slot; the first to go
  // where its memory is wanted.  Null where it could not be made (*err): none reserved, the request makes its own.
  Session* reserve(const plan::SessionPlan& plan, std::string* err);
  Session* reserved() const;  // the one no conversation has taken yet, else null
  // Whether a session of `plan` could be made now beside everything held: none reserved, a free slot, and memory that
  // no session and no parked conversation would give up for it.
  bool has_room(const plan::SessionPlan& plan) const;
  // GPU memory held before any request for the first one's session where that session cannot be made then without
  // pinning host memory (a long context's K/V past the GPU's part): a session of `plan` that no request runs in, in no
  // slot, given back as acquire begins so that the session it makes has that memory.  Null where it could not be made.
  Session* hold(const plan::SessionPlan& plan, std::string* err);
  bool holds() const { return held_ != nullptr; }  // hold()'s memory is still held (clear() frees it with the slots)
  int size() const { return static_cast<int>(slots_.size()); }
  // The resident sessions (id, tokens in the state), most recently used first.
  struct SlotInfo {
    int id = 0, tokens = 0, capacity = 0;
    uint64_t device_bytes = 0, host_bytes = 0;
    std::string key;  // the session key of the request it last ran (empty: none)
  };
  std::vector<SlotInfo> slots() const;
  // Frees every session (idle unload), its checkpoints kept in the store first.
  void clear();
  // Destroys the matching non-busy slot without parking its checkpoints into the store. Returns true if removed.
  bool discard(const Session* s);
  // Destroys the held session and every idle (non-busy) slot without parking into RAM. Returns the count removed.
  size_t discard_idle();
  // True if any resident slot currently has an active Generation (in_use()).
  bool any_in_use() const;
  // Refreshes the snapshot store budget against live OS host memory and pinned headroom (no pending session lease).
  bool refresh_cache_budget(const SnapshotStore::Entry* restore = nullptr);
  // The snapshot in the store that a session without the prompt's tokens starts it from (null: none).
  const SnapshotStore::Entry* stored(const std::vector<int32_t>& prompt,
                                     const std::vector<interfaces::MediaSpan>& media) const;
  // Free the oldest reusable prefix under physical page pressure. Never touch live work or the selected history.
  // `restore`: the snapshot the incoming request starts from (stored()), which what leaves never takes the room of.
  bool release_idle_prefix(const Session* keep, const SnapshotStore::Entry* restore = nullptr);
  // Whether a request beside its `history` gets one more session made, once `gone` conversations at rest left: a new
  // conversation does, unless the reserved one is there for it or every slot is taken.
  bool makes_one(const Session* history, size_t gone = 0) const {
    return !history && !reserved_ && slots_.size() - gone < size_t(max_);
  }
  // The conversations at rest beside `keep`, the least recently used first; before them the reserved session, where the
  // request does not take it itself (it has a `keep`).
  std::vector<Session*> at_rest(const Session* keep) const;
  // The rank of the conversation at rest in `s` once the request `choice` is of (history()) is admitted, whose own is
  // 1: past every rank for the reserved session, which holds none.
  int rank_beside(const Session* s, const Choice& choice) const;
  // Parks the first `n` of at_rest(keep): the device memory they hold goes to the weights.  A new conversation (no
  // `keep`) of `capacity` positions takes the slot of one of them over (choice->place, taken_over's), so that its
  // session is not made, and what the two share is not run, again.  `restore` as release_idle_prefix.
  void make_way(size_t n, const Session* keep, int capacity, Choice* choice,
                const SnapshotStore::Entry* restore = nullptr);
  // The one of those n whose slot it takes: the one it shares a prefix with (choice.sibling) before the others.  Null:
  // none has the capacity, or the request has a session (`keep`, or the reserved one).
  const Session* taken_over(size_t n, const Session* keep, int capacity, const Choice& choice) const;

 private:
  class Acquisition;
  struct Slot {
    std::unique_ptr<Session> s;
    uint64_t used = 0;
    int id = 0;
    std::string owner;      // the session key of the request it last ran (empty: none)
    bool prepared = false;  // that request only prepared its prompt (Choice::prepares)
  };
  // A conversation whose state has left its slot, as history() knows it again.  Followed until as many conversations as
  // there are slots were come for since: by then its slot would have gone to another anyway.
  struct Left {
    uint64_t used = 0;  // its slot's, as the next two
    std::string owner;
    bool prepared = false;
    std::string text;
    std::vector<interfaces::RenderedImage> images;  // their hashes, without the bytes
  };
  // How recently a request came for the conversation of a use, among those in the slots and those that left.
  int rank(uint64_t used) const;
  void forget_oldest();        // of those that left, the ones past the last rank
  void leaves(const Slot& s);  // the conversation in `s` leaves it
  std::vector<Slot>::iterator free_slot(std::vector<Slot>::const_iterator s);  // the next slot
  // The memory sessions can still take.
  struct Room {
    uint64_t device = 0, host = 0, pageable = 0;
    bool holds(const flyx_seq_size& size) const;
  };
  Room room() const;
  static uint64_t unmapped_bytes(uint64_t host, uint64_t mapped) { return host > mapped ? host - mapped : 0; }
  // What the store may hold beside the sessions and `pending_host` more bytes (`pending_mapped` of them mapped).
  uint64_t cache_budget(uint64_t pending_host, uint64_t pending_mapped) const;
  // Returns false when a non-null `restore` could not be protected and budget fell back to an unprotected shrink.
  bool cache_room(uint64_t pending_host, uint64_t pending_mapped = 0, const SnapshotStore::Entry* restore = nullptr);
  void save_if_resident(Session& s, const SnapshotStore::Entry** restore = nullptr);
  std::vector<Slot>::const_iterator slot_of(const Session* s) const;
  std::unique_ptr<Session> make_ahead(const plan::SessionPlan& plan, std::string* err);
  Engine* e_;
  int max_;
  SnapshotStore* store_ = nullptr;
  uint64_t cache_limit_, cache_credit_;
  std::vector<Slot> slots_;
  std::vector<Left> left_;
  DivergenceTable divergence_;
  CkptValueStats ckpt_stats_;
  uint64_t clock_ = 0;
  int next_id_ = 1;
  int reserved_ = 0;  // reserve()'s slot until a new conversation takes it or it is released (0: none)
  std::unique_ptr<Session> held_;  // hold()'s, until the first acquire
};

}  // namespace flyx
