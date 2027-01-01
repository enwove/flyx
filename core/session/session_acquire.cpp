// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// How a request gets its session: its own conversation's, a new one, or the slot of a conversation at rest.
#include <algorithm>
#include <tuple>

#include "core/session/prefix_cache.h"

namespace flyx {

class PrefixCache::Acquisition {
 public:
  Acquisition(PrefixCache* cache, const plan::SessionPlan& plan, const std::vector<int32_t>& prompt,
              const std::vector<interfaces::MediaSpan>& media, Choice* choice, std::string* err)
      : c_(*cache), plan_(plan), prompt_(prompt), media_(media), choice_(*choice), err_(err),
        previous_(choice->id ? choice->id : cache->reserved_) {}

  Session* run() {
    if (const At place = by_id(choice_.place); place != none()) {
      if (place->id != choice_.share) share_instructions();
      return take_over(*place, "the weights take the room of a second one");
    }
    if (const At own = by_id(previous_); own != none() && own->s->capacity() >= plan_.layout.max_ctx) {
      if (!choice_.id) share_instructions();
      return give(*own);
    }
    for (;;) {
      const Room free = c_.room();
      const bool fits = free.holds(plan_.size);
      bool out_of_memory = false;  // an allocator refused a session there seemed to be room for
      if (c_.size() < c_.max_ && fits) {
        auto failure = Session::InitFailure::kError;
        if (Session* made = make(&failure)) return made;
        if (failure == Session::InitFailure::kError) return nullptr;
        out_of_memory = failure == Session::InitFailure::kBackendOom || failure == Session::InitFailure::kHostOom;
        // kBudget is a concurrent reservation winning room the pre-check saw: wait for it.
        if (!out_of_memory) return wait(free);
      }
      if (!out_of_memory) {
        const At sibling = by_id(choice_.sibling);
        if (sibling != none() && sibling->s->in_use()) {
          choice_.busy = true;
          return nullptr;
        }
        if (const At slot = reusable(sibling, fits); slot != none()) return reuse(slot->id);
      }
      // Measure what the idle sessions could yield against the bill this build needs.  Below it, wait with every idle
      // session intact; at or above it, release a victim and retry (each release shrinks the slots, so the retry ends).
      const Room possible = with_idle(free);
      const At victim = first_to_leave();
      if (!possible.holds(plan_.size) || (victim == none() && !out_of_memory)) return wait(possible);
      if (victim == none()) {
        choice_.refused_memory = true;
        return nullptr;
      }
      park(*victim);
      release(victim);  // checkpoint and release both leases before retrying the allocator
    }
  }

 private:
  using At = std::vector<Slot>::iterator;

  At none() { return c_.slots_.end(); }
  At by_id(int id) {
    return std::find_if(c_.slots_.begin(), c_.slots_.end(), [&](const Slot& slot) { return slot.id == id; });
  }
  bool keyed() const { return !choice_.key.empty(); }
  bool own_key(const Slot& slot) const { return keyed() && slot.owner == choice_.key; }

  // The snapshot in the store that the prompt starts from, looked up again only once the store has changed.
  const SnapshotStore::Entry* restore() {
    if (!c_.store_) return nullptr;
    if (const uint64_t now = c_.store_->mutation_epoch(); !looked_up_ || epoch_ != now) {
      restore_ = c_.stored(prompt_, media_);
      epoch_ = now;
      looked_up_ = true;
    }
    return restore_;
  }
  // Cuts the store to what it may hold beside the sessions and `host` more bytes, `mapped` of them mapped.  While the
  // snapshot is kept, one that leaves was no better: there is nothing to look up again.
  void make_cache_room(uint64_t host = 0, uint64_t mapped = 0) {
    const SnapshotStore::Entry* keep = restore();
    if (c_.cache_room(host, mapped, keep) && c_.store_) epoch_ = c_.store_->mutation_epoch();
  }
  void park(Slot& slot) {
    const SnapshotStore::Entry* target = restore();
    c_.save_if_resident(*slot.s, &target);
  }
  // The request's own conversation too: it is followed until give() has a session for it.
  void release(At slot) {
    c_.free_slot(slot);
    make_cache_room();
  }

  Session* give(Slot& slot) {
    if (slot.id == c_.reserved_) {
      c_.reserved_ = 0;
      choice_.reason = "session " + std::to_string(slot.id) + " (made ahead)";
    }
    if (keyed() && choice_.keyed == Choice::Keyed::kNone)
      choice_.keyed = own_key(slot) ? Choice::Keyed::kOwn : Choice::Keyed::kOther;
    slot.owner = choice_.key;
    slot.prepared = choice_.prepares;
    choice_.id = slot.id;
    choice_.assignment = slot.used = ++c_.clock_;
    std::erase_if(c_.left_, [&](const Left& gone) { return gone.used == choice_.last_used; });
    c_.forget_oldest();
    return slot.s.get();
  }

  Session* take_over(Slot& slot, const char* why) {
    choice_.reason = "session " + std::to_string(slot.id) + " reused (" + why + ")";
    choice_.park = c_.store_ && c_.store_->keeps() && slot.s->resident_tokens();
    if (choice_.park) {
      make_cache_room();
      choice_.park = c_.store_->keeps();
    }
    c_.leaves(slot);
    return give(slot);
  }

  Session* wait(const Room& room) {
    const flyx_seq_size& need = plan_.size;
    choice_.pressure = true;
    choice_.need_device = need.device;
    choice_.need_host = need.host;
    choice_.room_device = room.device;
    choice_.room_host = room.host < need.host ? room.host : room.pageable;
    return nullptr;
  }

  // The instructions a new conversation shares with another go to it through the store.
  void share_instructions() {
    if (const At share = by_id(choice_.share); share != none()) share->s->share_system_checkpoint(restore());
  }

  // A new session.  The growing history is parked before the new host lease shrinks the cache; its sequence stays live
  // through init, so an allocation failure can still reclaim an unrelated resident first.
  Session* make(Session::InitFailure* failure) {
    const At own = by_id(previous_);
    if (own != none()) park(*own);
    make_cache_room(plan_.size.host, plan_.size.host_mapped);
    auto session = std::make_unique<Session>(c_.e_);
    if (!session->init(plan_, err_, failure)) {
      make_cache_room();
      return nullptr;
    }
    if (own != none()) release(own);
    share_instructions();
    session->set_store(c_.store_);
    session->set_divergence_table(&c_.divergence_);
    session->set_ckpt_value_stats(&c_.ckpt_stats_);
    c_.slots_.push_back({std::move(session), 0, c_.next_id_++, {}});
    choice_.reason = "new session " + std::to_string(c_.slots_.back().id);
    return give(c_.slots_.back());
  }

  // Of the idle slots that `may`, the one of the lowest rank.
  template <class May, class Rank>
  At lowest(May may, Rank rank) {
    At best = none();
    for (At it = c_.slots_.begin(); it != none(); ++it)
      if (!it->s->in_use() && may(*it) && (best == none() || rank(*it) < rank(*best))) best = it;
    return best;
  }

  // The slot whose session this request can run in as it is: its sibling's where it has one, else the least recently
  // used.  A request with a key reclaims its own key's other slots last: they hold the state it is about to come back
  // to.
  At reusable(At sibling, bool fits) {
    return lowest(
        [&](const Slot& slot) {
          const int capacity = slot.s->capacity(), need = plan_.layout.max_ctx;
          return (sibling == none() || slot.id == sibling->id) &&
                 (capacity == need || (c_.size() == c_.max_ && fits && capacity >= need));
        },
        [&](const Slot& slot) { return std::tuple(slot.id != c_.reserved_, own_key(slot), slot.used); });
  }

  // Release the growing conversation last, the reserved session, which holds none, first.  When its successor can
  // coexist, make() commits first.  With a key: the sibling first (its own stale state, or a keyless one sharing its
  // prefix), its own key's slots last.
  At first_to_leave() {
    return lowest([](const Slot&) { return true; },
                  [&](const Slot& slot) {
                    const bool reserved = slot.id == c_.reserved_;
                    return std::tuple(slot.id == previous_ && !reserved, !reserved,
                                      !keyed() || slot.id == choice_.sibling ? 0 : 1 + int(own_key(slot)), slot.used);
                  });
  }

  Session* reuse(int id) {
    if (const At own = by_id(previous_); own != none()) {
      park(*own);
      release(own);
    }
    return take_over(*by_id(id), choice_.sibling ? "shares a prefix" : "least recently used");
  }

  // `room` and what the idle sessions hold.
  Room with_idle(Room room) const {
    const auto add = [](uint64_t* sum, uint64_t bytes) { *sum += std::min(bytes, UINT64_MAX - *sum); };
    for (const Slot& slot : c_.slots_) {
      if (slot.s->in_use()) continue;
      const auto& bytes = slot.s->bytes();
      add(&room.device, bytes.device);
      add(&room.host, bytes.host);
      add(&room.pageable, unmapped_bytes(bytes.host, bytes.host_mapped));
    }
    return room;
  }

  PrefixCache& c_;
  const plan::SessionPlan& plan_;
  const std::vector<int32_t>& prompt_;
  const std::vector<interfaces::MediaSpan>& media_;
  Choice& choice_;
  std::string* err_;
  // The slot of the request's conversation.  A new one takes the reserved session as a conversation takes its own.
  const int previous_;
  const SnapshotStore::Entry* restore_ = nullptr;  // as of the store's epoch_
  uint64_t epoch_ = 0;
  bool looked_up_ = false;
};

Session* PrefixCache::acquire(const plan::SessionPlan& plan, const std::vector<int32_t>& prompt,
                              const std::vector<interfaces::MediaSpan>& media, Choice* choice, std::string* err) {
  if (held_) {  // the GPU memory held at load (hold): back for the session this request takes
    held_.reset();
    cache_room(0);
  }
  return Acquisition(this, max_ == 1 ? e_->full_session() : plan, prompt, media, choice, err).run();
}

}  // namespace flyx
