// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The one sequence that owns a model's per-sequence paged slots: ObjectTable's kv_exact, kv_draft and recurrent_state
// objects are a single sequence's K/V planes, low-bit K/V copy and ShortConv windows (bind_kv.h), so at most one live
// sequence binds them and only its passes map them.  A build claims the slots before it starts (seq_new: its dry sizing
// and its allocation read the one answer), settles the claim in the section that makes its sequence live (the sequence
// keeps the slots when it bound any, else they go back), and the sequence gives them back when freed, last
// (retire_sequence); a build that fails, throws or is refused gives them back without its sequence ever being seen.
// Plain C++: tested without a GPU (tests/backends/cuda/runtime/paged/slot_owner_test.cpp).
#pragma once

#include <mutex>

namespace flyx::cuda::paged {

// The slots' state.  Guarded by the caller's mutex (flyx_bmodel::active_seqs_mu): every member expects it held, each use
// a short leaf section there, so no lock order changes.  `Seq` is flyx_seq (a stand-in in the test).
template <class Seq>
class SlotOwner {
 public:
  // A build takes the slots: true when nobody holds them (an owner, or another build's claim).
  bool claim() {
    if (claimed_) return false;
    claimed_ = true;
    return true;
  }
  // The claimed build ended: `seq`, made live in the same section, owns the slots when it bound any; else, or with no
  // sequence (the build failed), they go back.
  void settle(Seq* seq, bool bound) {
    if (seq && bound) owner_ = seq;
    else claimed_ = false;
  }
  // A live sequence is freed: the slots go back when it owned them (retire_sequence's last section, once nothing of
  // the sequence is left on them).
  void release(const Seq* seq) {
    if (!seq || owner_ != seq) return;
    owner_ = nullptr;
    claimed_ = false;
  }
  // Somebody holds the slots: an owner, or a claim whose sequence is still being built (owner() null then).  A dry
  // sizing of a sequence that would claim now reads !claimed().
  bool claimed() const { return claimed_; }
  // The owner: built and live until release(); never a sequence still being built.
  Seq* owner() const { return owner_; }
  // Whether a pass of `seq` (`seq_binds`: it bound slots itself) maps the slots.  While anybody holds them, only the
  // owner's passes: a pass of another sequence, of none, or beside a build in flight must not pull, write back, zero or
  // rebind them.  While nobody does, a pass of no sequence (a test driving the scope) or of one that bound them by hand
  // (a test's); never one of a sequence built with its own buffers beside an owner since freed.
  bool pass_maps(const Seq* seq, bool seq_binds) const {
    if (claimed_) return seq != nullptr && seq == owner_;
    return seq == nullptr || seq_binds;
  }

 private:
  Seq* owner_ = nullptr;
  bool claimed_ = false;
};

// One build's claim, held across the build without the lock: taken in the constructor's section (when `wanted`),
// settled in the caller's section that makes the sequence live, and given back by the destructor when never settled
// (the build failed, threw, or was refused).  Declare it before the sequence it builds: a failed sequence is destroyed
// before its slots go back.
template <class Seq, class Mutex = std::mutex>
class SlotClaim {
 public:
  SlotClaim(SlotOwner<Seq>& owner, Mutex& mu, bool wanted) : owner_(owner), mu_(mu) {
    if (!wanted) return;
    std::lock_guard<Mutex> lock(mu_);
    held_ = owner_.claim();
  }
  SlotClaim(const SlotClaim&) = delete;
  SlotClaim& operator=(const SlotClaim&) = delete;
  ~SlotClaim() {
    if (!held_) return;
    std::lock_guard<Mutex> lock(mu_);
    owner_.settle(nullptr, false);
  }
  // This build may bind the slots.
  bool held() const { return held_; }
  // With the mutex held, in the section that makes `seq` live: the slots go to it when it bound any, else back.
  void settle_locked(Seq* seq, bool bound) {
    if (!held_) return;
    held_ = false;
    owner_.settle(seq, bound);
  }

 private:
  SlotOwner<Seq>& owner_;
  Mutex& mu_;
  bool held_ = false;
};

// seq_free's order (runtime/state.cpp).  The sequence leaves the live list in a first section under `mu` (`leave`),
// which also reads whether it owns the slots; `drain(owned)` then runs without `mu` (seq_free: the owner's streams
// synchronized, then its direct K/V holds given back under prefill_mu, the lock every other user of those holds takes);
// only then, in a last section under `mu`, do the slots go back, also when `drain` throws (what it left held is then
// the next owner's to reuse, as holds a load probe left are).  Until that section the freed sequence is still the
// owner: a build claiming meanwhile finds the slots held (an OWNER layout is refused, a LIVE one builds in its own
// memory) and no other sequence's pass maps them, so neither a kernel of the freed sequence still in flight nor the
// release of its holds reaches a new owner's.  Given back first, a build could claim them, map its first pass onto the
// holds still in place and lose those pages when the freed sequence's drain then released them.  A sequence that does
// not own the slots leaves them as they are; `drain` is told so, and need not wait.
template <class Seq, class Mutex, class Leave, class Drain>
void retire_sequence(SlotOwner<Seq>& slots, Mutex& mu, const Seq* seq, Leave&& leave, Drain&& drain) {
  bool owned = false;
  {
    std::lock_guard<Mutex> lock(mu);
    leave();
    owned = seq != nullptr && slots.owner() == seq;
  }
  struct GiveBack {
    SlotOwner<Seq>& slots;
    Mutex& mu;
    const Seq* seq;
    bool owned;
    ~GiveBack() {
      if (!owned) return;
      std::lock_guard<Mutex> lock(mu);
      slots.release(seq);
    }
  } give_back{slots, mu, seq, owned};
  drain(owned);
}

// set_resource_plan's read of the owner (backend.cpp), with residency_mu held exclusive so none of the owner's calls
// that write the slots (prefill, launch, rewind, restore, snapshot_load) runs beside it: whether the owner's state on the
// slots survives the publish (preserve_resident_kv).  It asks `Seq::kept_state`, not the position: read_result moves the
// position on without residency_mu, and a round launched from position 0, or one in flight, has already written rows
// the position does not show yet.  The owner kept, `quiesce(owner)` runs before the answer (the backend synchronizes the
// owner's streams: load_plan copies the kept state out on a stream of its own, which waits for no work of the owner, so
// a round still in flight would otherwise be copied half written).  Once per publish, never on a round's path.
template <class Seq, class Mutex, class Quiesce>
bool owner_state_to_keep(const SlotOwner<Seq>& slots, Mutex& mu, Quiesce&& quiesce) {
  std::lock_guard<Mutex> lock(mu);
  Seq* owner = slots.owner();  // built and registered: freed only after retire_sequence's last section under `mu`
  if (owner == nullptr || !owner->kept_state) return false;
  quiesce(*owner);
  return true;
}

}  // namespace flyx::cuda::paged
