// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The per-sequence paged slots' one owner (backends/cuda/runtime/paged/slot_owner.h), as seq_new, seq_size, seq_free and
// a paged pass use it: builds started together behind a barrier, at most one takes the slots; a build in flight holds
// them where every other build, dry sizing and pass sees it; a failure, a throw, a refusal, a build that bound nothing
// and a freed owner each give them back; a capture-only build never claims; a sequence built beside an owner is not
// promoted when the owner goes.  A freed owner gives them back only after its drain (retire_sequence, seq_free's
// order): a build beside the drain does not claim, and the one that claims after maps fresh pages the finished free
// never touches.  No GPU.
#include "backends/cuda/runtime/paged/slot_owner.h"

#include <atomic>
#include <barrier>
#include <mutex>
#include <semaphore>
#include <shared_mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "tests/common/check.h"

using flyx::test::check;
using flyx::cuda::paged::owner_state_to_keep;
using flyx::cuda::paged::retire_sequence;
using flyx::cuda::paged::SlotClaim;
using flyx::cuda::paged::SlotOwner;

namespace {

struct Seq {
  int id = 0;
  int position = 0;         // flyx_seq::position: read_result moves it on without residency_mu
  bool kept_state = false;  // flyx_seq::kept_state: what owner_state_to_keep asks
};

// The caller's mutex (flyx_bmodel::active_seqs_mu), counting a lock taken by the thread already holding it (a
// self-deadlock on a std::mutex) and any section the slots are read or changed outside.
class CheckedMutex {
 public:
  void lock() {
    if (holder_.load() == std::this_thread::get_id()) ++recursive;
    mu_.lock();
    holder_.store(std::this_thread::get_id());
  }
  void unlock() {
    holder_.store(std::thread::id());
    mu_.unlock();
  }
  bool held_here() const { return holder_.load() == std::this_thread::get_id(); }
  std::atomic<int> recursive{0};

 private:
  std::mutex mu_;
  std::atomic<std::thread::id> holder_{};
};

using Claim = SlotClaim<Seq, CheckedMutex>;

// How one round's claiming build ends.
enum class End { owns, bound_nothing, throws, refused };

// kBuilds builds (and one capture-only build) start together each round; the slots are free at each round's start.
// The one that claims holds them through a second barrier, where every other thread reads them as a build in flight;
// then it ends the round's way.  An owner is then contested again (nobody may claim) and freed.
void concurrent_builds() {
  constexpr int kBuilds = 8, kRounds = 400;
  SlotOwner<Seq> owner;
  CheckedMutex mu;
  std::vector<Seq> seqs(kBuilds + 1);
  for (int i = 0; i <= kBuilds; ++i) seqs[size_t(i)].id = i;
  std::atomic<int> claims_this_round{0};
  std::atomic<int> rounds_with_one{0}, rounds_with_more{0}, rounds_with_none{0};
  std::atomic<int> unseen_in_flight{0}, owner_while_building{0}, foreign_pass_mapped{0}, dry_disagrees{0};
  std::atomic<int> captures_claimed{0}, contested_owner_claimed{0}, freed_still_held{0}, ended_still_held{0};
  std::atomic<int> owner_pass_refused{0}, owner_wrong{0};
  std::barrier sync(kBuilds + 1);  // the builds and the capture-only one

  auto build = [&](int me) {
    const bool capture = me == kBuilds;
    for (int round = 0; round < kRounds; ++round) {
      const End end = End(round % 4);
      sync.arrive_and_wait();  // start: the slots are free
      bool mine = false;
      try {
        Claim claim(owner, mu, /*wanted=*/!capture);
        mine = claim.held();
        if (capture && mine) ++captures_claimed;
        if (mine) ++claims_this_round;
        sync.arrive_and_wait();  // every build has asked; the claim's build is in flight
        if (me == 0) {
          const int n = claims_this_round.exchange(0);
          (n == 1 ? rounds_with_one : n == 0 ? rounds_with_none : rounds_with_more)++;
        }
        {
          std::lock_guard<CheckedMutex> lock(mu);
          if (!owner.claimed()) ++unseen_in_flight;
          if (owner.owner() != nullptr) ++owner_while_building;
          // Seen from every thread: a pass of its own private sequence, or of none, leaves the slots alone; dry sizing
          // reads what a claim now would get (nothing).
          if (owner.pass_maps(&seqs[size_t(me)], false) || owner.pass_maps(nullptr, false)) ++foreign_pass_mapped;
          if (!mine && owner.claim()) ++dry_disagrees;
        }
        sync.arrive_and_wait();  // reads done before the build ends
        if (mine) {
          switch (end) {
            case End::owns: {
              std::lock_guard<CheckedMutex> lock(mu);  // the section that registers the sequence live
              claim.settle_locked(&seqs[size_t(me)], /*bound=*/true);
              break;
            }
            case End::bound_nothing: {
              std::lock_guard<CheckedMutex> lock(mu);
              claim.settle_locked(&seqs[size_t(me)], /*bound=*/false);
              break;
            }
            case End::throws:
              throw std::runtime_error("the build failed");
            case End::refused:
              break;  // returned before its sequence was registered
          }
        }
      } catch (const std::runtime_error&) {
        // the claim went back during unwinding
      }
      sync.arrive_and_wait();  // every build ended
      Seq* const holder = [&] {
        std::lock_guard<CheckedMutex> lock(mu);
        return owner.owner();
      }();
      if (end == End::owns) {
        if (!holder) {
          if (me == 0) ++owner_wrong;
        } else {
          std::lock_guard<CheckedMutex> lock(mu);
          const bool own = holder == &seqs[size_t(me)];
          if (own != owner.pass_maps(&seqs[size_t(me)], own)) ++owner_pass_refused;
          if (!own && owner.pass_maps(&seqs[size_t(me)], false)) ++foreign_pass_mapped;
        }
        // Contested while owned: no build, nor dry sizing, takes the slots.
        {
          Claim again(owner, mu, !capture);
          if (again.held()) ++contested_owner_claimed;
        }
        sync.arrive_and_wait();
        if (holder == &seqs[size_t(me)]) {
          std::lock_guard<CheckedMutex> lock(mu);  // seq_free's section
          owner.release(&seqs[size_t(me)]);
          if (owner.claimed() || owner.owner()) ++freed_still_held;
        }
      } else if (me == 0) {
        std::lock_guard<CheckedMutex> lock(mu);
        if (owner.claimed() || holder) ++ended_still_held;
      }
      sync.arrive_and_wait();  // the round's slots are free again
    }
  };
  std::vector<std::thread> threads;
  for (int i = 0; i <= kBuilds; ++i) threads.emplace_back(build, i);
  for (auto& t : threads) t.join();

  check(rounds_with_more.load() == 0, "builds started together: never two claims at once");
  check(rounds_with_one.load() == kRounds && rounds_with_none.load() == 0,
        "builds started together on free slots: exactly one claims each round");
  check(unseen_in_flight.load() == 0, "a build in flight holds the slots where every thread sees it");
  check(owner_while_building.load() == 0, "a sequence still being built is never published as the owner");
  check(foreign_pass_mapped.load() == 0, "no pass but the owner's maps the slots while they are held");
  check(dry_disagrees.load() == 0, "a dry sizing beside a build in flight reads the slots as taken");
  check(captures_claimed.load() == 0, "a capture-only build never claims");
  check(owner_wrong.load() == 0 && owner_pass_refused.load() == 0, "the settled owner's passes map the slots");
  check(contested_owner_claimed.load() == 0, "an owner's slots are claimed by nobody else");
  check(freed_still_held.load() == 0, "a freed owner gives the slots back");
  check(ended_still_held.load() == 0, "a build that bound nothing, threw or was refused gives the slots back");
  check(mu.recursive.load() == 0, "the claim never locks the mutex a settling section holds");
}

// The pass rule, state by state, from one thread.
void pass_rule() {
  SlotOwner<Seq> owner;
  Seq a{1}, b{2};
  // Nobody holds the slots: a test driving the scope with no sequence, or a sequence that bound them by hand, maps them
  // as before; a private sequence does not.
  check(owner.pass_maps(nullptr, false), "free: a pass of no sequence maps the slots (a test's synthetic pass)");
  check(owner.pass_maps(&a, true), "free: a sequence that bound the slots by hand maps them");
  check(!owner.pass_maps(&b, false), "free: a private sequence does not map them");
  // A build in flight.
  check(owner.claim(), "free slots are claimed");
  check(!owner.claim(), "a second claim beside the first fails");
  check(owner.claimed() && owner.owner() == nullptr, "in flight: held, with no owner published");
  check(!owner.pass_maps(nullptr, false) && !owner.pass_maps(&b, false) && !owner.pass_maps(&a, true),
        "in flight: no pass maps the slots");
  // Settled: a owns them.
  owner.settle(&a, true);
  check(owner.owner() == &a && owner.claimed(), "a build that bound the slots owns them");
  check(owner.pass_maps(&a, true), "the owner's pass maps the slots");
  check(!owner.pass_maps(&b, false) && !owner.pass_maps(nullptr, false), "nobody else's pass maps them");
  owner.release(&b);
  owner.release(nullptr);
  check(owner.owner() == &a, "freeing another sequence leaves the owner");
  // a freed: b, built beside it with its own buffers, is not promoted.
  owner.release(&a);
  check(!owner.claimed() && owner.owner() == nullptr, "a freed owner gives the slots back");
  check(!owner.pass_maps(&b, false), "a sequence built beside a freed owner keeps out of the slots");
  // A build that bound nothing, or failed, gives them back.
  check(owner.claim(), "freed slots are claimed again");
  owner.settle(&b, false);
  check(!owner.claimed() && owner.owner() == nullptr, "a build that bound nothing gives the slots back");
  check(owner.claim(), "and they are claimed again");
  owner.settle(nullptr, true);
  check(!owner.claimed() && owner.owner() == nullptr, "a build with no sequence gives the slots back");
}

// SlotClaim's own ends, from one thread.
void claim_ends() {
  SlotOwner<Seq> owner;
  CheckedMutex mu;
  Seq a{1};
  {
    Claim capture(owner, mu, /*wanted=*/false);
    check(!capture.held() && !owner.claimed(), "a capture-only build leaves the slots alone");
  }
  try {
    Claim c(owner, mu, true);
    check(c.held(), "a build claims free slots");
    throw std::runtime_error("allocation refused");
  } catch (const std::runtime_error&) {
  }
  check(!owner.claimed(), "a build that throws gives the slots back while unwinding");
  {
    Claim c(owner, mu, true);
    {
      std::lock_guard<CheckedMutex> lock(mu);
      c.settle_locked(&a, true);
      c.settle_locked(&a, false);  // settled once: a second settle changes nothing
    }
    check(!c.held(), "a settled claim is no longer the build's");
  }
  check(owner.owner() == &a && owner.claimed(), "the claim's end leaves a settled owner in place");
  {
    Claim c(owner, mu, true);
    check(!c.held(), "beside an owner a build does not claim");
  }
  check(owner.owner() == &a, "and its end does not touch the owner's slots");
  {
    std::lock_guard<CheckedMutex> lock(mu);
    owner.release(&a);
  }
  check(mu.recursive.load() == 0, "no section locks the mutex twice");
}

// PagedRuntime's direct K/V holds as a pass and seq_free use them (bind_kv.cpp), under the prefill_mu stand-in: the
// pages held (a generation; 0: none) and the sequence they were mapped for.
struct DirectHolds {
  int pages = 0;
  const Seq* direct_seq = nullptr;
  int next = 1;
  // ensure_direct_kv_mapped: ranges already held are reused, else fresh pages are mapped.
  int ensure(const Seq* s) {
    if (pages == 0) pages = next++;
    direct_seq = s;
    return pages;
  }
  // seq_free's drain: the holds go when they were mapped for `s`.
  void release_for(const Seq* s) {
    if (direct_seq != s) return;
    pages = 0;
    direct_seq = nullptr;
  }
};

// The owner's free paused in its drain (its streams' work still in flight), step by step from one other thread: a
// build, a dry sizing, a pass (prefill_mu, then the mutex inside it, as build_active_lists) and a free of a sequence
// that owns nothing all run beside it, none blocked and none taking the slots; once the free returns a build claims
// them and maps fresh pages, which nothing of the old owner touches.  False when the drain ran under the mutex (each
// step beside it would then block: the steps are skipped rather than hang).
bool retire_pause() {
  SlotOwner<Seq> owner;
  CheckedMutex mu, prefill;  // active_seqs_mu, prefill_mu
  DirectHolds holds;
  Seq a{1}, b{2}, c{3};
  {
    Claim claim(owner, mu, true);
    check(claim.held(), "retire: a claims the free slots");
    std::lock_guard<CheckedMutex> lock(mu);
    claim.settle_locked(&a, true);
  }
  int a_pages = 0;
  {
    std::lock_guard<CheckedMutex> lock(prefill);
    a_pages = holds.ensure(&a);  // a's pass mapped its caches directly
  }
  std::atomic<bool> a_work_done{false}, left_locked{false}, drained_locked{false}, told_owned{false};
  std::binary_semaphore paused{0}, resume{0};
  std::thread freeing([&] {
    retire_sequence(
        owner, mu, &a, [&] { left_locked = mu.held_here(); },
        [&](bool owned) {
          told_owned = owned;
          if (mu.held_here() || prefill.held_here()) drained_locked = true;
          paused.release();  // waiting on a's streams
          resume.acquire();
          a_work_done = true;
          std::lock_guard<CheckedMutex> lock(prefill);
          if (mu.held_here()) drained_locked = true;
          holds.release_for(&a);
        });
  });
  paused.acquire();
  if (drained_locked.load()) {
    check(false, "retire: the drain waits and takes prefill_mu without the mutex held");
    resume.release();
    freeing.join();
    return false;
  }
  {
    Claim claim(owner, mu, true);
    check(!claim.held(), "retire: a build beside the owner's drain does not claim (OWNER busy, LIVE its own memory)");
  }
  {
    std::lock_guard<CheckedMutex> lock(mu);
    check(owner.claimed() && owner.owner() == &a, "retire: the draining owner still holds the slots (dry sizing too)");
  }
  {
    std::lock_guard<CheckedMutex> plock(prefill);
    std::lock_guard<CheckedMutex> lock(mu);
    check(!owner.pass_maps(&b, false) && !owner.pass_maps(nullptr, false),
          "retire: a pass beside the drain goes through and maps nothing of the slots");
  }
  bool c_owned = true, c_drained = false;
  retire_sequence(owner, mu, &c, [] {}, [&](bool owned) {
    c_owned = owned;
    c_drained = true;
  });
  check(c_drained && !c_owned, "retire: a sequence that owns nothing is freed beside the drain, told it owns nothing");
  {
    std::lock_guard<CheckedMutex> lock(mu);
    check(owner.owner() == &a, "retire: and leaves the draining owner's slots");
  }
  resume.release();
  freeing.join();
  check(left_locked.load(), "retire: the sequence leaves the live list under the mutex");
  check(told_owned.load(), "retire: the owner's drain is told it owns the slots");
  check(!drained_locked.load(), "retire: the drain waits and takes prefill_mu without the mutex held");
  {
    std::lock_guard<CheckedMutex> lock(mu);
    check(!owner.claimed() && owner.owner() == nullptr, "retire: the slots are free once the free returns");
  }
  int b_pages = 0;
  {
    Claim claim(owner, mu, true);
    check(claim.held(), "retire: a build after the free claims the slots");
    check(a_work_done.load(), "retire: only after the old owner's work finished");
    {
      std::lock_guard<CheckedMutex> lock(prefill);
      check(holds.pages == 0, "retire: the old owner's holds are gone before anybody claims");
      b_pages = holds.ensure(&b);
    }
    std::lock_guard<CheckedMutex> lock(mu);
    claim.settle_locked(&b, true);
  }
  check(b_pages != a_pages, "retire: the new owner maps fresh pages, not the old owner's");
  {
    std::lock_guard<CheckedMutex> lock(prefill);
    check(holds.pages == b_pages && holds.direct_seq == &b,
          "retire: the old owner's free leaves the new owner's holds");
  }
  retire_sequence(owner, mu, &b, [] {}, [&](bool owned) {
    if (!owned) return;
    std::lock_guard<CheckedMutex> lock(prefill);
    holds.release_for(&b);
  });
  check(!owner.claimed() && holds.pages == 0, "retire: the new owner's free gives back its holds and the slots");
  check(mu.recursive.load() == 0 && prefill.recursive.load() == 0, "retire: no section locks a mutex twice");
  return true;
}

// A drain that throws (seq_free lets its errors go; a helper may not): the slots still go back.
void retire_throws() {
  SlotOwner<Seq> owner;
  CheckedMutex mu;
  Seq a{1};
  {
    Claim claim(owner, mu, true);
    std::lock_guard<CheckedMutex> lock(mu);
    claim.settle_locked(&a, true);
  }
  bool threw = false;
  try {
    retire_sequence(owner, mu, &a, [] {}, [](bool) { throw std::runtime_error("the drain failed"); });
  } catch (const std::runtime_error&) {
    threw = true;
  }
  check(threw && !owner.claimed() && owner.owner() == nullptr,
        "retire: a drain that throws still gives the slots back");
}

// Owners freed while builds on other threads try to claim: each builder tries once while the old owner's drain waits
// (refused; it also runs a pass of its own sequence there, prefill_mu then the mutex), then all race for the slots as
// they go back.  Each round the claim that wins comes after the old owner's work finished and its holds went, maps
// fresh pages, and finds them still its own once the old owner's free has returned.  The drain passes its barriers only
// because it holds no lock the builders take (under the mutex it would hang here: retire_pause finds that first, and
// main then skips this).
void retire_races() {
  constexpr int kBuilders = 6, kRounds = 200;
  SlotOwner<Seq> owner;
  CheckedMutex mu, prefill;
  DirectHolds holds;
  std::vector<Seq> olds(2), news(kBuilders);
  for (int i = 0; i < kBuilders; ++i) news[size_t(i)].id = 10 + i;
  std::atomic<bool> old_work_done{false}, round_claimed{false};
  std::atomic<int> winner{-1}, claims_in_drain{0}, claims_early{0}, claims_on_old_pages{0}, old_pages_reused{0};
  std::atomic<int> foreign_maps{0}, new_holds_lost{0}, rounds_claimed{0}, owner_told_not{0};
  int old_pages = 0;  // under prefill
  std::barrier sync(kBuilders + 1);

  auto freer = [&] {
    for (int round = 0; round < kRounds; ++round) {
      Seq* const old = &olds[size_t(round % 2)];
      {
        Claim claim(owner, mu, true);
        std::lock_guard<CheckedMutex> lock(mu);
        claim.settle_locked(old, true);
      }
      {
        std::lock_guard<CheckedMutex> lock(prefill);
        old_pages = holds.ensure(old);
      }
      old_work_done = false;
      round_claimed = false;
      sync.arrive_and_wait();  // 1: the round's owner and holds are in place
      retire_sequence(owner, mu, old, [] {}, [&](bool owned) {
        if (!owned) ++owner_told_not;  // the barriers below all the same: a wrong answer must not hang the builders
        sync.arrive_and_wait();  // 2: the builders try while the old owner's streams still run
        sync.arrive_and_wait();  // 3: they tried
        old_work_done = true;
        std::lock_guard<CheckedMutex> lock(prefill);
        holds.release_for(old);
      });
      sync.arrive_and_wait();  // 4: the free returned and a build owns the slots
      const int w = winner.exchange(-1);
      if (w >= 0) {
        ++rounds_claimed;
        Seq* const now = &news[size_t(w)];
        {
          std::lock_guard<CheckedMutex> lock(prefill);
          if (holds.direct_seq != now || holds.pages == 0 || holds.pages == old_pages) ++new_holds_lost;
        }
        retire_sequence(owner, mu, now, [] {}, [&](bool owned) {
          if (!owned) return;
          std::lock_guard<CheckedMutex> lock(prefill);
          holds.release_for(now);
        });
      }
      sync.arrive_and_wait();  // 5: free again for the next round
    }
  };
  auto builder = [&](int me) {
    Seq* const self = &news[size_t(me)];
    for (int round = 0; round < kRounds; ++round) {
      sync.arrive_and_wait();  // 1
      sync.arrive_and_wait();  // 2
      {
        Claim claim(owner, mu, true);
        if (claim.held()) ++claims_in_drain;  // given back as the claim ends
      }
      {
        std::lock_guard<CheckedMutex> plock(prefill);  // a pass of its own private sequence
        std::lock_guard<CheckedMutex> lock(mu);
        if (owner.pass_maps(self, false)) ++foreign_maps;
      }
      sync.arrive_and_wait();  // 3
      while (!round_claimed.load()) {
        Claim claim(owner, mu, true);
        if (!claim.held()) continue;  // no yield: on a busy machine it gives the rest of a time slice away
        if (!old_work_done.load()) ++claims_early;
        {
          std::lock_guard<CheckedMutex> lock(prefill);
          if (holds.pages != 0) ++claims_on_old_pages;
          if (holds.ensure(self) == old_pages) ++old_pages_reused;
        }
        {
          std::lock_guard<CheckedMutex> lock(mu);
          claim.settle_locked(self, true);
        }
        winner = me;
        round_claimed = true;
      }
      sync.arrive_and_wait();  // 4
      sync.arrive_and_wait();  // 5
    }
  };
  std::vector<std::thread> threads;
  threads.emplace_back(freer);
  for (int i = 0; i < kBuilders; ++i) threads.emplace_back(builder, i);
  for (auto& t : threads) t.join();

  check(owner_told_not.load() == 0, "races: each freed owner's drain is told it owns the slots");
  check(rounds_claimed.load() == kRounds, "races: every round a build claims the slots the freed owner gave back");
  check(claims_in_drain.load() == 0, "races: no build claims the slots while the old owner's drain runs");
  check(claims_early.load() == 0, "races: no build claims before the old owner's work finished");
  check(claims_on_old_pages.load() == 0 && old_pages_reused.load() == 0,
        "races: no build claims while the old owner's holds are in place, nor maps its pages");
  check(new_holds_lost.load() == 0, "races: the old owner's free never takes the new owner's holds");
  check(foreign_maps.load() == 0, "races: no other sequence's pass maps the slots");
  check(mu.recursive.load() == 0 && prefill.recursive.load() == 0, "races: no section locks a mutex twice");
}

// set_resource_plan's preserve_resident_kv (owner_state_to_keep), step by step as the runner's calls order it: a round
// launched from position 0 is kept (and its streams quiesced) before read_result moves the position; a rewind to 0
// drops it; a build in flight, a sequence beside the owner and a freed owner keep nothing.  Then a restore holding
// residency_mu shared: no publish runs until it is done, and the publish then keeps the restored state.
void owner_state_kept() {
  SlotOwner<Seq> slots;
  CheckedMutex mu;
  Seq owner{1};
  Seq other{2};
  int quiesced = 0;
  const Seq* quiesced_seq = nullptr;
  auto quiesce = [&](const Seq& s) {
    ++quiesced;
    quiesced_seq = &s;
  };
  check(!owner_state_to_keep(slots, mu, quiesce) && quiesced == 0, "kept: nobody holds the slots");
  check(slots.claim(), "kept: a build claims the slots");
  other.kept_state = true;  // a sequence beside the build, in its own memory
  check(!owner_state_to_keep(slots, mu, quiesce) && quiesced == 0, "kept: a build in flight has no state to keep");
  slots.settle(&owner, true);
  check(!owner_state_to_keep(slots, mu, quiesce) && quiesced == 0, "kept: a fresh owner has nothing written");
  owner.kept_state = true;  // submit_round: a round queued from position 0, its result not read yet
  check(owner.position == 0, "kept: the round's rows are not in the position before read_result");
  check(owner_state_to_keep(slots, mu, quiesce) && quiesced == 1 && quiesced_seq == &owner,
        "kept: a round in flight from position 0 is kept, its streams quiesced first");
  owner.position = 3;  // read_result
  check(owner_state_to_keep(slots, mu, quiesce) && quiesced == 2, "kept: the read round stays kept");
  owner.position = 0;  // rewind to 0: set_params
  owner.kept_state = owner.position > 0;
  check(!owner_state_to_keep(slots, mu, quiesce) && quiesced == 2, "kept: a rewind to 0 keeps nothing");
  owner.kept_state = true;
  slots.release(&owner);
  check(!owner_state_to_keep(slots, mu, quiesce) && quiesced == 2, "kept: a freed owner's state is nobody's");
  check(mu.recursive.load() == 0, "kept: no section locks the mutex twice");

  // A restore under residency_mu shared, paused between its first write and set_params.
  SlotOwner<Seq> slots2;
  Seq restored{3};
  check(slots2.claim(), "kept: the restoring sequence's build claims");
  slots2.settle(&restored, true);
  std::shared_mutex residency;
  std::binary_semaphore writing(0), finish(0);
  std::atomic<bool> published{false};
  int seen_position = -1;
  bool kept = false;
  std::thread restore([&] {
    std::shared_lock lock(residency);
    restored.kept_state = true;  // the checkpoint's state goes onto the slots
    writing.release();
    finish.acquire();
    restored.position = 5;  // set_params
    restored.kept_state = restored.position > 0;
  });
  writing.acquire();
  std::thread publish([&] {
    std::unique_lock lock(residency);
    kept = owner_state_to_keep(slots2, mu, [&](const Seq& s) { seen_position = s.position; });
    published.store(true);
  });
  const bool took = residency.try_lock();
  if (took) residency.unlock();
  check(!took, "kept: no publish takes residency_mu while a restore holds it");
  check(!published.load(), "kept: the publish waits for the restore");
  finish.release();
  restore.join();
  publish.join();
  check(published.load() && kept && seen_position == 5, "kept: the publish after a restore keeps the restored state");
}

// checkpoint, snapshot_bytes and snapshot_save under residency_mu shared (runner.cpp), step by step as they order
// it, paused mid-path: checkpoint's copy_checkpoint_state reads the bindings and queues its copies, then
// sync_stream before its bytes are the caller's; snapshot_bytes' sync_paged_kv_pointers drains what it queues
// itself; snapshot_save takes the one shared lock, sizes through the unlocked inner call, materializes and
// copies, then sync_stream. Beside each, paused with its work queued or its bindings just synced, no publish
// (unique_lock, set_resource_plan) takes residency_mu; the publish that follows finds the stream drained, so
// nothing it remaps is still being read. Two of the paths at once (two sessions) hold the shared lock together
// and the publish waits for both. The bindings and streams themselves are the real GPU regression's
// (golden_test's snapshot_through_host and mid_pass_checkpoint on CUDA, with a publish raced against a save).
void snapshot_checkpoint_hold() {
  enum class Path { checkpoint, bytes, save };
  for (const Path path : {Path::checkpoint, Path::bytes, Path::save}) {
    std::shared_mutex residency;
    std::binary_semaphore entered{0}, finish{0};
    std::atomic<bool> drained{false}, published{false}, drained_at_publish{false};
    std::thread api([&] {
      std::shared_lock lock(residency);  // the path's one shared lock (save's size call takes no second lock)
      if (path == Path::bytes) drained = true;  // sync_paged_kv_pointers drains what it queues before returning
      entered.release();
      finish.acquire();  // paused beside the publish: checkpoint's and save's copies still queued on the stream
      drained = true;    // sync_stream, before the return and before the lock goes
    });
    entered.acquire();
    const bool took = residency.try_lock();
    if (took) residency.unlock();
    check(!took, "snapshot paths: no publish takes residency_mu while one holds it shared");
    std::thread publish([&] {
      std::unique_lock lock(residency);
      drained_at_publish = drained.load();  // load_plan would remap the bindings here
      published = true;
    });
    check(!published.load(), "snapshot paths: the publish waits for the path beside it");
    finish.release();
    api.join();
    publish.join();
    check(published.load() && drained_at_publish.load(),
          "snapshot paths: the publish after one finds its stream already drained");
  }
  {  // Two sessions' paths at once: shared beside shared, the publish waits for both.
    std::shared_mutex residency;
    std::counting_semaphore<2> entered{0}, finish{0};
    std::atomic<int> inside{0}, drained{0}, drained_at_publish{0};
    std::atomic<bool> published{false};
    auto worker = [&] {
      std::shared_lock lock(residency);
      ++inside;
      entered.release();
      finish.acquire();  // paused mid-path, its copies queued
      ++drained;         // sync_stream, before the lock goes
    };
    std::thread one(worker), two(worker);
    entered.acquire();
    entered.acquire();
    check(inside.load() == 2, "snapshot paths: two sessions hold residency_mu shared together");
    const bool took = residency.try_lock();
    if (took) residency.unlock();
    check(!took, "snapshot paths: no publish takes residency_mu while two hold it shared");
    std::thread publish([&] {
      std::unique_lock lock(residency);
      drained_at_publish = drained.load();
      published = true;
    });
    finish.release();
    finish.release();
    one.join();
    two.join();
    publish.join();
    check(published.load() && drained_at_publish.load() == 2,
          "snapshot paths: the publish after both finds both streams drained");
  }
}

}  // namespace

int main() {
  owner_state_kept();
  snapshot_checkpoint_hold();
  pass_rule();
  claim_ends();
  concurrent_builds();
  const bool drain_unlocked = retire_pause();
  retire_throws();
  if (drain_unlocked) retire_races();
  return flyx::test::finish("slot_owner_test");
}
