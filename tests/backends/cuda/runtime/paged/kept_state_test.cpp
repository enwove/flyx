// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Which sequences' state a plan's publish keeps (backends/cuda/runtime/paged/kept_state.h), as enter_plan asks it:
// the plan's own session's and every sequence on the direct holds, each only with state worth keeping, its streams quiesced
// first.  Then the residency lock around it: a publish beside a restore, a checkpoint or a snapshot.  No GPU.
#include "backends/cuda/runtime/paged/kept_state.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <semaphore>
#include <shared_mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "tests/common/check.h"

using flyx::test::check;
using flyx::cuda::paged::publish_keeps_state;

namespace {

struct Seq {
  uint64_t session_id = 0;
  int position = 0;         // flyx_seq::position: read_result moves it on without residency_mu
  bool kept_state = false;  // flyx_seq::kept_state: what the publish asks
};

// enter_plan's keep_state, step by step as the runner's calls order it: a round launched from position 0
// is kept (and its streams quiesced) before read_result moves the position; a rewind to 0 drops it.  Then a restore
// holding residency_mu shared: no publish runs until it is done, and the publish then keeps the restored state.
void session_state_kept() {
  Seq mine{1}, other{2}, scratch{0};
  std::vector<Seq*> live;
  std::vector<const Seq*> quiesced;
  auto keeps = [&](uint64_t session, std::vector<const Seq*> direct = {}) {
    quiesced.clear();
    return publish_keeps_state(
        live, session, [&](const Seq& s) { return std::find(direct.begin(), direct.end(), &s) != direct.end(); },
        [&](const Seq& s) { quiesced.push_back(&s); });
  };
  using List = std::vector<const Seq*>;
  check(!keeps(1) && quiesced.empty(), "kept: no live sequence");
  live = {nullptr, &mine, &other, &scratch};
  check(!keeps(1) && quiesced.empty(), "kept: a fresh session has nothing written");
  mine.kept_state = true;  // submit_round: a round queued from position 0, its result not read yet
  check(mine.position == 0, "kept: the round's rows are not in the position before read_result");
  check(keeps(1) && quiesced == List{&mine}, "kept: a round in flight from position 0 is kept, its streams quiesced");
  mine.position = 3;  // read_result
  check(keeps(1) && quiesced == List{&mine}, "kept: the read round stays kept");
  check(!keeps(2) && quiesced.empty(), "kept: another session's plan moves none of its objects");
  check(!keeps(0) && quiesced.empty(), "kept: nor does the load template's");
  other.kept_state = true;
  check(keeps(2) && quiesced == List{&other}, "kept: the other session's plan keeps that session's own");
  mine.position = 0;  // rewind to 0: set_params
  mine.kept_state = mine.position > 0;
  check(!keeps(1) && quiesced.empty(), "kept: a rewind to 0 keeps nothing");

  // The direct K/V holds are the plan's to move whatever session they were mapped for.
  mine.kept_state = true;
  check(keeps(2, {&mine}) && quiesced == (List{&mine, &other}), "kept: the direct holds' sequence too, both quiesced");
  check(keeps(3, {&mine}) && quiesced == List{&mine}, "kept: alone where the plan's session has none");
  check(keeps(3, {&mine, &other}) && quiesced == (List{&mine, &other}),
        "kept: every sequence on direct holds, not the last one alone");
  mine.kept_state = false;
  check(!keeps(3, {&mine}) && quiesced.empty(), "kept: direct holds with nothing written keep nothing");
  live = {&other};  // freed: out of the live list, though the holds may still name it
  check(!keeps(1, {&mine}) && quiesced.empty(), "kept: a freed sequence's state is nobody's");

  // A failing drain is the publish's to report: nothing after it is asked.
  mine.kept_state = true;
  live = {&mine, &other};
  bool threw = false;
  int asked = 0;
  try {
    (void)publish_keeps_state(live, 1, [&](const Seq& s) { return &s == &other; }, [&](const Seq&) {
      ++asked;
      throw std::runtime_error("the stream failed");
    });
  } catch (const std::runtime_error&) {
    threw = true;
  }
  check(threw && asked == 1, "kept: a stream that fails to drain ends the publish");

  // A restore under residency_mu shared, paused between its first write and set_params.
  Seq restored{3};
  live = {&restored};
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
    kept = publish_keeps_state(live, 3, [](const Seq&) { return false; },
                               [&](const Seq& s) { seen_position = s.position; });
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

// checkpoint, snapshot_bytes and snapshot_save under residency_mu shared (snapshots.cpp), step by step as they order
// it, paused mid-path: checkpoint's copy_checkpoint_state reads the bindings and queues its copies, then
// sync_stream before its bytes are the caller's; snapshot_bytes' sync_paged_kv_pointers drains what it queues
// itself; snapshot_save takes the one shared lock, sizes through the unlocked inner call, materializes and
// copies, then sync_stream. Beside each, paused with its work queued or its bindings just synced, no publish
// (unique_lock, enter_plan) takes residency_mu; the publish that follows finds the stream drained, so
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
  session_state_kept();
  snapshot_checkpoint_hold();
  return flyx::test::finish("kept_state_test");
}
