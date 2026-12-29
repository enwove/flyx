// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The page-locked memory a load opens as it packs (backends/cuda/runtime/paged/pinned_opener.h): how it is cut, how
// many pieces an object waits for against a scan, and the opener's thread: its order, its failures, an early end.
// No GPU.
#include "backends/cuda/runtime/paged/pinned_opener.h"

#include <atomic>
#include <chrono>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "tests/common/check.h"

using flyx::test::check;
using flyx::cuda::paged::cut_pieces;
using flyx::cuda::paged::GranuleRange;
using flyx::cuda::paged::pieces_to_open;
using flyx::cuda::paged::PinnedOpener;

namespace {

void pieces_cover_their_run() {
  std::mt19937 rng(7);
  bool whole = true, within = true;
  for (int round = 0; round < 2000; ++round) {
    const size_t first = rng() % 50, end = first + rng() % 40, most = 1 + rng() % 9;
    std::vector<GranuleRange> pieces = {{1000, 1001}};  // those of an earlier run stay
    cut_pieces({first, end}, most, &pieces);
    whole = whole && pieces[0].first_g == 1000;
    size_t at = first;
    for (size_t i = 1; i < pieces.size(); ++i) {
      whole = whole && pieces[i].first_g == at;
      within = within && pieces[i].end_g > at && pieces[i].end_g - at <= most;
      at = pieces[i].end_g;
    }
    whole = whole && at == end;
  }
  check(whole, "the pieces of a run follow each other from its first granule to its last");
  check(within, "no piece is empty or longer than asked");
}

void an_object_waits_for_its_last_piece() {
  std::mt19937 rng(11);
  bool same = true;
  for (int round = 0; round < 5000; ++round) {
    std::vector<GranuleRange> pieces;
    for (int n = int(rng() % 8); n > 0; --n) {
      const size_t first = rng() % 30;
      pieces.push_back({first, first + 1 + rng() % 6});
    }
    const size_t first = rng() % 34;
    const GranuleRange object{first, first + 1 + rng() % 5};
    size_t want = 0;
    for (size_t i = 0; i < pieces.size(); ++i) {
      for (size_t g = object.first_g; g < object.end_g; ++g) {
        if (g >= pieces[i].first_g && g < pieces[i].end_g) want = i + 1;
      }
    }
    same = same && pieces_to_open(pieces, object) == want;
  }
  check(same, "an object waits for every piece up to the last that holds one of its granules");
}

std::vector<GranuleRange> run_of(size_t n) {
  std::vector<GranuleRange> pieces;
  cut_pieces({0, n}, 1, &pieces);
  return pieces;
}

void opens_in_order() {
  std::atomic<size_t> opened{0};
  std::atomic<bool> entered{false}, in_order{true};
  PinnedOpener opener(
      run_of(200), [&] { entered = true; },
      [&](const GranuleRange& p) {
        if (!entered || p.first_g != opened) in_order = false;
        ++opened;
      });
  bool enough = true;
  for (size_t n : {size_t(0), size_t(1), size_t(50), size_t(50), size_t(3), size_t(199)}) {
    opener.wait(n);
    enough = enough && opened >= n;
  }
  opener.finish();
  check(in_order, "the thread enters, then opens every piece in order");
  check(enough && opened == 200, "a wait returns once so many pieces are open, finish once all are");
  check(opener.waited_s() >= 0.0, "the waits are timed");
}

void failures_reach_the_packing() {
  std::atomic<size_t> opened{0};
  PinnedOpener opener(
      run_of(10), [] {},
      [&](const GranuleRange& p) {
        if (p.first_g == 4) throw std::runtime_error("no room");
        ++opened;
      });
  std::string said;
  try {
    opener.wait(5);
  } catch (const std::runtime_error& e) {
    said = e.what();
  }
  check(said == "no room" && opened == 4, "a wait throws what stopped the thread, which opens nothing more");
  said.clear();
  try {
    opener.finish();
  } catch (const std::runtime_error& e) {
    said = e.what();
  }
  check(said == "no room", "and so does every later one");

  said.clear();
  PinnedOpener refused(
      run_of(3), [] { throw std::runtime_error("no device"); }, [&](const GranuleRange&) { said += "opened"; });
  try {
    refused.wait(1);
  } catch (const std::runtime_error& e) {
    said += e.what();
  }
  check(said == "no device", "a thread that cannot start opens nothing and says so");
}

void a_load_given_up_opens_no_more() {
  std::atomic<size_t> opened{0};
  {
    PinnedOpener opener(
        run_of(5000), [] {},
        [&](const GranuleRange&) {
          ++opened;
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        });
    opener.wait(1);
  }
  check(opened >= 1 && opened < 5000, "an opener that goes early opens no further piece");
}

}  // namespace

int main() {
  pieces_cover_their_run();
  an_object_waits_for_its_last_piece();
  opens_in_order();
  failures_reach_the_packing();
  a_load_given_up_opens_no_more();
  return flyx::test::finish("pinned_opener_test");
}
