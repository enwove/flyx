// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// End-to-end check against golden outputs of the Python reference.
//
//   golden_test ASSET_DIR BACKEND
//
// For every golden prompt: plain decoding, DFlash2 decoding, decoding with
// oracle drafts (forces long accepted runs), and session reuse (continue,
// rewind inside the round window, restore a checkpoint, edit the prompt).
// Every path must produce the reference's greedy tokens.  A model without a
// drafter (golden "plain_only": the tiny Qwen3, the tiny Llama) runs the plain paths.
// --device-memory: only that sessions and engines give their device memory
// back, and that sessions' round graphs stay inside what they lease
// (device_memory, graph_memory below); --device-memory=graphs, =rooms, =tiers:
// the latter alone, on any model (golden_test ASSET_DIR cuda VARIANT
// MODEL --device-memory=graphs).  --copy-ring: strata's copies in host memory
// read through the copy ring at long contexts alone (copy_ring_rounds).
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <source_location>
#include <string>
#include <thread>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/grammar/grammar.h"
#include "core/modelfile/modelfile.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "core/exec/plans.h"
#include "core/plan/plans.h"
#include "core/session/session.h"
#include "nlohmann/json.hpp"
#include "tests/common/check.h"
#include "tests/common/decode_home.h"
#include "tests/common/gpu.h"
#include "tests/common/wide_rounds.h"
#include "tests/e2e/shared_preamble.h"

using namespace flyx;
using json = nlohmann::json;

namespace {

// The block drafter the tiny model holds, as its file says (flyx::drafter_source_kind): DFlash2, or DFlash or DSpine in
// its place; "" for none.
std::string g_block;
std::string block_label() { return g_block == "dspine" ? "DSpine" : g_block == "dflash" ? "DFlash" : "DFlash2"; }
// EAGLE-4's trunk: the chain a tree of its drafts starts with (Model::block_drafts, kEagleTrunk)
constexpr int kEagleTrunkDrafts = 7;

// A directory of this process's own under the temp directory, emptied when made and removed with what it holds when
// it goes. The program's ctest registrations (27) and other worktrees' suites run at once, so a fixed name would be
// shared by all of them, each one's removal racing the others' writes. Declare it before anything that writes into
// it (a SnapshotStore's disk tier), so it goes after them.
class ScratchDir {
 public:
  explicit ScratchDir(const std::string& name)
      : path_(std::filesystem::temp_directory_path() / (name + "-" + std::to_string(os::process_id()))) {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);  // left by an earlier process of this id that was killed
  }
  ~ScratchDir() {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
  }
  ScratchDir(const ScratchDir&) = delete;
  ScratchDir& operator=(const ScratchDir&) = delete;
  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

// Session::init, checked.  A session the engine refuses (no room left for it, as on a GPU other programs hold, or
// seq_new failed) has no sequence: a FAIL naming this file's line and why, and false.  generate refuses such a
// session, so a caller that goes on fails cleanly as well.
bool init_checked(Session& s, std::source_location at = std::source_location::current()) {
  std::string err;
  if (s.init(&err)) return true;
  check(false, "a session at golden_test.cpp:" + std::to_string(at.line()) + ": " + err);
  return false;
}

// Direct ABI launches follow Scheduler's publication protocol. Bind each member under
// one resource-plan lock, and launch nothing if any member's publication fails.
bool launch_on(Engine* e, flyx_plan* p, Session& s, const flyx_gen_params* g, std::string* why = nullptr) {
  std::lock_guard<std::recursive_mutex> hold(e->resource_plan_mu());
  std::string err;
  if (!test::publish_session_decode_home(s, &err)) {
    if (why) *why = err;
    return false;
  }
  if (e->api()->launch(p, s.seq(), g) == 0) return true;
  if (why) *why = e->api()->last_error();
  return false;
}

bool launch_together(Engine* e, const std::vector<flyx_plan*>& plans, const std::vector<Session*>& sessions,
                     const std::vector<const flyx_gen_params*>& gens, std::string* why = nullptr) {
  std::lock_guard<std::recursive_mutex> hold(e->resource_plan_mu());
  std::string err;
  if (!test::publish_batch_decode_home(sessions.data(), sessions.size(), &err)) {
    if (why) *why = err;
    return false;
  }
  std::vector<flyx_seq*> seqs;
  for (Session* s : sessions) seqs.push_back(s->seq());
  if (plans.size() != seqs.size() || gens.size() != seqs.size()) {
    if (why) *why = "launch_together: a plan and parameters per session";
    return false;
  }
  if (e->api()->launch_batch(plans.data(), seqs.data(), gens.data(), static_cast<int32_t>(seqs.size())) == 0)
    return true;
  if (why) *why = e->api()->last_error();
  return false;
}

std::string str(const std::vector<int32_t>& v, size_t n = 12) {
  std::string s;
  for (size_t i = 0; i < v.size() && i < n; ++i) s += (i ? " " : "") + std::to_string(v[i]);
  return v.size() > n ? s + " ..." : s;
}

// Where two token lists part, for a failing check's message.
std::string first_difference(const std::vector<int32_t>& got, const std::vector<int32_t>& want) {
  size_t i = 0;
  while (i < got.size() && i < want.size() && got[i] == want[i]) ++i;
  if (i == got.size() && i == want.size()) return "the same tokens";
  return "token " + std::to_string(i) + " of " + std::to_string(want.size()) + ": got " +
         (i < got.size() ? std::to_string(got[i]) : "nothing") + ", want " +
         (i < want.size() ? std::to_string(want[i]) : "nothing");
}

struct Out {
  std::vector<int32_t> tokens;
  flyx_usage usage{};
  std::string reuse;
};

// How many of a run's drafts are the reference's (`rounds`: the reference's rounds; the run's first result is its
// prefill's).
void drafts_equal(const std::vector<flyx_round_result>& trace, const json& rounds, int* same, int* total) {
  *same = *total = 0;
  for (size_t i = 1; i < trace.size() && i - 1 < rounds.size(); ++i) {
    const auto d = rounds[i - 1]["drafts"].get<std::vector<int32_t>>();
    for (int j = 0; j < trace[i].n_drafts && j < static_cast<int>(d.size()); ++j, ++*total)
      *same += trace[i].drafts[j] == d[size_t(j)];
  }
}

// Generate n tokens, greedy unless sampling is given, ignoring end of sequence.
Out gen(Session& s, const std::vector<int32_t>& prompt, int n, std::vector<flyx_round_result>* trace = nullptr,
        const SamplingParams& sampling = {}) {
  Out o;
  GenerateRequest rq;
  rq.prompt = prompt;
  rq.max_new_tokens = n;
  rq.ignore_eos = true;
  rq.sampling = sampling;
  GenerateResult res;
  std::string err;
  s.trace = trace;
  const TextSink collect = [&](std::string_view, const int32_t* t, int nt) {
    o.tokens.insert(o.tokens.end(), t, t + nt);
    return true;
  };
  if (generate(s, rq, collect, &res, &err) != 0) {
    std::printf("  generate failed: %s\n", err.c_str());
    ++flyx::test::failures;
  }
  s.trace = nullptr;
  o.usage = res.usage;
  return o;
}

// Compare all serialized bytes: the K/V and their scales, wrapped draft caches, recurrent state and the hidden row.
// Matching the next greedy token alone would not detect a missing draft cache or a wrong offset in a delta.
void snapshot_delta(Engine* e, Session& source, Session& dest, const std::vector<int32_t>& prompt,
                    const std::string& what) {
  const auto* api = e->api();
  auto save = [&](flyx_seq* seq, int begin, int pos, std::vector<uint8_t>* out) {
    uint64_t bytes = 0;
    if (api->snapshot_bytes(seq, 0, begin, &bytes) != 0) return false;
    out->resize(size_t(bytes));
    void* p = out->data();
    flyx_host_pieces pieces{&p, 1, 0, std::max<uint64_t>(4096, bytes)};
    return api->snapshot_save(seq, 0, begin, &pieces, bytes) == pos;
  };
  auto load = [&](std::vector<uint8_t>& data, int anchor) {
    void* p = data.data();
    flyx_host_pieces pieces{&p, 1, 0, std::max<size_t>(4096, data.size())};
    return api->snapshot_load(dest.seq(), &pieces, data.size(), anchor);
  };
  auto fill = [&](int begin, int end) {
    while (begin < end) {
      const int n = std::min(end - begin, e->prefill_chunk());
      if (api->prefill(e->prefill_plan(), source.seq(), prompt.data() + begin, n, nullptr) != 0) return false;
      begin += n;
    }
    return true;
  };
  std::vector<uint8_t> parent, delta, full, restored;
  const int first = 137, last = 301;
  bool ok = api->rewind(source.seq(), 0, prompt[0]) >= 0 && fill(0, first);
  const int a = ok ? api->checkpoint(source.seq(), 0) : -1;
  ok = a > 0 && save(source.seq(), 0, a, &parent) && fill(first, last);
  const int b = ok ? api->checkpoint(source.seq(), 0) : -1;
  ok = b > a && save(source.seq(), a, b, &delta) && save(source.seq(), 0, b, &full) && delta.size() < full.size();
  ok = ok && api->rewind(dest.seq(), 0, prompt[0]) >= 0 && load(delta, prompt[b]) < 0 &&
       load(parent, prompt[a]) == a && load(delta, prompt[b]) == b && api->checkpoint(dest.seq(), 0) == b &&
       save(dest.seq(), 0, b, &restored) && restored == full;
  check(ok, what + ": a parent plus its delta restores every checkpoint byte");
}

// A checkpoint through host memory: a session's kept in a store and loaded into a fresh session,
// which then decodes what a session that prefilled everything decodes, and drafts what it drafts (the drafters'
// caches go with the snapshot); `other`, a model of another state layout, refuses it.  A prompt long enough for a
// checkpoint worth keeping.
void snapshot_through_host(Engine* e, Engine* other, const std::vector<int32_t>& seed, const std::string& what,
                           bool every_draft) {
  std::vector<int32_t> prompt;
  while (prompt.size() < 320) prompt.insert(prompt.end(), seed.begin(), seed.end());
  std::string err;
  Session a(e), loaded(e), fresh(e), foreign(other);
  init_checked(a);
  init_checked(loaded);
  init_checked(fresh);
  init_checked(foreign);
  gen(a, prompt, 4);  // its checkpoint at the end of the prompt
  SnapshotStore store(uint64_t(1) << 30);
  std::string kept;
  const int held = a.save_to(store, &kept);
  check(held >= 256 && store.size() == 1, what + ": a checkpoint kept in host memory (" + kept + ")");
  auto longer = prompt;
  longer.insert(longer.end(), seed.begin(), seed.begin() + static_cast<std::ptrdiff_t>(std::min<size_t>(8, seed.size())));
  loaded.set_store(&store);
  std::vector<flyx_round_result> ta, tb;
  const Out oa = gen(loaded, longer, 16, &ta), ob = gen(fresh, longer, 16, &tb);
  int same = 0, total = 0;
  for (size_t i = 1; i < ta.size() && i < tb.size(); ++i)
    for (int j = 0; j < ta[i].n_drafts && j < tb[i].n_drafts; ++j, ++total) same += ta[i].drafts[j] == tb[i].drafts[j];
  check(oa.tokens == ob.tokens && oa.usage.reused_tokens == held,
        what + ": loaded into a fresh session, the tokens of one that prefilled it all (" +
            std::to_string(oa.usage.reused_tokens) + " of " + std::to_string(longer.size()) + " reused)");
  check(total > 0 && (every_draft ? same == total : same * 5 >= total * 4),
        what + ":   the drafts of that session: " + std::to_string(same) + " / " + std::to_string(total));
  const SnapshotStore::Entry* s = store.find(longer, longer.size(), 0);
  const flyx_host_pieces pieces = s ? s->view() : flyx_host_pieces{};
  check(s && other->api()->snapshot_load(foreign.seq(), &pieces, s->bytes, longer[0]) < 0,
        what + ": a model of another state layout refuses it");
  // The store's memory: pieces of the backend's (page-locked) when it gives some, reused when a snapshot replaces
  // another, and the store's own before an unload (own_memory), the snapshot loading the same from there.
  const uint64_t reserved = store.reserved();
  check(s && reserved >= s->bytes && reserved <= store.budget(), what + ": the store's memory within its budget");
  a.save_to(store, &kept);
  check(store.size() == 1 && store.reserved() == reserved, what + ": the same tokens again reuse the pieces");
  store.own_memory();
  s = store.find(longer, longer.size(), 0);
  Session again(e);
  init_checked(again);
  again.set_store(&store);
  const Out oc = gen(again, longer, 16);
  check(s && !s->backend_owned() && oc.tokens == ob.tokens && oc.usage.reused_tokens == held,
        what + ": in the store's own memory, it loads the same");
  // The disk tier: a store with memory for one snapshot sends the older of two to disk; a session
  // continuing it reads it back (sending the other there) and gets the tokens of one that prefilled it all.
  {
    const ScratchDir dir("flyx-golden-disk");
    SnapshotStore small(SnapshotStore::kPieceBytes);
    std::string why;
    check(small.set_disk(os::from_path(dir.path()), uint64_t(1) << 30, &why), what + ": a disk tier (" + why + ")");
    auto other = prompt;
    other[0] = (other[0] + 5) % 300;
    Session sa(e), sb(e), back(e);
    init_checked(sa);
    init_checked(sb);
    init_checked(back);
    gen(sa, prompt, 4);
    gen(sb, other, 4);
    sa.save_to(small, &why);
    sb.save_to(small, &why);
    small.settle();
    check(small.size() == 2 && small.on_disk() == 1, what + ": of two snapshots, the older on disk (" +
                                                         std::to_string(small.on_disk()) + " of " +
                                                         std::to_string(small.size()) + ")");
    back.set_store(&small);
    const Out od = gen(back, longer, 16);
    small.settle();
    check(od.tokens == ob.tokens && od.usage.reused_tokens == held && small.on_disk() == 1,
          what + ": read back from disk, the same tokens (" + std::to_string(od.usage.reused_tokens) + " reused)");
  }
  // Larger than the store's memory: straight to disk a few pieces at a time (null pieces skipped,
  // ABI 31), and loaded from there the same way, the file kept.  No memory at all, and pieces of 4096 bytes: the
  // snapshot takes many calls each way.
  {
    const ScratchDir dir("flyx-golden-direct");
    SnapshotStore none(0, 4096);
    std::string why;
    check(none.set_disk(os::from_path(dir.path()), uint64_t(1) << 30, &why),
          what + ": a disk tier alone (" + why + ")");
    Session sa(e), back(e);
    init_checked(sa);
    init_checked(back);
    gen(sa, prompt, 4);
    const int on = sa.save_to(none, &why);
    const SnapshotStore::Entry* d = none.find(longer, longer.size(), 0);
    const uint64_t bytes = d ? d->bytes : 0;
    check(on == held && d && none.on_disk() == none.size() && bytes > SnapshotStore::kBounce * 4096 &&
              why.find("on disk") != std::string::npos,
          what + ": larger than the store's memory, to disk " + std::to_string(bytes / 4096 + 1) + " pieces of 4096 (" +
              why + ")");
    back.set_store(&none);
    const Out od = gen(back, longer, 16);
    check(od.tokens == ob.tokens && od.usage.reused_tokens == held && none.on_disk() == none.size() &&
              none.bytes() == 0,
          what + ": loaded from disk a few pieces at a time, the same tokens (" +
              std::to_string(od.usage.reused_tokens) + " reused)");
    if (e->backend_name() == "cpu_ref") {  // every prompt end is a distinct checkpoint on this backend
      const int next = back.save_to(none, &why);
      auto follow = longer;
      follow.push_back(seed.front());
      const auto* child = none.find(follow, follow.size() - 1, held);
      check(child && d && child->parent == d->disk_id && next > held,
            what + ": a longer disk checkpoint shares the earlier range");
      if (child) {
        // Keep the expected size so discovery succeeds, then fail the actual load after its parent has been read.
        std::fstream file(os::to_path(child->file), std::ios::binary | std::ios::in | std::ios::out);
        const int magic = file.get();
        file.seekp(0);
        file.put(static_cast<char>(magic ^ 0xff));
        file.close();
        check(magic != EOF && file.good(), what + ": the child header was changed");
        Session recover(e), cold(e);
        init_checked(recover);
        init_checked(cold);
        recover.set_store(&none);
        const Out got = gen(recover, follow, 4), want = gen(cold, follow, 4);
        check(got.usage.reused_tokens == held && got.tokens == want.tokens,
              what + ": an unreadable child falls back to its intact prefix and yields the cold tokens (" +
                  std::to_string(got.usage.reused_tokens) + " reused)");
      }
    }
  }
  snapshot_delta(e, a, loaded, prompt, what);
}

// Rounds of several sequences: sequences, each at the end of its own prompt, run rounds together
// (launch_batch) with the plans given, whose drafters and widths may differ; each gets, round after round, the ring
// entries (tokens, drafts, how many accepted, position) the same rounds give it alone, and where every plan is plain
// decoding its row of the head's logits too (the ABI's logits): the bits of its round alone, whichever sequence's
// buffers the backend scored the round's rows into.
// The second creation order exercises independent page bindings in a permuted batch.
void batch_rounds(Engine* e, const std::vector<std::vector<int32_t>>& prompts, const std::vector<size_t>& plan_of,
                  const std::string& what, int expected_drafts = -1, bool permuted = false) {
  const auto* api = e->api();
  const size_t n = prompts.size(), vocab = size_t(e->model().desc().vocab);
  const bool plain = std::all_of(plan_of.begin(), plan_of.end(), [&](size_t p) { return e->widths()[p] == 0; });
  std::string err;
  std::vector<std::unique_ptr<Session>> alone, together;
  std::vector<flyx_plan*> plans;
  std::vector<flyx_seq*> seqs;
  std::vector<Session*> members;
  auto pool_bytes = [&](uint64_t except = 0) {
    flyx_kv_pool_usage usage{};
    check(api->kv_pool_usage && api->kv_pool_usage(e->bmodel(), except, 0, &usage) == 0,
          what + ": session page accounting query");
    return usage.other_device + usage.other_pinned + usage.other_pageable;
  };
  if (permuted) {
    // Create the second member first. Neither creation nor preparation order selects an owner.
    if (n < 2 || e->paged_owners() != 0) {
      check(false, what + ": permuted batch needs two sessions and no previous leases");
      return;
    }
    for (size_t i = 0; i < n; ++i) {
      alone.push_back(std::make_unique<Session>(e));
      together.push_back(std::make_unique<Session>(e));
    }
    if (!init_checked(*together[1])) return;
    for (size_t i = 0; i < n; ++i)
      if (i != 1 && !init_checked(*together[i])) return;
    for (size_t i = 0; i < n; ++i)
      if (!init_checked(*alone[i])) return;
    for (size_t i = 0; i < n; ++i) {
      plans.push_back(e->round_plan(plan_of[i]));
      seqs.push_back(together[i]->seq());
      members.push_back(together[i].get());
    }
    std::vector<uint64_t> ids;
    bool scoped = e->paged_owners() == int(2 * n);
    for (size_t i = 0; i < n; ++i) {
      for (auto* session : {alone[i].get(), together[i].get()}) {
        const auto id = session->plan_session_id();
        scoped = scoped && id && std::find(ids.begin(), ids.end(), id) == ids.end() &&
                 session->paged_owner() && session->kv_geometry() && !session->kv_geometry()->paged_kv_off();
        ids.push_back(id);
      }
    }
    check(scoped, what + ": all members and references have distinct paged sessions");
    if (!scoped) return;
    check(pool_bytes() == 0, what + ": empty sessions reserve addresses without committing KV pages");
    Engine::KvForecast next{}, full{};
    full.demand_device = UINT64_MAX;
    check(!e->fits_shared_kv(128, nullptr, {full}, &next) && pool_bytes() == 0,
          what + ": unmapped linear growth of a running peer consumes admission budget");
    full = {};
    full.pages.device_bytes = UINT64_MAX;
    check(!e->fits_shared_kv(128, nullptr, {full}, &next) && e->fits_shared_kv(128, nullptr, {}, &next) &&
              next.pages.device_bytes + next.pages.ram_bytes > 0 && pool_bytes() == 0,
          what + ": admission waits on pressure and never maps its forecast");
    for (size_t i = 0; i < n; ++i) gen(*alone[i], prompts[i], 1);  // at the end of its prompt, its first token next
    gen(*together[1], prompts[1], 1);
    for (size_t i = 2; i < n; ++i) gen(*together[i], prompts[i], 1);
    gen(*together[0], prompts[0], 1);
    const uint64_t all = pool_bytes();
    check(e->fits_shared_kv(128, alone.front().get(), {}, &next) && pool_bytes() == all,
          what + ": forecasting an existing prefix leaves every mapping intact");
    for (auto id : ids)
      check(pool_bytes(id) < all, what + ": every active session holds separate physical pages");
  } else {
    for (size_t i = 0; i < n; ++i) {
      alone.push_back(std::make_unique<Session>(e));
      together.push_back(std::make_unique<Session>(e));
      if (!init_checked(*alone.back()) || !init_checked(*together.back())) return;
      gen(*alone.back(), prompts[i], 1);  // at the end of its prompt, its first token the next input
      gen(*together.back(), prompts[i], 1);
      plans.push_back(e->round_plan(plan_of[i]));
      seqs.push_back(together.back()->seq());
      members.push_back(together.back().get());
    }
  }
  flyx_gen_params g{};
  g.top_p = 1.f;
  const std::vector<const flyx_gen_params*> gens(n, &g);
  int same = 0, total = 0;
  bool ok = true;
  std::string why;
  for (int r = 0; r < 6 && ok; ++r) {
    std::vector<flyx_round_result> a(n), b(n);
    std::vector<std::vector<float>> la(plain ? n : 0, std::vector<float>(vocab)), lb(la);
    // Interleave independent rounds with batches so the most recent publication belongs to a different session.
    for (size_t i = 0; i < n; ++i)
      ok = ok && launch_on(e, plans[i], *alone[i], &g, &why) && api->read(alone[i]->seq(), &a[i]) == 0 &&
           (!plain || api->logits(alone[i]->seq(), 0, la[i].data()) == 0);
    ok = ok && launch_together(e, plans, members, gens, &why);
    for (size_t i = 0; i < n; ++i) ok = ok && api->read(seqs[i], &b[i]) == 0;
    if (!ok) {
      std::printf("  %s: %s\n", what.c_str(), why.empty() ? api->last_error() : why.c_str());
      break;
    }
    for (size_t i = 0; i < n; ++i, ++total) {
      const flyx_round_result &x = a[i], &y = b[i];
      same += x.n_tokens == y.n_tokens && x.n_accepted == y.n_accepted && x.position == y.position &&
              x.stopped == y.stopped && x.n_drafts == y.n_drafts &&
              (expected_drafts < 0 || x.n_drafts == expected_drafts) &&
              std::equal(x.tokens, x.tokens + x.n_tokens, y.tokens) &&
              std::equal(x.drafts, x.drafts + x.n_drafts, y.drafts) &&
              (!plain || (api->logits(seqs[i], 0, lb[i].data()) == 0 && la[i] == lb[i]));
    }
  }
  check(ok && total > 0 && same == total, what + ": each sequence gets what it gets alone (" + std::to_string(same) +
                                              " of " + std::to_string(total) + " ring entries" +
                                              (plain ? " and rows of the logits" : "") + ")");
  if (permuted) {
    const auto remaining = pool_bytes(alone.back()->plan_session_id());
    alone.pop_back();
    check(remaining && pool_bytes() == remaining, what + ": retire only the departing member's pages");
    Session fresh(e);
    if (init_checked(fresh)) {
      check(pool_bytes() == remaining, what + ": recycled VA has no old mappings");
      gen(fresh, prompts.back(), 1);
      check(pool_bytes() > remaining, what + ": recycled VA maps a new prefix");
    }
  }
}

using TreePlans = std::vector<std::pair<int, flyx_plan*>>;

// Given trees for tree_rounds: the engine's (Engine::tree_widths(): 3, 7 and 15 drafts; none with engine_trees
// false) and, lowered here, trees of `wider` drafts (ascending; rounds of more than FLYX_MAX_ROWS rows, on an
// engine with wide rows: CUDA's backend option wide=1): no engine lowers those of its own.  The plans lowered here are
// freed with it, so the sessions that ran them go first.
class GivenTrees {
 public:
  GivenTrees(Engine* e, const std::vector<int>& wider, bool engine_trees = true) : e_(e) {
    if (engine_trees)
      for (size_t i = 0; i < e->tree_widths().size(); ++i) plans_.emplace_back(e->tree_widths()[i], e->tree_plan(i));
    for (int w : wider) {
      auto program = e->model().round_program(w, -1, true);
      for (auto& n : program)
        if (n.kind == FLYX_NODE_GIVEN) n.arg1 = FLYX_GIVEN_TREE;
      const flyx_program rp{FLYX_PHASE_ROUND, w, w + 1, static_cast<int32_t>(program.size()), program.data()};
      flyx_plan* p = nullptr;
      if (e->api()->lower(e->bmodel(), &rp, &p) != 0) {
        refused_ += (refused_.empty() ? "" : "; ") + std::to_string(w) + " drafts: " + e->api()->last_error();
        continue;
      }
      plans_.emplace_back(w, p);
      own_.push_back(p);
    }
  }
  ~GivenTrees() {
    for (flyx_plan* p : own_) e_->api()->plan_free(p);
  }
  GivenTrees(const GivenTrees&) = delete;
  GivenTrees& operator=(const GivenTrees&) = delete;
  const TreePlans& plans() const { return plans_; }
  bool lowered() const { return refused_.empty(); }  // every one of `wider`
  // The widths the backend did not lower, and why, for a check's message: " (refused: 63 drafts: ...)"; empty: none.
  std::string refusal() const { return refused_.empty() ? "" : " (refused: " + refused_ + ")"; }

 private:
  Engine* e_;
  TreePlans plans_;
  std::vector<flyx_plan*> own_;
  std::string refused_;
};

// How tree_rounds runs its rounds, besides the request's sampling.
struct TreeRun {
  const TreePlans* trees = nullptr;   // the widths and plans to take (null: the engine's, Engine::tree_widths())
  float min_p = 0.f;                  // the relaxed rules' min-p (gen.accept_min_p)
  std::vector<int>* paths = nullptr;  // the paths' lengths, round by round: recorded, or given with path_first
  bool path_first = false;            // the path the first rows of each tree, of the lengths given
  flyx_plan* then = nullptr;          // a drafter's plan, `after` rounds of it after the trees
  int after = 0;
  // Every round launched before the one before it is read (two in flight, as the engine runs them), with its drafts
  // where that round's hidden path leaves the sequence: the ring of pinned slots a round's drafts and tree go
  // through, the drafts written at their positions behind a round not yet run, and the rows a round in flight may
  // move the sequence on by, with real tokens.
  bool two_in_flight = false;
};

// Tree rounds (docs/design/tree-verification.md): rounds that verify a tree of given drafts, plain decoding's
// continuation hidden on a random path of a random tree (the other drafts never the token decoding chooses at their
// depth), emit plain decoding's tokens and accept exactly that path, round after round; sampling and penalties
// included, as each row's choice is its path's decoded alone.  The first rounds take every tree width once, widest
// first (trees of more than FLYX_MAX_ROWS rows where run.trees has them: GEMMs and the head 16 rows at a time), the
// rounds after them trees of random widths.  With run.paths, the paths' lengths, round by round: with path_first the
// path is the first rows of each tree, of the lengths given (its rows need no moving after the accept), else they
// are recorded there.  Returns the ring entries of run.after rounds of plan run.then (a drafter's) launched after
// the trees, for comparing what the drafters see; empty on failure.
std::vector<flyx_round_result> tree_rounds(Engine* e, const std::vector<int32_t>& prompt, const SamplingParams& sp,
                                           const std::string& what, const TreeRun& run = {}) {
  std::vector<flyx_round_result> tail;
  TreePlans engine_trees;
  for (size_t i = 0; i < e->tree_widths().size(); ++i) engine_trees.emplace_back(e->tree_widths()[i], e->tree_plan(i));
  const TreePlans* trees = run.trees ? run.trees : &engine_trees;
  if (trees->empty()) {
    check(false, what + ": no tree rounds");
    return tail;
  }
  const auto* api = e->api();
  const int n_new = 64;
  std::string err;
  auto generated = [&](Session& s, int n, std::vector<int32_t>* out) {
    GenerateRequest rq;
    rq.prompt = prompt;
    rq.max_new_tokens = n;
    rq.ignore_eos = true;
    rq.sampling = sp;
    GenerateResult res;
    const TextSink collect = [&](std::string_view, const int32_t* t, int nt) {
      out->insert(out->end(), t, t + nt);
      return true;
    };
    return generate(s, rq, collect, &res, &err) == 0;
  };
  std::vector<int32_t> want, first;
  Session ref(e), s(e);
  if (!ref.init(&err) || !s.init(&err) || !generated(ref, n_new + 2 * FLYX_MAX_WIDE_ROWS, &want) ||
      !generated(s, 1, &first) || first.empty() || first[0] != want[0]) {
    check(false, what + ": plain decoding and the first token (" + err + ")");
    return tail;
  }
  flyx_gen_params g{};
  g.temperature = sp.temperature;
  g.top_p = sp.top_p;
  g.top_k = sp.top_k;
  g.seed = sp.seed;
  g.presence_penalty = sp.presence_penalty;
  g.frequency_penalty = sp.frequency_penalty;
  g.accept_min_p = run.min_p;
  const int vocab = e->model().desc().vocab;
  uint32_t rng = 12345u, shape = 777u;  // shape: the trees' widths alone, the same with path_first
  auto draw = [](uint32_t* r, uint32_t n) {
    *r = *r * 1664525u + 1013904223u;
    return (*r >> 8) % n;
  };
  auto next = [&](uint32_t n) { return draw(&rng, n); };
  std::vector<int32_t> got = {want[0]};
  int launched = 0, rounds = 0, as_walked = 0, accepted = 0, off_first = 0;
  // The rounds launched and not yet read, each one's hidden path's length; `at`: the tokens known once they are read,
  // each having accepted its path.
  std::deque<int> in_flight;
  size_t at = got.size();
  auto read_one = [&]() {
    flyx_round_result r{};
    if (api->read(s.seq(), &r) != 0) return false;
    ++rounds;
    as_walked += r.n_accepted == in_flight.front();
    accepted += r.n_accepted;
    got.insert(got.end(), r.tokens, r.tokens + r.n_tokens);
    in_flight.pop_front();
    return true;
  };
  bool ok = true;
  const size_t n_widths = trees->size();
  while (ok && at < size_t(n_new)) {
    const size_t wi = size_t(launched) < n_widths ? n_widths - 1 - size_t(launched) : draw(&shape, uint32_t(n_widths));
    const int W = (*trees)[wi].first;
    // The path to a random node of a random tree; the drafts on it are what decoding chooses there.
    const size_t nw = static_cast<size_t>(W);
    std::vector<int32_t> parents(nw), depth(nw), drafts(nw);
    const int L = run.path_first ? std::min(W, (*run.paths)[size_t(launched) % run.paths->size()]) : 0;
    for (int i = 0; i < W; ++i) parents[size_t(i)] = run.path_first && i < L ? i - 1 : int(next(uint32_t(i + 1))) - 1;
    for (int i = 0; i < W; ++i) depth[size_t(i)] = parents[size_t(i)] < 0 ? 1 : depth[size_t(parents[size_t(i)])] + 1;
    int deepest = 0;  // half the trees hide their deepest path
    for (int i = 0; i < W; ++i)
      if (depth[size_t(i)] > depth[size_t(deepest)]) deepest = i;
    const int x = run.path_first ? L - 1 : next(2) ? deepest : int(next(uint32_t(W)));  // the path's last node
    if (run.paths && !run.path_first) run.paths->push_back(depth[size_t(x)]);
    std::vector<bool> on(nw, false);
    for (int c = x; c >= 0; c = parents[size_t(c)]) on[size_t(c)] = true;
    const size_t base = in_flight.empty() ? got.size() : at;  // want[base + d - 1]: decoding's token at depth d
    for (int i = 0; i < W; ++i) {
      const int32_t truth = want[base + size_t(depth[size_t(i)]) - 1];
      int32_t t = int32_t(next(uint32_t(vocab)));
      if (t == truth) t = (t + 1) % vocab;
      drafts[size_t(i)] = on[size_t(i)] ? truth : t;
      off_first += on[size_t(i)] && i + 1 != depth[size_t(i)];
    }
    g.drafts = drafts.data();
    g.n_drafts = W;
    g.drafts_at = static_cast<int32_t>(prompt.size() + base);
    g.parents = parents.data();
    ok = api->launch((*trees)[wi].second, s.seq(), &g) == 0;
    if (ok) {
      ++launched;
      in_flight.push_back(depth[size_t(x)]);
      at = base + size_t(depth[size_t(x)]) + 1;
      if (in_flight.size() == (run.two_in_flight ? size_t(FLYX_MAX_IN_FLIGHT) : 1)) ok = read_one();
    }
  }
  while (ok && !in_flight.empty()) ok = read_one();
  if (!ok) {
    check(false, what + ": " + api->last_error());
    return tail;
  }
  got.resize(std::min(got.size(), want.size()));
  check(got == std::vector<int32_t>(want.begin(), want.begin() + std::ptrdiff_t(got.size())),
        what + ": " + std::to_string(rounds) + " tree rounds give plain decoding's tokens (" +
            first_difference(got, std::vector<int32_t>(want.begin(), want.begin() + std::ptrdiff_t(got.size()))) + ")");
  check(as_walked == rounds, what + ":   each accepts its hidden path (" + std::to_string(as_walked) + " of " +
                                 std::to_string(rounds) + ", " + std::to_string(accepted) + " drafts, " +
                                 std::to_string(off_first) + " path rows off the first chain; widths up to " +
                                 std::to_string(trees->back().first) + (run.two_in_flight ? ", two in flight" : "") +
                                 ")");
  // Rewinding into the last tree round refolds the replay rows its accept moved into place: plain rounds from there
  // go on as plain decoding (without penalties: a rewind does not take tokens back out of the reply's counts).
  size_t plain_plan = e->widths().size();
  for (size_t i = 0; i < e->widths().size(); ++i)
    if (e->widths()[i] == 0) plain_plan = i;
  if (!run.then && plain_plan < e->widths().size() && sp.presence_penalty == 0 && sp.frequency_penalty == 0 &&
      got.size() >= 2) {
    const int32_t pos = static_cast<int32_t>(prompt.size() + got.size()) - 2;
    bool rewound = api->rewind(s.seq(), pos, got[got.size() - 2]) == 1;
    flyx_gen_params pg = g;
    pg.drafts = nullptr;
    pg.n_drafts = 0;
    pg.parents = nullptr;
    std::vector<int32_t> again;
    for (int k = 0; rewound && k < 4; ++k) {
      flyx_round_result r{};
      rewound = api->launch(e->round_plan(plain_plan), s.seq(), &pg) == 0 && api->read(s.seq(), &r) == 0;
      again.insert(again.end(), r.tokens, r.tokens + r.n_tokens);
    }
    const auto from = want.begin() + std::ptrdiff_t(got.size()) - 1;
    check(rewound && again.size() == 4 && std::equal(again.begin(), again.end(), from),
          what + ":   rewound into the last tree round, plain rounds go on as plain decoding");
  }
  flyx_gen_params plain{};
  plain.temperature = sp.temperature;
  plain.top_p = sp.top_p;
  plain.top_k = sp.top_k;
  plain.seed = sp.seed;
  plain.presence_penalty = sp.presence_penalty;
  plain.frequency_penalty = sp.frequency_penalty;
  for (int i = 0; i < run.after && run.then; ++i) {
    flyx_round_result r{};
    if (api->launch(run.then, s.seq(), &plain) != 0 || api->read(s.seq(), &r) != 0) break;
    tail.push_back(r);
  }
  return tail;
}

constexpr int kReferenceWidth = -2;
// The block drafter's drafts a round in the reference's rounds (the golden file's "width": its block's rows but the
// anchor; 15 for a block of 16), which a fixed-width engine drafts too: a DFlash block of 8 drafts 7, not 15 from
// its block stretched (its rows attend both ways, so the stretched rows change the first seven's drafts).
int g_reference_width = 15;

// A PEFT adapter given beside the model (the sixth argument, --lora): every engine of the run loads it.
std::string g_lora_file;

// FLYX_LOAD_READS=on (the CUDA golden tests *_load_reads): where the model file opens unbuffered here, the backend took
// its weights from the core's reads, none failed, and no byte was read twice (a range the loader queued ahead and
// then asked again otherwise, so read once more: its chunk plans' ranges must match exactly).
void check_load_reads(const Engine& e, const std::string& path, const std::string& backend) {
  if (backend != "cuda" || os::getenv_str("FLYX_LOAD_READS") != "on") return;
  static std::map<std::string, bool> unbuffered;  // by path: the file opens unbuffered here
  if (!unbuffered.count(path)) {
    os::MappedFile f;
    std::string err;
    unbuffered[path] = f.open(path, &err) && f.open_unbuffered() != nullptr;
  }
  const LoadReads::Record& rec = e.load_reads();
  check(rec.offered, "FLYX_LOAD_READS=on: the open was given the core's reads");
  if (!unbuffered[path]) {
    std::printf("  --   FLYX_LOAD_READS=on: %s does not open unbuffered here (the mapping served it)\n", path.c_str());
    return;
  }
  const LoadReads::Report& r = rec.report;
  check(r.reads > 0 && r.failed == 0 && r.repeated == 0 && r.untaken == 0,
        "FLYX_LOAD_READS=on: " + std::to_string(r.reads) + " reads of " + std::to_string(r.read_bytes) + " bytes, " +
            std::to_string(r.failed) + " failed, " + std::to_string(r.repeated_bytes) + " bytes read twice, " +
            std::to_string(r.untaken) + " ranges begun and never taken (" + std::to_string(r.declined) +
            " ranges declined)");
}

using kv_storage::KvFormat;
KvFormat kv_of(bool fp8) { return fp8 ? KvFormat::fp8 : KvFormat::binary16; }

std::unique_ptr<Engine> make(const std::string& path, const std::string& backend, bool spec,
                             const std::string& drafter = g_block, KvFormat kv = KvFormat::binary16,
                             const std::string& backend_options = "", bool lookup = false, int max_ctx = 512,
                             int width = kReferenceWidth, bool draft_trees = false, int kv_gpu = -1,
                             const std::string& kv_method = "exact", int kv_copy_gpu = -1, int prefill_chunk = 16,
                             int adaptive = -1) {
  EngineOptions o;
  if (adaptive >= 0) {  // adaptive stopping on (1) or off (0); else FLYX_ADAPTIVE's, on unless 0
    o.adaptive = adaptive == 1;
    o.adaptive_given = true;
  }
  o.kv_gpu = kv_gpu;  // K/V past it in host memory: 1 GB of it at most here
  o.kv_copy_gpu = kv_copy_gpu;  // the strata copy of the layers past it in host memory too
  o.kv_ram = kv_gpu >= 0 ? 1'000'000'000 : 0;
  o.kv_method = kv_method;
  o.lookup = lookup;  // off unless asked: the reference drafts are the drafter's own
  // Trees unless asked for: the drafter's default (Model::draft_trees_by_default), but with a K/V method named
  // other than exact the drafter's chains, as a tree reads every position (its exact K/V would leave the method
  // untested, Engine::load).
  o.draft_trees = draft_trees;
  o.draft_trees_given = draft_trees || kv_method != "exact";
  o.backend_options = backend_options;
  o.kv = kv == KvFormat::nvfp4 ? FLYX_KV_NVFP4 : kv == KvFormat::fp8 ? FLYX_KV_FP8 : FLYX_KV_16;
  o.max_ctx = max_ctx;
  o.backend = backend;
  o.lora_file = g_lora_file;
  o.speculative = spec;
  o.drafter = drafter;
  o.prefill_chunk = prefill_chunk;  // several chunks per prompt
  // fixed widths, as in the reference rounds (MTP 3, a block drafter its golden file's width), unless given (-1:
  // chosen every round)
  o.width = width != kReferenceWidth ? width : !spec ? 0 : drafter == "mtp" ? 3 : g_reference_width;
  auto e = std::make_unique<Engine>();
  std::string err;
  if (!e->load(path, o, &err)) {
    std::printf("load failed: %s\n", err.c_str());
    std::exit(1);
  }
  check_load_reads(*e, path, backend);
  return e;
}

// Exercise a prefill plan of the given rules (the rest resident) with the production loader. Decode returns to the
// solved layout.
std::unique_ptr<Engine> hand_prefill(const std::string& model, EngineOptions opt, const json& rules) {
  auto e = std::make_unique<Engine>();
  std::string err;
  bool ok = false;
  {
    const ScratchDir scratch("flyx-streamed");
    std::filesystem::create_directories(scratch.path());
    const auto path = scratch.path() / "plan.json";
    {
      std::ofstream out(path, std::ios::binary | std::ios::trunc);
      out << json{{"shape", {{"rows", opt.prefill_chunk}, {"order", "pass_by_pass"}}},
                  {"default_keep", "resident"}, {"rules", rules}};
    }
    opt.resource_plan_file = path.string();
    ok = e->load(model, opt, &err);
  }
  if (!ok) {
    std::fprintf(stderr, "a hand prefill plan's load failed: %s\n", err.c_str());
    std::exit(1);
  }
  check(e->unified_loop_available(), "a hand prefill plan uses unified execution");
  return e;
}

// Streamed prefill layers (past the first with keep_first).
std::unique_ptr<Engine> streamed_prefill(const std::string& model, EngineOptions opt, bool keep_first) {
  json rules = json::array({{{"kind", "dense_weights"}, {"keep", "streamed"}}});
  if (keep_first) rules.push_back({{"kind", "dense_weights"}, {"layers", {0}}, {"keep", "resident"}});
  return hand_prefill(model, std::move(opt), rules);
}

// Every dense layer streamed in decode (FLYX_DECODE_STREAM=all): the rounds copy each layer a layer ahead into the
// backend's decode dense ring (two device slots) and run without captured graphs.
std::unique_ptr<Engine> streamed_decode(const std::string& model, EngineOptions opt) {
  opt.decode_stream = true;
  opt.decode_stream_all = true;
  auto e = std::make_unique<Engine>();
  std::string err;
  if (!e->load(model, opt, &err)) {
    std::fprintf(stderr, "streamed decode load failed: %s\n", err.c_str());
    std::exit(1);
  }
  return e;
}

void prefill_only_checks(Engine* e, const std::vector<int32_t>& base) {
  const int align = e->prefill_align();
  const int boundary = (64 + align - 1) / align * align;
  std::string err;
  for (int n : {1, 7, e->prefill_chunk(), boundary, boundary + 3}) {
    GenerateRequest rq;
    for (int i = 0; i < n; ++i) rq.prompt.push_back(base[size_t(i) % base.size()]);
    rq.prefill_only = true;
    rq.stop = {":"};
    for (bool extend : {false, true}) {
      Session warm(e), cold(e);
      if (!init_checked(warm) || !init_checked(cold)) continue;
      GenerateResult result;
      std::vector<flyx_round_result> trace;
      warm.trace = &trace;
      int output = 0;
      const auto sink = [&](std::string_view, const int32_t*, int count) { output += count; return true; };
      const bool ok = generate(warm, rq, sink, &result, &err) == 0;
      warm.trace = nullptr;
      check(ok && trace.empty() && output == 0 && result.usage.new_tokens == 0 && result.usage.rounds == 0 &&
                result.usage.decode_ms == 0 && result.stop_token == -1 && result.usage.finish_reason == FLYX_FINISH_LENGTH,
            "prefill only: no chosen token or decoding rounds");
      auto next = rq.prompt;
      if (extend) next.insert(next.end(), base.begin(), base.begin() + std::min(size_t(5), base.size()));
      const auto after = gen(warm, next, 8);
      check(after.tokens == gen(cold, next, 8).tokens && after.usage.reused_tokens == n,
            "prefill only: " + std::string(extend ? "continued" : "identical") + " prompt at " +
                std::to_string(n) + " reuses " + std::to_string(after.usage.reused_tokens) + " prompt tokens");
    }
  }
  {
    Session warm(e), cold(e);
    init_checked(warm);
    init_checked(cold);
    std::vector<int32_t> prompt;
    for (int i = 0; i < boundary; ++i) prompt.push_back(base[size_t(i) % base.size()]);
    gen(warm, prompt, 5);
    const int decoded = warm.state_pos();
    GenerateRequest warm_tail;
    warm_tail.prefill_only = true;
    warm_tail.prompt = warm.tokens();
    warm_tail.prompt.resize(size_t(decoded / align * align + e->prefill_chunk()), base.front());
    GenerateResult result;
    const bool ok = generate(warm, warm_tail, [](std::string_view, const int32_t*, int) { return true; },
                             &result, &err) == 0;
    // A one-pass prewarm continued the previous decode. Edit inside that pass, beyond the old rollback window.
    // The last checkpoint before the edit belongs to the original prompt; state by position goes back to the edit
    // itself, in passes of a round's rows.
    const int back = flyx::test::by_position(*e) && e->prefill_chunk() <= FLYX_MAX_ROWS ? decoded + 4 : boundary;
    auto edit = warm_tail.prompt;
    edit[size_t(decoded + 4)] = (edit[size_t(decoded + 4)] + 1) % e->model().desc().vocab;
    const auto got = gen(warm, edit, 8), want = gen(cold, edit, 8);
    check(ok && decoded > boundary && result.usage.reused_tokens == decoded &&
              got.usage.reused_tokens == back && got.tokens == want.tokens,
          "a prewarm extends the live decode at " + std::to_string(decoded) + " but an edit takes the prompt up at " +
              std::to_string(back) + " (" + std::to_string(got.usage.reused_tokens) + " reused)");
  }
  Session s(e);
  if (!init_checked(s)) return;
  GenerateRequest rq;
  rq.prefill_only = true;
  rq.prompt = base;
  std::atomic<bool> cancel{true};
  rq.cancel = &cancel;
  GenerateResult result;
  check(generate(s, rq, [](std::string_view, const int32_t*, int) { return true; }, &result, &err) == 0 &&
            result.usage.finish_reason == FLYX_FINISH_CANCEL && result.usage.new_tokens == 0,
        "a cancelled prefill-only request stops before generating");
}

// A session the engine refused (Session::init failed: no room left for it, as on a GPU other programs hold, or
// seq_new failed) has no sequence: generate refuses it with init's reason, and the backend's calls refuse a null
// sequence, none of them a crash.  The room is taken here by a lease of all the ledger has left; the reference
// backend's ledger has no budget, so its session is one never initialized.
void refused_session(Engine* e, const std::vector<int32_t>& prompt) {
  const bool budget = e->ledger().budget() > 0;
  std::string why, refused;
  Lease all = budget ? e->ledger().reserve("test", "all that is left", e->ledger().available(), &why) : Lease{};
  Session s(e);
  const bool made = budget && s.init(&refused);
  all.release();
  GenerateRequest rq;
  rq.prompt = prompt;
  rq.max_new_tokens = 4;
  rq.ignore_eos = true;
  GenerateResult res;
  std::string err;
  const bool turned_away = !made && generate(s, rq, [](std::string_view, const int32_t*, int) { return true; },
                                             &res, &err) != 0;
  check(turned_away && err.find(budget ? refused : "init was not called") != std::string::npos,
        "a session the engine refused (" + (budget ? refused : std::string("never initialized")) +
            "): generate refuses it (" + err + ")");
  if (e->backend_name() != "cuda") return;
  const auto* api = e->api();
  flyx_gen_params g{};
  g.top_p = 1.f;
  flyx_round_result r{};
  uint64_t bytes = 0;
  float logit = 0;
  flyx_plan* plans[2] = {e->round_plan(0), e->round_plan(0)};
  flyx_seq* none[2] = {nullptr, nullptr};
  const flyx_gen_params* gens[2] = {&g, &g};
  void* piece = &logit;
  const flyx_host_pieces pieces{&piece, 1, 0, sizeof logit};
  const bool every = api->prefill(e->prefill_plan(), nullptr, prompt.data(), 1, nullptr) < 0 &&
                     api->launch(plans[0], nullptr, &g) < 0 && api->launch_batch(plans, none, gens, 2) < 0 &&
                     api->read(nullptr, &r) < 0 && api->logits(nullptr, 0, &logit) < 0 && api->ready(nullptr) < 0 &&
                     api->set_reply(nullptr, prompt.data(), 1) < 0 && api->rewind(nullptr, 0, prompt[0]) < 0 &&
                     api->checkpoint(nullptr, 0) < 0 && api->restore(nullptr, 0, prompt[0]) < 0 &&
                     api->snapshot_bytes(nullptr, 0, 0, &bytes) < 0 &&
                     api->snapshot_save(nullptr, 0, 0, &pieces, sizeof logit) < 0 &&
                     api->snapshot_load(nullptr, &pieces, sizeof logit, prompt[0]) < 0 &&
                     api->set_oracle(nullptr, prompt.data(), 1) < 0;
  check(every, std::string("every backend call on no sequence refused (") + api->last_error() + ")");
}

// A tree round of more than FLYX_MAX_ROWS rows in flight before strata attention's switch (auto): a
// round launched behind it takes its phase from the rows the rounds in flight may move the sequence on by (CUDA:
// in_flight_rows(), a tree round's own rows), and a tree round past 16 rows reads no strata copy.  With the switch
// past what a round of 64 rows and one of 16 can reach and within what two of 64 can, a chain of 63 drafts (plain
// decoding's tokens) runs exact, a second one launched behind it is refused, and plain rounds after it, across the
// switch, go on as plain decoding on the same engine.
void tree_round_before_strata(const std::string& model, const std::string& backend,
                              const std::vector<int32_t>& prompt) {
  const int p = static_cast<int>(prompt.size()), W = FLYX_MAX_WIDE_ROWS - 1, after = 3 * FLYX_MAX_ROWS + 8;
  const int from = p + FLYX_MAX_WIDE_ROWS + 3 * FLYX_MAX_ROWS;
  // As make() would (plain decoding, binary16 K/V), loaded here.
  EngineOptions o;
  o.kv_gpu = o.kv_copy_gpu = -1;
  o.kv_ram = 0;
  o.kv_method = "auto";
  o.backend_options = "wide=1,strata_denom=8,strata_least=1,strata_from=" + std::to_string(from);
  o.kv = FLYX_KV_16;
  o.max_ctx = 512;
  o.backend = backend;
  o.speculative = false;
  o.prefill_chunk = 16;
  o.width = 0;
  auto e = std::make_unique<Engine>();
  std::string err;
  if (!e->load(model, o, &err)) {
    check(false, "a tree round before strata's switch: load: " + err);
    return;
  }
  if (e->kv_layout().method == FLYX_KV_READ_ALL) {  // every position read, no switch
    std::printf("  --   a tree round before strata's switch: the file reads every position\n");
    return;
  }
  // Auto takes no switch only where strata's kernels do not take the model's attention (gpt-oss's sinks), where an
  // explicit strata is refused; there auto reads every position exactly.
  flyx_seq_size size{};
  const bool no_switch =
      e->api()->seq_size(e->bmodel(), &e->kv_layout(), &size) == 0 && size.strata_from >= o.max_ctx;
  flyx_seq_layout seven = e->kv_layout();
  seven.method_arg = 7;
  check(e->api()->seq_size(e->bmodel(), &seven, &size) != 0, "auto with a copy of 7 bits: refused, switch or not");
  // What to expect apart from the backend's own say (strata_supported and the copy's sinks, which auto and an explicit
  // strata both read): of the models this runs on, the tiny gpt-oss has sinks, which the copy's kernels do not take
  // (hd=128 G=8/16 gained strata kernels in attention_strata.cu).
  bool kernels = true;
  const flyx_model_desc& d = e->model().desc();
  for (int i = 0; i < d.n_blocks; ++i)
    if (const flyx_block& b = d.blocks[i]; b.kind == FLYX_BLOCK_ATTN && b.attn.sinks >= 0) kernels = false;
  check(no_switch != kernels, kernels ? "a model strata has kernels for: auto switches"
                                     : "a model strata has no kernels for (gpt-oss's sinks): auto takes no switch");
  EngineOptions strata = o;
  strata.kv_method = "strata";
  std::string why;
  const bool strata_loads = std::make_unique<Engine>()->load(model, strata, &why);
  if (no_switch) {
    check(!strata_loads && why.find("strata") != std::string::npos,
          "auto takes no switch to strata: an explicit strata is refused too (" + why + ")");
    EngineOptions exact = o;
    exact.kv_method = "exact";
    auto x = std::make_unique<Engine>();
    Session a(e.get());
    if (!x->load(model, exact, &err) || !a.init(&err)) {
      check(false, "  auto and exact past the switch's place: the engines and sessions (" + err + ")");
      return;
    }
    Session xs(x.get());
    const int n = from - p + FLYX_MAX_ROWS;
    const std::vector<int32_t> got = gen(a, prompt, n).tokens, want = xs.init(&err) ? gen(xs, prompt, n).tokens
                                                                                   : std::vector<int32_t>{};
    check(got.size() == size_t(n) && got == want,
          "  past the switch's place, auto gives exact's tokens (" + first_difference(got, want) + ")");
    return;
  }
  check(strata_loads, "auto switches to strata where an explicit strata loads (" + why + ")");
  const GivenTrees chain(e.get(), {W}, false);
  Session ref(e.get()), s(e.get());
  if (!chain.lowered() || !ref.init(&err) || !s.init(&err)) {
    check(false, "a tree round before strata's switch: the plan and sessions" + chain.refusal() + " " + err);
    return;
  }
  const std::vector<int32_t> want = gen(ref, prompt, W + 2 + after).tokens, first = gen(s, prompt, 1).tokens;
  if (want.size() != size_t(W + 2 + after) || first.size() != 1 || first[0] != want[0]) {
    check(false, "a tree round before strata's switch: plain decoding and the first token");
    return;
  }
  std::vector<int32_t> drafts(want.begin() + 1, want.begin() + 1 + W), parents(drafts.size());
  for (int i = 0; i < W; ++i) parents[size_t(i)] = i - 1;
  flyx_gen_params g{};
  g.top_p = 1.f;
  g.drafts = drafts.data();
  g.n_drafts = W;
  g.drafts_at = p + 1;
  g.parents = parents.data();
  const auto* api = e->api();
  flyx_plan* tree = chain.plans()[0].second;
  flyx_round_result r{};
  const bool ran = api->launch(tree, s.seq(), &g) == 0;
  const bool refused = ran && api->launch(tree, s.seq(), &g) != 0;
  std::vector<int32_t> got = first;
  bool read = ran && api->read(s.seq(), &r) == 0;
  if (read) got.insert(got.end(), r.tokens, r.tokens + r.n_tokens);
  check(ran && refused && read && r.n_accepted == W,
        "a tree round of " + std::to_string(W + 1) + " rows before strata's switch runs (" +
            std::to_string(r.n_accepted) + " drafts accepted); one launched behind it, whose rows it may move past "
            "the switch, is refused");
  size_t plain = e->widths().size();
  for (size_t i = 0; i < e->widths().size(); ++i)
    if (e->widths()[i] == 0) plain = i;
  flyx_gen_params pg{};
  pg.top_p = 1.f;
  for (int k = 0; read && plain < e->widths().size() && k < after; ++k) {
    read = api->launch(e->round_plan(plain), s.seq(), &pg) == 0 && api->read(s.seq(), &r) == 0;
    got.insert(got.end(), r.tokens, r.tokens + r.n_tokens);
  }
  check(read && got == want, "  plain rounds after it, across the switch, give plain decoding's tokens (" +
                                 first_difference(got, want) + ")");
}

// Adaptive stopping (FLYX_ADAPTIVE) on and off, every drafter the file has, its rounds chosen every round: the same
// tokens, greedy and sampled (gate 4).  A sequential drafter's chains (MTP) take an adaptive plan where the backend
// lowers one (CUDA 12.4 and graphs); a block drafter (DFlash2) takes none (Model::adaptive_checkpoints).  Off, no
// drafter has a plan.
void adaptive_stopping(const std::string& model, const std::string& backend, const std::vector<int32_t>& prompt) {
  auto on = make(model, backend, true, "all", KvFormat::binary16, "", false, 512, -1, false, -1, "exact", -1, 16, 1);
  auto off = make(model, backend, true, "all", KvFormat::binary16, "", false, 512, -1, false, -1, "exact", -1, 16, 0);
  int planned = 0;
  bool off_none = true;
  for (int d = 0; d < on->model().drafters(); ++d) {
    planned += on->adaptive_plan(d) != nullptr;
    off_none = off_none && off->adaptive_plan(d) == nullptr;
  }
  check(off_none, "adaptive stopping: no plan with it off");
  SamplingParams sampled;
  sampled.temperature = 0.8f;
  sampled.seed = 7;
  constexpr int kTokens = 48;
  bool same = true, verified = true;
  int stopped = 0;  // drafter's rounds that verified a checkpoint of its adaptive plan
  for (const SamplingParams& sp : {SamplingParams{}, sampled}) {
    Session a(on.get()), b(off.get());
    if (!init_checked(a) || !init_checked(b)) return;
    std::vector<flyx_round_result> trace;
    std::vector<int> which;
    a.trace_rounds = &which;
    const std::vector<int32_t> tokens = gen(a, prompt, kTokens, &trace, sp).tokens;
    a.trace_rounds = nullptr;
    same = same && tokens == gen(b, prompt, kTokens, nullptr, sp).tokens;
    // The drafts a round's result says it verified (the ring's n_drafts; `flyx bench --prompts --json` records it a
    // round): plain decoding's none, a drafter's round its chain's width or, stopped by the drafter's adaptive plan,
    // one of its checkpoints; never fewer than the round accepted.
    const auto& cps = on->adaptive_checkpoints();
    for (size_t k = 1; k < trace.size() && k < which.size(); ++k) {
      const flyx_round_result& r = trace[k];
      bool ok = r.n_accepted <= r.n_drafts;
      if (which[k] >= 0) {
        const size_t i = size_t(which[k]);
        const int d = on->round_drafters()[i];
        const bool at_checkpoint = d >= 0 && on->adaptive_plan(d) && size_t(d) < cps.size() &&
                                   std::find(cps[size_t(d)].begin(), cps[size_t(d)].end(), r.n_drafts) !=
                                       cps[size_t(d)].end();
        ok = ok && (d < 0 ? r.n_drafts == 0 : r.n_drafts == on->widths()[i] || at_checkpoint);
        stopped += at_checkpoint;
      }
      verified = verified && ok;
    }
  }
  check(same, "adaptive stopping on and off (" + std::string(planned ? "active, " : "inactive, ") +
                  std::to_string(planned) + " of " + std::to_string(on->model().drafters()) +
                  " drafters planned): the same tokens, greedy and sampled");
  check(verified, "adaptive stopping: a round's result says the drafts it verified, a drafter's its chain's width "
                  "or a checkpoint of its adaptive plan (" + std::to_string(stopped) + " rounds at a checkpoint)");
}

// The end of the context, the same on every backend (flyx_room): plain
// decoding of a prompt of n tokens in a sequence of max_ctx stops after
// max_ctx - FLYX_MAX_ROWS + 2 - n tokens (the prefill's token, then a round
// a token while one more round fits), and a prompt that leaves no room for a
// round is refused.
void context_end(const std::string& model, const std::string& backend, const std::vector<int32_t>& base) {
  const int max_ctx = 64;
  // CUDA's wide rows (backend option wide=1) for the tree rounds past 16 rows below; plain decoding takes none.
  auto e = make(model, backend, false, "", KvFormat::binary16, backend == "cuda" ? "wide=1" : "", false, max_ctx);
  auto prompt_of = [&](int n) {
    std::vector<int32_t> p;
    for (int i = 0; i < n; ++i) p.push_back(base[size_t(i) % base.size()]);
    return p;
  };
  std::string err;
  for (int n : {20, max_ctx - FLYX_MAX_ROWS}) {
    Session s(e.get());
    if (!init_checked(s)) continue;
    const int got = static_cast<int>(gen(s, prompt_of(n), 1000).tokens.size());
    const int want = max_ctx - FLYX_MAX_ROWS + 2 - n;
    check(got == want, "context end: a prompt of " + std::to_string(n) + " tokens in " + std::to_string(max_ctx) +
                           " decodes " + std::to_string(got) + " tokens (want " + std::to_string(want) + ")");
  }
  Session s(e.get());
  if (!init_checked(s)) return;
  GenerateRequest rq;
  rq.prompt = prompt_of(max_ctx - FLYX_MAX_ROWS + 1);
  rq.max_new_tokens = 4;
  rq.ignore_eos = true;
  GenerateResult res;
  const TextSink none = [](std::string_view, const int32_t*, int) { return true; };
  check(generate(s, rq, none, &res, &err) != 0, "context end: a prompt that leaves no room for a round is refused");
  // Tree rounds of more than FLYX_MAX_ROWS rows (31 and 63 drafts, lowered here) where the context has room for one
  // round of FLYX_MAX_ROWS rows: the chain of plain decoding's tokens each is given is accepted up to max_ctx and no
  // further (accept_tree stops at the context's end), the sequence stops there, and the round launched after it, in
  // flight, does nothing.  Both write their rows' K/V past max_ctx, the second up to max_ctx + R - 1 for R rows, in
  // the slots the backend keeps beyond it (CUDA: cap = max_ctx + its wide rows); with too few, a layer's would run
  // onto the next layer's first positions: the prompt's K/V, every layer's, must be the bytes they were before the
  // two rounds.
  if (e->tree_widths().empty()) return;  // a backend without tree rounds (cpu_ref)
  const GivenTrees wide_trees(e.get(), {2 * FLYX_MAX_ROWS - 1, FLYX_MAX_WIDE_ROWS - 1}, false);
  if (!wide_trees.lowered()) {  // a gated delta net keeps trees of FLYX_MAX_ROWS rows
    check(wide_trees.refusal().find("gated delta net") != std::string::npos,
          "context end: trees of more than " + std::to_string(FLYX_MAX_ROWS) + " rows refused only on a gated delta "
          "net" + wide_trees.refusal());
    return;
  }
  auto wide = make(model, backend, false);  // plain decoding past this context's end
  const int n = max_ctx - FLYX_MAX_ROWS, most = max_ctx - n;
  const auto* api = e->api();
  for (const auto& [W, plan] : wide_trees.plans()) {
    const std::string rows = std::to_string(W + 1) + " rows";
    Session ref(wide.get()), t(e.get());
    if (!ref.init(&err) || !t.init(&err)) {
      check(false, "context end, a tree round of " + rows + ": sessions (" + err + ")");
      return;
    }
    const std::vector<int32_t> want = gen(ref, prompt_of(n), W + 1).tokens, first = gen(t, prompt_of(n), 1).tokens;
    if (want.size() != size_t(W) + 1 || first.size() != 1 || first[0] != want[0]) {
      check(false, "context end, a tree round of " + rows + ": plain decoding and the first token");
      return;
    }
    // The prompt's K/V as a checkpoint at its end saves them (snapshot_save: every layer's, from the live caches).
    auto prompt_kv = [&](std::vector<unsigned char>* bytes) {
      uint64_t size = 0;
      if (api->snapshot_bytes(t.seq(), 0, 0, &size) != 0) return false;
      const uint64_t piece = std::max<uint64_t>(4096, (size + 4095) / 4096 * 4096);
      bytes->assign(size_t(piece), 0);
      void* at = bytes->data();
      const flyx_host_pieces dst{&at, 1, 0, piece};
      if (api->snapshot_save(t.seq(), 0, 0, &dst, size) != n) return false;
      bytes->resize(size_t(size));
      return true;
    };
    std::vector<unsigned char> kv_before, kv_after;
    const bool saved = api->checkpoint(t.seq(), 0) == n && prompt_kv(&kv_before);
    std::vector<int32_t> drafts(want.begin() + 1, want.end()), parents(drafts.size());
    for (int i = 0; i < W; ++i) parents[size_t(i)] = i - 1;
    flyx_gen_params g{};
    g.top_p = 1.f;
    g.drafts = drafts.data();
    g.n_drafts = W;
    g.drafts_at = n + 1;
    g.parents = parents.data();
    flyx_round_result r{}, after{};
    const bool ran = api->launch(plan, t.seq(), &g) == 0 && api->launch(plan, t.seq(), &g) == 0 &&
                     api->read(t.seq(), &r) == 0 && api->read(t.seq(), &after) == 0;
    check(ran && r.n_tokens == most && r.n_accepted == most - 1 && r.stopped && r.position == max_ctx &&
              std::equal(r.tokens, r.tokens + most, want.begin() + 1),
          "context end: a tree round of " + rows + " " + std::to_string(most) + " positions before it emits plain "
              "decoding's " + std::to_string(most) + " tokens and stops (" + std::to_string(r.n_tokens) +
              ", position " + std::to_string(r.position) + (ran ? "" : std::string(": ") + api->last_error()) + ")");
    check(ran && after.n_tokens == 0 && after.stopped && after.position == max_ctx,
          "context end:   the tree round in flight after it does nothing");
    check(saved && prompt_kv(&kv_after) && kv_after == kv_before,
          "context end:   the prompt's K/V, every layer's, are the bytes they were before the two rounds (" +
              std::to_string(kv_before.size()) + " bytes)");
  }
}

// A checkpoint kept inside a prefill pass (prefill_snapshot: a multiple of the alignment the pass crosses, not its
// last): the same bytes as a pass that ends there, and restored, the first token a fresh prefill chooses.  Only where
// passes keep a state at a boundary (prefill_align > 1: the chunked GDN recurrence).
void mid_pass_checkpoint(const std::string& model, const std::string& backend, const std::vector<int32_t>& base) {
  auto run_mode = [&](bool spec, const std::string& drafter, const std::string& label) {
    auto e = make(model, backend, spec, drafter, KvFormat::binary16, "", false, 512, 0, false, -1, "exact", -1, 256);
    const auto* api = e->api();
    const int align = e->prefill_align();
    if (align <= 1 || !api->prefill_snapshot) return;
    std::vector<int32_t> p;
    while (int(p.size()) < 3 * align + 5) p.insert(p.end(), base.begin(), base.end());
    const int n = int(p.size()), c = align;  // inside the pass, >= 2*align (128 > kHring) before its end
    auto save = [&](flyx_seq* seq, std::vector<uint8_t>* out) {
      uint64_t bytes = 0;
      if (api->snapshot_bytes(seq, 0, 0, &bytes) != 0) return false;
      out->resize(size_t(std::max<uint64_t>(4096, bytes)));
      void* q = out->data();
      flyx_host_pieces pieces{&q, 1, 0, out->size()};
      return api->snapshot_save(seq, 0, 0, &pieces, bytes) == c && (out->resize(size_t(bytes)), true);
    };
    flyx_gen_params g{};
    g.top_p = 1.f;
    flyx_round_result r{};
    Session fresh(e.get()), whole(e.get()), cut(e.get());
    if (!init_checked(fresh) || !init_checked(whole) || !init_checked(cut)) return;
    bool ok = api->prefill(e->prefill_plan(), fresh.seq(), p.data(), n, &g) == 0 && api->read(fresh.seq(), &r) == 0;
    const int32_t want = r.tokens[0];
    // One pass over the prompt keeping c; a pass that ends at c.
    ok = ok && api->prefill_snapshot(whole.seq(), c) == 0 &&
         api->prefill(e->prefill_plan(), whole.seq(), p.data(), n, nullptr) == 0 && api->checkpoint(whole.seq(), 0) == c;
    ok = ok && api->prefill(e->prefill_plan(), cut.seq(), p.data(), c, nullptr) == 0 && api->checkpoint(cut.seq(), 0) == c;
    std::vector<uint8_t> a, b;
    bool same = false;
    if (!spec) {
      // An intra-pass snapshot at c omits the pass-end pre-head vector (flags = 0), whereas a pass ending at c
      // appends it (H floats, kSnapshotHasHead). Every other header field and every state byte must match bit for bit.
      constexpr size_t kHdr = 40;  // SnapshotHeader: magic(4)+ver(4)+layout(8)+pos(4)+begin(4)+bytes(8)+delta(4)+flags(4)
      const size_t head_bytes = size_t(e->model().desc().hidden) * sizeof(float);
      same = ok && save(whole.seq(), &a) && save(cut.seq(), &b) && a.size() >= kHdr &&
             ((!api->replay_head && a == b) ||
              (api->replay_head && b.size() == a.size() + head_bytes &&
               std::equal(a.begin(), a.begin() + 24, b.begin()) &&
               std::equal(a.begin() + 32, a.begin() + 36, b.begin() + 32) &&
               std::equal(a.begin() + kHdr, a.end(), b.begin() + kHdr)));
    } else {
      // With MTP, whole populated MTP KV[c - 1] from p[c] while cut did not yet; loading whole's mid-pass snapshot
      // into a fresh session and prefilling an edited aligned chunk from c rewrites MTP KV[c - 1] from
      // (ring[c - 1], alt[0]) while keeping MTP KV[2*c - 1] untouched, proving ring_snap preserved hidden[c - 1]
      // past kHring=64 overwrites across all snapshot bytes.
      std::vector<uint8_t> mid;
      std::vector<int32_t> alt(p.begin() + c, p.begin() + 2 * c);
      alt[0] = alt[0] == 1 ? 2 : 1;
      Session dest(e.get());
      auto load_snap = [&](flyx_seq* seq, std::vector<uint8_t>& buf, int32_t anchor) {
        void* q = buf.data();
        flyx_host_pieces pieces{&q, 1, 0, buf.size()};
        return api->snapshot_load(seq, &pieces, buf.size(), anchor) == c;
      };
      auto save1 = [&](flyx_seq* seq, std::vector<uint8_t>* out) {
        uint64_t bytes = 0;
        if (api->snapshot_bytes(seq, 1, 0, &bytes) != 0) return false;
        out->resize(size_t(std::max<uint64_t>(4096, bytes)));
        void* q = out->data();
        flyx_host_pieces pieces{&q, 1, 0, out->size()};
        return api->snapshot_save(seq, 1, 0, &pieces, bytes) == 2 * c && (out->resize(size_t(bytes)), true);
      };
      const bool mtp_ok = ok && init_checked(dest) && save(whole.seq(), &mid) && load_snap(dest.seq(), mid, alt[0]) &&
                          api->restore(cut.seq(), 0, alt[0]) == c &&
                          api->prefill(e->prefill_plan(), dest.seq(), alt.data(), c, nullptr) == 0 &&
                          api->prefill(e->prefill_plan(), cut.seq(), alt.data(), c, nullptr) == 0 &&
                          api->checkpoint(dest.seq(), 1) == 2 * c && api->checkpoint(cut.seq(), 1) == 2 * c;
      same = mtp_ok && save1(dest.seq(), &a) && save1(cut.seq(), &b) && a == b;
    }
    // Restored at c, the rest of the prompt: the first token of the fresh prefill.
    ok = ok && api->restore(whole.seq(), 0, p[size_t(c)]) == c &&
         api->prefill(e->prefill_plan(), whole.seq(), p.data() + c, n - c, &g) == 0 && api->read(whole.seq(), &r) == 0;
    check(ok && same && r.tokens[0] == want,
          "checkpoint inside a prefill pass (" + label + ", at " + std::to_string(c) + " of " + std::to_string(n) +
              "): the bytes of a pass ending there, and restored, the fresh prefill's first token");
  };
  run_mode(false, "", "plain");
  run_mode(true, "mtp", "mtp");
}

// A snapshot a pass keeps lies no further back from the pass end than the session's rings hold its window
// (seq_limits' max_snap_lag: here the MTP layer's ring, past 8 of mtp_window's windows).  One asked for further back,
// in a pass wider than the session was built for (a prefill borrow's), is refused, not dropped (its checkpoint would hold
// the pass end's state); one within it is kept.
void snapshot_lag(const std::string& model, const std::string& backend, const std::vector<int32_t>& base) {
  auto e = make(model, backend, true, "mtp", KvFormat::binary16, "mtp_window=16", false, 512, 0, false, -1, "exact", -1, 64);
  const auto* api = e->api();
  const int align = e->prefill_align();
  if (align <= 1 || !api->prefill_snapshot) return;
  Session s(e.get());
  if (!init_checked(s)) return;
  flyx_seq_limits lim{};
  const bool reported = api->seq_limits && api->seq_limits(s.seq(), 0, &lim) == 0;
  check(reported && lim.max_snap_lag >= e->prefill_chunk() && lim.max_snap_lag < 512,
        "seq_limits: the MTP ring keeps a snapshot's window " + std::to_string(lim.max_snap_lag) + " rows back");
  const int n = std::min(lim.max_rows, (lim.max_snap_lag / align + 2) * align);
  if (n > 512) return;
  std::vector<int32_t> p;
  while (int(p.size()) < n) p.insert(p.end(), base.begin(), base.end());
  p.resize(size_t(n));
  flyx_plan* wide = nullptr;
  bool ok = plan::lower_prefill(api, e->bmodel(), e->model(), n, &wide, /*temporary=*/true) == 0;
  const bool refused = ok && api->prefill_snapshot(s.seq(), 0) == 0 &&
                       api->prefill(wide, s.seq(), p.data(), n, nullptr) != 0 &&
                       std::string(api->last_error()).find("seq_limits") != std::string::npos;
  const int near = (n - 1) / align * align;
  const bool kept = ok && api->prefill_snapshot(s.seq(), near) == 0 &&
                    api->prefill(wide, s.seq(), p.data(), n, nullptr) == 0 && api->checkpoint(s.seq(), 0) == near;
  if (wide) api->plan_free(wide);
  check(refused && kept, "a snapshot " + std::to_string(n) + " rows before a " + std::to_string(n) +
                             "-row pass's end is refused, one " + std::to_string(n - near) + " rows back kept");
}

// Rewinding partway into a committed round must clamp that slot's valid row count so a later prefill + rewind past the
// cut point never replays stale pre-edit GDN rows.
void rewind_prefill_rewind(const std::string& model, const std::string& backend, const std::vector<int32_t>& base) {
  auto e = make(model, backend, true, "mtp", KvFormat::binary16, "", false, 512, 4);
  const auto* api = e->api();
  if (e->widths().empty()) return;
  size_t plan_idx = 0;
  for (size_t i = 0; i < e->widths().size(); ++i)
    if (e->widths()[i] == 4) plan_idx = i;
  if (e->widths()[plan_idx] < 3) return;
  Session s(e.get()), ref(e.get());
  if (!init_checked(s) || !init_checked(ref)) return;
  const std::vector<int32_t> truth = gen(ref, base, 6).tokens;
  if (truth.size() < 5) return;
  flyx_gen_params g{};
  g.top_p = 1.f;
  flyx_round_result r{};
  const int l0 = int(base.size());
  std::vector<int32_t> oracle = base;
  oracle.insert(oracle.end(), truth.begin(), truth.end());
  bool ok = api->prefill(e->prefill_plan(), s.seq(), base.data(), l0, &g) == 0 && api->read(s.seq(), &r) == 0;
  // Force all 4 drafts to match the model's greedy continuation so meta[0] records start=l0, rows=5.
  // The round under s's own decode home (launch_on): ref, of another K/V geometry where s holds the paged K/V slots,
  // published the last one.
  ok = ok && api->set_oracle(s.seq(), oracle.data(), int32_t(oracle.size())) == 0 &&
       launch_on(e.get(), e->round_plan(plan_idx), s, &g) && api->read(s.seq(), &r) == 0 && r.n_tokens == 5;
  // Rewind to l0 + 1 (clamping meta[0].rows from 5 to 1), then prefill 4 different tokens to l0 + 5.
  std::vector<int32_t> alt(4);
  for (int i = 0; i < 4; ++i) alt[size_t(i)] = truth[size_t(i + 1)] == 1 ? 2 : 1;
  const int rw1 = ok ? api->rewind(s.seq(), l0 + 1, alt[0]) : -1;
  ok = ok && rw1 == 1 && api->prefill(e->prefill_plan(), s.seq(), alt.data(), 4, nullptr) == 0;
  // Rewinding to l0 + 3 (inside the old [l0, l0 + 5] span, past the new l0 + 1 clamp) must reset (return 0), not fold.
  const int rw2 = ok ? api->rewind(s.seq(), l0 + 3, alt[2]) : -1;
  check(ok && rw1 == 1 && rw2 == 0,
        "rewind clamps round slot rows so prefill + second rewind past the cut refuses stale GDN replay");
}

// Mixed golden suites also exercise targets without a ModelTree. Check the refusal until the
// target supplies a tree, then run its normal token and draft comparisons automatically.
bool check_cuda_tree_refusal(const std::string& path, const std::string& backend) {
  if (backend != "cuda") return false;
  ModelFile file;
  std::string err;
  interfaces::ModelOptions mo;
  mo.speculative = false;
  mo.drafter = "none";
  if (!file.open(path, &err)) return false;
  auto model = interfaces::open_model(file, mo, &err);
  if (!model || model->model_tree()) return false;
  EngineOptions o;
  o.backend = backend;
  o.max_ctx = 512;
  o.speculative = false;
  o.drafter = "none";
  auto e = std::make_unique<Engine>();
  const bool loaded = e->load(path, o, &err);
  check(!loaded && !e->bmodel() && err.find("requires a ModelTree") != std::string::npos,
        "CUDA refuses a target without a ModelTree: " + err);
  return true;
}

// The tiny Qwen3 (models/llama) with its DSpine drafter from its exact weights, drafting 15 a round: transformers'
// tokens, and its drafts round for round the reference drafter's from transformers' own hidden states at its taps
// (golden_qwen3_dspine.json): its taps and context on an architecture the reference has no model of.
void dspine_qwen3_checks(const std::string& dir, const std::string& backend) {
  std::ifstream f(os::to_path(dir + "/golden_qwen3_dspine.json"), std::ios::binary);
  if (!f) {
    check(false, "dspine on Qwen3: golden_qwen3_dspine.json is missing (make_tiny.py)");
    return;
  }
  const json g = json::parse(f);
  const auto path = dir + "/tiny_qwen3_dspine.flyx";
  if (check_cuda_tree_refusal(path, backend)) return;
  auto e = make(path, backend, true, "dspine", KvFormat::binary16, "draft_weights=exact", false, 512, 15);
  bool tokens = true;
  int same = 0, total = 0;
  for (const auto& c : g["cases"]) {
    const auto prompt = c["prompt"].get<std::vector<int32_t>>(), want = c["tokens"].get<std::vector<int32_t>>();
    Session s(e.get());
    if (!init_checked(s)) return;
    std::vector<flyx_round_result> trace;
    tokens = tokens && gen(s, prompt, int(want.size()), &trace).tokens == want;
    int sm = 0, tt = 0;
    drafts_equal(trace, c["rounds"], &sm, &tt);
    same += sm, total += tt;
  }
  check(tokens, "dspine on Qwen3: transformers' tokens");
  check(total > 0 && same * 10 >= total * 9, "  its drafts the reference's from transformers' hidden states (" +
                                                 std::to_string(same) + " / " + std::to_string(total) + ")");
}

// DSpark (DeepSeek's block drafter, models/drafters/dflash2.h: plain layers, every row of its block a draft, a Markov
// head as the selector without a gate).  On the tiny Qwen3.5 with one in its file: at its block (7 drafts) its drafts
// are the reference's and its tokens plain decoding's, with the reference's oracle drafts its rounds accept as many,
// and chosen every round the tokens again.  On the tiny Qwen3 with one in a drafter file of its own: plain decoding's
// tokens.
void dspark_checks(const std::string& dir, const std::string& backend) {
  const std::string model = dir + "/tiny_dspark.flyx";
  std::ifstream f(os::to_path(dir + "/golden_dspark.json"), std::ios::binary);
  if (!f || !std::filesystem::exists(os::to_path(model))) {
    check(false, "dspark: tiny_dspark.flyx and golden_dspark.json are missing (make_tiny.py)");
    return;
  }
  const json g = json::parse(f);
  auto fixed = make(model, backend, true, "dspark", KvFormat::binary16, "", false, 512, 7);
  auto chosen = make(model, backend, true, "dspark", KvFormat::binary16, "", false, 512, -1);
  bool tokens = true, oracle_n = true, chosen_tokens = true;
  int same = 0, total = 0;
  for (const auto& c : g["cases"]) {
    const auto prompt = c["prompt"].get<std::vector<int32_t>>();
    const auto want = c["tokens"].get<std::vector<int32_t>>();
    const int n = int(want.size());
    Session s(fixed.get()), so(fixed.get()), sc(chosen.get());
    if (!init_checked(s) || !init_checked(so) || !init_checked(sc)) return;
    std::vector<flyx_round_result> trace;
    tokens = tokens && gen(s, prompt, n, &trace).tokens == want;
    int sm = 0, tt = 0;
    drafts_equal(trace, c["rounds"], &sm, &tt);
    same += sm, total += tt;
    const auto oracle = c["oracle"].get<std::vector<int32_t>>();
    fixed->api()->set_oracle(so.seq(), oracle.data(), static_cast<int32_t>(oracle.size()));
    std::vector<flyx_round_result> otrace;
    tokens = tokens && gen(so, prompt, n, &otrace).tokens == want;
    fixed->api()->set_oracle(so.seq(), nullptr, 0);
    const auto want_n = c["oracle_n"].get<std::vector<int>>();
    for (size_t i = 1; i < otrace.size() && i - 1 < want_n.size(); ++i)
      oracle_n = oracle_n && otrace[i].n_accepted == want_n[i - 1];
    chosen_tokens = chosen_tokens && gen(sc, prompt, n).tokens == want;
  }
  check(tokens, "dspark: drafting 7 a round (its block, the anchor's row too) gives the reference's tokens");
  check(total > 0 && same * 10 >= total * 9,
        "  its drafts are the reference's (" + std::to_string(same) + " / " + std::to_string(total) + ")");
  check(oracle_n, "  with oracle drafts its rounds accept as many as the reference's (long runs, rollback)");
  check(chosen_tokens, "  chosen every round: the reference's tokens");
  if (backend == "cuda" && g["cases"].size() >= 2) {
    // Two sessions' rounds batched: a block without convolutions drafts each chain alone (DFlashBlock::groups), so
    // each gets what it gets alone, and the batch holds no grouped buffers for it.
    batch_rounds(fixed.get(), {g["cases"][0]["prompt"].get<std::vector<int32_t>>(),
                               g["cases"][1]["prompt"].get<std::vector<int32_t>>()},
                 {0, 0}, "  rounds of two sessions batched, each chain alone", 7);
  }
  {  // Seeded sampling: drafts coupled to the target's noise (ops::coupled_draft_score) change only how many are
     // accepted, never the tokens; and with draft trees (the walk's chain as their trunk) the tokens are the same.
    auto none = make(model, backend, false);
    auto trees = make(model, backend, true, "dspark", KvFormat::binary16, "", false, 512, -1, true);
    SamplingParams sampled;
    sampled.temperature = 0.8f;
    sampled.seed = 7;
    bool same_sampled = true, same_trees = true;
    int accepted = 0, drafts = 0;
    for (const auto& c : g["cases"]) {
      const auto prompt = c["prompt"].get<std::vector<int32_t>>();
      const auto want = c["tokens"].get<std::vector<int32_t>>();
      Session a(none.get()), b(fixed.get()), t(trees.get()), ts(trees.get());
      if (!init_checked(a) || !init_checked(b) || !init_checked(t) || !init_checked(ts)) return;
      const auto want_sampled = gen(a, prompt, 40, nullptr, sampled).tokens;
      std::vector<flyx_round_result> trace;
      same_sampled = same_sampled && gen(b, prompt, 40, &trace, sampled).tokens == want_sampled;
      for (size_t i = 1; i < trace.size(); ++i) accepted += trace[i].n_accepted, drafts += trace[i].n_drafts;
      same_trees = same_trees && gen(t, prompt, int(want.size())).tokens == want &&
                   gen(ts, prompt, 40, nullptr, sampled).tokens == want_sampled;
    }
    check(same_sampled, "  sampled (T 0.8, seeded), drafts coupled to its noise: plain decoding's tokens (" +
                            std::to_string(accepted) + " of " + std::to_string(drafts) + " drafts accepted)");
    check(same_trees, "  with draft trees, greedy and sampled: the same tokens");
  }
  if (backend == "cuda") {  // the generic regions (gate 2): fusion=0 drafts what the fused rounds draft, round for round
    auto generic = make(model, backend, true, "dspark", KvFormat::binary16, "fusion=0", false, 512, 7);
    bool same_generic = true;
    int rounds = 0;
    for (const auto& c : g["cases"]) {
      const auto prompt = c["prompt"].get<std::vector<int32_t>>();
      const auto want = c["tokens"].get<std::vector<int32_t>>();
      Session s(fixed.get()), u(generic.get());
      if (!init_checked(s) || !init_checked(u)) return;
      std::vector<flyx_round_result> fused_trace, generic_trace;
      same_generic = same_generic && gen(s, prompt, int(want.size()), &fused_trace).tokens == want &&
                     gen(u, prompt, int(want.size()), &generic_trace).tokens == want &&
                     fused_trace.size() == generic_trace.size();
      for (size_t i = 1; same_generic && i < fused_trace.size(); ++i, ++rounds) {
        const flyx_round_result &x = fused_trace[i], &y = generic_trace[i];
        same_generic = x.n_drafts == y.n_drafts && std::equal(x.drafts, x.drafts + x.n_drafts, y.drafts);
      }
    }
    check(same_generic && rounds > 0, "  fusion=0: the fused rounds' drafts, round for round (" +
                                          std::to_string(rounds) + " rounds), and the reference's tokens");
  }
  if (backend == "cuda") {  // its projections Q8_0 beside the bf16 target by default; draft_weights=exact: bf16
    auto exact = make(model, backend, true, "dspark", KvFormat::binary16, "draft_weights=exact", false, 512, 7);
    bool same_exact = true;
    int accepted = 0;
    for (const auto& c : g["cases"]) {
      const auto prompt = c["prompt"].get<std::vector<int32_t>>();
      const auto want = c["tokens"].get<std::vector<int32_t>>();
      Session s(exact.get());
      if (!init_checked(s)) return;
      std::vector<flyx_round_result> trace;
      same_exact = same_exact && gen(s, prompt, int(want.size()), &trace).tokens == want;
      for (size_t i = 1; i < trace.size(); ++i) accepted += trace[i].n_accepted;
    }
    check(same_exact && accepted > 0,
          "  draft_weights=exact (a bf16 drafter, not its default Q8_0): the reference's tokens (" +
              std::to_string(accepted) + " drafts accepted)");
  }

  // The tiny Qwen3 (models/llama) with a DSpark drafter file beside it: its taps, context and rounds.
  const std::string qwen3 = dir + "/tiny_qwen3.flyx", drafter = dir + "/tiny_dspark_qwen3.flyx";
  if (check_cuda_tree_refusal(qwen3, backend)) return;
  auto plain = make(qwen3, backend, false);
  EngineOptions o;
  o.backend = backend;
  o.speculative = true;
  o.drafter = "dspark";
  o.drafter_files = {drafter};
  o.lookup = false;
  o.kv = FLYX_KV_16;
  o.max_ctx = 512;
  o.prefill_chunk = 16;
  o.width = -1;
  Engine e;
  std::string err;
  if (!e.load(qwen3, o, &err)) {
    check(false, "dspark on Qwen3: load: " + err);
    return;
  }
  bool q3 = true;
  int drafted = 0;
  std::ifstream fq(os::to_path(dir + "/golden_qwen3.json"), std::ios::binary);
  const json gq = json::parse(fq);
  for (const auto& c : gq["cases"]) {
    const auto prompt = c["prompt"].get<std::vector<int32_t>>();
    Session a(plain.get()), b(&e);
    if (!init_checked(a) || !init_checked(b)) return;
    std::vector<flyx_round_result> trace;
    q3 = q3 && gen(a, prompt, 32).tokens == gen(b, prompt, 32, &trace).tokens;
    for (const auto& r : trace) drafted += r.n_drafts > 0;
  }
  check(q3 && drafted > 0, "dspark on Qwen3 from a drafter file: plain decoding's tokens (" + std::to_string(drafted) +
                               " drafted rounds)");
}

// A DFlash2 drafter whose block (8) is less than a round's rows: its chains of 15 drafts come from a wider block (the
// backends' wide block, width + 1 mask rows in one pass), at a fixed width and chosen every round; either way the
// tokens are plain decoding's.
void wide_block(const std::string& model, const std::string& backend,
                const std::vector<std::vector<int32_t>>& prompts) {
  if (!std::filesystem::exists(os::to_path(model))) {
    check(false, "wide block: " + model + " is missing (make_tiny.py)");
    return;
  }
  auto plain = make(model, backend, false);
  auto fixed = make(model, backend, true, g_block, KvFormat::binary16, "", false, 512, FLYX_MAX_ROWS - 1);
  auto chosen = make(model, backend, true, g_block, KvFormat::binary16, "", false, 512, -1);
  const auto& w = chosen->widths();
  check(std::find(w.begin(), w.end(), FLYX_MAX_ROWS - 1) != w.end(),
        "wide block: DFlash2 rounds of 15 drafts from a block of 8 among the chosen widths");
  constexpr int kTokens = 48;
  bool same = true;
  int wide = 0;
  for (const auto& p : prompts) {
    Session a(plain.get()), b(fixed.get()), c(chosen.get());
    if (!init_checked(a) || !init_checked(b) || !init_checked(c)) return;
    std::vector<flyx_round_result> trace;
    const auto ref = gen(a, p, kTokens).tokens;
    same = same && gen(b, p, kTokens, &trace).tokens == ref && gen(c, p, kTokens).tokens == ref;
    for (const auto& r : trace) wide += r.n_drafts == FLYX_MAX_ROWS - 1;
  }
  check(same && wide > 0, "wide block: DFlash2 chains of 15 drafts (" + std::to_string(wide) +
                              " rounds), fixed and chosen every round, give plain decoding's tokens");
}

// Wide lookup rounds (the backend option wide=1: up to FLYX_MAX_WIDE_ROWS rows, every row a 16-row round's bits):
// rounds of 31, 47 and 63 given drafts, plain decoding's own continuation so that every row is accepted, give its
// tokens; so do drafts that go wrong part way, rejected there (wide_lookup_walk).  An NVFP4 model takes the 17..64-row
// GEMMs, a bf16 one 16 rows at a time.
// `plain`: the engine whose plain decoding they are held to; `wide`: one with wide rows (wide=1) and lookup rounds.
void wide_rounds_of(Engine* plain, Engine* wide, const std::vector<int32_t>& prompt, const std::string& what) {
  const std::vector<size_t> ks = wide_lookup_plans(*wide);
  check(ks.size() == plan::wide_given_widths().size(), what + ": lookup rounds of 31, 47 and 63 drafts lowered");
  if (ks.empty()) return;
  constexpr int kTokens = 320;
  Session sp(plain);
  if (!init_checked(sp)) return;
  const std::vector<int32_t> ref = gen(sp, prompt, kTokens).tokens;
  Session s(wide);
  if (!init_checked(s)) return;
  gen(s, prompt, 1);  // the prompt and ref[0], the next round's anchor
  const WideWalk walk = wide_lookup_walk(*wide, s, prompt, ref);
  if (!walk.launched) {
    check(false, what + ": launch and read");
    return;
  }
  check(walk.same && walk.rounds >= 4 && walk.longest == FLYX_MAX_WIDE_ROWS - 1 && walk.cut > 0,
        what + ": " + std::to_string(walk.rounds) + " rounds of 31 to 63 drafts give plain decoding's tokens" +
            (walk.same ? "" : " (NOT: they differ at " + std::to_string(walk.at) + ")") + " (" +
            std::to_string(walk.at) + " of them; " + std::to_string(walk.longest) + " accepted at most, " +
            std::to_string(walk.cut) + " cut at a wrong draft)");
}

// Rounds behind a lookup round not yet read: a chain of given drafts, plain decoding's own continuation whole or with a
// wrong draft at another place each time, the first and the last ones among them (the round behind begins wherever the
// accept leaves the sequence), then a round of `behind` launched before it is read, over and over, give plain
// decoding's tokens.
void behind_given_chains(Engine* e, const std::vector<int32_t>& prompt, const std::vector<int32_t>& ref,
                         const SamplingParams& sp, size_t given, size_t behind, const std::string& what) {
  const int w = e->lookup_widths()[given];
  const auto* api = e->api();
  Session s(e);
  if (!init_checked(s)) return;
  GenerateRequest rq;
  rq.prompt = prompt;
  rq.max_new_tokens = 1;
  rq.ignore_eos = true;
  rq.sampling = sp;
  GenerateResult first;
  std::string why;
  std::vector<int32_t> got;
  const TextSink collect = [&](std::string_view, const int32_t* t, int n) {
    got.insert(got.end(), t, t + n);
    return true;
  };
  bool ok = generate(s, rq, collect, &first, &why) == 0;
  flyx_gen_params g{};
  g.temperature = sp.temperature;
  g.top_p = sp.top_p;
  g.top_k = sp.top_k;
  g.seed = sp.seed;
  const auto read = [&](int* accepted) {
    flyx_round_result r{};
    if (api->read(s.seq(), &r) != 0) return false;
    got.insert(got.end(), r.tokens, r.tokens + r.n_tokens);
    *accepted = r.n_accepted;
    return true;
  };
  std::vector<int> places = {w, 0};  // the drafts before the wrong one (w: none is)
  if (w < FLYX_MAX_ROWS) {
    for (int at = 1; at < w; ++at) places.push_back(at);
  } else {  // few chains fit: both sides of a launch's rows, then the rest
    places.insert(places.end(), {FLYX_MAX_ROWS - 1, FLYX_MAX_ROWS, 1, w - 1, w / 2});
  }
  int pairs = 0, as_given = 0;
  for (; ok && got.size() + size_t(w) + FLYX_MAX_ROWS + 1 <= ref.size(); ++pairs) {
    std::vector<int32_t> drafts(ref.begin() + long(got.size()), ref.begin() + long(got.size()) + w);
    const int right = places[size_t(pairs) % places.size()];
    if (right < w) drafts[size_t(right)] = (drafts[size_t(right)] + 1) % e->model().desc().vocab;
    flyx_gen_params chain = g;
    chain.drafts = drafts.data();
    chain.n_drafts = w;
    chain.drafts_at = static_cast<int32_t>(prompt.size() + got.size());
    int accepted = 0, drafted = 0;
    ok = launch_on(e, e->lookup_plan(given), s, &chain, &why) && launch_on(e, e->round_plan(behind), s, &g, &why);
    if (ok && !(read(&accepted) && read(&drafted))) ok = false, why = api->last_error();
    as_given += ok && accepted == right;
  }
  const std::vector<int32_t> want(ref.begin(), ref.begin() + long(std::min(got.size(), ref.size())));
  const int least = w < FLYX_MAX_ROWS ? int(places.size()) : 3;  // every place; of a wide one the first three
  check(ok && pairs >= least && as_given == pairs && got == want,
        what + ": " + std::to_string(pairs) + " rounds of " + std::to_string(w) + " given drafts, a round of " +
            std::to_string(e->widths()[behind]) + " drafts behind each: plain decoding's tokens, " +
            std::to_string(as_given) + " accepted as given (" + (ok ? first_difference(got, want) : why) + ")");
}

// Whether a wide round leaves each of its rows' logits in the session, as the model the engine opened says: CUDA's
// head scores such a round's rows at once where every head of the model is GGML blocks with inputs in 8 bits
// (FLYX_ACT_Q8) kept packed (the backend's default, blocks=packed), and 16 rows at a time otherwise, the session's
// logits then the last 16 rows'.
bool wide_round_keeps_logits(const flyx_model_desc& d) {
  bool heads = false;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_HEAD) continue;
    if (d.weights[d.blocks[i].head.w].activations != FLYX_ACT_Q8) return false;
    heads = true;
  }
  return heads;
}

// Numerics class R on wide lookup rounds' own rows, of a model whose wide rounds leave their logits
// (wide_round_keeps_logits): rounds of 31, of 47 and of 63 given drafts, each width one round after another over plain
// decoding's own continuation of the prompt, give plain decoding's tokens, and each round's first FLYX_MAX_ROWS rows
// (the rows the ABI's logits reads) the logits of plain decoding's rounds at those rows' positions, bit for bit.  The
// rounds after a wide one do not show its last layer's MLP (they read the K/V, written before it; a model of one
// layer: no MLP at all): the round's own logits do.
void wide_round_logits(Engine* plain, Engine* wide, const std::vector<int32_t>& prompt, const std::string& what) {
  constexpr int kTokens = 320;  // as wide_rounds_of walks
  const size_t vocab = size_t(plain->model().desc().vocab);
  flyx_gen_params g{};
  g.top_p = 1.f;
  flyx_round_result r{};
  std::string why;
  // Plain decoding: ref[0] the prompt's choice, then a token a round; round i's logits at alone[i * vocab].
  Session sp(plain);
  if (!init_checked(sp)) return;
  std::vector<int32_t> ref = gen(sp, prompt, 1).tokens;
  std::vector<float> alone(size_t(kTokens) * vocab), row(vocab);
  bool ok = ref.size() == 1;
  for (int i = 0; ok && i < kTokens; ++i) {
    ok = launch_on(plain, plain->round_plan(0), sp, &g, &why);
    if (!ok) break;
    ok = plain->api()->read(sp.seq(), &r) == 0 && r.n_tokens == 1 &&
         plain->api()->logits(sp.seq(), 0, alone.data() + size_t(i) * vocab) == 0;
    if (ok) ref.push_back(r.tokens[0]);
    else why = plain->api()->last_error();
  }
  if (!ok) {
    check(false, what + ": plain decoding's rounds and their logits: launch and read (" + why + ")");
    return;
  }
  for (size_t k : wide_lookup_plans(*wide)) {
    const int w = wide->lookup_widths()[k];
    Session s(wide);
    if (!init_checked(s)) return;
    gen(s, prompt, 1);  // the prompt and ref[0], the first round's anchor
    bool read = true, tokens = true;
    int rounds = 0, rows = 0, same = 0;
    // A round at ref[at]: its drafts ref[at + 1 .. at + w], its tokens those and ref[at + w + 1], the next round's
    // anchor; its row j takes ref[at + j], as plain decoding's round at + j.
    for (int at = 0; read && tokens && at + w + 1 <= kTokens; at += w + 1, ++rounds) {
      flyx_gen_params given = g;
      given.drafts = ref.data() + at + 1;
      given.n_drafts = w;
      given.drafts_at = static_cast<int32_t>(prompt.size()) + at + 1;
      read = launch_on(wide, wide->lookup_plan(k), s, &given, &why);
      if (read && wide->api()->read(s.seq(), &r) != 0) {
        read = false;
        why = wide->api()->last_error();
      }
      tokens = read && r.n_accepted == w && r.n_tokens == w + 1 &&
               std::equal(r.tokens, r.tokens + r.n_tokens, ref.begin() + at + 1);
      for (int j = 0; tokens && j < FLYX_MAX_ROWS; ++j, ++rows)
        same += wide->api()->logits(s.seq(), j, row.data()) == 0 &&
                std::memcmp(row.data(), alone.data() + size_t(at + j) * vocab, vocab * sizeof(float)) == 0;
    }
    check(read && tokens && rounds > 0 && same == rows,
          what + ": " + std::to_string(rounds) + " rounds of " + std::to_string(w + 1) +
              " rows give plain decoding's tokens, and the first " + std::to_string(FLYX_MAX_ROWS) +
              " rows of each plain decoding's logits bit for bit (" + std::to_string(same) + " of " +
              std::to_string(rows) + " rows)" + (read ? "" : " (NOT: launch and read " + why + ")") +
              (!read || tokens ? "" : " (NOT the tokens: " + std::to_string(r.n_accepted) + " drafts accepted)"));
  }
}

void wide_rounds(const std::string& model, const std::string& backend, const std::vector<int32_t>& prompt) {
  auto plain = make(model, backend, false);
  auto wide = make(model, backend, true, "none", KvFormat::binary16, "wide=1", true);  // lookup rounds only
  wide_rounds_of(plain.get(), wide.get(), prompt, "wide rounds");
  if (wide_round_keeps_logits(wide->model().desc())) wide_round_logits(plain.get(), wide.get(), prompt, "wide rounds");
}

flyx_graph_stats graph_stats(Engine* e, Session& s);

// Strata's copies in host memory read through the copy ring a chunk of the scan's splits at a time
// (runtime/tiers.cpp copy_chunks, strata_copy_chunks=16): at 21,000 to 29,600 positions in chunks of up to 16,384,
// two to four a copy, staged ahead by DMA (and by the stage kernel: stage_dma=0), copied on the attention's stream
// (stage_ahead=0), in 64 KiB pieces, in chunks of half the ring, plain decoding and each drafter's rows, and two
// sessions' rounds batched; and whole copies (strata_copy_chunks=1), asked for and as the default chooses (here,
// where the ring's chunks take no less than whole copies).  Each session decodes, takes an edited prompt that keeps
// the first 21,000 tokens (a rewind below the positions its round graphs were made for: they are made again), then
// one that runs on past 29,000 (past their 4,096 positions: made again, at four chunks).  Every one gives the
// tokens of the same engine with every copy on the GPU, whose scan reads the whole copies; the chunks' rounds hold
// graphs of more nodes than whole copies' (their scans and copies a chunk: the chunks ran).  And wide lookup rounds
// (wide=1: a copy staged once for all of a round's rows, flyx_bmodel::wide_round) the tokens of that engine's plain
// decoding.
void copy_ring_rounds(const std::string& model, const std::string& backend, const std::vector<int32_t>& seed) {
  if (backend != "cuda") return;
  constexpr int kCtx = 32768, kChunk = 512, kN = 40, kFirst = 24000, kKept = 21000, kLast = 29600;
  const std::string narrow = "strata_denom=8,strata_least=1";
  std::vector<int32_t> first;
  for (int i = 0; int(first.size()) < kFirst; ++i)
    for (int32_t t : seed)
      if (int(first.size()) < kFirst) first.push_back((t + 7 * i) % 300);
  std::vector<int32_t> edited(first.begin(), first.begin() + kKept);
  for (int i = 0; i < 300; ++i) edited.push_back((seed[size_t(i) % seed.size()] + 3 * i + 1) % 300);
  auto engine = [&](bool spec, const std::string& drafter, const std::string& options, int copy_gpu) {
    return make(model, backend, spec, drafter, KvFormat::binary16, narrow + (options.empty() ? "" : "," + options), false, kCtx,
                kReferenceWidth, false, 0, "strata", copy_gpu, kChunk);
  };
  struct Run {
    std::vector<int32_t> tokens;
    int reused = -1;
    flyx_graph_stats graphs{};  // the session's at its end: the graphs of the last request's rounds
  };
  // A session's three requests: the first prompt, the edited one, the edited one and its reply run on past kLast.
  auto three = [&](Engine* e) {
    Run out;
    Session s(e);
    if (!init_checked(s)) return out;
    const auto a = gen(s, first, kN);
    const auto b = gen(s, edited, kN);
    std::vector<int32_t> longer = edited;
    longer.insert(longer.end(), b.tokens.begin(), b.tokens.end());
    for (int i = 0; int(longer.size()) < kLast; ++i) longer.push_back(first[size_t(i) % first.size()]);
    const auto c = gen(s, longer, kN);
    out.tokens = a.tokens;
    out.tokens.insert(out.tokens.end(), b.tokens.begin(), b.tokens.end());
    out.tokens.insert(out.tokens.end(), c.tokens.begin(), c.tokens.end());
    out.reused = b.usage.reused_tokens;
    out.graphs = graph_stats(e, s);
    return out;
  };
  auto gpu = engine(false, "", "", -1);
  check(gpu->kv_layout().device_positions == 0 && gpu->kv_layout().copy_host == 0,
        "copy ring: the reference's K/V in host memory, its copies on the GPU");
  // (A model with recurrent layers takes the edited prompt from its checkpoint before position kKept, or prefills it
  // whole: either way its rounds' prefix goes back below the one their graphs were made for.)
  const Run want = three(gpu.get());
  check(want.tokens.size() == size_t(3 * kN) && want.reused <= kKept,
        "copy ring: the reference decodes, the edited prompt reusing " + std::to_string(want.reused) + " tokens");
  // Whole copies first: the graphs the chunks' rounds hold are more than theirs.
  const std::string chunked = "strata_copy_chunks=16";
  auto hosted_whole = engine(false, "", "strata_copy_chunks=1", 0);
  const Run whole = three(hosted_whole.get());
  check(hosted_whole->kv_layout().copy_host > 0 && whole.tokens == want.tokens && whole.graphs.held > 0,
        "copy ring, whole copies (strata_copy_chunks=1): every copy in host memory, the tokens of the copies on the "
        "GPU");
  hosted_whole.reset();
  const struct {
    const char* what;
    bool spec;
    std::string drafter, options;
    int graphs;  // against whole copies' graphs: 1 more (the chunks ran), 0 the same, -1 not compared
  } cases[] = {
      {"plain decoding", false, "", chunked, 1},
      {"staged by the stage kernel (stage_dma=0)", false, "", chunked + ",stage_dma=0", 1},
      {"copied on the attention's stream (stage_ahead=0)", false, "", chunked + ",stage_ahead=0", -1},
      {"MTP's rows", true, "mtp", chunked, -1},
      {"the block drafter's rows", true, g_block, chunked, -1},
      {"as the default chooses (whole copies here)", false, "", "", 0},
      {"in pieces of 64 KiB (copy_dma_us=1)", false, "", chunked + ",copy_dma_us=1", 1},
      {"wide chunks (copy_lead=2)", false, "", chunked + ",copy_lead=2", -1},
  };
  for (const auto& c : cases) {
    auto hosted = engine(c.spec, c.drafter, c.options, 0);
    const int copies = hosted->kv_layout().copy_host;
    const Run got = three(hosted.get());
    const bool held = c.graphs < 0 || (c.graphs > 0 ? got.graphs.held > whole.graphs.held
                                                    : got.graphs.held == whole.graphs.held);
    check(copies > 0 && got.tokens == want.tokens && held,
          std::string("copy ring, ") + c.what + ": every copy in host memory (" + std::to_string(copies) +
              "), the tokens of the copies on the GPU, graphs holding " + std::to_string(got.graphs.held) +
              " bytes (whole copies' " + std::to_string(whole.graphs.held) + ")");
  }
  {  // two sessions' rounds batched: each chunk copied on the batch's stream
    auto hosted = engine(false, "", chunked, 0);
    std::vector<int32_t> other = first;
    other[0] = (other[0] + 5) % 300;
    std::vector<size_t> plain_round;
    for (size_t i = 0; i < hosted->widths().size() && plain_round.empty(); ++i)
      if (hosted->widths()[i] == 0) plain_round.push_back(i);
    if (!plain_round.empty())
      batch_rounds(hosted.get(), {first, other}, {plain_round[0], plain_round[0]},
                   "copy ring: two sessions' rounds batched, every copy in host memory");
  }
  {  // wide lookup rounds, their copies staged once for all of a round's rows
    auto wide = make(model, backend, true, "none", KvFormat::binary16, narrow + ",wide=1", true, kCtx, kReferenceWidth, false, 0,
                     "strata", 0, kChunk);
    wide_rounds_of(gpu.get(), wide.get(), first, "copy ring, wide rounds of copies in host memory");
  }
}

// K/V caches in host memory: with every position there, the reference's tokens, plain and with each
// drafter, binary16 and fp8 alike; with the GPU's part ending inside the prompt, or inside the decoded tokens, the
// tokens of a context wholly on the GPU.  The tiny model's rows are 128 bytes, so the 2 MB the driver maps at least
// make a GPU part of 16,384 positions.
void kv_in_host_memory(const std::string& model, const std::string& backend, const std::vector<int32_t>& prompt,
                       const std::vector<int32_t>& want) {
  const int N = static_cast<int>(want.size());
  std::string err;
  auto tokens = [&](Engine* e, const std::vector<int32_t>& p, int n) {
    Session s(e);
    if (!s.init(&err)) return std::vector<int32_t>{-1, -1};
    return gen(s, p, n).tokens;
  };
  {
    auto plain = make(model, backend, false, "", KvFormat::binary16, "", false, 512, kReferenceWidth, false, 0);
    auto spec = make(model, backend, true, g_block, KvFormat::binary16, "", false, 512, kReferenceWidth, false, 0);
    auto mtp = make(model, backend, true, "mtp", KvFormat::binary16, backend == "cuda" ? "draft_weights=exact" : "", false, 512,
                    kReferenceWidth, false, 0);
    check(backend != "cuda" || (plain->kv_layout().device_positions == 0 && plain->kv_layout().max_ctx == 512),
          "K/V all in host memory: placed so (" + std::to_string(plain->kv_layout().device_positions) + " on the GPU)");
    // The K/V's host memory is mapped for the device alone, which no process memory figure counts: the engine says
    // how much of a session's host memory that is, and how much its sessions hold of it now (ABI 39).
    const plan::Budget& b = plain->budget();
    check(backend != "cuda" || (b.session_host_mapped > 0 && b.session_host_mapped <= b.session_host_bytes),
          "K/V all in host memory: " + std::to_string(b.session_host_mapped) + " of the session's " +
              std::to_string(b.session_host_bytes) + " host bytes mapped for the device alone");
    {
      Session held(plain.get());
      check(held.init(&err) && plain->host_mapped_in_use() == b.session_host_mapped,
            "K/V all in host memory: a session holds its mapped host memory");
    }
    check(plain->host_mapped_in_use() == 0, "K/V all in host memory: given back with the session");
    check(tokens(plain.get(), prompt, N) == want && tokens(spec.get(), prompt, N) == want &&
              tokens(mtp.get(), prompt, N) == want,
          "K/V all in host memory: the reference's tokens, plain, DFlash2 and MTP");
    snapshot_through_host(spec.get(), plain.get(), prompt, "snapshot, K/V in host memory", backend == "cpu_ref");
    auto gpu8 = make(model, backend, false, "", KvFormat::fp8);
    auto plain8 = make(model, backend, false, "", KvFormat::fp8, "", false, 512, kReferenceWidth, false, 0);
    auto spec8 = make(model, backend, true, g_block, KvFormat::fp8, "", false, 512, kReferenceWidth, false, 0);
    const auto t8 = tokens(gpu8.get(), prompt, N);
    check(tokens(plain8.get(), prompt, N) == t8 && tokens(spec8.get(), prompt, N) == t8,
          "K/V all in host memory, fp8: the GPU's tokens, plain and DFlash2");
    auto gpu4 = make(model, backend, false, "", KvFormat::nvfp4);
    auto plain4 = make(model, backend, false, "", KvFormat::nvfp4, "", false, 512, kReferenceWidth, false, 0);
    auto spec4 = make(model, backend, true, g_block, KvFormat::nvfp4, "", false, 512, kReferenceWidth, false, 0);
    const auto t4 = tokens(gpu4.get(), prompt, N);
    check(tokens(plain4.get(), prompt, N) == t4 && tokens(spec4.get(), prompt, N) == t4,
          "K/V all in host memory, nvfp4: the GPU's tokens, plain and " + block_label());
  }
  if (backend != "cuda") return;  // the reference backend places nothing
  const int ctx = 20480;
  auto gpu = make(model, backend, false, "", KvFormat::binary16, "", false, ctx);
  auto plain = make(model, backend, false, "", KvFormat::binary16, "", false, ctx, kReferenceWidth, false, 16384);
  auto spec = make(model, backend, true, g_block, KvFormat::binary16, "", false, ctx, kReferenceWidth, false, 16384);
  // The copies to the staging right before each attention, not beside the layers before it: the same tokens.
  auto inline_copies = make(model, backend, false, "", KvFormat::binary16, "stage_ahead=0", false, ctx, kReferenceWidth, false, 16384);
  const int at = plain->kv_layout().device_positions;
  check(at == 16384 && gpu->kv_layout().device_positions >= ctx,
        "K/V past 16,384 positions in host memory: placed so (" + std::to_string(at) + ")");
  const plan::Budget& part = plain->budget();
  check(gpu->budget().session_host_mapped == 0 && part.session_host_mapped > 0 &&
            part.session_host_mapped <= part.session_host_bytes,
        "K/V past 16,384 positions: its host part mapped for the device alone, none with all on the GPU");
  // One session each: the second prompt reuses the first's tokens and prefills across the boundary.
  auto two_prompts = [&](Engine* e) {
    Session s(e);
    std::vector<std::vector<int32_t>> out;
    if (!s.init(&err)) return out;
    for (int len : {at - 24, at + 40}) {
      std::vector<int32_t> p;
      for (int i = 0; i < len; ++i) p.push_back(prompt[size_t(i) % prompt.size()]);
      out.push_back(gen(s, p, 48).tokens);
    }
    return out;
  };
  const auto t = two_prompts(gpu.get()), tp = two_prompts(plain.get()), ts = two_prompts(spec.get());
  const auto ti = two_prompts(inline_copies.get());
  for (size_t i = 0; i < 2; ++i)
    check(t.size() == 2 && t[i].size() == 48 && tp.size() == 2 && tp[i] == t[i] && ts.size() == 2 && ts[i] == t[i] &&
              ti.size() == 2 && ti[i] == t[i],
          std::string("K/V's GPU part ending inside the ") + (i == 0 ? "decoded tokens" : "prompt") +
              ": the GPU's tokens, plain, DFlash2 and with the copies inline");
  {  // NVFP4 with host tiers: exact matches device-only NVFP4 across the boundary, and auto switches to Strata
     // past the device part while keeping speculation bit-identical to plain decoding (Gate 4).
    auto gpu4 = make(model, backend, false, "", KvFormat::nvfp4, "", false, ctx);
    auto exact4 = make(model, backend, false, "", KvFormat::nvfp4, "", false, ctx, kReferenceWidth, false, 16384);
    auto spec_exact4 = make(model, backend, true, g_block, KvFormat::nvfp4, "", false, ctx, kReferenceWidth, false,
                            16384);
    auto auto4 = make(model, backend, false, "", KvFormat::nvfp4, "", false, ctx, kReferenceWidth, false, 16384,
                      "auto");
    auto spec_auto4 = make(model, backend, true, g_block, KvFormat::nvfp4, "", false, ctx, kReferenceWidth, false,
                           16384, "auto");
    const auto t4 = two_prompts(gpu4.get()), te4 = two_prompts(exact4.get()), tse4 = two_prompts(spec_exact4.get());
    const auto ta4 = two_prompts(auto4.get()), tsa4 = two_prompts(spec_auto4.get());
    for (size_t i = 0; i < 2; ++i) {
      check(t4.size() == 2 && t4[i].size() == 48 && te4.size() == 2 && te4[i] == t4[i] && tse4.size() == 2 &&
                tse4[i] == t4[i],
            std::string("K/V nvfp4 + exact with host tiers (") + (i == 0 ? "decoded tokens" : "prompt") +
                "): matches device-only nvfp4");
      check(ta4.size() == 2 && ta4[i].size() == 48 && tsa4.size() == 2 && tsa4[i] == ta4[i],
            std::string("K/V nvfp4 + auto with host tiers (") + (i == 0 ? "decoded tokens" : "prompt") +
                "): drafted rounds match plain across Strata switch");
    }
  }
}

// The MTP layer's draft steps over its first and last positions, a 400-token prompt, FP8 caches: a
// window as long as the context gives the drafts of none (its positions gathered in order); its first 16 and last 64
// positions in a ring of 192 slots give the drafts of the same positions over a slot a position (the ring across its
// wraps), and plain decoding's tokens; a snapshot of the ring, loaded, the drafts of the session it was taken from.
void mtp_window_checks(const std::string& model, const std::string& backend, const std::vector<int32_t>& prompt,
                       const std::vector<int32_t>& want) {
  if (backend != "cuda") return;
  std::vector<int32_t> longp;
  while (longp.size() < 400) {
    longp.insert(longp.end(), prompt.begin(), prompt.end());
    longp.insert(longp.end(), want.begin(), want.end());
  }
  longp.resize(400);
  std::string err;
  auto run = [&](const std::string& opts, std::vector<int32_t>* drafts) {
    auto e = make(model, backend, true, "mtp", KvFormat::fp8, opts, false, 512);
    Session s(e.get());
    if (!s.init(&err)) return std::vector<int32_t>{-1};
    std::vector<flyx_round_result> trace;
    const auto out = gen(s, longp, 48, &trace).tokens;
    for (const flyx_round_result& r : trace) drafts->insert(drafts->end(), r.drafts, r.drafts + r.n_drafts);
    return out;
  };
  std::vector<int32_t> d_none, d_all, d_ring, d_flat;
  const auto t_none = run("mtp_window=0", &d_none), t_all = run("mtp_window=1024", &d_all);
  const auto t_ring = run("mtp_window=64,mtp_sink=16,mtp_copy=0", &d_ring), t_flat = run("mtp_window=64,mtp_sink=16,mtp_copy=0,mtp_ring=0", &d_flat);
  std::vector<int32_t> t_plain;
  {
    auto plain = make(model, backend, false, "", KvFormat::fp8, "", false, 512);
    Session s(plain.get());
    if (s.init(&err)) t_plain = gen(s, longp, 48).tokens;
  }
  check(!d_none.empty() && d_all == d_none && t_all == t_none,
        "MTP over a window as long as the context: the drafts of none (" + std::to_string(d_none.size()) + ")");
  check(!d_ring.empty() && d_ring == d_flat && t_ring == t_flat,
        "MTP over its first 16 and last 64 positions: a ring of 192 slots gives the drafts of a slot a position");
  check(t_plain.size() == 48 && t_none == t_plain && t_ring == t_plain,
        "MTP over its first 16 and last 64 positions decodes plain decoding's tokens");
  auto ring = make(model, backend, true, "mtp", KvFormat::fp8, "mtp_window=64,mtp_sink=16,mtp_copy=0", false, 512);
  auto exact = make(model, backend, true, "mtp", KvFormat::fp8, "mtp_window=0", false, 512);
  snapshot_through_host(ring.get(), exact.get(), prompt, "snapshot, MTP over a ring of 192 slots", false);
  // Over a 2- or 3-bit copy of every position, its last 64 exact from the ring (strata attention, the correction
  // reading the ring's slots): the drafts of the same over a slot a position, plain decoding's tokens.
  for (int bits : {2, 3}) {
    const std::string copy = "mtp_window=64,mtp_copy=" + std::to_string(bits);
    std::vector<int32_t> c_ring, c_flat;
    const auto tc_ring = run(copy, &c_ring), tc_flat = run(copy + ",mtp_ring=0", &c_flat);
    check(!c_ring.empty() && c_ring == c_flat && tc_ring == tc_flat && tc_ring == t_plain,
          "MTP over a " + std::to_string(bits) +
              "-bit copy, its last 64 positions exact: a ring gives the drafts of a slot a position, plain decoding's "
              "tokens");
  }
  auto copy = make(model, backend, true, "mtp", KvFormat::fp8, "mtp_window=64,mtp_copy=2", false, 512);
  snapshot_through_host(copy.get(), exact.get(), prompt, "snapshot, MTP over a 2-bit copy", false);
}

// Strata attention: a round reads a low-bit copy of every position and refines each row's most
// attended pairs from the cache.  Drafting must still not change the output (rule 4): DFlash2 and MTP rounds give
// plain decoding's tokens, with the K/V in host memory too, binary16 and FP8 caches, 2 and 3 bits; and rounds of
// several sequences give each one's tokens alone.  The selection is narrowed (1 pair in 8, at least 1) so that the
// tiny model's short contexts leave most pairs to the copy; with every pair refined it is the cache's attention.
// A checkpoint of one --kv-method auto load restored into another load's session (the scheduler keeps its snapshots
// across an idle unload): two loads may choose different switches for the same physical layout (ABI 60), so the
// snapshot names the rows exact attention computed (snapshot_exact_rows).  Below both switches it loads; between them
// it is refused, under the same switch it loads, and what loads restores every checkpoint byte.
void snapshot_across_switches(const std::string& model, const std::string& backend,
                              const std::vector<int32_t>& prompt, const std::string& narrow) {
  constexpr int kLow = 160, kHigh = 224;  // the two loads' switches
  auto at = [&](int from) {
    return make(model, backend, false, "", KvFormat::binary16, narrow + ",strata_from=" + std::to_string(from), false, 512,
                kReferenceWidth, false, -1, "auto");
  };
  auto first = at(kLow), same = at(kLow), later = at(kHigh);
  std::vector<int32_t> tokens;
  while (tokens.size() < size_t(kHigh) + 32) tokens.insert(tokens.end(), prompt.begin(), prompt.end());
  std::string err;
  Session src(first.get()), same_s(same.get()), later_s(later.get());
  if (!src.init(&err) || !same_s.init(&err) || !later_s.init(&err)) {
    check(false, "snapshots across switches: sessions: " + err);
    return;
  }
  const auto* api = first->api();
  auto fill = [&](Engine* e, Session& s, int end) {
    if (api->rewind(s.seq(), 0, tokens[0]) < 0) return false;
    for (int begin = 0; begin < end;) {
      const int n = std::min(end - begin, e->prefill_chunk());
      if (api->prefill(e->prefill_plan(), s.seq(), tokens.data() + begin, n, nullptr) != 0) return false;
      begin += n;
    }
    return true;
  };
  auto save = [&](Engine* e, Session& s, int end, std::vector<uint8_t>* out) {  // end < 0: the state as it is
    if (end >= 0 && !fill(e, s, end)) return -1;
    const int pos = api->checkpoint(s.seq(), 0);
    uint64_t bytes = 0;
    if (pos <= 0 || api->snapshot_bytes(s.seq(), 0, 0, &bytes) != 0) return -1;
    out->resize(size_t(bytes));
    void* p = out->data();
    flyx_host_pieces pieces{&p, 1, 0, std::max<uint64_t>(4096, bytes)};
    return api->snapshot_save(s.seq(), 0, 0, &pieces, bytes) == pos ? pos : -1;
  };
  auto load = [&](Session& dest, std::vector<uint8_t>& data, int anchor) {
    if (api->rewind(dest.seq(), 0, tokens[0]) < 0) return -1;
    void* p = data.data();
    flyx_host_pieces pieces{&p, 1, 0, std::max<size_t>(4096, data.size())};
    return api->snapshot_load(dest.seq(), &pieces, data.size(), anchor);
  };
  std::vector<uint8_t> below, between, again;
  const int low = save(first.get(), src, kLow / 2, &below);
  const int mid = save(first.get(), src, (kLow + kHigh) / 2, &between);
  check(low > 0 && low < kLow && mid > kLow && mid < kHigh, "snapshots across switches: checkpoints at " +
                                                                 std::to_string(low) + " and " + std::to_string(mid));
  if (!(low > 0 && low < kLow && mid > kLow && mid < kHigh)) return;  // the failure above says why
  check(load(later_s, below, tokens[size_t(low)]) == low,
        "a checkpoint below both switches loads into a load of another switch");
  check(load(later_s, between, tokens[size_t(mid)]) < 0,
        "a checkpoint between two loads' switches is refused (rows exact in one, through the copy in the other)");
  check(load(same_s, between, tokens[size_t(mid)]) == mid && save(same.get(), same_s, -1, &again) == mid &&
            again == between,
        "under the same switch it loads, every checkpoint byte restored");
}

// Where a session's caches are placed never changes what it computes: a session on the GPU from the start gives the
// tokens, and the last round's logits, of one with its K/V in host memory, and a checkpoint saved from either placement
// loads into the other with every byte restored.  The CPU reference places nothing, so there it checks the state's way
// through host memory alone.
void kv_placements(const std::string& model, const std::string& backend, const std::vector<int32_t>& prompt,
                   const std::vector<int32_t>& want) {
  const int turns = 3, n = std::max(4, static_cast<int>(want.size()) / 4);
  // Each turn's prompt: the one before, its reply and the first of the prompt again.
  auto run = [&](Session& s, std::vector<float>* logits) {
    std::vector<int32_t> out, p = prompt;
    for (int t = 0; t < turns; ++t) {
      const Out o = gen(s, p, n);
      out.insert(out.end(), o.tokens.begin(), o.tokens.end());
      p.insert(p.end(), o.tokens.begin(), o.tokens.end());
      p.insert(p.end(), prompt.begin(), prompt.begin() + std::ptrdiff_t(std::min<size_t>(prompt.size(), 24)));
    }
    Engine* e = s.engine();
    logits->assign(size_t(e->model().desc().vocab), 0.f);
    if (e->api()->logits(s.seq(), 0, logits->data()) != 0) logits->clear();
    return out;
  };
  // A checkpoint of the state in the session's first slot (-1: refused).
  auto save = [](Session& s, std::vector<uint8_t>* out) {
    const auto* api = s.engine()->api();
    const int pos = api->checkpoint(s.seq(), 0);
    uint64_t bytes = 0;
    if (pos <= 0 || api->snapshot_bytes(s.seq(), 0, 0, &bytes) != 0) return -1;
    out->resize(size_t(bytes));
    void* p = out->data();
    const flyx_host_pieces pieces{&p, 1, 0, std::max<uint64_t>(4096, bytes)};
    return api->snapshot_save(s.seq(), 0, 0, &pieces, bytes) == pos ? pos : -1;
  };
  auto both_placements = [&](Engine* e, const std::string& label) {
    flyx_seq_layout gpu = e->kv_layout();
    gpu.device_positions = gpu.max_ctx;
    gpu.copy_host = 0;
    plan::SessionPlan on_gpu;
    std::string err;
    Session host_s(e), gpu_s(e);
    if (!host_s.init(e->full_session(), &err) || !e->session_plan(gpu, &on_gpu, &err) || !gpu_s.init(on_gpu, &err)) {
      check(false, label + ": a session of each placement: " + err);
      return;
    }
    std::vector<float> host_logits, gpu_logits;
    const auto host_tokens = run(host_s, &host_logits), gpu_tokens = run(gpu_s, &gpu_logits);
    check(host_tokens.size() == size_t(turns * n) && gpu_tokens == host_tokens && !host_logits.empty() &&
              gpu_logits == host_logits,
          label + ": a session on the GPU from the start, the tokens and logits of one in host memory" +
              (gpu_tokens == host_tokens ? "" : ": " + first_difference(gpu_tokens, host_tokens)));
    // Each placement's checkpoint loaded into a fresh session of the other, and saved from there again.
    auto crosses = [&](Session& from, const plan::SessionPlan& to, const std::string& way) {
      std::vector<uint8_t> saved, again;
      Session dest(e);
      const int pos = save(from, &saved);
      int at = -1, back = -1;
      if (pos > 0 && dest.init(to, &err)) {
        const auto* api = e->api();
        void* p = saved.data();
        const flyx_host_pieces pieces{&p, 1, 0, std::max<uint64_t>(4096, saved.size())};
        const int32_t anchor = size_t(pos) < from.tokens().size() ? from.tokens()[size_t(pos)] : prompt[0];
        at = api->snapshot_load(dest.seq(), &pieces, saved.size(), anchor);
        if (at == pos) back = save(dest, &again);
      }
      check(pos > 0 && at == pos && back == pos && again == saved,
            label + ": a checkpoint " + way + ", every byte restored (at " + std::to_string(pos) + ", loaded at " +
                std::to_string(at) + ")" + (pos > 0 ? "" : ": not saved"));
    };
    crosses(host_s, on_gpu, "from host memory to the GPU");
    crosses(gpu_s, e->full_session(), "from the GPU to host memory");
  };
  auto plain = make(model, backend, false, "", KvFormat::binary16, "", false, 512, kReferenceWidth, false, 0);
  both_placements(plain.get(), "placements, K/V in host memory");
  auto spec = make(model, backend, true, g_block, KvFormat::binary16, "", false, 512, kReferenceWidth, false, 0);
  both_placements(spec.get(), "placements, K/V in host memory, " + block_label());
  // A layout no backend reads (strata_from below FLYX_STRATA_ADVISE) has no bill.
  flyx_seq_layout unread = plain->kv_layout();
  unread.strata_from = FLYX_STRATA_ADVISE - 1;
  plan::SessionPlan none;
  std::string why;
  check(!plain->session_plan(unread, &none, &why) && !why.empty(), "placements: a layout no backend reads is refused");
  if (backend != "cuda") return;
  const std::string narrow = "strata_denom=8,strata_least=1";
  auto strata = make(model, backend, false, "", KvFormat::binary16, narrow, false, 512, kReferenceWidth, false, 0, "strata", 0);
  check(strata->kv_layout().copy_host >= 2, "placements, strata: the copies in host memory to start with");
  both_placements(strata.get(), "placements, strata, the K/V and the copies in host memory");
  auto aut = make(model, backend, false, "", KvFormat::binary16, narrow + ",strata_from=160", false, 512, kReferenceWidth, false, 0,
                  "auto", 0);
  both_placements(aut.get(), "placements, auto (switch at 160), the K/V and the copies in host memory");
}

void strata_rounds(const std::string& model, const std::string& backend, const std::vector<int32_t>& prompt,
                   const std::vector<int32_t>& want) {
  if (backend != "cuda") return;  // the reference backend reads every position
  const int N = static_cast<int>(want.size());
  const std::string narrow = "strata_denom=8,strata_least=1";
  std::string err;
  snapshot_across_switches(model, backend, prompt, narrow);
  auto tokens = [&](Engine* e) {
    Session s(e);
    if (!s.init(&err)) return std::vector<int32_t>{-1};
    return gen(s, prompt, N).tokens;
  };
  auto kv_name = [](KvFormat f) {
    return f == KvFormat::nvfp4 ? ", nvfp4" : f == KvFormat::fp8 ? ", fp8" : ", binary16";
  };
  for (const char* method : {"strata", "strata:3"})
    for (const KvFormat fmt : {KvFormat::binary16, KvFormat::fp8, KvFormat::nvfp4}) {
      auto plain = make(model, backend, false, "", fmt, narrow, false, 512, kReferenceWidth, false, -1, method);
      auto spec = make(model, backend, true, g_block, fmt, narrow, false, 512, kReferenceWidth, false, -1, method);
      auto mtp = make(model, backend, true, "mtp", fmt, narrow, false, 512, kReferenceWidth, false, -1, method);
      auto host = make(model, backend, true, g_block, fmt, narrow, false, 512, kReferenceWidth, false, 0, method);
      // every position in host memory, plain decoding: with scaled (FP8/NVFP4) caches the pairs re-read are kept on the
      // device, read from there the rounds after
      auto host_plain = make(model, backend, false, "", fmt, narrow, false, 512, kReferenceWidth, false, 0, method);
      // the copy in host memory too, every layer's or one layer's on the GPU
      auto copy_host = make(model, backend, true, g_block, fmt, narrow, false, 512, kReferenceWidth, false, 0, method,
                            0);
      auto copy_one = make(model, backend, true, "mtp", fmt, narrow, false, 512, kReferenceWidth, false, 0, method, 1);
      const auto t = tokens(plain.get());
      check(t.size() == size_t(N) && tokens(spec.get()) == t && tokens(mtp.get()) == t && tokens(host.get()) == t &&
                tokens(host_plain.get()) == t,
            std::string(method) + kv_name(fmt) +
                ": DFlash2 and MTP decode == plain decode, the K/V in host memory too (pairs kept on the device)");
      check(tokens(copy_host.get()) == t && tokens(copy_one.get()) == t,
            std::string(method) + kv_name(fmt) +
                ": the copy in host memory, read through stagings: DFlash2 and MTP decode == plain decode");
      // the selection over chunks of 8 pairs: the pick of one chunk, so the same tokens
      auto chunked = make(model, backend, true, g_block, fmt, narrow + ",strata_chunk=8", false, 512,
                          kReferenceWidth, false, -1, method);
      check(tokens(chunked.get()) == t, std::string(method) + kv_name(fmt) +
                                            ": the selection in chunks of 8 pairs picks what one chunk picks");
    }
  {
    auto all = make(model, backend, false, "", KvFormat::binary16, "strata_least=100000", false, 512, kReferenceWidth, false, -1,
                    "strata");
    check(tokens(all.get()) == want, "strata with every pair refined: the reference's tokens");
  }
  {  // Rounds whose rows pass 128 and 256 keys.  A row whose keys fill one split more than the row's before it has
     // shorter splits (attn_split_range: 128 keys are [0, 128); 129 are [0, 96) and [96, 129)), so in such a round the
     // last row is not the one whose first split ends last, and every row still reads all of its own keys: drafted
     // rounds give plain decoding's tokens.  The prompt repeated to 100 tokens, 180 decoded after it.
    std::vector<int32_t> longer;
    while (longer.size() < 100) longer.push_back(prompt[longer.size() % prompt.size()]);
    const int more = 180;
    auto across = [&](Engine* e) {
      Session s(e);
      if (!s.init(&err)) return std::vector<int32_t>{-1};
      return gen(s, longer, more).tokens;
    };
    for (const char* method : {"strata", "strata:3"}) {
      auto plain = make(model, backend, false, "", KvFormat::fp8, narrow, false, 512, kReferenceWidth, false, -1, method);
      auto spec = make(model, backend, true, g_block, KvFormat::fp8, narrow, false, 512, kReferenceWidth, false, -1, method);
      auto mtp = make(model, backend, true, "mtp", KvFormat::fp8, narrow, false, 512, kReferenceWidth, false, -1, method);
      const auto t = across(plain.get());
      check(t.size() == size_t(more) && across(spec.get()) == t && across(mtp.get()) == t,
            std::string(method) + ": rounds across 128 and 256 keys: " + block_label() +
                " and MTP decode == plain decode");
    }
  }
  {  // auto: exact rows below the switch, the copy's from it, in the middle of the reply here. Before
     // it, the exact reference's tokens; across it, drafted rounds (some about the switch, reading both) give plain
     // decoding's tokens, rounds in flight and rounds of one row alike.
    const int from = static_cast<int>(prompt.size()) + N / 2;
    const std::string at = narrow + ",strata_from=" + std::to_string(from);
    for (const KvFormat fmt : {KvFormat::binary16, KvFormat::fp8, KvFormat::nvfp4}) {
      auto plain = make(model, backend, false, "", fmt, at, false, 512, kReferenceWidth, false, -1, "auto");
      auto spec = make(model, backend, true, g_block, fmt, at, false, 512, kReferenceWidth, false, -1, "auto");
      auto mtp = make(model, backend, true, "mtp", fmt, at, false, 512, kReferenceWidth, false, -1, "auto");
      auto chosen = make(model, backend, true, g_block, fmt, at, false, 512, -1, false, -1, "auto");
      auto exact = make(model, backend, false, "", fmt, "", false, 512, kReferenceWidth, false, -1);
      // the K/V in host memory: the copy moves between its homes as the rounds cross the switch
      auto host = make(model, backend, true, g_block, fmt, at, false, 512, kReferenceWidth, false, 0, "auto");
      // and the copy in host memory for good: read there about the switch, through stagings past it
      auto copy_host = make(model, backend, true, g_block, fmt, at, false, 512, kReferenceWidth, false, 0, "auto",
                            0);
      const auto t = tokens(plain.get()), te = tokens(exact.get());
      check(t.size() == size_t(N) && te.size() == size_t(N) &&
                std::equal(t.begin(), t.begin() + N / 2 + 1, te.begin()),
            std::string("auto") + kv_name(fmt) + ": exact attention's tokens before the switch");
      check(tokens(spec.get()) == t && tokens(mtp.get()) == t && tokens(chosen.get()) == t,
            std::string("auto") + kv_name(fmt) +
                ": DFlash2, MTP and chosen widths decode == plain decode across the switch");
      check(tokens(host.get()) == t && tokens(copy_host.get()) == t,
            std::string("auto") + kv_name(fmt) +
                ": the K/V (and the copy) in host memory, DFlash2 across the switch == plain decode");
      // --kv-gpu below the context and no switch given: the one the target's K/V on the GPU sets (Engine::load's
      // auto_from), whichever drafter is named; the drafter's chosen rounds (EAGLE-4's chains alone, its trees reading
      // every position) give plain decoding's tokens there too.
      auto gpu_plain = make(model, backend, false, "", fmt, narrow, false, 512, kReferenceWidth, false, from, "auto");
      auto gpu_spec = make(model, backend, true, g_block, fmt, narrow, false, 512, -1, false, from, "auto");
      check(tokens(gpu_spec.get()) == tokens(gpu_plain.get()),
            std::string("auto") + kv_name(fmt) + ": --kv-gpu " + std::to_string(from) +
                ", no switch given: " + block_label() + "'s chosen rounds decode == plain decode");
      // The switch at the start: strata's tokens (2-bit default, and explicit 3-bit); past the context: exact's.
      auto first = make(model, backend, false, "", fmt, narrow + ",strata_from=0", false, 512, kReferenceWidth, false,
                        -1, "auto");
      auto strata2 = make(model, backend, false, "", fmt, narrow, false, 512, kReferenceWidth, false, -1, "strata:2");
      auto first3 = make(model, backend, false, "", fmt, narrow + ",strata_from=0", false, 512, kReferenceWidth, false,
                         -1, "auto:3");
      auto strata3 = make(model, backend, false, "", fmt, narrow, false, 512, kReferenceWidth, false, -1, "strata:3");
      auto never = make(model, backend, false, "", fmt, narrow + ",strata_from=100000", false, 512, kReferenceWidth,
                        false, -1, "auto");
      check(tokens(first.get()) == tokens(strata2.get()) && tokens(first3.get()) == tokens(strata3.get()) &&
                tokens(never.get()) == te,
            std::string("auto") + kv_name(fmt) +
                ": switched at the start, strata's tokens (2-bit default and explicit 3-bit); never, exact attention's");
    }
  }
  {  // turns: a second prompt's prefill reads the caches through the stagings, over the pool the copy
     // shares; the rounds after it move back only what changed.  The last round's logits (every position's copy
     // weighs in them, where the tiny model's tokens hardly move) and the tokens of a session whose copy never moves.
    const int vocab = make(model, backend, false)->model().desc().vocab;
    for (const KvFormat fmt : {KvFormat::binary16, KvFormat::fp8, KvFormat::nvfp4}) {
      auto host = make(model, backend, false, "", fmt, narrow, false, 512, kReferenceWidth, false, 0,
                       "strata");
      auto dev = make(model, backend, false, "", fmt, narrow, false, 512, kReferenceWidth, false, -1,
                      "strata");
      // the copy in host memory, every layer's
      auto copy_host = make(model, backend, false, "", fmt, narrow, false, 512, kReferenceWidth,
                            false, 0, "strata", 0);
      auto turns = [&](Engine* e, std::vector<float>* logits) {
        Session s(e);
        if (!s.init(&err)) return std::vector<int32_t>{-1};
        auto out = gen(s, prompt, N / 2).tokens;
        auto p2 = prompt;
        p2.insert(p2.end(), out.begin(), out.end());
        p2.insert(p2.end(), prompt.begin(), prompt.begin() + std::ptrdiff_t(std::min<size_t>(prompt.size(), 40)));
        const auto more = gen(s, p2, N / 2).tokens;
        out.insert(out.end(), more.begin(), more.end());
        logits->assign(size_t(vocab), 0.f);
        if (e->api()->logits(s.seq(), 0, logits->data()) != 0) logits->clear();
        return out;
      };
      std::vector<float> lh, ld, lc;
      const auto th = turns(host.get(), &lh), td = turns(dev.get(), &ld), tc = turns(copy_host.get(), &lc);
      check(th.size() == size_t(N / 2) * 2 && th == td && !lh.empty() && lh == ld,
            std::string("strata, two turns, the K/V in host memory") + kv_name(fmt) +
                ": the logits and tokens of a session whose copy never moves");
      check(copy_host->kv_layout().copy_host >= 2 && tc == td && lc == ld,
            std::string("strata, two turns, the K/V and the copy in host memory") + kv_name(fmt) +
                ": the same logits and tokens");
    }
  }
  {  // stagings of 64 positions, prefill passes of 48 rows: a 400-token prompt's passes read the keys
     // past them a window at a time, the second turn's short pass where they are in host memory.  The last round's
     // logits and the tokens of a session whose K/V is on the GPU; auto with its switch at 200 (stagings that reach it,
     // 320 positions).
    const int vocab = make(model, backend, false)->model().desc().vocab;
    std::vector<int32_t> longp;
    while (longp.size() < 400) {
      longp.insert(longp.end(), prompt.begin(), prompt.end());
      longp.insert(longp.end(), want.begin(), want.end());
    }
    longp.resize(400);
    for (const char* method : {"strata", "auto"})
      for (const KvFormat fmt : {KvFormat::binary16, KvFormat::fp8, KvFormat::nvfp4}) {
        const std::string opts =
            narrow + (std::string(method) == "auto" ? ",strata_from=200" : "");
        auto dev = make(model, backend, false, "", fmt, opts, false, 512, kReferenceWidth, false, -1, method, -1, 48);
        auto win = make(model, backend, false, "", fmt, opts + ",stage_window=64", false, 512, kReferenceWidth, false,
                        0, method, -1, 48);
        auto mtp = make(model, backend, true, "mtp", fmt, opts + ",stage_window=64", false, 512, kReferenceWidth, false,
                        0, method, -1, 48);
        auto turns = [&](Engine* e, std::vector<float>* logits) {
          Session s(e);
          if (!s.init(&err)) return std::vector<int32_t>{-1};
          auto out = gen(s, longp, N / 2).tokens;
          auto p2 = longp;
          p2.insert(p2.end(), out.begin(), out.end());
          p2.insert(p2.end(), longp.begin(), longp.begin() + 8);
          const auto more = gen(s, p2, N / 2).tokens;
          out.insert(out.end(), more.begin(), more.end());
          logits->assign(size_t(vocab), 0.f);
          if (e->api()->logits(s.seq(), 0, logits->data()) != 0) logits->clear();
          return out;
        };
        std::vector<float> ld, lw, lm;
        const auto td = turns(dev.get(), &ld), tw = turns(win.get(), &lw), tm = turns(mtp.get(), &lm);
        check(td.size() == size_t(N / 2) * 2 && tw == td && !ld.empty() && lw == ld && tm == td,
              std::string(method) + kv_name(fmt) +
                  ": stagings of 64 positions, prefills a window of keys at a time and short ones in host memory: the "
                  "logits and tokens of the K/V on the GPU, MTP's tokens too");
      }
  }
  {  // a snapshot carries the copy with the cache: loaded, the tokens of a session that prefilled it all
    for (const KvFormat fmt : {KvFormat::fp8, KvFormat::nvfp4}) {
      auto host = make(model, backend, true, g_block, fmt, narrow, false, 512, kReferenceWidth, false, 0, "strata");
      auto exact = make(model, backend, true, g_block, fmt, "", false, 512, kReferenceWidth, false, 0);
      snapshot_through_host(host.get(), exact.get(), prompt, std::string("snapshot, strata") + kv_name(fmt), false);
    }
  }
  // Capture with a whole prefix and a partial 16-position tile, then reuse the same sequence for a much shorter
  // edited prompt. Restoring the original conversation grows the prefix again. Tiny-model tokens alone can miss
  // a stale copy or a missing grid; compare the last round's logits on each turn too.
  for (bool drafted : {false, true}) {
    const char* method = drafted ? "strata:3" : "strata:2";
    const std::string opts = narrow;
    auto sm = make(model, backend, drafted, "mtp", KvFormat::fp8, opts + ",stage_dma=0", false, 512, kReferenceWidth,
                   false, 0, method, 0, 64);
    auto dma = make(model, backend, drafted, "mtp", KvFormat::fp8, opts, false, 512, kReferenceWidth, false, 0, method, 0, 64);
    SnapshotStore store(uint64_t(1) << 28);
    Session control(sm.get()), candidate(dma.get());
    const std::string label = std::string(method) + (drafted ? ", sampled MTP" : ", greedy plain") + ", default DMA";
    if (!control.init(&err) || !candidate.init(&err)) {
      check(false, label + ": creating sessions: " + err);
      continue;
    }
    check(dma->kv_layout().copy_host >= 2, label + ": both staging slots in use");
    SamplingParams sampling;
    if (drafted) {
      sampling.temperature = 0.8f;
      sampling.seed = 7919;
    }
    const int vocab = sm->model().desc().vocab;
    auto compare = [&](const std::vector<int32_t>& p, const std::string& turn) {
      const Out a = gen(control, p, 21, nullptr, sampling), b = gen(candidate, p, 21, nullptr, sampling);
      std::vector<float> la(size_t(vocab), 0.f), lb(size_t(vocab), 0.f);
      check(a.tokens.size() == 21 && a.tokens == b.tokens && sm->api()->logits(control.seq(), 0, la.data()) == 0 &&
                dma->api()->logits(candidate.seq(), 0, lb.data()) == 0 && la == lb,
            label + ": " + turn + " gives the kernel copy's logits and tokens");
      return b.usage.reused_tokens;
    };
    std::vector<int32_t> history(333);
    for (size_t i = 0; i < history.size(); ++i) history[i] = int32_t((17 * i + i / 13) % size_t(vocab));
    compare(history, "long prompt");
    const int kept = candidate.save_to(store, &err);
    check(kept >= 256, label + ": a prompt checkpoint kept for restore");
    std::vector<int32_t> edit(history.begin(), history.begin() + 45);
    edit.front() = (edit.front() + 1) % vocab;
    compare(edit, "shorter edit");
    control.set_store(&store);
    candidate.set_store(&store);
    history.push_back(edit.front());
    check(compare(history, "restored prompt") == kept, label + ": reused the saved prefix");
  }
  auto both = make(model, backend, true, "all", KvFormat::fp8, narrow, false, 512, -1, false, -1, "strata");
  std::vector<size_t> pick;
  for (size_t i = 0; i < both->widths().size(); ++i)
    if (both->widths()[i] == 0) {
      pick.push_back(i);
      break;
    }
  for (int d = 0; d < 4; ++d) {
    size_t best = both->widths().size();
    for (size_t i = 0; i < both->widths().size(); ++i)
      if (both->round_drafters()[i] == d && (best == both->widths().size() || both->widths()[i] < both->widths()[best]))
        best = i;
    if (best < both->widths().size()) pick.push_back(best);
  }
  auto other = prompt;
  other[0] = (other[0] + 7) % 300;
  const std::vector<std::vector<int32_t>> prompts = {prompt, other, prompt};
  batch_rounds(both.get(), std::vector<std::vector<int32_t>>(prompts.begin(),
                                                              prompts.begin() + std::ptrdiff_t(std::min<size_t>(3, pick.size()))),
               std::vector<size_t>(pick.begin(), pick.begin() + std::ptrdiff_t(std::min<size_t>(3, pick.size()))),
               "strata: rounds of several sequences, plain and each drafter");

  // Pageable and hybrid WDDM+pageable host K/V overflow: must match pinned host K/V bit-for-bit across
  // prefill windows, exact->strata switch, plain/MTP/DFlash2, rollback, checkpoints, cross-mode snapshots, and batches.
  {
    const int vocab = make(model, backend, false)->model().desc().vocab;
    std::vector<int32_t> longp;
    while (longp.size() < 400) {
      longp.insert(longp.end(), prompt.begin(), prompt.end());
      longp.insert(longp.end(), want.begin(), want.end());
    }
    longp.resize(400);
    auto turns = [&](Engine* e, std::vector<float>* logits, int p1_len, int p2_add) {
      Session s(e);
      if (!s.init(&err)) return std::vector<int32_t>{-1};
      std::vector<int32_t> p1(longp.begin(), longp.begin() + p1_len);
      auto out = gen(s, p1, N / 2).tokens;
      auto p2 = p1;
      p2.insert(p2.end(), out.begin(), out.end());
      p2.insert(p2.end(), longp.begin(), longp.begin() + p2_add);
      const auto more = gen(s, p2, N / 2).tokens;
      out.insert(out.end(), more.begin(), more.end());
      logits->assign(size_t(vocab), 0.f);
      if (e->api()->logits(s.seq(), 0, logits->data()) != 0) logits->clear();
      return out;
    };
    for (const char* method : {"strata", "auto"})
      for (bool fp8 : {false, true}) {
        const std::string base =
            narrow + ",stage_window=64" + (std::string(method) == "auto" ? ",strata_from=200" : "");
        auto pinned =
            make(model, backend, false, "", kv_of(fp8), base + ",pageable_kv=off", false, 512, kReferenceWidth, false, 0,
                 method, 0, 48);
        auto paged =
            make(model, backend, false, "", kv_of(fp8), base + ",pageable_kv=on", false, 512, kReferenceWidth, false, 0,
                 method, 0, 48);
        auto paged_mtp =
            make(model, backend, true, "mtp", kv_of(fp8), base + ",pageable_kv=on", false, 512, kReferenceWidth, false, 0,
                 method, 0, 48);
        auto paged_df =
            make(model, backend, true, g_block, kv_of(fp8), base + ",pageable_kv=on", false, 512, kReferenceWidth, false, 0,
                 method, 0, 48);
        flyx_seq_size sz_pin{}, sz_pg{};
        const flyx_seq_layout lp = pinned->kv_layout(), lq = paged->kv_layout();
        const bool ok_sz = pinned->api()->seq_size(pinned->bmodel(), &lp, &sz_pin) == 0 &&
                           paged->api()->seq_size(paged->bmodel(), &lq, &sz_pg) == 0;
        check(ok_sz && sz_pg.host_mapped < sz_pin.host_mapped,
              std::string("pageable_kv=on, ") + method + (fp8 ? ", fp8" : ", binary16") +
                  ": reduces host_mapped (" + std::to_string(sz_pg.host_mapped) + " < " +
                  std::to_string(sz_pin.host_mapped) + ")");
        // Multi-window prefill (>16 rows per chunk): exact bit-for-bit match against pinned host KV.
        // Note: logits(seq, 0) is row 0 of the last round, so compare logits plain-vs-plain (and tokens across all).
        std::vector<float> lpin, lpg, lmtp, ldf;
        const auto tpin = turns(pinned.get(), &lpin, 384, 24), tpg = turns(paged.get(), &lpg, 384, 24),
                   tmtp = turns(paged_mtp.get(), &lmtp, 384, 24), tdf = turns(paged_df.get(), &ldf, 384, 24);
        check(tpin.size() == size_t(N / 2) * 2 && tpg == tpin && tmtp == tpin && tdf == tpin && !lpin.empty() &&
                  lpg == lpin,
              std::string("pageable_kv=on, ") + method + (fp8 ? ", fp8" : ", binary16") +
                  ": windowed prefill plain matches pinned logits bit-for-bit; MTP and " + block_label() +
                  " match tokens");
        // Short tail prefill past stage_window (<=16 rows): uses windowed attention_split (SplitWindow) and must
        // match pinned host KV bit-for-bit across plain, MTP, and DFlash2.
        std::vector<float> spin, spg, smtp, sdf;
        const auto stpin = turns(pinned.get(), &spin, 400, 8), stpg = turns(paged.get(), &spg, 400, 8),
                   stmtp = turns(paged_mtp.get(), &smtp, 400, 8), stdf = turns(paged_df.get(), &sdf, 400, 8);
        check(stpg.size() == size_t(N / 2) * 2 && stpg == stpin && stmtp == stpg && stdf == stpg && !spg.empty() &&
                  spg == spin,
              std::string("pageable_kv=on, ") + method + (fp8 ? ", fp8" : ", binary16") +
                  ": short-tail windowed prefill matches pinned tokens and logits bit-for-bit; MTP/" + block_label() +
                  " match");
        // The same with tails of 273 to 280 keys, whose splits are 96 keys: one ends inside a window of 64, and that
        // launch holds both the split that reads the state the launch before left and the one that leaves its own.
        std::vector<float> xpin, xpg, xmtp, xdf;
        const int inner = 272 - N / 2;
        const auto xtpin = turns(pinned.get(), &xpin, inner, 8), xtpg = turns(paged.get(), &xpg, inner, 8),
                   xtmtp = turns(paged_mtp.get(), &xmtp, inner, 8), xtdf = turns(paged_df.get(), &xdf, inner, 8);
        check(xtpg.size() == size_t(N / 2) * 2 && xtpg == xtpin && xtmtp == xtpg && xtdf == xtpg && !xpg.empty() &&
                  xpg == xpin,
              std::string("pageable_kv=on, ") + method + (fp8 ? ", fp8" : ", binary16") +
                  ": short-tail windowed prefill with a split ending inside a window matches pinned bit-for-bit");
        // Budget contract (AGENTS.md): under finite WDDM auto budget even when a single session uses <25% of it
        // (picking 0 pageable layers at seq_size()), seq_size() must still bound full-spill VRAM and host memory.
        // Compared at paged's round width: wide=auto widens an NVFP4 stack's rounds to FLYX_MAX_WIDE_ROWS only where
        // the device has 24 GB free as the engine opens (CUDA settle_rows), which other processes' memory decides
        // (ctest -j 8 on a 32 GB card: paged opened wide, auto_big narrow, its quote a granule short of paged's).
        const std::string paged_width = sz_pg.wide_rows > FLYX_MAX_ROWS ? ",wide=1" : ",wide=0";
        auto auto_big = make(model, backend, false, "", kv_of(fp8),
                             base + ",pageable_kv=auto,pinned_host_mb=8192" + paged_width, false, 512,
                             kReferenceWidth, false, 0, method, 0, 48);
        flyx_seq_size sz_auto{};
        const flyx_seq_layout la = auto_big->kv_layout();
        const bool ok_auto = auto_big->api()->seq_size(auto_big->bmodel(), &la, &sz_auto) == 0;
        check(ok_auto && sz_auto.wide_rows == sz_pg.wide_rows && sz_auto.device >= sz_pg.device &&
                  sz_auto.host >= sz_pg.host,
              std::string("pageable_kv=auto (<25% budget), ") + method + (fp8 ? ", fp8" : ", binary16") +
                  ": seq_size bounds full-spill VRAM (" + std::to_string(sz_auto.device) + " >= " +
                  std::to_string(sz_pg.device) + ") and host (" + std::to_string(sz_auto.host) + " >= " +
                  std::to_string(sz_pg.host) + ") at " + std::to_string(sz_pg.wide_rows) + "-row rounds (" +
                  std::to_string(sz_auto.wide_rows) + ")");
      }
    // Rollback (edited prompt), checkpoint restore, and cross-mode snapshots (pinned <-> pageable).
    {
      const std::string opts = narrow;
      auto pinned = make(model, backend, true, "mtp", KvFormat::fp8, opts + ",pageable_kv=off", false, 512, kReferenceWidth,
                         false, 0, "strata:2", 0, 64);
      auto paged = make(model, backend, true, "mtp", KvFormat::fp8, opts + ",pageable_kv=on", false, 512, kReferenceWidth,
                        false, 0, "strata:2", 0, 64);
      SnapshotStore store_pin(uint64_t(1) << 28), store_pg(uint64_t(1) << 28);
      Session s_pin(pinned.get()), s_pg(paged.get());
      check(s_pin.init(&err) && s_pg.init(&err), "pageable_kv rollback/snapshot: init sessions");
      std::vector<int32_t> history(333);
      for (size_t i = 0; i < history.size(); ++i) history[i] = int32_t((17 * i + i / 13) % size_t(vocab));
      const auto a1 = gen(s_pin, history, 20).tokens, b1 = gen(s_pg, history, 20).tokens;
      check(a1.size() == 20 && a1 == b1, "pageable_kv=on: long prompt + MTP matches pinned");
      const int k_pin = s_pin.save_to(store_pin, &err), k_pg = s_pg.save_to(store_pg, &err);
      check(k_pin >= 256 && k_pin == k_pg, "pageable_kv=on: checkpoint saved at identical position");
      // Edit prompt shorter -> rollback / reset, then restore from the OPPOSITE mode's snapshot store!
      std::vector<int32_t> edit(history.begin(), history.begin() + 45);
      edit.front() = (edit.front() + 1) % vocab;
      const auto a2 = gen(s_pin, edit, 16).tokens, b2 = gen(s_pg, edit, 16).tokens;
      check(a2.size() == 16 && a2 == b2, "pageable_kv=on: edited shorter prompt matches pinned");
      s_pin.set_store(&store_pg);   // pinned loads snapshot written by pageable session
      s_pg.set_store(&store_pin);   // pageable loads snapshot written by pinned session
      history.push_back(edit.front());
      const Out a3 = gen(s_pin, history, 20), b3 = gen(s_pg, history, 20);
      std::vector<float> la(size_t(vocab), 0.f), lb(size_t(vocab), 0.f);
      check(a3.usage.reused_tokens == k_pg && b3.usage.reused_tokens == k_pin && a3.tokens == b3.tokens &&
                pinned->api()->logits(s_pin.seq(), 0, la.data()) == 0 &&
                paged->api()->logits(s_pg.seq(), 0, lb.data()) == 0 && la == lb,
            "pageable_kv=on: cross-mode snapshot load (pinned <-> pageable) gives identical tokens and logits");
      // The two ways back that leave the session's caches where they are, both past the device's part, where the
      // tail ring no longer holds what the rounds after the edit overwrote and is read again from pageable memory
      // (reload_page_ring): a rewind inside the last rounds (the edit two tokens before the end of the reply), then
      // the prompt's checkpoint restored (the edit at the reply's first token, behind every round kept).
      Session r_pin(pinned.get()), r_pg(paged.get());
      check(r_pin.init(&err) && r_pg.init(&err), "pageable_kv rewind/restore: init sessions");
      std::vector<int32_t> turn(history.begin(), history.begin() + 333);
      const auto c1 = gen(r_pin, turn, 20).tokens, d1 = gen(r_pg, turn, 20).tokens;
      check(c1.size() == 20 && c1 == d1, "pageable_kv=on: the turn to go back into matches pinned");
      std::vector<int32_t> near = turn;
      near.insert(near.end(), c1.begin(), c1.begin() + 18);
      near.push_back((c1[18] + 1) % vocab);
      const Out c2 = gen(r_pin, near, 12), d2 = gen(r_pg, near, 12);
      std::vector<float> lc(size_t(vocab), 0.f), ld(size_t(vocab), 0.f);
      check(c2.usage.reused_tokens > int(turn.size()) && d2.usage.reused_tokens == c2.usage.reused_tokens &&
                c2.tokens.size() == 12 && d2.tokens == c2.tokens &&
                pinned->api()->logits(r_pin.seq(), 0, lc.data()) == 0 &&
                paged->api()->logits(r_pg.seq(), 0, ld.data()) == 0 && lc == ld,
            "pageable_kv=on: a rewind inside the last rounds (" + std::to_string(d2.usage.reused_tokens) + " of " +
                std::to_string(near.size()) + " reused) gives pinned's tokens and logits");
      std::vector<int32_t> far = turn;
      far.push_back((c1[0] + 1) % vocab);
      const Out c3 = gen(r_pin, far, 12), d3 = gen(r_pg, far, 12);
      // (at the prompt's end, or the multiple of the backend's prefill alignment before it: 320 with chunked GDN)
      check(c3.usage.reused_tokens >= 256 && c3.usage.reused_tokens <= int(turn.size()) &&
                d3.usage.reused_tokens == c3.usage.reused_tokens &&
                c3.tokens.size() == 12 && d3.tokens == c3.tokens &&
                pinned->api()->logits(r_pin.seq(), 0, lc.data()) == 0 &&
                paged->api()->logits(r_pg.seq(), 0, ld.data()) == 0 && lc == ld,
            "pageable_kv=on: the prompt's checkpoint restored (" + std::to_string(d3.usage.reused_tokens) + " of " +
                std::to_string(far.size()) + " reused) gives pinned's tokens and logits");
    }
    // Batched rounds with pageable_kv=on.
    {
      auto pg_batch = make(model, backend, true, "all", KvFormat::fp8, narrow + ",pageable_kv=on", false, 512, -1, false, 0,
                           "strata", 0);
      std::vector<size_t> pb;
      for (size_t i = 0; i < pg_batch->widths().size(); ++i)
        if (pg_batch->widths()[i] == 0) {
          pb.push_back(i);
          break;
        }
      for (int d = 0; d < 4; ++d) {
        size_t best = pg_batch->widths().size();
        for (size_t i = 0; i < pg_batch->widths().size(); ++i)
          if (pg_batch->round_drafters()[i] == d &&
              (best == pg_batch->widths().size() || pg_batch->widths()[i] < pg_batch->widths()[best]))
            best = i;
        if (best < pg_batch->widths().size()) pb.push_back(best);
      }
      batch_rounds(pg_batch.get(),
                   std::vector<std::vector<int32_t>>(prompts.begin(),
                                                     prompts.begin() + std::ptrdiff_t(std::min<size_t>(3, pb.size()))),
                   std::vector<size_t>(pb.begin(), pb.begin() + std::ptrdiff_t(std::min<size_t>(3, pb.size()))),
                   "pageable_kv=on: batched rounds, plain and each drafter");
    }
    // Hybrid WDDM+pageable split (pinned_host_mb choosing a partial mix of pinned and pageable layers),
    // including stage_window=64 so short-tail prefills mix direct pinned layers and SplitWindow pageable layers.
    {
      const int hctx = 32768;
      const std::string hbase = narrow + ",stage_window=64";
      auto h_pin = make(model, backend, false, "", KvFormat::binary16, hbase + ",pageable_kv=off", false, hctx, kReferenceWidth,
                        false, 0, "strata", 0);
      auto h_pg = make(model, backend, false, "", KvFormat::binary16, hbase + ",pageable_kv=on", false, hctx, kReferenceWidth,
                       false, 0, "strata", 0);
      flyx_seq_size sz_pin{}, sz_pg{};
      const flyx_seq_layout lpin = h_pin->kv_layout(), lpg = h_pg->kv_layout();
      check(h_pin->api()->seq_size(h_pin->bmodel(), &lpin, &sz_pin) == 0 &&
                h_pg->api()->seq_size(h_pg->bmodel(), &lpg, &sz_pg) == 0,
            "hybrid pageable_kv: query pinned and pageable sizes");
      // Full-pinned needs ~(32 MiB + host); backing off by kv_delta/4 lands cleanly between 1 and 2 pinned layers.  The
      // host part the MTP session below needs, whose checkpoints copy the MTP layer's ring too (past 8 of mtp_window's
      // windows: KvBuf::swa_ring).
      const uint64_t kv_delta = sz_pin.host_mapped > sz_pg.host_mapped ? sz_pin.host_mapped - sz_pg.host_mapped : 0;
      flyx_seq_size sz_pin_mtp{};
      {
        auto h_pin_mtp = make(model, backend, true, "mtp", KvFormat::binary16, hbase + ",pageable_kv=off", false, hctx,
                              kReferenceWidth, false, 0, "strata", 0);
        const flyx_seq_layout l = h_pin_mtp->kv_layout();
        const bool sized = h_pin_mtp->api()->seq_size(h_pin_mtp->bmodel(), &l, &sz_pin_mtp) == 0;
        check(sized && sz_pin_mtp.host_mapped == sz_pin.host_mapped && sz_pin_mtp.host >= sz_pin.host,
              "hybrid pageable_kv: the MTP session's pinned size (" + std::to_string(sz_pin_mtp.host) + " >= " +
                  std::to_string(sz_pin.host) + " host bytes, the same K/V)");
      }
      const int mid_mb = int(((32ull << 20) + sz_pin_mtp.host - kv_delta / 4) / (1ull << 20));
      auto h_mix_plain = make(model, backend, false, "", KvFormat::binary16,
                              hbase + ",pageable_kv=auto,pinned_host_mb=" + std::to_string(mid_mb), false, hctx,
                              kReferenceWidth, false, 0, "strata", 0);
      auto h_mix = make(model, backend, true, "mtp", KvFormat::binary16,
                        hbase + ",pageable_kv=auto,pinned_host_mb=" + std::to_string(mid_mb), false, hctx,
                        kReferenceWidth, false, 0, "strata", 0);
      flyx_seq_size sz_mix{};
      const flyx_seq_layout lmix = h_mix->kv_layout();
      const bool ok_mix = h_mix->api()->seq_size(h_mix->bmodel(), &lmix, &sz_mix) == 0;
      check(ok_mix && sz_mix.host_mapped > sz_pg.host_mapped && sz_mix.host_mapped < sz_pin.host_mapped,
            "hybrid pageable_kv=auto,pinned_host_mb=" + std::to_string(mid_mb) + ": partial split (" +
                std::to_string(sz_pg.host_mapped) + " < " + std::to_string(sz_mix.host_mapped) + " < " +
                std::to_string(sz_pin.host_mapped) + ")");
      std::vector<float> lp_out, lmp_out, lm_out;
      const auto tp = turns(h_pin.get(), &lp_out, 400, 8), tmp = turns(h_mix_plain.get(), &lmp_out, 400, 8),
                 tm = turns(h_mix.get(), &lm_out, 400, 8);
      check(tp.size() == size_t(N / 2) * 2 && tmp == tp && tm == tp && !lp_out.empty() && lmp_out == lp_out,
            "hybrid pageable_kv=auto (pinned + pageable mix, plain+MTP, stage_window=64): identical tokens and logits");
    }
    // Adaptive stopping + pageable_kv=on: adaptive plans cannot put cudaLaunchHostFunc inside conditional IF graph
    // bodies, so the session's rounds cannot stop on the device (seq_stops_on_device 0) and the engine launches fixed
    // widths in the adaptive plan's place, each from its CUDA graph (from_graph > 0, without_graph == 0), exact bits.
    // Also verify auto mode bounds both all-pinned adaptive graphs and all-pageable fixed rounds' graphs in seq_size().
    {
      auto ad_pin = make(model, backend, true, "mtp", KvFormat::fp8, narrow + ",pageable_kv=off", false, 512, -1, false, 0,
                         "strata:2", 0, 64, 1);
      flyx_seq_size sz_ad_pin{}, sz_ad_pg{}, sz_ad_auto0{};
      const flyx_seq_layout l_ad_pin = ad_pin->kv_layout();
      const bool ok_ad_pin = ad_pin->api()->seq_size(ad_pin->bmodel(), &l_ad_pin, &sz_ad_pin) == 0;
      // The three at ad_pin's round width, which wide=auto takes from the device's free memory as each one opens (the
      // full-spill bound above).
      const std::string pin_width = sz_ad_pin.wide_rows > FLYX_MAX_ROWS ? ",wide=1" : ",wide=0";
      auto ad_pg = make(model, backend, true, "mtp", KvFormat::fp8, narrow + ",pageable_kv=on" + pin_width, false, 512, -1,
                        false, 0, "strata:2", 0, 64, 1);
      auto ad_auto0 = make(model, backend, true, "mtp", KvFormat::fp8, narrow + ",pageable_kv=auto,pinned_host_mb=0" + pin_width,
                           false, 512, -1, false, 0, "strata:2", 0, 64, 1);
      const flyx_seq_layout l_ad_pg = ad_pg->kv_layout(), l_ad_auto0 = ad_auto0->kv_layout();
      const bool ok_ad_sz = ok_ad_pin && ad_pg->api()->seq_size(ad_pg->bmodel(), &l_ad_pg, &sz_ad_pg) == 0 &&
                            ad_auto0->api()->seq_size(ad_auto0->bmodel(), &l_ad_auto0, &sz_ad_auto0) == 0;
      check(ok_ad_sz && sz_ad_pg.wide_rows == sz_ad_pin.wide_rows && sz_ad_auto0.wide_rows == sz_ad_pin.wide_rows &&
                sz_ad_auto0.device >= sz_ad_pin.device && sz_ad_auto0.device >= sz_ad_pg.device,
            "pageable_kv=auto adaptive MTP: seq_size bounds both pinned adaptive (" +
                std::to_string(sz_ad_pin.device) + ") and paged flat (" + std::to_string(sz_ad_pg.device) +
                ") <= " + std::to_string(sz_ad_auto0.device) + " at " + std::to_string(sz_ad_pin.wide_rows) +
                "-row rounds (" + std::to_string(sz_ad_pg.wide_rows) + ", " + std::to_string(sz_ad_auto0.wide_rows) +
                ")");
      Session sp(ad_pin.get()), sg(ad_pg.get());
      check(sp.init(&err) && sg.init(&err), "pageable_kv=on adaptive: init sessions");
      const auto tp = gen(sp, prompt, N).tokens, tg = gen(sg, prompt, N).tokens;
      flyx_graph_stats gs{};
      const bool has_gs = ad_pg->api()->graph_stats && ad_pg->api()->graph_stats(sg.seq(), &gs) == 0;
      check(tp.size() == size_t(N) && tg == tp && has_gs && gs.from_graph > 0 && gs.without_graph == 0,
            "pageable_kv=on adaptive MTP: identical tokens to pinned and fixed widths run from CUDA graphs (" +
                std::to_string(gs.from_graph) + " from graph, " + std::to_string(gs.without_graph) + " without)");
    }
    // Non-zero unaligned device_positions (17000 -> rounds down to 16384 VMM granule) with auto switch past it:
    // exact rounds in [16384, 16400) must skip graph capture without disabling s->graphs for subsequent strata rounds.
    {
      const int uctx = 20480;
      const std::string uopts = narrow + ",strata_from=16400";
      auto u_pin = make(model, backend, false, "", KvFormat::binary16, uopts + ",pageable_kv=off", false, uctx, kReferenceWidth,
                        false, 17000, "auto", 0, 512);
      auto u_pg = make(model, backend, false, "", KvFormat::binary16, uopts + ",pageable_kv=on", false, uctx, kReferenceWidth,
                       false, 17000, "auto", 0, 512);
      flyx_seq_size sz_up{}, sz_ug{};
      const flyx_seq_layout lup = u_pin->kv_layout(), lug = u_pg->kv_layout();
      const bool ok_u = u_pin->api()->seq_size(u_pin->bmodel(), &lup, &sz_up) == 0 &&
                        u_pg->api()->seq_size(u_pg->bmodel(), &lug, &sz_ug) == 0;
      check(ok_u && sz_ug.device_positions == 16384 && sz_ug.host_mapped == 0 && sz_ug.host <= sz_up.host + (1ull << 20),
            "pageable_kv=on unaligned kv_gpu=17000: rounded to 16384 and host size excludes device prefix (" +
                std::to_string(sz_ug.host) + " vs pinned " + std::to_string(sz_up.host) + ")");
      std::vector<int32_t> p16k(16390);
      for (size_t i = 0; i < p16k.size(); ++i) p16k[i] = int32_t((13 * i + 5) % size_t(vocab));
      Session sp(u_pin.get()), sg(u_pg.get());
      check(sp.init(&err) && sg.init(&err), "pageable_kv=on unaligned kv_gpu=17000: init sessions");
      const auto tp = gen(sp, p16k, 24).tokens, tg = gen(sg, p16k, 24).tokens;
      flyx_graph_stats gs{};
      const bool has_gs = u_pg->api()->graph_stats && u_pg->api()->graph_stats(sg.seq(), &gs) == 0;
      check(tp.size() == 24 && tg == tp && has_gs && gs.from_graph >= 10,
            "pageable_kv=on unaligned kv_gpu=17000 across auto switch: identical tokens and graphs stay active (" +
                std::to_string(gs.from_graph) + " from graph, " + std::to_string(gs.without_graph) + " without)");
    }
  }
}

// The tensor-core round attention for every row (rows_attention_from=0: by default it takes rows of 8,192 keys or
// more, past what the tiny model reaches), over binary16 and FP8 caches: drafted rounds give plain decoding's tokens.
void rows_on_tensor_cores(const std::string& model, const std::string& backend, const std::vector<int32_t>& prompt,
                          const std::vector<int32_t>& want) {
  if (backend != "cuda") return;
  const int N = static_cast<int>(want.size());
  const std::string all = "rows_attention_from=0";
  std::string err;
  auto tokens = [&](Engine* e) {
    Session s(e);
    if (!s.init(&err)) return std::vector<int32_t>{-1};
    return gen(s, prompt, N).tokens;
  };
  struct Config {
    KvFormat kv;
    const char* extra;  // backend options beside `all`
    const char* name;
  };
  // q and p in the kernel's default (one binary16 part), in three binary16 parts (rows_attention_parts=3), and
  // q as e4m3 on FP8 tensor cores (binary16 q on GPUs without them), plus NVFP4 K/V.
  const Config configs[] = {{KvFormat::binary16, "", "binary16"},
                            {KvFormat::fp8, "", "fp8"},
                            {KvFormat::fp8, ",rows_attention_parts=3", "fp8, q and p in three parts"},
                            {KvFormat::fp8, ",rows_attention_q=fp8", "fp8, q in e4m3"},
                            {KvFormat::nvfp4, "", "nvfp4"},
                            {KvFormat::nvfp4, ",rows_attention_parts=3", "nvfp4, q and p in three parts"}};
  for (const Config& c : configs) {
    const std::string opt = all + c.extra;
    auto plain = make(model, backend, false, "", c.kv, opt, false, 512, kReferenceWidth);
    auto spec = make(model, backend, true, g_block, c.kv, opt, false, 512, kReferenceWidth);
    auto mtp = make(model, backend, true, "mtp", c.kv, opt, false, 512, kReferenceWidth);
    auto chosen = make(model, backend, true, g_block, c.kv, opt, false, 512, -1);
    auto host = make(model, backend, true, g_block, c.kv, opt, false, 512, kReferenceWidth, false, 0);
    const auto t = tokens(plain.get());
    check(t.size() == size_t(N) && tokens(spec.get()) == t && tokens(mtp.get()) == t && tokens(chosen.get()) == t &&
              tokens(host.get()) == t,
          std::string("rounds' attention on tensor cores, ") + c.name +
              ": DFlash2, MTP and chosen widths decode == plain decode, the K/V in host memory too");
  }
}

// A model without a drafter: plain decoding against the reference, and the
// session paths that do not need drafts.
// The drafter's own trees (FLYX_DRAFT_TREE: DFlash2's candidates, best first by calibrated edge value,
// ops/draft/ref.h): its trees of every size taking turns with its chain give the reference's tokens, their rows chain
// first and each draft's edge probability reported, the rounds teaching the drafter's calibration; chosen every round
// with the chains, too; sampled, plain decoding's for one seed; with oracle drafts (a chain of them in a tree round)
// the long accepted runs; and a session continued from inside its last rounds.
void drafted_trees(const std::string& model, const std::string& backend, const std::vector<int32_t>& prompt,
                   const std::vector<int32_t>& want, const std::vector<int32_t>& oracle) {
  const int N = static_cast<int>(want.size());
  const std::string who = g_block == "eagle4" ? "EAGLE-4" : "DFlash2";
  auto trees = make(model, backend, true, g_block, KvFormat::binary16, "", false, 512, -1, true);
  std::vector<size_t> turns;
  for (size_t i = 0; i < trees->widths().size(); ++i)
    if (trees->round_trees()[i]) turns.push_back(i);
  // EAGLE-4's trees are of 15 drafts (its chain of 7 and branches; narrower ones its chains price better)
  check(turns.size() == (g_block == "eagle4" ? 1 : plan::tree_widths().size()),
        who + " drafts trees of every size it has");
  // Each tree's trunk bound (Engine::round_trunks: the most drafts SpecController learns the chain from): EAGLE-4's
  // chain of 7 (its kernel drafts it first), DFlash2's whole tree, whose trunk is its leading chain rows
  // (tree_chain_rows), as long as best first makes it (the tiny DFlash2's block of 16 rows reaches past every tree).
  bool trunk_bounds = true;
  for (size_t i : turns)
    trunk_bounds = trunk_bounds && trees->round_trunks()[i] == (g_block == "eagle4"
                                                                    ? std::min(trees->widths()[i], kEagleTrunkDrafts)
                                                                    : trees->widths()[i]);
  check(trunk_bounds, "  " + who + "'s trees: " +
                    (g_block == "eagle4" ? "a trunk of its chain's first 7 drafts" : "a trunk up to the whole tree"));
  const int tree_drafter = turns.empty() ? 0 : trees->round_drafters()[turns[0]];
  for (size_t i = 0; i < trees->widths().size(); ++i)  // and its chains
    if (!trees->round_trees()[i] && trees->widths()[i] > 0) turns.push_back(i);
  std::string err;
  int tree_rounds = 0, oracle_whole = 0;
  // DFlash2's calibrated trees: rows chain first (the anchor's first-taken child, its first-taken child, ... to a
  // draft with none in the tree, then the rest), each draft's edge probability q in [0, 1] (0: a duplicate or an
  // oracle draft) and no margin. EAGLE-4's trees keep their own layout and report no confidence.
  int chain_first = 0, rated = 0, rounds_seen = 0;
  auto check_rows = [&](const flyx_round_result& t, size_t plan) {
    if (g_block == "eagle4" || t.n_drafts <= 0) return;
    ++rounds_seen;
    const int n = std::min(t.n_drafts, FLYX_MAX_ROWS - 1);
    const int chain = tree_chain_rows(t.parents, n, trees->round_trunks()[plan]);
    bool ok = chain >= 1;
    for (int j = chain; j < n; ++j) ok = ok && t.parents[j] >= -1 && t.parents[j] < j && t.parents[j] != chain - 1;
    chain_first += ok;
    bool probs = true;
    for (int j = 0; j < n; ++j) probs = probs && t.draft_prob[j] >= 0.f && t.draft_prob[j] <= 1.f && t.draft_margin[j] == 0.f;
    rated += probs;
  };
  auto turn_rounds = [&](const std::vector<int32_t>* with_oracle, int* tree_accepted) {
    Session s(trees.get());
    init_checked(s);
    if (with_oracle) trees->api()->set_oracle(s.seq(), with_oracle->data(), static_cast<int32_t>(with_oracle->size()));
    s.rounds().cycle(turns);
    std::vector<flyx_round_result> trace;
    const auto out = gen(s, prompt, N, &trace).tokens;
    *tree_accepted = tree_rounds = oracle_whole = 0;
    int from = 0;  // the tokens before round r
    for (size_t r = 1; r < trace.size(); ++r) {
      from += trace[r - 1].n_tokens;
      const size_t plan = turns[(r - 1) % turns.size()];
      if (!trees->round_trees()[plan]) continue;
      *tree_accepted += trace[r].n_accepted, ++tree_rounds;
      if (with_oracle) {  // the oracle's drafts from there that are the reference's, as many as the tree holds
        int right = 0;
        while (right < trees->widths()[plan] && from + right < N &&
               (*with_oracle)[prompt.size() + size_t(from + right)] == want[size_t(from + right)])
          ++right;
        oracle_whole += trace[r].n_accepted == right || r + 1 == trace.size();  // the token limit cuts the last round
      }
      check_rows(trace[r], plan);
    }
    if (with_oracle) trees->api()->set_oracle(s.seq(), nullptr, 0);
    return out;
  };
  int accepted = 0, oracle_accepted = 0;
  const bool same = turn_rounds(nullptr, &accepted) == want;
  check(same, who + " trees taking turns with its chains: the reference's tokens (" +
                  std::to_string(accepted) + " drafts accepted in tree rounds)");
  if (g_block != "eagle4") {
    check(rounds_seen > 0 && chain_first == rounds_seen && rated == rounds_seen,
          "  its rows chain first, each draft's edge probability in [0, 1] and no margin (" +
              std::to_string(chain_first) + " and " + std::to_string(rated) + " of " + std::to_string(rounds_seen) +
              " tree rounds)");
    check(trees->tree_calibration()->samples(tree_drafter) > 0,
          "  the greedy rounds teach its calibration (" +
              std::to_string(trees->tree_calibration()->samples(tree_drafter)) + " drafts)");
  }
  const bool same_oracle = turn_rounds(&oracle, &oracle_accepted) == want;
  // EAGLE-4's trees of 15 are 10 steps deep: the oracle's path whole (but in the last round, which the token limit
  // cuts); DFlash2's take a chain of the oracle's drafts, each round accepting those before its first wrong one
  const bool long_runs = g_block == "eagle4" ? tree_rounds > 1 && oracle_accepted >= 10 * (tree_rounds - 1)
                                             : tree_rounds > 1 && oracle_accepted > 0 && oracle_whole == tree_rounds;
  check(same_oracle && long_runs,
        "  with oracle drafts: long accepted runs (" + std::to_string(oracle_accepted) + " in " +
            std::to_string(tree_rounds) + " tree rounds, " + std::to_string(N) + " tokens)");
  {
    Session s(trees.get());
    init_checked(s);
    check(gen(s, prompt, N).tokens == want, "  chosen every round with its chains: the reference's tokens");
    auto p2 = prompt;
    p2.insert(p2.end(), want.begin(), want.begin() + N - 2);
    check(gen(s, p2, 2).tokens == std::vector<int32_t>(want.end() - 2, want.end()),
          "  continued from inside its last rounds");
  }
  GenerateRequest rq;
  rq.prompt = prompt;
  rq.max_new_tokens = N;
  rq.ignore_eos = true;
  rq.sampling = SamplingParams{0.8f, 1.f, 0, 11};
  auto sampled = [&](Engine* e, bool cycle) {
    Session s(e);
    init_checked(s);
    if (cycle) s.rounds().cycle(turns);
    std::vector<int32_t> toks;
    GenerateResult res;
    generate(s, rq, [&](std::string_view, const int32_t* t, int nt) {
      toks.insert(toks.end(), t, t + nt);
      return true;
    }, &res, &err);
    return toks;
  };
  auto plain = make(model, backend, false);
  const auto a = sampled(plain.get(), false);
  const int64_t taught = trees->tree_calibration()->samples(tree_drafter);  // (the greedy rounds')
  check(static_cast<int>(a.size()) == N && sampled(trees.get(), true) == a,
        "  sampled (T=0.8): trees taking turns == plain for one seed");
  if (g_block != "eagle4") {
    // ... and the sampled rounds teach the calibration too, which steers the next sampled reply's trees: its tokens
    // stay plain decoding's
    const int64_t more = trees->tree_calibration()->samples(tree_drafter) - taught;
    check(more > 0 && sampled(trees.get(), true) == a,
          "  sampled again with the calibration learned: plain decoding's tokens (" + std::to_string(more) +
              " sampled drafts taught it)");
  }
  if (g_block != "eagle4" || backend != "cuda") return;
  // EAGLE-4's trunk is its chain, sampling and with penalties too (each trunk node's child the chain's draft there:
  // mtp_choose's choice from the same candidates, counts and noise): from each of 8 prompts, the first round of a
  // tree of 15 drafts the chain of 7's drafts first.
  size_t chain = trees->widths().size();
  for (size_t i = 0; i < trees->widths().size(); ++i)
    if (!trees->round_trees()[i] && trees->widths()[i] == kEagleTrunkDrafts) chain = i;
  const SamplingParams sp{0.8f, 0.95f, 0, 5, 0.5f, 0.3f};
  int trunks = 0, prompts = 0;
  for (int k = 0; k < 8 && chain < trees->widths().size(); ++k, ++prompts) {
    auto p = prompt;
    p.insert(p.end(), want.begin(), want.begin() + std::min(N, 2 * k));
    auto first_drafts = [&](size_t round) {
      Session s(trees.get());
      init_checked(s);
      s.rounds().cycle({round});
      std::vector<flyx_round_result> trace;
      gen(s, p, 8, &trace, sp);
      if (trace.size() < 2 || trace[1].n_drafts < kEagleTrunkDrafts) return std::vector<int32_t>{};
      return std::vector<int32_t>(trace[1].drafts, trace[1].drafts + kEagleTrunkDrafts);
    };
    const auto c = first_drafts(chain), t = first_drafts(turns[0]);
    trunks += !c.empty() && c == t;
  }
  check(prompts == 8 && trunks == prompts, "  sampled with penalties: a tree's first 7 drafts are its chain's (" +
                                             std::to_string(trunks) + " of " + std::to_string(prompts) + " prompts)");
  // A tree's nodes take K/V slots of the drafter's cache past the round's rows (P->position - 1 + node: 35 past the
  // round's start for a tree of 15 drafts, 10 steps of 4 nodes), and a cache larger than the 2 MiB the driver maps
  // at least is mapped as its positions come. The tiny drafter's row is 128 bytes, 16,384 of them such a unit: a
  // round that starts 34 slots before the second unit has its 16 rows and the 16 of the round launched behind it in
  // the first unit, its last two nodes in the second. Every round a tree: plain decoding's tokens.
  const int ctx = 20480, unit_slots = 16384;
  auto long_trees = make(model, backend, true, g_block, KvFormat::binary16, "", false, ctx, -1, true);
  auto long_plain = make(model, backend, false, "", KvFormat::binary16, "", false, ctx);
  size_t tree = long_trees->widths().size();
  for (size_t i = 0; i < long_trees->widths().size(); ++i)
    if (long_trees->round_trees()[i]) tree = i;
  std::vector<int32_t> long_prompt;
  for (int i = 0; i < unit_slots - 34; ++i) long_prompt.push_back(prompt[size_t(i) % prompt.size()]);
  auto long_tokens = [&](Engine* e, bool trees_only) {
    Session s(e);
    init_checked(s);
    if (trees_only) s.rounds().cycle({tree});
    return gen(s, long_prompt, 8).tokens;
  };
  const auto long_want = long_tokens(long_plain.get(), false);
  check(tree < long_trees->widths().size() && long_want.size() == 8 &&
            long_tokens(long_trees.get(), true) == long_want,
        "  a tree whose nodes cross into the next unit of the drafter's K/V memory: plain decoding's tokens");
}

// A block drafter's context step on the taps its rounds keep (CUDA: flyx_seq::KeptTaps, backend option kept_taps=0
// runs it every round) writes its cache's bits: each round's drafts, their confidences, the drafts accepted and the
// tokens the same with the taps kept and without, over plain rounds that keep more rows than the taps hold, drafted
// rounds after them, two rounds in flight, rounds of two sequences (launch_batch) on kept rows, a rewind into the last
// round, a checkpoint restored and a prompt continued; and a prompt continued under a prefill plan that streams the
// drafter's weights, which have no device pages outside its steps (its publish settles the rows kept).  The same
// script for the fold a drafted round leaves to the next (CUDA: Pass::fold_ahead, backend option fold_ahead=0 folds
// in the round): every value those of each round folding its own.  And for the context step on the rows kept beside
// the drafting (CUDA: backend option context_beside=1, a DFlash2 drafter's whose context projections take 8-bit inputs,
// draft_weights=q8; a DSpine drafter's step runs ahead whatever the option): every value those of the step ahead of
// the drafting (context_beside=0) on the same weights.
void kept_taps_like_each_round(const std::string& model, const std::vector<int32_t>& prompt) {
  // Widths chosen every round (-1): the plain round's plan beside the drafted ones.
  auto kept = make(model, "cuda", true, g_block, KvFormat::binary16, "", false, 1024, -1);
  auto each = make(model, "cuda", true, g_block, KvFormat::binary16, "kept_taps=0", false, 1024, -1);
  auto folded = make(model, "cuda", true, g_block, KvFormat::binary16, "fold_ahead=0", false, 1024, -1);
  auto kept_rows = [](Engine* e) {
    flyx_backend_abilities ab{};
    check(flyx_backend_query_abilities(e->api(), e->bmodel(), &ab) == 0, "kept taps: the backend's abilities");
    return ab.context_kept_rows;
  };
  const int rows = kept_rows(kept.get());
  const std::vector<int>& widths = kept->widths();
  const std::vector<bool>& trees = kept->round_trees();
  const size_t n = widths.size();
  size_t plain = n, drafted = n;  // the plain round's plan and the widest chain drafted one
  std::vector<size_t> chain_plans;
  for (size_t i = 0; i < n; ++i) {
    if (widths[i] == 0) plain = i;
    else if (!trees[i]) {
      chain_plans.push_back(i);
      if (drafted == n || widths[i] > widths[drafted]) drafted = i;
    }
  }
  std::sort(chain_plans.begin(), chain_plans.end(), [&](size_t a, size_t b) { return widths[a] < widths[b]; });
  if (rows <= 0 || kept_rows(each.get()) != 0 || plain == n || drafted == n || chain_plans.empty() ||
      widths != each->widths() || trees != each->round_trees()) {
    check(false, "kept taps: " + std::to_string(rows) + " rows kept, " + std::to_string(kept_rows(each.get())) +
                     " with kept_taps=0, " + std::to_string(n) + " round plans (" +
                     std::string(plain == n ? "no" : "a") + " plain one, " + std::string(drafted == n ? "no" : "a") +
                     " drafted one), alike with kept_taps=0: " + (widths == each->widths() ? "yes" : "no"));
    return;
  }
  // Every read's entry and every call's return, in order.
  auto script = [&](Engine* e, int* drafted_rounds) {
    const auto* api = e->api();
    std::vector<int64_t> out;
    Session s(e);
    if (!init_checked(s)) return out;
    flyx_gen_params g{};
    g.top_p = 1.f;
    std::vector<int32_t> stream = prompt;  // the prompt, then every token emitted: stream[position] is the anchor
    auto note = [&](const flyx_round_result& r) {
      out.insert(out.end(), {r.position, r.n_tokens, r.n_accepted, r.n_drafts});
      out.insert(out.end(), r.tokens, r.tokens + r.n_tokens);
      out.insert(out.end(), r.drafts, r.drafts + r.n_drafts);
      for (int i = 0; i < std::min(r.n_drafts, int32_t(FLYX_MAX_ROWS)); ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &r.draft_prob[i], sizeof(bits));
        out.push_back(bits);
      }
      stream.resize(size_t(r.position - r.n_tokens + 1));
      stream.insert(stream.end(), r.tokens, r.tokens + r.n_tokens);
      *drafted_rounds += r.n_drafts > 0;
    };
    auto read = [&] {
      flyx_round_result r{};
      if (api->read(s.seq(), &r) != 0) return false;
      note(r);
      return true;
    };
    auto launch = [&](size_t plan) { return launch_on(e, e->round_plan(plan), s, &g); };
    auto rounds = [&](size_t plan, int n) {
      for (int i = 0; i < n; ++i)
        if (!launch(plan) || !read()) return false;
      return true;
    };
    flyx_round_result r{};
    bool ok = api->prefill(e->prefill_plan(), s.seq(), prompt.data(), int32_t(prompt.size()), &g) == 0 &&
              api->read(s.seq(), &r) == 0;
    if (ok) note(r);
    // past the rows the taps hold, then drafted
    ok = ok && rounds(drafted, 1) && rounds(plain, rows + 6) && rounds(drafted, 2) && rounds(plain, 5) &&
         rounds(drafted, 1);
    // width transitions across all chain drafted plans (e.g. w15 -> w7 -> w3 -> w0 -> w3 -> w7 -> w15), steady-state
    // narrow replay, active-span settle_kept flushes (< FLYX_MAX_ROWS and > FLYX_MAX_ROWS with remainder), and
    // two-in-flight shrink/grow transitions
    const size_t narrow = chain_plans.front();
    const size_t mid = chain_plans[chain_plans.size() / 2];
    for (size_t k = chain_plans.size(); ok && k-- > 0;) ok = rounds(chain_plans[k], 1);
    ok = ok && rounds(plain, 1);
    for (size_t plan : chain_plans) ok = ok && rounds(plan, 1);
    ok = ok && rounds(narrow, 2);
    if (chain_plans.size() >= 3) ok = ok && rounds(mid, 2);
    ok = ok && rounds(plain, 3) && rounds(narrow, 1);
    ok = ok && rounds(plain, 21) && rounds(narrow, 1);
    ok = ok && launch(drafted) && launch(narrow) && read() && read();
    ok = ok && launch(narrow) && launch(drafted) && read() && read();
    if (chain_plans.size() >= 3) {
      ok = ok && launch(drafted) && launch(mid) && read() && read();
      ok = ok && launch(mid) && launch(narrow) && read() && read();
    }
    // two in flight, either order
    ok = ok && launch(plain) && launch(drafted) && read() && read() && launch(drafted) && launch(plain) && read() &&
         read();
    // rounds of two sequences on the rows the first kept (launch_batch runs the step on them first), plain and
    // drafted, then the first's own rounds again
    Session other(e);
    ok = ok && init_checked(other) &&
         api->prefill(e->prefill_plan(), other.seq(), prompt.data(), int32_t(prompt.size()), &g) == 0 &&
         api->read(other.seq(), &r) == 0 && rounds(plain, 5);
    for (const size_t plan : {plain, plain, drafted}) {
      const std::vector<flyx_plan*> plans(2, e->round_plan(plan));
      const std::vector<Session*> both{&s, &other};
      const std::vector<const flyx_gen_params*> gens(2, &g);
      flyx_round_result o{};
      ok = ok && launch_together(e, plans, both, gens) && read() && api->read(other.seq(), &o) == 0;
      if (ok) {
        out.insert(out.end(), {o.position, o.n_tokens, o.n_accepted, o.n_drafts});
        out.insert(out.end(), o.tokens, o.tokens + o.n_tokens);
      }
    }
    ok = ok && rounds(plain, 3) && rounds(drafted, 1);
    // a rewind into the last round
    ok = ok && rounds(plain, 3);
    if (ok) {
      const int32_t pos = int32_t(stream.size()) - 2;
      out.push_back(api->rewind(s.seq(), pos, stream[size_t(pos)]));
      stream.resize(size_t(pos) + 1);
      ok = out.back() == 1 && rounds(drafted, 2) && rounds(plain, 4) && rounds(drafted, 1) && rounds(narrow, 1);
    }
    // a checkpoint, rounds past it, its restore
    if (ok) {
      const int32_t at = api->checkpoint(s.seq(), 0);
      out.push_back(at);
      const std::vector<int32_t> back = stream;  // the stream at the checkpoint: its anchor at `at`
      ok = at == int32_t(stream.size()) - 1 && rounds(plain, 6) && rounds(drafted, 1);
      if (ok) {
        out.push_back(api->restore(s.seq(), 0, back.back()));
        stream = back;
        ok = out.back() == at && rounds(drafted, 1) && rounds(plain, 20) && rounds(drafted, 1);
      }
    }
    // a prompt continued after kept rows (non-multiple-of-16 eager settle_kept flush)
    if (ok) ok = rounds(plain, 19);
    if (ok) {
      stream.insert(stream.end(), prompt.begin(), prompt.begin() + std::ptrdiff_t(std::min<size_t>(prompt.size(), 6)));
      const std::vector<int32_t> more(stream.end() - std::ptrdiff_t(std::min<size_t>(prompt.size(), 6)) - 1,
                                      stream.end());  // the anchor, then the new tokens
      ok = api->prefill(e->prefill_plan(), s.seq(), more.data(), int32_t(more.size()), &g) == 0 &&
           api->read(s.seq(), &r) == 0;
      if (ok) {
        note(r);
        ok = rounds(drafted, 1) && rounds(plain, 3) && rounds(drafted, 1);
      }
    }
    if (!ok) out.push_back(-1);
    return out;
  };
  int with_kept = 0, with_each = 0, with_folded = 0;
  const std::vector<int64_t> a = script(kept.get(), &with_kept), b = script(each.get(), &with_each),
                             c = script(folded.get(), &with_folded);
  check(!a.empty() && a.back() != -1 && a == b && with_kept > 10,
        "kept taps: " + std::to_string(with_kept) + " drafted rounds, their drafts, confidences and tokens those of " +
            "every round's context step (" + std::to_string(a.size()) + " values against " +
            std::to_string(b.size()) + ")");
  check(!a.empty() && a.back() != -1 && a == c,
        "fold ahead: " + std::to_string(with_kept) + " drafted rounds, their drafts, confidences and tokens those of " +
            "every round folding its own (" + std::to_string(a.size()) + " values against " +
            std::to_string(c.size()) + ")");
  {
    auto beside = make(model, "cuda", true, g_block, KvFormat::binary16, "context_beside=1", false, 1024, -1);
    auto ahead = make(model, "cuda", true, g_block, KvFormat::binary16, "context_beside=0", false, 1024, -1);
    int with_beside = 0, with_ahead = 0;
    const bool plans = beside->widths() == widths && beside->round_trees() == trees && ahead->widths() == widths &&
                       ahead->round_trees() == trees;
    const std::vector<int64_t> d = plans ? script(beside.get(), &with_beside) : std::vector<int64_t>{},
                               e = plans ? script(ahead.get(), &with_ahead) : std::vector<int64_t>{};
    check(plans && !d.empty() && d.back() != -1 && d == e && d == b && with_beside > 10,
          "context beside: " + std::to_string(with_beside) + " drafted rounds on native drafter weights, their drafts, " +
              "confidences and tokens those of the step ahead of the drafting and kept_taps=0 (" +
              std::to_string(d.size()) + " values against " + std::to_string(e.size()) +
              (plans ? ")" : "; other round plans)"));
  }
  {
    auto beside = make(model, "cuda", true, g_block, KvFormat::binary16, "draft_weights=q8,context_beside=1", false,
                       1024, -1);
    auto ahead = make(model, "cuda", true, g_block, KvFormat::binary16, "draft_weights=q8,context_beside=0", false,
                      1024, -1);
    int with_beside = 0, with_ahead = 0;
    const bool plans = beside->widths() == widths && beside->round_trees() == trees && ahead->widths() == widths &&
                       ahead->round_trees() == trees;
    const std::vector<int64_t> d = plans ? script(beside.get(), &with_beside) : std::vector<int64_t>{},
                               e = plans ? script(ahead.get(), &with_ahead) : std::vector<int64_t>{};
    check(plans && !d.empty() && d.back() != -1 && d == e && with_beside > 10,
          "context beside: " + std::to_string(with_beside) + " drafted rounds on Q8_0 drafter weights, their drafts, " +
              "confidences and tokens those of the step ahead of the drafting (" + std::to_string(d.size()) +
              " values against " + std::to_string(e.size()) + (plans ? ")" : "; other round plans)"));
  }
  const json streamed_drafter = json::array({{{"kind", "drafter_weights"}, {"keep", "streamed"}}});
  auto continued = [&](Engine* e) {
    Session s(e);
    std::vector<int32_t> out;
    if (!init_checked(s)) return out;
    out = gen(s, prompt, 24).tokens;
    std::vector<int32_t> longer = prompt;
    longer.insert(longer.end(), out.begin(), out.end());
    longer.insert(longer.end(), prompt.begin(), prompt.begin() + std::ptrdiff_t(std::min<size_t>(prompt.size(), 6)));
    const std::vector<int32_t> more = gen(s, longer, 24).tokens;
    out.insert(out.end(), more.begin(), more.end());
    return out;
  };
  const std::vector<int32_t> ta = continued(hand_prefill(model, kept->options(), streamed_drafter).get()),
                             tb = continued(hand_prefill(model, each->options(), streamed_drafter).get());
  check(ta.size() == 48 && ta == tb,
        "kept taps beside a prefill plan streaming the drafter's weights: a continued prompt's tokens those of every "
        "round's context step");
}

// DFlash2's trees by default (Model::draft_trees_by_default): with the width chosen every round, its trees beside its
// chains on an attention-only target (a gated delta net's target drafts chains unless trees are asked for), the
// reference's tokens and plain decoding's for one seed; a pinned width (--width N) its chain of N, unless trees are
// asked for (--draft-trees): then a tree of N drafts in its place (plans.h build), the same tokens. A width of one
// draft has no tree.
void dflash2_trees_by_default(const std::string& model, const std::string& backend,
                              const std::vector<int32_t>& prompt, const std::vector<int32_t>& want) {
  const int N = static_cast<int>(want.size());
  std::string err;
  GenerateRequest rq;
  rq.prompt = prompt;
  rq.max_new_tokens = N;
  rq.ignore_eos = true;
  rq.sampling = SamplingParams{0.8f, 1.f, 0, 23};
  auto sampled = [&](Engine* e) {
    Session s(e);
    init_checked(s);
    std::vector<int32_t> toks;
    GenerateResult res;
    generate(s, rq, [&](std::string_view, const int32_t* t, int nt) {
      toks.insert(toks.end(), t, t + nt);
      return true;
    }, &res, &err);
    return toks;
  };
  auto greedy = [&](Engine* e) {
    Session s(e);
    init_checked(s);
    return gen(s, prompt, N).tokens;
  };
  auto has_trees = [](const Engine& e) {
    return std::find(e.round_trees().begin(), e.round_trees().end(), true) != e.round_trees().end();
  };
  auto plain = make(model, backend, false);
  const auto plain_sampled = sampled(plain.get());
  // the tiny Llama and Qwen3 targets attend alone; the tiny Qwen3.5's gated delta net layers keep chains by default
  const flyx_model_desc& desc = plain->model().desc();
  bool by_default = true;
  for (int i = 0; i < desc.n_blocks; ++i) by_default = by_default && desc.blocks[i].kind != FLYX_BLOCK_GDN;
  {
    auto chosen = make(model, backend, true, g_block, KvFormat::binary16, "", false, 512, -1);
    check(chosen->model().draft_trees_by_default() == by_default && chosen->options().draft_trees == by_default &&
              has_trees(*chosen) == by_default,
          std::string("DFlash2, width chosen every round: ") +
              (by_default ? "trees beside its chains by default (attention-only target)"
                          : "chains alone by default (a gated delta net's target)"));
    check(greedy(chosen.get()) == want && sampled(chosen.get()) == plain_sampled,
          "  its chosen rounds: the reference's tokens, plain decoding's sampled (T=0.8) for one seed");
  }
  constexpr int kWidth = 11;
  {
    auto chain = make(model, backend, true, g_block, KvFormat::binary16, "", false, 512, kWidth);
    check(!chain->options().draft_trees && !has_trees(*chain),
          "DFlash2 --width " + std::to_string(kWidth) + ": its chain of " + std::to_string(kWidth) + ", no trees");
  }
  {
    auto tree = make(model, backend, true, g_block, KvFormat::binary16, "", false, 512, kWidth, true);
    bool only_tree = has_trees(*tree);
    for (size_t i = 0; i < tree->widths().size(); ++i)
      if (tree->widths()[i] > 0) only_tree = only_tree && tree->round_trees()[i] && tree->widths()[i] == kWidth;
    check(only_tree, "DFlash2 --width " + std::to_string(kWidth) + " --draft-trees: a tree of " +
                         std::to_string(kWidth) + " drafts in its chain's place");
    check(greedy(tree.get()) == want && sampled(tree.get()) == plain_sampled,
          "  its tree rounds: the reference's tokens, plain decoding's sampled (T=0.8) for one seed");
  }
  {
    auto one = make(model, backend, true, g_block, KvFormat::binary16, "", false, 512, 1, true);
    check(!has_trees(*one) && greedy(one.get()) == want,
          "DFlash2 --width 1 --draft-trees: a chain of one draft (no tree of one), the reference's tokens");
  }
}

// Repeated-prompt end-checkpoint first-token replay: live state, rollback window, local checkpoint restore,
// RAM/disk SnapshotStore restore, changed sampling/penalties/grammar/thinking mask, edited-prompt fallback,
// and speculative drafter parity.
void repeated_prompt_replay(Engine* plain, Engine* spec, const std::vector<int32_t>& seed_prompt) {
  const int align = plain->prefill_align();
  const int target_len = std::min(256, std::max(align, (plain->options().max_ctx - 80) / align * align));
  const int n = target_len / align * align;
  std::vector<int32_t> p;
  p.reserve(size_t(n));
  for (int i = 0; i < n; ++i) p.push_back(seed_prompt[size_t(i) % seed_prompt.size()]);

  auto run_req = [](Session& s, GenerateRequest rq, std::vector<int>* passes = nullptr) {
    Out o;
    if (passes) {
      passes->clear();
      rq.on_prefill = [passes](int done, int) { passes->push_back(done); };
    }
    GenerateResult res;
    std::string err;
    const int rc = generate(s, rq,
                            [&](std::string_view, const int32_t* t, int nt) {
                              o.tokens.insert(o.tokens.end(), t, t + nt);
                              return true;
                            },
                            &res, &err);
    check(rc == 0, "repeated_prompt_replay: generate: " + err);
    o.usage = res.usage;
    o.reuse = res.reuse;
    return o;
  };
  auto make_req = [](const std::vector<int32_t>& prompt, int max_new, const SamplingParams& sp = {}) {
    GenerateRequest rq;
    rq.prompt = prompt;
    rq.max_new_tokens = max_new;
    rq.ignore_eos = true;
    rq.sampling = sp;
    return rq;
  };
  auto fresh = [&](Engine* e, const GenerateRequest& rq) {
    Session sf(e);
    init_checked(sf);
    return run_req(sf, rq);
  };

  constexpr int kOut = 16;
  const SamplingParams greedy{};
  const SamplingParams samp_a{0.9f, 0.9f, 16, 12345};
  const SamplingParams samp_b{1.1f, 0.85f, 8, 99999};
  const SamplingParams samp_pen{0.8f, 0.95f, 16, 4242, 1.2f, 0.8f};

  const Out want_greedy = fresh(plain, make_req(p, kOut, greedy));
  const Out want_a = fresh(plain, make_req(p, kOut, samp_a));
  const Out want_b = fresh(plain, make_req(p, kOut, samp_b));
  const Out want_pen = fresh(plain, make_req(p, kOut, samp_pen));

  // 1. Rollback window + past rollback window (checkpoint restore) + changed sampling & penalties.
  {
    Session s(plain);
    init_checked(s);
    std::vector<int> passes;
    const Out cold = run_req(s, make_req(p, 2, greedy), &passes);
    check(cold.usage.reused_tokens == 0 && cold.tokens == std::vector<int32_t>(want_greedy.tokens.begin(), want_greedy.tokens.begin() + 2),
          "prompt-end replay: cold baseline matches fresh");

    const Out in_window = run_req(s, make_req(p, kOut, greedy), &passes);
    check(in_window.usage.reused_tokens == n && passes == std::vector<int>{n} &&
              in_window.reuse.find("rolled back to prompt end") != std::string::npos &&
              in_window.tokens == want_greedy.tokens,
          "prompt-end replay: greedy retry inside rollback window (" + std::to_string(in_window.usage.reused_tokens) +
              "/" + std::to_string(n) + ", " + in_window.reuse + ", " +
              first_difference(in_window.tokens, want_greedy.tokens) + ")");

    // Advance well past FLYX_ROUND_SLOTS so the next retry must restore the prompt-end checkpoint (state by position
    // still rolls back).
    const std::string past = flyx::test::by_position(*plain) ? "rolled back to prompt end"
                                                              : "restored the prompt-end checkpoint";
    run_req(s, make_req(p, 40, greedy));
    const Out from_ckpt = run_req(s, make_req(p, kOut, greedy), &passes);
    check(from_ckpt.usage.reused_tokens == n && passes == std::vector<int>{n} &&
              from_ckpt.reuse.find(past) != std::string::npos &&
              from_ckpt.tokens == want_greedy.tokens,
          "prompt-end replay: greedy retry past rollback window (" + std::to_string(from_ckpt.usage.reused_tokens) +
              "/" + std::to_string(n) + ", " + from_ckpt.reuse + ", " +
              first_difference(from_ckpt.tokens, want_greedy.tokens) + ")");

    // Same prompt with fixed-seed stochastic sampling, repeated twice, then changed seed/top_k/top_p and penalties.
    const Out ra1 = run_req(s, make_req(p, kOut, samp_a), &passes);
    check(ra1.usage.reused_tokens == n && passes == std::vector<int>{n} && ra1.tokens == want_a.tokens,
          "prompt-end replay: greedy -> fixed-seed sampled (" + first_difference(ra1.tokens, want_a.tokens) + ")");
    const Out ra2 = run_req(s, make_req(p, kOut, samp_a), &passes);
    check(ra2.usage.reused_tokens == n && passes == std::vector<int>{n} && ra2.tokens == want_a.tokens,
          "prompt-end replay: repeated fixed-seed sampled matches fresh");
    const Out rb = run_req(s, make_req(p, kOut, samp_b), &passes);
    check(rb.usage.reused_tokens == n && passes == std::vector<int>{n} && rb.tokens == want_b.tokens,
          "prompt-end replay: changed seed/temp/top_p/top_k (" + first_difference(rb.tokens, want_b.tokens) + ")");
    const Out rpen = run_req(s, make_req(p, kOut, samp_pen), &passes);
    check(rpen.usage.reused_tokens == n && passes == std::vector<int>{n} && rpen.tokens == want_pen.tokens,
          "prompt-end replay: changed presence/frequency penalties (" +
              first_difference(rpen.tokens, want_pen.tokens) + ")");

    // A thinking budget (at least 1 token, which leaves the replayed first token to the model): its close forced at
    // the second token, a token the greedy reply has at neither of the two.
    const int vocab = plain->model().desc().vocab;
    int32_t forced_tok = (want_greedy.tokens[1] + 1) % vocab;
    if (forced_tok == want_greedy.tokens[0]) forced_tok = (forced_tok + 1) % vocab;
    GenerateRequest rq_think = make_req(p, kOut, greedy);
    rq_think.thinking_budget = 1;
    rq_think.thinking_inside = true;
    rq_think.thinking_close = {forced_tok};
    const Out want_think = fresh(plain, rq_think);
    const Out got_think = run_req(s, rq_think, &passes);
    check(got_think.usage.reused_tokens == n && passes == std::vector<int>{n} && got_think.tokens.size() > 1 &&
              got_think.tokens[0] == want_greedy.tokens[0] && got_think.tokens[1] == forced_tok &&
              got_think.tokens[1] != want_greedy.tokens[1] && got_think.tokens == want_think.tokens,
          "prompt-end replay: a thinking budget's close forced after the replayed first token (" +
              first_difference(got_think.tokens, want_think.tokens) + ")");

    // Grammar mask that rejects the greedy first token and accepts an alternate ASCII token.
    std::string gram_tag;
    const std::string g0 = plain->tokenizer().decode({want_greedy.tokens[0]});
    for (int32_t tok = 0; tok < vocab && gram_tag.empty(); ++tok) {
      if (tok == want_greedy.tokens[0]) continue;
      const std::string txt = plain->tokenizer().decode({tok});
      if (txt.empty() || txt.size() > 8) continue;
      bool printable = true;
      for (unsigned char ch : txt)
        if (ch < 33 || ch > 126) printable = false;
      if (!printable || (!g0.empty() && txt[0] == g0[0])) continue;
      try {
        const std::string cand =
            json{{"type", "structural_tag"}, {"format", {{"type", "const_string"}, {"value", txt + "Z"}}}}.dump();
        std::string gerr;
        auto m = plain->grammar().matcher(cand, &gerr);
        if (m && m->accept(tok) && !m->accept(want_greedy.tokens[0])) gram_tag = cand;
      } catch (const std::exception&) {
      }
    }
    if (!gram_tag.empty()) {
      std::string gerr;
      auto m_fresh = plain->grammar().matcher(gram_tag, &gerr);
      auto m_rep = plain->grammar().matcher(gram_tag, &gerr);
      if (m_fresh && m_rep) {
        GenerateRequest rq_gf = make_req(p, 4, greedy);
        rq_gf.grammar = m_fresh.get();
        const Out want_g = fresh(plain, rq_gf);
        GenerateRequest rq_gr = make_req(p, 4, greedy);
        rq_gr.grammar = m_rep.get();
        const Out got_g = run_req(s, rq_gr, &passes);
        check(got_g.usage.reused_tokens == n && passes == std::vector<int>{n} && !got_g.tokens.empty() &&
                  got_g.tokens[0] != want_greedy.tokens[0] && got_g.tokens == want_g.tokens,
              "prompt-end replay: grammar mask rejects prior first token (" +
                  first_difference(got_g.tokens, want_g.tokens) + ")");
      }
    }

    // SnapshotStore RAM + disk restore of prompt-end checkpoint (when prompt >= kSnapshotWorth = 256).
    if (n >= 256) {
      // Refresh greedy run so the prompt-end checkpoint is current.
      run_req(s, make_req(p, 4, greedy));
      SnapshotStore ram_store(uint64_t(128) << 20, 65536);
      std::string why;
      const int saved = s.save_to(ram_store, &why);
      check(saved == n, "prompt-end replay: saved prompt-end checkpoint to RAM SnapshotStore (" + why + ")");
      Session s_ram(plain);
      init_checked(s_ram);
      s_ram.set_store(&ram_store);
      const Out from_ram = run_req(s_ram, make_req(p, kOut, samp_b), &passes);
      check(from_ram.usage.reused_tokens == n && passes == std::vector<int>{n} && from_ram.tokens == want_b.tokens,
            "prompt-end replay: restored from RAM SnapshotStore with new sampling (" +
                std::to_string(from_ram.usage.reused_tokens) + "/" + std::to_string(n) + ", " +
                first_difference(from_ram.tokens, want_b.tokens) + ")");

      {
        const ScratchDir disk_dir("flyx-replay-disk");
        SnapshotStore disk_store(0, 65536);
        std::string derr;
        check(disk_store.set_disk(os::from_path(disk_dir.path()), uint64_t(128) << 20, &derr),
              "prompt-end replay: set_disk: " + derr);
        const int saved_disk = s.save_to(disk_store, &why);
        disk_store.settle();
        check(saved_disk == n && disk_store.on_disk() >= 1,
              "prompt-end replay: saved prompt-end checkpoint to disk SnapshotStore (" + why + ")");
        Session s_disk(plain);
        init_checked(s_disk);
        s_disk.set_store(&disk_store);
        const Out from_disk = run_req(s_disk, make_req(p, kOut, samp_a), &passes);
        check(from_disk.usage.reused_tokens == n && passes == std::vector<int>{n} && from_disk.tokens == want_a.tokens,
              "prompt-end replay: restored from disk SnapshotStore with new sampling (" +
                  std::to_string(from_disk.usage.reused_tokens) + "/" + std::to_string(n) + ", " +
                  first_difference(from_disk.tokens, want_a.tokens) + ")");
      }
    }

    // Edited prompt fallbacks past rollback window: extended reuses full prompt-end checkpoint `n`, while
    // diverged/shorter end-edits reuse the preceding pass boundary (`before_last`) rather than dropping to 0, or with
    // state by position, in passes of a round's rows, all they share (but the last token, which runs again).
    const int chunk = plain->prefill_chunk();
    const int prev_pass = n > chunk ? (n - 1) / chunk * chunk : 0;
    const int short_len = prev_pass > 0 ? std::max(prev_pass + 2, n - 5) : n - 5;
    auto p_short = std::vector<int32_t>(p.begin(), p.begin() + std::min(n - 1, short_len));
    auto p_flip = p;
    p_flip.back() = (p_flip.back() + 1) % vocab;
    auto p_ext = p;
    p_ext.insert(p_ext.end(), {1 % vocab, 2 % vocab, 3 % vocab});
    const bool deep = flyx::test::by_position(*plain) && chunk <= FLYX_MAX_ROWS;
    const int shared_short = deep ? int(p_short.size()) - 1 : prev_pass;
    auto setup_edited = [&](Session& se) {
      init_checked(se);
      GenerateRequest rqp = make_req(p, 40, greedy);
      rqp.checkpoints = {n};
      run_req(se, rqp);
      // Confirm an exact replay preserves the `before_last` checkpoint at `prev_pass`.
      const Out rep = run_req(se, make_req(p, 40, greedy));
      check(rep.usage.reused_tokens == n,
            "prompt-end replay: exact replay before edited fallback (" + rep.reuse + ")");
    };
    struct EditCase {
      const char* label;
      std::vector<int32_t> prompt;
      int want_reused;
    };
    for (const auto& ec : std::vector<EditCase>{
             {"extended", p_ext, n},
             {"diverged", p_flip, deep ? n - 1 : prev_pass},
             {"shorter", p_short, shared_short},
         }) {
      Session se(plain);
      setup_edited(se);
      const Out got_e = run_req(se, make_req(ec.prompt, 8, greedy));
      const Out want_e = fresh(plain, make_req(ec.prompt, 8, greedy));
      check(got_e.usage.reused_tokens == ec.want_reused && got_e.tokens == want_e.tokens,
            std::string("prompt-end replay: edited prompt fallback (") + ec.label + ", reused " +
                std::to_string(got_e.usage.reused_tokens) + "/" + std::to_string(ec.want_reused) + ", " + got_e.reuse +
                "): " + first_difference(got_e.tokens, want_e.tokens));
    }
  }

  // 1b. Non-aligned prompt length when prefill_align > 1: in-window rewind (Path 2) still replays from `n_u`,
  // while past-window skips unaligned prompt-end checkpointing and safely falls back to the aligned checkpoint.
  if (align > 1) {
    const int n_u = std::min(2 * align + 5, plain->options().max_ctx - 80);
    if (n_u > align && n_u % align != 0) {
      std::vector<int32_t> pu;
      pu.reserve(size_t(n_u));
      for (int i = 0; i < n_u; ++i) pu.push_back(seed_prompt[size_t(i) % seed_prompt.size()]);
      const int aligned_ck = n_u / align * align;
      const Out want_ug = fresh(plain, make_req(pu, kOut, greedy));
      const Out want_ua = fresh(plain, make_req(pu, kOut, samp_a));
      Session su(plain);
      init_checked(su);
      std::vector<int> passes;
      GenerateRequest rqc = make_req(pu, 2, greedy);
      rqc.checkpoints = {aligned_ck};
      run_req(su, rqc);
      const Out u_rw_g = run_req(su, make_req(pu, 2, greedy), &passes);
      check(u_rw_g.usage.reused_tokens == n_u && passes == std::vector<int>{n_u} &&
                u_rw_g.reuse.find("rolled back to prompt end") != std::string::npos &&
                u_rw_g.tokens == std::vector<int32_t>(want_ug.tokens.begin(), want_ug.tokens.begin() + 2),
            "prompt-end replay: non-aligned in-window greedy (" + std::to_string(u_rw_g.usage.reused_tokens) + "/" +
                std::to_string(n_u) + ", " + u_rw_g.reuse + ")");
      const Out u_rw_a = run_req(su, make_req(pu, kOut, samp_a), &passes);
      check(u_rw_a.usage.reused_tokens == n_u && passes == std::vector<int>{n_u} &&
                u_rw_a.reuse.find("rolled back to prompt end") != std::string::npos && u_rw_a.tokens == want_ua.tokens,
            "prompt-end replay: non-aligned in-window sampled (" + first_difference(u_rw_a.tokens, want_ua.tokens) +
                ")");
      // Advance past rollback window: unaligned prompt-end checkpoint was skipped, so fallback resumes at aligned_ck.
      GenerateRequest rq_past = make_req(pu, 40, greedy);
      rq_past.checkpoints = {aligned_ck};
      run_req(su, rq_past);
      const Out u_past = run_req(su, make_req(pu, kOut, greedy), &passes);
      check(u_past.usage.reused_tokens == aligned_ck && u_past.tokens == want_ug.tokens,
            "prompt-end replay: non-aligned past-window falls back to aligned checkpoint (" +
                std::to_string(u_past.usage.reused_tokens) + "/" + std::to_string(aligned_ck) + ", " + u_past.reuse +
                ", " + first_difference(u_past.tokens, want_ug.tokens) + ")");
    }
  }

  // 2. Speculative decoding (drafter attached): exact parity vs plain on both Path 2 (in-window rewind)
  // and Path 3 (past rollback window checkpoint restore), verifying drafted rounds run cleanly after replay.
  if (spec) {
    Session ss(spec);
    init_checked(ss);
    std::vector<int> passes;
    std::vector<flyx_round_result> trace;
    run_req(ss, make_req(p, 2, greedy));  // 1 round: inside FLYX_ROUND_SLOTS - 1 (= 2) rollback window
    ss.trace = &trace;
    const Out sg_rw = run_req(ss, make_req(p, 2, greedy), &passes);
    ss.trace = nullptr;
    int drafted_rw = 0;
    for (size_t i = 1; i < trace.size(); ++i) drafted_rw += trace[i].n_drafts > 0;
    check(sg_rw.usage.reused_tokens == n && passes == std::vector<int>{n} &&
              sg_rw.reuse.find("rolled back to prompt end") != std::string::npos && drafted_rw > 0 &&
              sg_rw.tokens == std::vector<int32_t>(want_greedy.tokens.begin(), want_greedy.tokens.begin() + 2),
          "prompt-end replay (" + std::string(spec->drafter()) + "): greedy inside rollback window (" +
              std::to_string(sg_rw.usage.reused_tokens) + "/" + std::to_string(n) + ", drafted=" +
              std::to_string(drafted_rw) + ", " + sg_rw.reuse + ")");
    trace.clear();
    ss.trace = &trace;
    const Out sa_rw = run_req(ss, make_req(p, kOut, samp_a), &passes);
    ss.trace = nullptr;
    int drafted_sa_rw = 0;
    for (size_t i = 1; i < trace.size(); ++i) drafted_sa_rw += trace[i].n_drafts > 0;
    check(sa_rw.usage.reused_tokens == n && passes == std::vector<int>{n} &&
              sa_rw.reuse.find("rolled back to prompt end") != std::string::npos && drafted_sa_rw > 0 &&
              sa_rw.tokens == want_a.tokens,
          "prompt-end replay (" + std::string(spec->drafter()) + "): sampled inside rollback window (" +
              std::to_string(sa_rw.usage.reused_tokens) + "/" + std::to_string(n) + ", drafted=" +
              std::to_string(drafted_sa_rw) + ", " + sa_rw.reuse + ", " +
              first_difference(sa_rw.tokens, want_a.tokens) + ")");

    run_req(ss, make_req(p, 40, greedy));  // past rollback window
    const Out sg = run_req(ss, make_req(p, kOut, greedy), &passes);
    check(sg.usage.reused_tokens == n && passes == std::vector<int>{n} &&
              sg.reuse.find("restored the prompt-end checkpoint") != std::string::npos &&
              sg.tokens == want_greedy.tokens,
          "prompt-end replay (" + std::string(spec->drafter()) + "): greedy past rollback (" +
              std::to_string(sg.usage.reused_tokens) + "/" + std::to_string(n) + ", " + sg.reuse + ", " +
              first_difference(sg.tokens, want_greedy.tokens) + ")");
    const Out sa = run_req(ss, make_req(p, kOut, samp_a), &passes);
    check(sa.usage.reused_tokens == n && passes == std::vector<int>{n} && sa.tokens == want_a.tokens,
          "prompt-end replay (" + std::string(spec->drafter()) + "): fixed-seed sampled (" +
              first_difference(sa.tokens, want_a.tokens) + ")");
    const Out sb = run_req(ss, make_req(p, kOut, samp_b), &passes);
    check(sb.usage.reused_tokens == n && passes == std::vector<int>{n} && sb.tokens == want_b.tokens,
          "prompt-end replay (" + std::string(spec->drafter()) + "): changed seed (" +
              first_difference(sb.tokens, want_b.tokens) + ")");
  }
}

std::pair<uint64_t, uint64_t> pool_weights(const Engine& e, bool spec) {
  interfaces::ManifestRequest r;
  r.phase = interfaces::ManifestPhase::decode;
  r.round_rows = 1;
  r.context = 64;
  r.speculation = spec;
  uint64_t target = 0, drafter = 0;
  for (const auto& o : e.build_adjusted_manifest(r).objects)
    if (o.kind == interfaces::ObjectKind::dense_weights || o.kind == interfaces::ObjectKind::expert_group ||
        o.kind == interfaces::ObjectKind::embed_weights || o.kind == interfaces::ObjectKind::head_weights)
      target += o.bytes;
    else if (o.kind == interfaces::ObjectKind::drafter_weights)
      drafter += o.bytes;
  return {target, drafter};
}

int plain_only(const json& g, const std::string& model, const std::string& backend, const std::string& required) {
  auto plain = make(model, backend, false);
  auto plain8 = make(model, backend, false, "", KvFormat::fp8);
  if (backend == "cuda") {
    const auto prompt = g["cases"][0]["prompt"].get<std::vector<int32_t>>();
    Session resident(plain.get());
    init_checked(resident);
    const auto expected = gen(resident, prompt, 12).tokens;
    for (bool keep_first : {false, true}) {
      const char* cap = keep_first ? "stream after first layer" : "stream all layers";
      auto streamed = streamed_prefill(model, plain->options(), keep_first);
      Session session(streamed.get());
      init_checked(session);
      check(gen(session, prompt, 12).tokens == expected, std::string(cap) + " preserves greedy tokens");
      const auto other = g["cases"][1]["prompt"].get<std::vector<int32_t>>();
      batch_rounds(streamed.get(), {prompt, other}, {0, 0},
                   std::string(cap) + " interleaves streamed rounds from two sessions");
    }
    EngineOptions tiered_options = plain->options();
    tiered_options.kv_gpu = 0;
    tiered_options.kv_ram = 1'000'000'000;
    auto tiered = streamed_prefill(model, tiered_options, true);
    Session session(tiered.get());
    init_checked(session);
    const bool same = gen(session, prompt, 12).tokens == expected;
    const flyx_graph_stats gs = graph_stats(tiered.get(), session);
    check(same && gs.from_graph > 0, "streamed prefill beside host K/V: greedy tokens from round graphs (" +
                                         std::to_string(gs.from_graph) + " from a graph, " +
                                         std::to_string(gs.without_graph) + " without)");
    auto sdec = streamed_decode(model, plain->options());
    {
      Session s(sdec.get());
      init_checked(s);
      const bool same_dec = gen(s, prompt, 12).tokens == expected;
      const flyx_graph_stats ds = graph_stats(sdec.get(), s);
      check(same_dec && ds.from_graph > 0,
            "streamed decode (every dense layer through the decode dense ring): greedy tokens from round graphs (" +
                std::to_string(ds.from_graph) + " from a graph, " + std::to_string(ds.without_graph) + " without)");
      // Seeded sampling matches plain non-streamed decoding bit-for-bit (Gate 4).
      SamplingParams samp;
      samp.temperature = 0.8f;
      samp.top_p = 0.95f;
      samp.seed = 42;
      Session sp_plain(plain.get()), sp_dec(sdec.get());
      init_checked(sp_plain);
      init_checked(sp_dec);
      check(gen(sp_dec, prompt, 12, nullptr, samp).tokens == gen(sp_plain, prompt, 12, nullptr, samp).tokens,
            "streamed decode (plain): seeded sampling matches non-streamed decode");
    }
    batch_rounds(sdec.get(), {prompt, g["cases"][1]["prompt"].get<std::vector<int32_t>>()}, {0, 0},
                 "streamed decode: rounds of two sessions one after the other");
    // The dense MLPs on the CPU (dense_cpu=1, where the CPU runs them) and each such layer's rest through the decode
    // dense ring: the CPU Q4_K MLP gives the GPU's bits, so the tokens are plain decoding's.
    EngineOptions cpu_options = plain->options();
    cpu_options.backend_options += std::string(cpu_options.backend_options.empty() ? "" : ",") + "dense_cpu=1";
    auto cdec = streamed_decode(model, cpu_options);
    {
      Session s(cdec.get());
      init_checked(s);
      check(gen(s, prompt, 12).tokens == expected,
            "dense MLPs on the CPU, their layers' rests through the decode dense ring: greedy tokens");
      SamplingParams samp;
      samp.temperature = 0.8f;
      samp.top_p = 0.95f;
      samp.seed = 42;
      Session sp_plain(plain.get()), sp_cpu(cdec.get());
      init_checked(sp_plain);
      init_checked(sp_cpu);
      check(gen(sp_cpu, prompt, 12, nullptr, samp).tokens == gen(sp_plain, prompt, 12, nullptr, samp).tokens,
            "dense MLPs on the CPU: seeded sampling matches non-streamed decode");
    }
  }
  prefill_only_checks(plain.get(), g["cases"][0]["prompt"].get<std::vector<int32_t>>());
  repeated_prompt_replay(plain.get(), nullptr, g["cases"][0]["prompt"].get<std::vector<int32_t>>());
  flyx::test::shared_preamble(*plain, g["cases"][0]["prompt"].get<std::vector<int32_t>>(), 0, "plain");
  refused_session(plain.get(), g["cases"][0]["prompt"].get<std::vector<int32_t>>());
  // Prompt passes of up to 64 rows, as a real prompt takes them (the engines above pass 16 rows at a time, which run
  // the kernels of a round's 1..16 rows): GEMMs of more rows, the prefill MLP's own epilogue (without adapters).
  auto passes64 = make(model, backend, false, "", KvFormat::binary16, "", false, 512, kReferenceWidth, false, -1, "exact", -1, 64);
  flyx::test::shared_preamble(*passes64, g["cases"][0]["prompt"].get<std::vector<int32_t>>(), 0,
                              "plain, passes of up to 64 rows");
  std::printf("backend %s, model %s, no drafter\n", plain->backend_name().c_str(), model.c_str());
  // A file with a drafter of its own: with every drafter it has (--drafter all), as the engine takes them, and with
  // --drafter none; both must give the reference's tokens.
  std::vector<std::unique_ptr<Engine>> drafting;
  auto d = make(model, backend, true, "all", KvFormat::binary16, "", required.empty(), 512, required.empty() ? -1 : kReferenceWidth);
  if (!required.empty()) check(d->drafter() == required, "the backend runs the fixture's " + required + " drafter");
  if (d->model().drafters() > 0) {
    std::string rounds;
    for (size_t i = 0; i < d->widths().size(); ++i) rounds += (i ? ", " : "") + d->round_name(i);
    const std::string mine = d->model().drafter();
    std::printf("drafter %s of the file's %s: rounds %s\n", d->drafter(), mine.c_str(), rounds.c_str());
    bool drafts = false;
    for (int r : d->round_drafters()) drafts |= r >= 0;
    check(std::string(d->drafter()) == mine && drafts,
          "the drafter in use is the one whose rounds run (" + std::string(d->drafter()) + ")");
    EngineOptions o;
    o.backend = backend;
    o.max_ctx = 512;
    // The file's drafters by name: one, or all of them where it has several ("mtp+dflash2": the tiny Qwen3.5's).
    o.drafter = mine.find('+') == std::string::npos ? mine : "all";
    o.lora_file = g_lora_file;
    std::string why;
    Engine named;
    check(named.load(model, o, &why), "--drafter " + mine + ": loads (" + why + ")");
    drafting.push_back(std::move(d));
    drafting.push_back(make(model, backend, true, "none", KvFormat::binary16, "", true, 512, -1));
  }
  int k = 0;
  std::string err;
  {  // The K/V cache the caller does not choose: resolved from Model::default_kv_format(),
     // regardless of free GPU memory.
    EngineOptions o;
    o.backend = backend;
    o.max_ctx = 512;
    o.speculative = false;
    Engine e;
    check(e.load(model, o, &err), "default K/V cache: load: " + err);
    check(e.model().default_kv_format() == KvFormat::fp8 && e.options().kv == FLYX_KV_FP8,
          "default K/V cache: FP8 on " + e.model_file().arch());
  }
  // A file held to its own plain decoding is held to it after a prompt's pass of more than 16 rows too, but where its
  // passes round apart from its rounds, so that a near tie parts them: where its golden file says so
  // ("own_through_passes": false: the tiny gpt-oss, whose 8-bit inputs on the pass kernels give other bits than a
  // round's, numerics.md), or where the model the engine opened gives a weight one rounding of its inputs in passes of
  // more than 16 rows and another in rounds (FLYX_ACT_NVFP4_BF16: on sm_120a, with --activations unset, every NVFP4
  // matrix whose K is a multiple of 128, the tiny Llama's NVFP4 copy whatever its file declares; FLYX_ACT_MXFP8_Q8), or
  // where the CUDA backend's int8 block GEMM takes the passes of its k- and i-quants (option i8_block).
  const flyx_model_desc& opened = plain->model().desc();
  bool inputs_round_apart = false;
  for (int i = 0; i < opened.n_weights; ++i)
    inputs_round_apart = inputs_round_apart || opened.weights[i].activations == FLYX_ACT_NVFP4_BF16 ||
                         opened.weights[i].activations == FLYX_ACT_MXFP8_Q8;
  if (backend == "cuda" && test::i8_block_device(plain->device()))
    for (int i = 0; i < opened.n_weights; ++i)
      if (const flyx_weight& w = opened.weights[i]; w.t && w.t->ndim == 2 && w.activations == FLYX_ACT_Q8)
        inputs_round_apart = inputs_round_apart || (flyx_block_values(w.t->dtype) == 256 && w.t->shape[1] % 256 == 0);
  const bool own_through_passes = g.value("own_through_passes", true) && !inputs_round_apart;
  // There the same pass is held with a round's inputs (--activations bf16, i8_block=0) to that engine's own plain
  // decoding, so the pass kernels and the prefill MLP's epilogue stay held on every GPU.
  const auto round_inputs = [&](int prefill_chunk) {
    EngineOptions o = plain->options();
    o.activations = "bf16";
    if (backend == "cuda") o.backend_options += std::string(o.backend_options.empty() ? "" : ",") + "i8_block=0";
    o.prefill_chunk = prefill_chunk;
    auto e = std::make_unique<Engine>();
    std::string why;
    if (!e->load(model, o, &why)) {
      std::printf("load failed (a round's inputs in passes): %s\n", why.c_str());
      std::exit(1);
    }
    return e;
  };
  std::unique_ptr<Engine> plain_alike, passes64_alike;
  if (inputs_round_apart && g.value("own_through_passes", true)) {
    plain_alike = round_inputs(plain->options().prefill_chunk);
    passes64_alike = round_inputs(64);
  }
  // The prompt and its first N - 8 tokens in one pass of more than 16 rows, then its last 8 tokens.
  const auto through_pass = [](Engine* passes, const std::vector<int32_t>& prompt, const std::vector<int32_t>& want,
                               const std::string& what) {
    const int N = static_cast<int>(want.size()), at = N - 8;
    auto p5 = prompt;
    p5.insert(p5.end(), want.begin(), want.begin() + at);
    Session s64(passes);
    init_checked(s64);
    const auto got = gen(s64, p5, N - at).tokens;
    check(got == std::vector<int32_t>(want.begin() + at, want.end()),
          "a prompt of " + std::to_string(p5.size()) + " tokens in one pass" + what + " (" +
              first_difference(got, std::vector<int32_t>(want.begin() + at, want.end())) + ")");
  };
  for (const auto& c : g["cases"]) {
    auto prompt = c["prompt"].get<std::vector<int32_t>>();
    Session sp(plain.get());
    if (!init_checked(sp)) continue;
    // A case without the reference's tokens (golden_llama_nvfp4.json: the reference has no Llama of NVFP4 weights)
    // holds the file to its own plain decoding, as every check below does (rule 4).
    const bool own = !c.contains("tokens");
    auto want = own ? gen(sp, prompt, 48).tokens : c["tokens"].get<std::vector<int32_t>>();
    const int N = static_cast<int>(want.size());
    if (own)
      std::printf("case %d: prompt %zu tokens, its own plain decoding\n", k++, prompt.size());
    else
      std::printf("case %d: prompt %zu tokens, min margin %.3g\n", k++, prompt.size(), c["min_margin"].get<double>());
    auto o = gen(sp, prompt, N);
    check(o.tokens == want, "plain decode: " + str(o.tokens));
    for (size_t i = 0; i < drafting.size(); ++i) {
      Session sd(drafting[i].get());
      init_checked(sd);
      const Out result = gen(sd, prompt, N);
      if (i == 0 && !required.empty()) check(result.usage.drafted > 0, required + " drafted tokens in this run");
      check(result.tokens == want,
            std::string(i == 0 ? "--drafter all (in use: " : "--drafter none (in use: ") +
                drafting[i]->drafter() + "): the same");
    }
    {
      Session s8(plain8.get());
      init_checked(s8);
      check(static_cast<int>(gen(s8, prompt, N).tokens.size()) == N, "fp8 kv cache: decodes");
    }
    auto p2 = prompt;
    p2.insert(p2.end(), want.begin(), want.begin() + N - 2);
    o = gen(sp, p2, 2);
    check(o.tokens == std::vector<int32_t>(want.end() - 2, want.end()), "continue the session");
    check(o.usage.reused_tokens == static_cast<int>(p2.size()) - 1,
          "  reused " + std::to_string(o.usage.reused_tokens) + " of " + std::to_string(p2.size()));
    auto p3 = prompt;
    p3.insert(p3.end(), want.begin(), want.begin() + 20);
    o = gen(sp, p3, N - 20);
    check(o.tokens == std::vector<int32_t>(want.begin() + 20, want.end()), "continue from an earlier point");
    std::printf("       reused %d of %zu tokens\n", o.usage.reused_tokens, p3.size());
    auto p4 = prompt;
    p4.back() = (p4.back() + 1) % 300;
    o = gen(sp, p4, 16);
    Session fresh(plain.get());
    init_checked(fresh);
    check(o.tokens == gen(fresh, p4, 16).tokens, "edited prompt: reused session == fresh session");
    if (own && !own_through_passes) {
      std::printf("  --   a prompt in one pass of more than 16 rows: its own tokens not held (passes round apart%s)\n",
                  inputs_round_apart ? ": its inputs" : "");
      if (passes64_alike) {
        Session sb(plain_alike.get());
        init_checked(sb);
        through_pass(passes64_alike.get(), prompt, gen(sb, prompt, N).tokens,
                     ", inputs as a round's: its own tokens so after it");
      }
    } else {
      through_pass(passes64.get(), prompt, want, ": the reference's tokens after it");
    }
    if (k == 1) {  // rounds of several sequences (launch_batch: the server's, two requests or more), plain decoding
      size_t round = plain->widths().size();
      for (size_t i = 0; i < plain->widths().size(); ++i)
        if (plain->widths()[i] == 0) round = i;
      auto other = prompt;
      other[0] = (other[0] + 7) % 300;
      auto twice = prompt;
      twice.insert(twice.end(), prompt.begin(), prompt.end());
      check(round < plain->widths().size(), "rounds of several sequences: a plain round");
      if (round < plain->widths().size())
        batch_rounds(plain.get(), {prompt, other, twice}, {round, round, round},
                     "rounds of three sequences, plain decoding");
    }
    // A gated delta net's tree recurrence stages 16 rows: a file with one (the tiny Qwen3.5 beside a LoRA adapter)
    // lowers no tree past them, which golden.json's checks hold.
    bool attention_only = true;
    const flyx_model_desc& desc = plain->model().desc();
    for (int i = 0; i < desc.n_blocks; ++i) attention_only = attention_only && desc.blocks[i].kind != FLYX_BLOCK_GDN;
    if (k == 1 && backend == "cuda" && attention_only) {  // a second architecture's tree rounds (attention only)
      SamplingParams greedy, sampled, penalized;
      sampled.temperature = 0.8f;
      sampled.seed = 7;
      penalized.presence_penalty = 0.5f;
      penalized.frequency_penalty = 0.3f;
      {  // without wide rows (backend option wide=0) a round verifies 16 rows at most
        auto narrow = make(model, backend, false, "", KvFormat::binary16, "wide=0");
        const GivenTrees t(narrow.get(), {2 * FLYX_MAX_ROWS - 1}, false);
        check(!t.lowered(), "wide=0: no tree round of " + std::to_string(2 * FLYX_MAX_ROWS) + " rows" + t.refusal());
      }
      // Trees of 31 drafts beside the engine's (32 rows: the GEMMs, the head and the choice 16 rows at a time), lowered
      // here on the engine's wide rows (wide=1): an engine lowers no tree of more than 16 rows of its own (plans.h,
      // tree_widths).
      auto we = make(model, backend, false, "", KvFormat::binary16, "wide=1"), we8 = make(model, backend, false, "", KvFormat::fp8, "wide=1");
      GivenTrees trees(we.get(), {2 * FLYX_MAX_ROWS - 1}), trees8(we8.get(), {2 * FLYX_MAX_ROWS - 1});
      check(trees.lowered() && trees8.lowered(),
            "tree rounds of 31 drafts: lowered" + trees.refusal() + trees8.refusal());
      tree_rounds(we.get(), prompt, greedy, "tree rounds", {.trees = &trees.plans()});
      tree_rounds(we.get(), prompt, sampled, "tree rounds, sampling", {.trees = &trees.plans()});
      tree_rounds(we8.get(), prompt, greedy, "tree rounds, fp8 kv cache", {.trees = &trees8.plans()});
      // Past 16 rows too: a row's penalties count its ancestors' drafts, the relaxed rules' statistics every row's
      // and their drafts' logits gathered 16 rows at a time.
      tree_rounds(we.get(), prompt, penalized, "tree rounds, penalties", {.trees = &trees.plans()});
      tree_rounds(we.get(), prompt, greedy, "tree rounds, min-p 1 (only the top token qualifies)",
                  {.trees = &trees.plans(), .min_p = 1.f});
      // Trees of 47 and 63 drafts, the most a round verifies (FLYX_MAX_WIDE_ROWS rows).
      const GivenTrees wide(we.get(), {FLYX_MAX_WIDE_ROWS - 17, FLYX_MAX_WIDE_ROWS - 1}, false);
      check(wide.lowered(), "tree rounds of 47 and 63 drafts: lowered" + wide.refusal());
      if (wide.lowered()) {
        tree_rounds(we.get(), prompt, greedy, "tree rounds of 47 and 63 drafts", {.trees = &wide.plans()});
        tree_rounds(we.get(), prompt, sampled, "tree rounds of 47 and 63 drafts, sampling",
                    {.trees = &wide.plans()});
        // A round launched while the one before it is in flight, its drafts behind that round's hidden path.
        tree_rounds(we.get(), prompt, sampled, "tree rounds of 47 and 63 drafts two in flight, sampling",
                    {.trees = &wide.plans(), .two_in_flight = true});
      }
      // K/V all in host memory: a tree round's rows staged after the text's for every attention;
      // every width from 3 to 63 drafts, read one at a time and two in flight.
      auto host = make(model, backend, false, "", KvFormat::binary16, "wide=1", false, 512, kReferenceWidth, false, 0);
      const GivenTrees host_trees(host.get(), {2 * FLYX_MAX_ROWS - 1, FLYX_MAX_WIDE_ROWS - 1});
      check(host_trees.lowered(),
            "tree rounds of 31 and 63 drafts, K/V in host memory: lowered" + host_trees.refusal());
      tree_rounds(host.get(), prompt, greedy, "tree rounds, K/V in host memory", {.trees = &host_trees.plans()});
      tree_rounds(host.get(), prompt, greedy, "tree rounds two in flight, K/V in host memory",
                  {.trees = &host_trees.plans(), .two_in_flight = true});
      tree_round_before_strata(model, backend, prompt);
    }
  }
  context_end(model, backend, g["cases"][0]["prompt"].get<std::vector<int32_t>>());
  adaptive_stopping(model, backend, g["cases"][0]["prompt"].get<std::vector<int32_t>>());
  if (backend == "cuda") wide_rounds(model, backend, g["cases"][0]["prompt"].get<std::vector<int32_t>>());
  return flyx::test::finish("golden_test");
}

// A session's round graphs and its shares of batch graphs (the backend's graph_stats), and its
// rounds' total.
flyx_graph_stats graph_stats(Engine* e, Session& s) {
  flyx_graph_stats st{};
  if (!e->api()->graph_stats || e->api()->graph_stats(s.seq(), &st) != 0) st = {};
  return st;
}

// `rounds` rounds of several sequences (launch_batch) of plan p, every sequence's read after each.
bool batched(Engine* e, flyx_plan* p, const std::vector<Session*>& sessions, int rounds) {
  const auto* api = e->api();
  flyx_gen_params g{};
  g.top_p = 1.f;
  std::vector<flyx_plan*> plans(sessions.size(), p);
  const std::vector<const flyx_gen_params*> gens(sessions.size(), &g);
  flyx_round_result r{};
  for (int i = 0; i < rounds; ++i) {
    // under the decode home the Scheduler publishes for the batch (launch_together)
    if (!launch_together(e, plans, sessions, gens)) return false;
    for (Session* s : sessions)
      if (api->read(s->seq(), &r) != 0) return false;
  }
  return true;
}

// The device memory this process holds: its own share where the system tells it (flyx_memory_info::process: Windows'
// count, which no other program moves), else what the whole device has in use.  The graph tests below measured the
// device's free memory, and on a desktop that moves under them: over eight runs of a graph test on an RTX 5070 Ti
// the graphs took 18,432 KiB by the process's share every time and 4,288 to 32,576 KiB by the free memory (one of them
// past the bound).
int64_t device_held(Engine* e) {
  flyx_memory_info mi{};
  e->api()->memory(e->bmodel(), &mi);
  return mi.process ? int64_t(mi.process) : int64_t(mi.total) - int64_t(mi.free);
}

// Every lookup round of e on s once (launch and read, greedy), after a round of plan 0, its drafts that round's last
// token.
bool looked_up(Engine* e, Session& s) {
  flyx_gen_params g{};
  g.top_p = 1.f;
  flyx_round_result r{};
  if (e->api()->launch(e->round_plan(0), s.seq(), &g) != 0 || e->api()->read(s.seq(), &r) != 0) return false;
  for (size_t k = 0; k < e->lookup_widths().size(); ++k) {
    const std::vector<int32_t> drafts(size_t(e->lookup_widths()[k]), r.n_tokens > 0 ? r.tokens[r.n_tokens - 1] : 0);
    g.drafts = drafts.data();
    g.n_drafts = int32_t(drafts.size());
    g.drafts_at = r.position;
    if (e->api()->launch(e->lookup_plan(k), s.seq(), &g) != 0 || e->api()->read(s.seq(), &r) != 0) return false;
  }
  return true;
}

// The sessions' round graphs inside what they lease.  Sessions kept alive, each having run every kind of round its
// engine has (every round plan in turn, drafted trees among them where the K/V are read exactly, every lookup round,
// the rounds the engine chooses on a text that repeats; sampled, with a penalty, with relaxed acceptance: graphs
// of other heads, for which a session gives up the ones it ran least lately; rounds of two sessions batched, past the
// hits that capture their graph), with the K/V on the GPU and MTP's window (mtp_window=32: its
// draft steps read the last 32 positions past 256), and with the K/V and every layer's low-bit copy in host memory,
// across auto's switch:
//   * the room what the lease with graphs has more than the lease without (the backend's own figure), and the rounds
//     the sessions ran without a graph few: one in kWithoutPart at most (a room too tight for the rounds a session
//     runs, which then gives up graphs it needs again, fails here);
//   * the device memory the sessions took more with graphs than without within the rooms they leased, give or take
//     the driver's last piece of 2 MiB and 2 MiB for what other programs did meanwhile (the driver keeps what the
//     graphs a session gave up held, for the next: what they took is the most the sessions' graphs ever held, and
//     more where pieces were left part used, which the rooms' pool part is for): a bound per graph that falls short
//     (a kernel node counted at half its bytes) fails here;
//   * not loose ones: the graphs counted under twice what they took, the rooms under twice that count;
//   * every kernel's parameters known to the driver, and none past the bound per node was measured with
//     (backends/cuda/backend.h: kGraphParamBytes).
// Case `which` of the two (each in a process of its own: the driver keeps a destroyed graph's memory for the next ones,
// which would take none of the device's), one engine at a time (a real model's two would not fit beside each other).
// `tight`: those two, where the model's graphs are as large as the prices are tight
// for (the tiny Llama's rounds are smaller: plain decoding's alone leased 3.9 times what they took).
void graph_memory(const std::string& model, const std::string& backend, const std::vector<int32_t>& prompt,
                  const std::string& drafter, int which, bool tight = true) {
  constexpr uint64_t kGraphParamBound = 1024;
  constexpr int kSessions = 8, kBatched = 12;  // past BatchRounds::kGraphWarmHits (8): captured, then replayed
  constexpr int64_t kWithoutPart = 6;  // a change of head runs up to kGraphRecent (8) rounds without: 7 a session here
  constexpr int64_t kMiB = 1 << 20, kPiece = 2 * kMiB, kOthers = 2 * kMiB;
  std::vector<int32_t> twice = prompt;
  twice.insert(twice.end(), prompt.begin(), prompt.end());
  SamplingParams sampled, penalized, relaxed;
  sampled.temperature = 0.8f;
  sampled.seed = 7;
  penalized = sampled;
  penalized.presence_penalty = 0.5f;
  relaxed.accept_min_p = 0.3f;
  struct Case {
    const char* what;
    int kv_gpu;
    const char* kv_method;
    int kv_copy_gpu;
    std::string options;
    bool trees;  // drafted trees (their rounds read every position exactly: not beside strata)
  };
  const Case cases[] = {
      {"K/V on the GPU", -1, "exact", -1, "mtp_window=32", true},
      {"K/V and the copies in host memory, auto's switch at 48", 0, "auto", 0,
       "strata_denom=8,strata_least=1,strata_from=48", false},
  };
  {
    const Case& c = cases[std::clamp(which, 0, 1)];
    struct Taken {
      // billed: what the sessions' own bills lease (Engine::reserve_session), the paged K/V slots' owner at the
      // engine's B1 and every other session at its Bn (exec::CommittedSessionBills, ABI 113): not kSessions times
      // session_bytes(), which is B1's (the cached full_session_ bill) while seven of the eight build OFF.
      int64_t each = 0, device = 0, leased = 0, billed = -1, held = 0, room = 0, from_graph = 0, without_graph = 0;
      int owners = 0;
      uint64_t params = 0, unknown = 0;
      size_t rounds = 0, lookup = 0;
    };
    auto take = [&](const std::string& graphs) {
      const std::string options = c.options + (c.options.empty() || graphs.empty() ? "" : ",") + graphs;
      auto e = make(model, backend, true, drafter, KvFormat::binary16, options, true, 512, -1, c.trees, c.kv_gpu, c.kv_method,
                    c.kv_copy_gpu);
      std::vector<size_t> every(e->widths().size());
      for (size_t i = 0; i < every.size(); ++i) every[i] = i;
      std::vector<std::unique_ptr<Session>> kept;
      Taken t;
      const int64_t held0 = device_held(e.get()), used0 = int64_t(e->ledger().used());
      for (int i = 0; i < kSessions; ++i) {
        kept.push_back(std::make_unique<Session>(e.get()));
        Session& s = *kept.back();
        if (!init_checked(s)) break;
        while (s.commit(0, 0)) {
        }  // the graphs of its likeliest rounds first, as the server's next session has them
        s.rounds().cycle(every);
        gen(s, prompt, int(2 * every.size()) + 8);  // every round plan twice
        // and every lookup round (its drafts given), which the chooser takes by the clock on a text that repeats:
        // the rooms count their graphs, so each is launched here, its graph captured on its first launch
        check(looked_up(e.get(), s), std::string("graph memory, ") + c.what + ": every lookup round launched");
        s.rounds().cycle({});
        gen(s, twice, 32);
        gen(s, twice, 24, nullptr, sampled);
        gen(s, twice, 24, nullptr, penalized);
        gen(s, twice, 24, nullptr, relaxed);
      }
      for (size_t i = 1; i < kept.size(); i += 2)
        check(batched(e.get(), e->round_plan(0), {kept[i - 1].get(), kept[i].get()}, kBatched),
              std::string("graph memory, ") + c.what + ": rounds of two sessions batched");
      for (auto& s : kept) {
        const flyx_graph_stats st = graph_stats(e.get(), *s);
        check(e->api()->graph_capture_attempts && e->api()->graph_capture_attempts(s->seq()) >= st.captured,
              std::string("graph memory, ") + c.what + ": the clock sees at least every graph kept");
        t.held += int64_t(st.held);
        t.room += int64_t(st.room);
        t.from_graph += int64_t(st.from_graph);
        t.without_graph += int64_t(st.without_graph);
        t.params = std::max(t.params, st.params_most);
        t.unknown += st.params_unknown;
      }
      t.each = int64_t(e->session_bytes());
      t.device = device_held(e.get()) - held0;
      t.leased = int64_t(e->ledger().used()) - used0;
      if (const exec::CommittedSessionBills bills = e->committed_session_bills(); bills.known) {
        t.billed = 0;
        for (const auto& s : kept) {
          if (!s->seq()) continue;  // refused: no lease kept (init_checked failed above)
          t.owners += s->paged_owner() ? 1 : 0;
          t.billed += int64_t(s->paged_owner() ? bills.first_device : bills.additional_device);
        }
      }
      t.rounds = e->widths().size();
      t.lookup = e->lookup_widths().size();
      return t;
    };
    const Taken off = take("graphs=0"), on = take("");
    const std::string at = std::string("graph memory, ") + c.what + ": ";
    const int64_t room = on.each - off.each, graphs = on.device - off.device;
    check(room > 0 && on.room == kSessions * room && off.room == 0 && off.from_graph == 0,
          at + "a session leases its arena (" + std::to_string(off.each >> 10) + " KiB) and room for its graphs (" +
              std::to_string(room >> 10) + " KiB: " + std::to_string(on.rounds) + " rounds, " +
              std::to_string(on.lookup) + " lookup rounds), the backend's own figure; none with graphs off");
    check(on.from_graph > 0 && on.without_graph * kWithoutPart <= on.from_graph + on.without_graph &&
              on.billed >= 0 && on.leased == on.billed && off.billed >= 0 && off.leased == off.billed,
          at + std::to_string(kSessions) + " sessions' rounds: " + std::to_string(on.from_graph) + " from a graph, " +
              std::to_string(on.without_graph) + " without (one in " + std::to_string(kWithoutPart) +
              " at most); their graphs " + std::to_string(on.held >> 10) + " KiB of " + std::to_string(on.room >> 10) +
              "; leased " + std::to_string(on.leased >> 10) + " KiB, their bills " + std::to_string(on.billed >> 10) +
              " KiB (" + std::to_string(on.owners) + " owner of the paged K/V slots; graphs off " +
              std::to_string(off.leased >> 10) + " and " + std::to_string(off.billed >> 10) + " KiB, " +
              std::to_string(off.owners) + ")");
    check(graphs <= on.room + kPiece + kOthers && graphs > 0,
          at + "they took " + std::to_string(graphs >> 10) + " KiB of the device's memory past their arenas (" +
              std::to_string(off.device >> 10) + " KiB with graphs off), within the " + std::to_string(on.room >> 10) +
              " KiB of rooms they leased");
    if (tight) {
      // Not loose ones.  What the graphs took follows what the sessions hold at the end, and that follows the clock:
      // the width chooser times its rounds, so the graphs a session ends with differ from run to run (ten runs on an
      // RTX 5070 Ti: 140,794 to 152,642 KiB counted, 102,400 to 112,640 taken, of 215,680 KiB of rooms).  Against the
      // rooms themselves "under twice what they took" was 1.91 to 2.11: it failed four runs of the ten.  Each half
      // of it holds every run: the count against what was taken, the rooms against the count.  That second half held
      // only with every lookup round launched (looked_up): left to the chooser, a session ran some of them or none,
      // and NVFP4's rooms were 1.68 to 2.13 times the count on an RTX PRO 6000 Workstation, 1.25 on the Server
      // edition, where it ran them all.
      const std::string counts = " (" + std::to_string(on.room >> 10) + " KiB of rooms, " +
                                 std::to_string(on.held >> 10) + " counted, " + std::to_string(graphs >> 10) +
                                 " taken)";
      check(on.held < 2 * std::max<int64_t>(graphs, kPiece),
            at + "their graphs counted under twice what they took" + counts);
      check(on.room < 2 * on.held, at + "the rooms under twice what their graphs are counted at" + counts);
    }
    check(on.params <= kGraphParamBound && on.unknown == 0,
          at + "no round graph's kernel takes more than " + std::to_string(kGraphParamBound) +
              " bytes of parameters (" + std::to_string(on.params) + "; the driver did not say for " +
              std::to_string(on.unknown) + ")");
  }
}

// Rounds alone (launch and read, greedy) of plan p on session s.
bool alone(Engine* e, flyx_plan* p, Session& s, int rounds) {
  flyx_gen_params g{};
  g.top_p = 1.f;
  flyx_round_result r{};
  for (int i = 0; i < rounds; ++i)  // under its own decode home (launch_on), not the last batch's
    if (!launch_on(e, p, s, &g) || e->api()->read(s.seq(), &r) != 0) return false;
  return true;
}

// A session left alone after rounds batched with three others in turn: the batch graphs it was in give way to its own
// rounds' graph within the kGraphRecent (8) rounds after, judged by its own rounds however few batches run since,
// and its rounds run from that graph from then on.  Plain decoding: a room of one plan's graph and one batch share
// and the pool's part, which the three batch graphs' shares and its own graph do not fit in together.
void graph_after_batch(const std::string& model, const std::string& backend, const std::vector<int32_t>& prompt) {
  auto e = make(model, backend, false, "", KvFormat::binary16, "", false, 512, 0);
  if (!e->api()->graph_stats) return;
  flyx_plan* plan = e->round_plan(0);
  Session a(e.get()), b(e.get()), c(e.get()), d(e.get());
  if (!init_checked(a) || !init_checked(b) || !init_checked(c) || !init_checked(d)) return;
  for (Session* s : {&a, &b, &c, &d}) gen(*s, prompt, 1);
  bool ok = true;
  for (int i = 0; i < 16 && ok; ++i)
    ok = batched(e.get(), plan, {&a, &b}, 1) && batched(e.get(), plan, {&a, &c}, 1) &&
         batched(e.get(), plan, {&a, &d}, 1);
  check(ok, "graph after batches: 48 rounds of two sessions batched, three pairs in turn");
  const flyx_graph_stats before = graph_stats(e.get(), a);
  constexpr int kAlone = 40;
  std::vector<uint64_t> from;  // from_graph after each round alone
  for (int i = 0; i < kAlone && ok; ++i) {
    ok = alone(e.get(), plan, a, 1);
    from.push_back(graph_stats(e.get(), a).from_graph);
  }
  const flyx_graph_stats after = graph_stats(e.get(), a);
  // The first round alone tries to capture its own graph. Even when the recent batch graphs leave it no room,
  // the capture held up the host. A retry that fits is a separate attempt.
  const uint64_t attempts = e->api()->graph_capture_attempts ? e->api()->graph_capture_attempts(a.seq()) : 0;
  check(attempts >= after.captured + (after.without_graph > before.without_graph ? 1u : 0u),
        "graph after batches: " + std::to_string(attempts) + " capture attempts for " +
            std::to_string(after.captured) + " graphs kept");
  const uint64_t last = ok ? from.back() - from[size_t(kAlone - 21)] : 0;  // of its last 20 rounds alone
  check(ok && before.from_graph >= 16 && last == 20 && after.held <= after.room,
        "graph after batches: of 48 batched rounds " + std::to_string(before.from_graph) +
            " from a graph; alone after them, its last 20 of " + std::to_string(kAlone) + " rounds from its graph (" +
            std::to_string(last) + "), " + std::to_string(after.held >> 10) + " KiB held of " +
            std::to_string(after.room >> 10));
}

// A session that goes from rounds alone to rounds batched with another and back, again and again (a server's long
// request while short ones come and go beside it): its room holds its own graph and its share of the batch graph
// together, so after the first time round it captures nothing more and runs every round from a graph.
void graph_switching(const std::string& model, const std::string& backend, const std::vector<int32_t>& prompt) {
  auto e = make(model, backend, false, "", KvFormat::binary16, "", false, 512, 0);
  if (!e->api()->graph_stats) return;
  flyx_plan* plan = e->round_plan(0);
  Session a(e.get()), b(e.get());
  if (!init_checked(a) || !init_checked(b)) return;
  gen(a, prompt, 1);
  gen(b, prompt, 1);
  constexpr int kTurns = 4, kRounds = 16;  // past BatchRounds::kGraphWarmHits (8) batched, past kGraphRecent alone
  bool ok = batched(e.get(), plan, {&a, &b}, kRounds) && alone(e.get(), plan, a, kRounds);
  const flyx_graph_stats first = graph_stats(e.get(), a);
  for (int i = 1; i < kTurns && ok; ++i)
    ok = batched(e.get(), plan, {&a, &b}, kRounds) && alone(e.get(), plan, a, kRounds);
  const flyx_graph_stats last = graph_stats(e.get(), a);
  const uint64_t captured = last.captured - first.captured, without = last.without_graph - first.without_graph;
  check(ok && first.captured >= 2 && captured == 0 && without == 0,
        "graph switching: a session batched and alone in turn, " + std::to_string(kTurns) + " times " +
            std::to_string(kRounds) + " rounds each: graphs captured " + std::to_string(first.captured) +
            " the first time, then " + std::to_string(captured) + "; rounds without a graph then " +
            std::to_string(without) + " (" + std::to_string(last.held >> 10) + " KiB held of " +
            std::to_string(last.room >> 10) + ")");
}

// What seq_size counts for round plans no session ran yet: a greedy round of each captured on a sequence of its own
// whose device arena is one piece of memory under all its addresses (the backend's counting sequence), against each
// plan's first graph on a session of the same layout that runs it.  Two engines alike, the same rounds lowered on each
// past the load's (plain decoding and each of the drafter's widths, chains): on one seq_size counts them, on the other
// a session of 64 tokens runs them first.  Every plan then counted the same way on both, seq_size gives the same.
void graph_count_capture(const std::string& model, const std::string& backend, const std::vector<int32_t>& prompt,
                         bool spec) {
  auto a = make(model, backend, spec), b = make(model, backend, spec);
  if (!b->api()->graph_stats) return;
  struct Lowered {
    Engine* e;
    std::vector<flyx_plan*> plans;
    ~Lowered() {
      for (flyx_plan* p : plans) e->api()->plan_free(p);
    }
  } on_a{a.get(), {}}, on_b{b.get(), {}};
  std::vector<std::pair<int, int>> rounds = {{0, -1}};  // (width, drafter)
  for (size_t i = 0; i < a->widths().size(); ++i)
    if (a->widths()[i] > 0 && a->round_drafters()[i] >= 0 && !a->round_trees()[i])
      rounds.emplace_back(a->widths()[i], a->round_drafters()[i]);
  const auto* api = b->api();
  const flyx_seq_layout layout{64, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
  // Open s before lowering on_a.plans / on_b.plans, so that seq_size does not pre-count on_b.plans on the counting
  // sequence before s runs them. Freed before the two seq_size below, as the bare sequence was.
  std::string why;
  flyx_graph_stats st_before{}, st{};
  bool ran = true;
  {
    plan::SessionPlan bill;
    bill.layout = layout;
    bill.sizing_epoch = b->full_session().sizing_epoch;
    if (ran && api->seq_size(b->bmodel(), &layout, &bill.size) != 0) {
      ran = false;
      why = std::string("seq_size: ") + api->last_error();
    }
    Session s(b.get());
    if (ran && !s.init(bill, &why)) ran = false;
    if (ran && api->graph_stats(s.seq(), &st_before) != 0) {
      ran = false;
      why = std::string("graph_stats(before): ") + api->last_error();
    }
    for (const auto& [w, d] : rounds)
      for (Lowered* on : {&on_a, &on_b}) {
        auto program = on->e->model().round_program(w, d, false);
        const flyx_program rp{FLYX_PHASE_ROUND, w, w + 1, static_cast<int32_t>(program.size()), program.data()};
        flyx_plan* p = nullptr;
        if (on->e->api()->lower(on->e->bmodel(), &rp, &p) == 0) on->plans.push_back(p);
      }
    if (ran && (on_a.plans.size() != rounds.size() || on_b.plans.size() != rounds.size())) {
      ran = false;
      why = "a plan not lowered";
    }
    flyx_gen_params g{};
    g.limit = 0;
    flyx_round_result r{};
    const int n = std::min<int>(8, int(prompt.size()));
    if (ran && (api->prefill(b->prefill_plan(), s.seq(), prompt.data(), n, &g) != 0 || api->read(s.seq(), &r) != 0)) {
      ran = false;
      why = std::string("prefill: ") + api->last_error();
    }
    for (flyx_plan* p : on_b.plans)
      if (ran && (!launch_on(b.get(), p, s, &g, &why) || api->read(s.seq(), &r) != 0)) {
        ran = false;
        if (why.empty()) why = std::string("read: ") + api->last_error();
      }
    if (ran && api->graph_stats(s.seq(), &st) != 0) {
      ran = false;
      why = std::string("graph_stats: ") + api->last_error();
    }
    if (ran)
      check(api->graph_capture_attempts && api->graph_capture_attempts(s.seq()) == st.captured,
            "round graphs: one capture attempt per graph when every plan fits");
  }
  const uint64_t new_captured = st.captured - st_before.captured;
  flyx_seq_size counted{}, run{};
  const bool sized = a->api()->seq_size(a->bmodel(), &layout, &counted) == 0 &&
                     api->seq_size(b->bmodel(), &layout, &run) == 0;
  check(ran && new_captured == rounds.size() && sized && counted.device == run.device,
        "round graphs counted on the counting sequence as on a session that runs them (" +
            std::to_string(rounds.size()) + " plans lowered past the load's, " + std::to_string(new_captured) +
            " graphs captured on the session" + (ran ? std::string() : ", not run: " + why) + "): " +
            std::to_string(counted.device) + " and " + std::to_string(run.device) + " bytes a session of 64 tokens");
}

}  // namespace

// Sessions and engines give their device memory back: what this process holds of the device (device_held: its own
// share where the system tells it, else the whole device's use) before and after 20 sessions, and after an engine,
// come and go.  The whole device's use is every program's, so this runs as a test of its own that runs alone
// (--device-memory; cuda_device_memory in tests/CMakeLists.txt), and the golden tests beside each other.
int device_memory(const std::string& model, const std::string& backend, const std::vector<int32_t>& prompt) {
  auto spec = make(model, backend, true);
  auto plain = make(model, backend, false, "none");
  // The whole device's use moves with other programs too (on WSL, the desktop): 64 MiB.  The process's own share came
  // back to the KiB in every run (RTX 5070 Ti, driver 610.88, also beside another program taking and freeing up to
  // 1 GiB every few seconds): 8 MiB, four of the driver's 2 MiB pages, and a leak of 1 MiB a session shows.
  flyx_memory_info mi{};
  plain->api()->memory(plain->bmodel(), &mi);
  const int64_t slack = mi.process ? 8ll << 20 : 64ll << 20;
  std::string err;
  const int64_t before = device_held(plain.get());
  for (int i = 0; i < 20; ++i) {
    Session t(spec.get());
    if (!init_checked(t)) break;
    gen(t, prompt, 8);
  }
  const int64_t after = device_held(plain.get());
  check(after <= before + slack,
        "20 sessions made and freed: device memory back (" + std::to_string((after - before) >> 20) + " MB apart)");
  const int64_t e0 = device_held(plain.get());
  {
    auto extra = make(model, backend, true);
    Session t(extra.get());
    init_checked(t);
    gen(t, prompt, 8);
  }
  const int64_t e1 = device_held(plain.get());
  check(e1 <= e0 + slack,
        "an engine loaded and unloaded: device memory back (" + std::to_string((e1 - e0) >> 20) + " MB apart)");
  graph_memory(model, backend, prompt, "all", 0);
  graph_after_batch(model, backend, prompt);
  graph_switching(model, backend, prompt);
  graph_count_capture(model, backend, prompt, false);
  graph_count_capture(model, backend, prompt, true);
  if (g_block == "dspine") {
    flyx_memory_info with{}, without{};
    const auto* api = spec->api();
    const bool measured = api->memory(spec->bmodel(), &with) == 0 && api->memory(plain->bmodel(), &without) == 0;
    // Where the weights live in the paged runtime (flyx_memory_info::paged_device > 0), both the target weights and
    // DSpine's drafter weights are objectified into the paged pool (memory().weights == 0 for both, spec_pool_draft > 0
    // for DSpine's drafter_weights objects).
    const bool paged = with.paged_device > 0 || without.paged_device > 0;
    const auto [spec_pool, spec_pool_draft] = paged ? pool_weights(*spec, true) : std::pair<uint64_t, uint64_t>{};
    const auto [plain_pool, plain_pool_draft] = paged ? pool_weights(*plain, false) : std::pair<uint64_t, uint64_t>{};
    const uint64_t with_held = with.weights + spec_pool + spec_pool_draft;
    const uint64_t plain_held = without.weights + plain_pool + plain_pool_draft;
    const bool weights_ok =
        paged ? (with.paged_device > 0 && without.paged_device > 0 && with.weights == 0 && without.weights == 0 &&
                 plain_pool > 0 && plain_pool_draft == 0 && spec_pool_draft > 0 && spec_pool == plain_pool &&
                 plain_pool <= without.paged_device && spec_pool + spec_pool_draft <= with.paged_device)
              : with.weights > without.weights;
    check(measured && weights_ok && with_held >= plain_held,
          "DSpine weights: " + std::to_string(with_held) + " bytes held (plain " + std::to_string(plain_held) +
              "; legacy " + std::to_string(with.weights) + " and " + std::to_string(without.weights) +
              ", paged weights " + std::to_string(spec_pool) + " and " + std::to_string(plain_pool) + " of pools " +
              std::to_string(with.paged_device) + " and " + std::to_string(without.paged_device) + "), draft " +
              std::to_string(spec_pool_draft));
  }
  return flyx::test::finish("golden_test");
}

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  auto args = os::utf8_arguments(argc, argv);
  // --device-memory[=MODE], anywhere: the device memory checks alone (cuda_device_memory*), MODE the round graphs'
  // alone (below); "sessions" for the flag without one.
  std::string memory_checks;
  for (size_t i = 1; i < args.size();) {
    if (args[i] != "--device-memory" && args[i].rfind("--device-memory=", 0) != 0) {
      ++i;
      continue;
    }
    memory_checks = args[i] == "--device-memory" ? "sessions" : args[i].substr(16);
    args.erase(args.begin() + ptrdiff_t(i));
  }
  // --copy-ring, anywhere: strata's copies in host memory through the copy ring at long contexts alone
  // (copy_ring_rounds; golden_cuda_copy_ring).
  bool copy_ring = false;
  for (size_t i = 1; i < args.size();) {
    if (args[i] != "--copy-ring") {
      ++i;
      continue;
    }
    copy_ring = true;
    args.erase(args.begin() + ptrdiff_t(i));
  }
  const bool memory_mode = memory_checks.empty() || memory_checks == "sessions" || memory_checks == "graphs" ||
                           memory_checks == "rooms" || memory_checks == "tiers";
  if (args.size() < 3 || !memory_mode) {
    std::fprintf(stderr, "usage: golden_test ASSET_DIR BACKEND [VARIANT [MODEL [LORA_DIR|- [REQUIRED_DRAFTER]]]] "
                         "[--device-memory[=graphs|rooms|tiers]] [--copy-ring]  (--device-memory: the device "
                         "memory checks alone; --copy-ring: the copy ring's at long contexts alone)\n");
    return 2;
  }
  const std::string& dir = args[1];
  const std::string& backend = args[2];
  // "_nvfp4": the NVFP4 copy of the model; "_qwen3": the tiny Qwen3; "_llama": the tiny Llama (no q/k norms);
  // "_window": a drafter that attends a sliding window of 8 (shorter than its block); "_causal": the same window,
  // causal attention within the block
  const std::string variant = args.size() > 3 ? "_" + args[3] : "";
  const std::string reference = dir + "/golden" + variant + ".json";
  std::ifstream f(os::to_path(reference), std::ios::binary);
  if (!f) {
    std::fprintf(stderr, "cannot open golden reference %s\n", reference.c_str());
    return 1;
  }
  json g;
  try {
    g = json::parse(f);
  } catch (const json::parse_error& ex) {
    std::fprintf(stderr, "%s: %s\n", reference.c_str(), ex.what());
    return 1;
  }
  const std::string model = args.size() > 4 ? args[4] : dir + "/tiny" + variant + ".flyx";
  g_reference_width = g.value("width", 15);
  g_block = flyx::drafter_source_kind(model);
  if (args.size() > 5 && args[5] != "-") g_lora_file = args[5];
  if (copy_ring) {
    copy_ring_rounds(model, backend, g["cases"][0]["prompt"].get<std::vector<int32_t>>());
    return flyx::test::finish("golden_test");
  }
  if (!memory_checks.empty()) {
    const auto prompt = g["cases"][0]["prompt"].get<std::vector<int32_t>>();
    if (memory_checks == "sessions") return device_memory(model, backend, prompt);
    // The round graphs alone, on any model given, every drafter it has: the K/V on the GPU (graphs; rooms: without
    // the rooms' bound from above, for a model of smaller graphs), or the K/V and the copies in host memory across
    // auto's switch (tiers).
    graph_memory(model, backend, prompt, "all", memory_checks == "tiers" ? 1 : 0, memory_checks != "rooms");
    return flyx::test::finish("golden_test");
  }
  if (g.value("plain_only", false)) return plain_only(g, model, backend, args.size() > 6 ? args[6] : "");
  auto spec = make(model, backend, true);
  auto plain = make(model, backend, false);
  prefill_only_checks(plain.get(), g["cases"][0]["prompt"].get<std::vector<int32_t>>());
  repeated_prompt_replay(plain.get(), spec.get(), g["cases"][0]["prompt"].get<std::vector<int32_t>>());
  flyx::test::shared_preamble(*plain, g["cases"][0]["prompt"].get<std::vector<int32_t>>(), 0, "plain");
  flyx::test::shared_preamble(*spec, g["cases"][0]["prompt"].get<std::vector<int32_t>>(), 0, spec->drafter());
  refused_session(plain.get(), g["cases"][0]["prompt"].get<std::vector<int32_t>>());
  // Drafts are compared with the reference's from engines that draft from
  // exact weights; the others draft from NVFP4 copies (the output must not
  // change, only the drafts may).
  auto spec_exact = backend == "cpu_ref" ? nullptr : make(model, backend, true, g_block, KvFormat::binary16, "draft_weights=exact");
  auto spec_nvfp4 = backend == "cpu_ref" ? nullptr : make(model, backend, true, g_block, KvFormat::binary16, "draft_weights=nvfp4");
  auto spec_q8 = backend == "cpu_ref" ? nullptr : make(model, backend, true, g_block, KvFormat::binary16, "draft_weights=q8");
  auto mtp = make(model, backend, true, "mtp", KvFormat::binary16, backend == "cuda" ? "draft_weights=exact" : "");
  auto mtp_q = make(model, backend, true, "mtp");
  // Every drafter the model has: rounds of each at a fixed width (MTP 7, DFlash2 15), and the
  // drafter and width chosen every round.
  auto both = make(model, backend, true, "all");
  auto both_chosen = make(model, backend, true, "all", KvFormat::binary16, "", false, 512, -1);
  // FP8 and NVFP4 K/V caches: drafting must never change output (Gate 4).
  auto plain8 = make(model, backend, false, g_block, KvFormat::fp8);
  auto spec8 = make(model, backend, true, g_block, KvFormat::fp8);
  auto mtp8 = make(model, backend, true, "mtp", KvFormat::fp8);
  auto plain4 = make(model, backend, false, g_block, KvFormat::nvfp4);
  auto spec4 = make(model, backend, true, g_block, KvFormat::nvfp4);
  auto mtp4 = make(model, backend, true, "mtp", KvFormat::nvfp4);
  auto both4 = make(model, backend, true, "all", KvFormat::nvfp4, "", false, 512, -1);
  // Stream target layers past the first beside this drafter, including its oracle runs.
  auto streamed = backend == "cuda" ? streamed_prefill(model, spec->options(), true) : nullptr;
  // Every dense layer streamed in decode beside this drafter (its verify rounds' rows) and beside MTP.
  auto streamed_dec = backend == "cuda" ? streamed_decode(model, spec->options()) : nullptr;
  auto streamed_mtp = backend == "cuda" ? streamed_decode(model, make(model, backend, true, "mtp")->options()) : nullptr;
  std::printf("backend %s, drafts per round %d\n", spec->backend_name().c_str(), spec->width());
  // Before any session teaches the engine a round's cost, the load's price holds at every context.
  {
    auto longer = make(model, backend, true, "all", KvFormat::binary16, "", false, 2048, -1);
    const auto& costs = longer->round_costs();
    bool flat = longer->widths().size() > 1 && longer->round_costs_timed();
    for (size_t i = 0; i < longer->widths().size(); ++i)
      flat = flat && !costs.learned(i) && costs.cost(i, 64) == costs.cost(i, 2048);
    check(flat, "every round starts at the same price at 64 and 2048 tokens");
  }

  // The engine's own behaviour (sampling, penalties, grammars, lookup drafts, kept checkpoints, requests taking turns,
  // stop strings) is the same code whatever the prompt: held on one case of the file, the first whose penalties change
  // its tokens (make_tiny.py makes one), so that they are held to the reference's too.  Every case holds the drafters.
  size_t behaviour_case = 0;
  for (size_t i = 0; i < g["cases"].size(); ++i)
    if (const json& pen = g["cases"][i]["penalty"]; !pen.is_null() && pen["differs"].get<bool>()) {
      behaviour_case = i;
      break;
    }
  int k = 0;
  for (const auto& c : g["cases"]) {
    auto prompt = c["prompt"].get<std::vector<int32_t>>();
    auto want = c["tokens"].get<std::vector<int32_t>>();
    const int N = static_cast<int>(want.size());
    std::printf("case %d: prompt %zu tokens, min margin %.3g\n", k++, prompt.size(), c["min_margin"].get<double>());

    Session sp(plain.get());
    std::string err;
    if (!init_checked(sp)) continue;
    auto o = gen(sp, prompt, N);
    check(o.tokens == want, "plain decode: " + str(o.tokens));

    {
      Session a8(plain8.get()), b8(spec8.get()), c8(mtp8.get());
      init_checked(a8);
      init_checked(b8);
      init_checked(c8);
      const auto t8 = gen(a8, prompt, N).tokens;
      check(gen(b8, prompt, N).tokens == t8 && gen(c8, prompt, N).tokens == t8,
            "fp8 kv cache: " + block_label() + " and MTP decode == plain decode");
    }
    {
      Session a4(plain4.get()), b4(spec4.get()), c4(mtp4.get()), d4(both4.get());
      init_checked(a4);
      init_checked(b4);
      init_checked(c4);
      init_checked(d4);
      const auto t4 = gen(a4, prompt, N).tokens;
      check(t4.size() == size_t(N) && gen(b4, prompt, N).tokens == t4 && gen(c4, prompt, N).tokens == t4 &&
                gen(d4, prompt, N).tokens == t4,
            "nvfp4 kv cache: " + block_label() + ", MTP, and all drafters == plain decode");
      if (k == 1) {
        // Forced long accepted runs (oracle drafts from plain4's own tokens)
        Session so4(spec4.get());
        init_checked(so4);
        spec4->api()->set_oracle(so4.seq(), t4.data(), static_cast<int32_t>(t4.size()));
        check(gen(so4, prompt, N).tokens == t4, "nvfp4 kv cache: oracle drafts (forced long accepted runs)");
        spec4->api()->set_oracle(so4.seq(), nullptr, 0);

        // Fixed-seed sampling: plain4 == spec4 == mtp4 == both4
        SamplingParams samp;
        samp.temperature = 0.8f;
        samp.top_p = 0.95f;
        samp.seed = 42;
        Session sa4(plain4.get()), sb4(spec4.get()), sc4(mtp4.get()), sd4(both4.get());
        init_checked(sa4);
        init_checked(sb4);
        init_checked(sc4);
        init_checked(sd4);
        const auto ts4 = gen(sa4, prompt, N, nullptr, samp).tokens;
        check(gen(sb4, prompt, N, nullptr, samp).tokens == ts4 &&
                  gen(sc4, prompt, N, nullptr, samp).tokens == ts4 &&
                  gen(sd4, prompt, N, nullptr, samp).tokens == ts4,
              "nvfp4 kv cache: fixed-seed sampling matches across plain, " + block_label() + ", MTP and all");

        // Rollback inside round window, checkpoint restore, and edited prompt
        auto p_rew = prompt;
        p_rew.insert(p_rew.end(), t4.begin(), t4.begin() + N - 2);
        check(gen(b4, p_rew, 2).tokens == std::vector<int32_t>(t4.end() - 2, t4.end()),
              "nvfp4 kv cache: rewind inside the round window");
        auto p_ckpt = prompt;
        p_ckpt.insert(p_ckpt.end(), t4.begin(), t4.begin() + std::min(N - 1, 20));
        check(gen(b4, p_ckpt, N - std::min(N - 1, 20)).tokens ==
                  std::vector<int32_t>(t4.begin() + std::min(N - 1, 20), t4.end()),
              "nvfp4 kv cache: checkpoint restore + continuation");
        auto p_edit = prompt;
        p_edit.back() = (p_edit.back() + 1) % 300;
        Session pe4(plain4.get());
        init_checked(pe4);
        check(gen(b4, p_edit, 16).tokens == gen(pe4, p_edit, 16).tokens,
              "nvfp4 kv cache: edited prompt matches plain decode");

        // Stop string: drafted == plain under NVFP4
        const std::string stop_tok = plain4->tokenizer().decode(std::vector<int32_t>{t4[3]});
        if (!stop_tok.empty()) {
          auto run_stop = [&](Engine* e) {
            Session ss4(e);
            init_checked(ss4);
            GenerateRequest rq;
            rq.prompt = prompt;
            rq.max_new_tokens = N;
            rq.ignore_eos = true;
            rq.stop = {stop_tok};
            std::string text;
            GenerateResult res;
            std::string serr;
            generate(ss4, rq, [&](std::string_view sv, const int32_t*, int) { text.append(sv); return true; },
                     &res, &serr);
            return text;
          };
          const std::string stop_plain = run_stop(plain4.get()), stop_spec = run_stop(spec4.get());
          check(stop_plain == stop_spec, "nvfp4 kv cache: stop strings match plain decode");
        }

        // Snapshot through host on NVFP4
        snapshot_through_host(spec4.get(), plain4.get(), prompt, "snapshot, nvfp4", backend == "cpu_ref");
      }
    }
    if (streamed) {
      Session st(streamed.get()), sto(streamed.get());
      init_checked(st);
      init_checked(sto);
      const auto oracle = c["oracle"].get<std::vector<int32_t>>();
      streamed->api()->set_oracle(sto.seq(), oracle.data(), static_cast<int32_t>(oracle.size()));
      check(gen(st, prompt, N).tokens == want && gen(sto, prompt, N).tokens == want,
            g_block + " beside streamed prefill layers, oracle drafts too: the reference's tokens");
    }
    if (streamed_dec) {
      Session sd(streamed_dec.get()), sdo(streamed_dec.get()), sm(streamed_mtp.get());
      init_checked(sd);
      init_checked(sdo);
      init_checked(sm);
      const auto oracle = c["oracle"].get<std::vector<int32_t>>();
      streamed_dec->api()->set_oracle(sdo.seq(), oracle.data(), static_cast<int32_t>(oracle.size()));
      check(gen(sd, prompt, N).tokens == want && gen(sdo, prompt, N).tokens == want &&
                gen(sm, prompt, N).tokens == want,
            g_block + " and MTP with every dense layer streamed in decode, oracle drafts too: the reference's tokens");
      if (k == 1) {
        // Seeded sampling (temp > 0, fixed seed) matches non-streamed plain decoding bit-for-bit (Gate 4).
        SamplingParams samp;
        samp.temperature = 0.8f;
        samp.top_p = 0.95f;
        samp.seed = 42;
        Session sp_plain(plain.get()), sp_dec(streamed_dec.get()), sp_mtp(streamed_mtp.get());
        init_checked(sp_plain);
        init_checked(sp_dec);
        init_checked(sp_mtp);
        const auto want_samp = gen(sp_plain, prompt, N, nullptr, samp).tokens;
        check(gen(sp_dec, prompt, N, nullptr, samp).tokens == want_samp &&
                  gen(sp_mtp, prompt, N, nullptr, samp).tokens == want_samp,
              "streamed decode (" + g_block + " and MTP): seeded sampling matches non-streamed decode");

        // Rewind inside the round window, checkpoint restore, and edited prompt match non-streamed decoding.
        streamed_dec->api()->set_oracle(sdo.seq(), nullptr, 0);
        auto p_rew = prompt;
        p_rew.insert(p_rew.end(), want.begin(), want.begin() + N - 2);
        check(gen(sdo, p_rew, 2).tokens == std::vector<int32_t>(want.end() - 2, want.end()),
              "streamed decode (" + g_block + "): rewind inside the round window matches non-streamed decode");

        auto p_ckpt = prompt;
        p_ckpt.insert(p_ckpt.end(), want.begin(), want.begin() + 20);
        check(gen(sd, p_ckpt, N - 20).tokens == std::vector<int32_t>(want.begin() + 20, want.end()),
              "streamed decode (" + g_block + "): checkpoint restore + continuation matches non-streamed decode");

        auto p_edit = prompt;
        p_edit.back() = (p_edit.back() + 1) % 300;
        Session plain_edit(plain.get());
        init_checked(plain_edit);
        check(gen(sd, p_edit, 16).tokens == gen(plain_edit, p_edit, 16).tokens,
              "streamed decode (" + g_block + "): edited prompt matches non-streamed decode");

        // Two concurrent sessions running drafter rounds match non-streamed decoding.
        size_t drafter_idx = 0;
        for (size_t i = 0; i < streamed_dec->widths().size(); ++i)
          if (streamed_dec->round_drafters()[i] >= 0) {
            drafter_idx = i;
            break;
          }
        auto other = prompt;
        other[0] = (other[0] + 7) % 300;
        batch_rounds(streamed_dec.get(), {prompt, other}, {drafter_idx, drafter_idx},
                     "streamed decode (" + g_block + "): two concurrent sessions running drafter rounds");
        Session plain_other(plain.get()), dec_other(streamed_dec.get());
        init_checked(plain_other);
        init_checked(dec_other);
        check(gen(dec_other, other, N).tokens == gen(plain_other, other, N).tokens,
              "streamed decode (" + g_block + "): concurrent peer prompt matches non-streamed decode");
      }
    }

    Session ss(spec.get());
    init_checked(ss);
    std::vector<flyx_round_result> trace;
    o = gen(ss, prompt, N, &trace);
    check(o.tokens == want, block_label() + " decode");
    int same = 0, total = 0;
    drafts_equal(trace, c["rounds"], &same, &total);
    std::printf("       drafts equal to the reference: %d / %d\n", same, total);
    if (backend == "cpu_ref") {
      check(same == total, "drafter matches the reference exactly");
    } else {  // from exact weights: float32 against float64, so nearly all (the keys each row attends, a window's too)
      Session sx(spec_exact.get());
      init_checked(sx);
      std::vector<flyx_round_result> tx;
      const bool same_tokens = gen(sx, prompt, N, &tx).tokens == want;
      drafts_equal(tx, c["rounds"], &same, &total);
      check(same_tokens && total > 0 && same * 10 >= total * 9,
            block_label() + " from exact weights: the reference's tokens, its drafts " + std::to_string(same) + " / " +
                std::to_string(total));
      Session s4(spec_nvfp4.get()), s8(spec_q8.get());
      init_checked(s4);
      init_checked(s8);
      check(gen(s4, prompt, N).tokens == want && gen(s8, prompt, N).tokens == want,
            block_label() + " streaming nvfp4 and q8 draft_weights: exact target tokens");
    }

    Session so(spec.get());
    init_checked(so);
    auto oracle = c["oracle"].get<std::vector<int32_t>>();
    spec->api()->set_oracle(so.seq(), oracle.data(), static_cast<int32_t>(oracle.size()));
    trace.clear();
    o = gen(so, prompt, N, &trace);
    check(o.tokens == want, "oracle drafts (long accepted runs)");
    std::vector<int> ns;
    for (size_t i = 1; i < trace.size(); ++i) ns.push_back(trace[i].n_accepted);
    auto want_n = c["oracle_n"].get<std::vector<int>>();
    check(std::vector<int>(ns.begin(), ns.begin() + std::min(ns.size(), want_n.size())) == want_n,
          "accepted drafts per round match the reference");

    // Continue the same session from inside the last rounds: a fold rewind.
    auto p2 = prompt;
    p2.insert(p2.end(), want.begin(), want.begin() + N - 2);
    o = gen(so, p2, 2);
    check(o.tokens == std::vector<int32_t>(want.end() - 2, want.end()), "rewind inside the round window");
    check(o.usage.reused_tokens == static_cast<int>(p2.size()) - 1,
          "  reused " + std::to_string(o.usage.reused_tokens) + " of " + std::to_string(p2.size()));
    spec->api()->set_oracle(so.seq(), nullptr, 0);

    // Far back: restore the end-of-prompt checkpoint, then prefill.
    auto p3 = prompt;
    p3.insert(p3.end(), want.begin(), want.begin() + 20);
    o = gen(ss, p3, N - 20);
    check(o.tokens == std::vector<int32_t>(want.begin() + 20, want.end()), "continue from an earlier point");
    std::printf("       reused %d of %zu tokens\n", o.usage.reused_tokens, p3.size());

    // Edited prompt: compare a reused session with a fresh one.
    auto p4 = prompt;
    p4.back() = (p4.back() + 1) % 300;
    o = gen(ss, p4, 16);
    Session fresh(spec.get());
    init_checked(fresh);
    auto o2 = gen(fresh, p4, 16);
    check(o.tokens == o2.tokens, "edited prompt: reused session == fresh session");

    if (k == 1) {  // a checkpoint through host memory, with each drafter's caches
      snapshot_through_host(spec.get(), plain.get(), prompt, "snapshot, DFlash2", backend == "cpu_ref");
      snapshot_through_host(mtp.get(), plain.get(), prompt, "snapshot, MTP", backend == "cpu_ref");
      kv_in_host_memory(model, backend, prompt, want);
      strata_rounds(model, backend, prompt, want);
      kv_placements(model, backend, prompt, want);
      mtp_window_checks(model, backend, prompt, want);
      rows_on_tensor_cores(model, backend, prompt, want);
    }
    if (k == 1) {  // rounds of several sequences: plain decoding beside each drafter's narrowest round; one plan, thrice
      Engine* E = both_chosen.get();
      std::vector<size_t> pick;
      for (size_t i = 0; i < E->widths().size(); ++i)
        if (E->widths()[i] == 0) {
          pick.push_back(i);
          break;
        }
      for (int d = 0; d < 4; ++d) {
        size_t best = E->widths().size();
        for (size_t i = 0; i < E->widths().size(); ++i)
          if (E->round_drafters()[i] == d && (best == E->widths().size() || E->widths()[i] < E->widths()[best])) best = i;
        if (best < E->widths().size()) pick.push_back(best);
      }
      auto other = prompt;
      other[0] = (other[0] + 7) % 300;
      auto twice = prompt;
      twice.insert(twice.end(), prompt.begin(), prompt.end());
      const std::vector<std::vector<int32_t>> prompts = {prompt, other, twice, prompt};
      batch_rounds(E, std::vector<std::vector<int32_t>>(prompts.begin(), prompts.begin() + std::ptrdiff_t(pick.size())),
                   pick, "rounds of several sequences, plain and each drafter");
      batch_rounds(E, {prompt, other, twice}, {pick.back(), pick.back(), pick.back()},
                   "rounds of three sequences, one plan");
      // Repeat after permuting the creation and submission order of the paged sessions.
      if (backend == "cuda" && E->unified_manifest_load() && E->unified_loop_available() &&
          seq_kv_geometry_available(E->api()) && E->paged_owners() == 0 && !pick.empty() && E->widths()[pick[0]] == 0)
        batch_rounds(E, {prompt, other, twice}, {pick[0], pick[0], pick[0]},
                     "rounds of three sequences, plain, permuted paged sessions", -1, true);
    }
    if (k == 1 && backend == "cuda") {  // tree rounds (the reference backend has none)
      SamplingParams greedy, sampled, penalized;
      sampled.temperature = 0.8f;
      sampled.top_p = 0.95f;
      sampled.seed = 7;
      penalized.presence_penalty = 0.5f;
      penalized.frequency_penalty = 0.3f;
      tree_rounds(plain.get(), prompt, greedy, "tree rounds");
      tree_rounds(plain.get(), prompt, sampled, "tree rounds, sampling");
      tree_rounds(plain.get(), prompt, penalized, "tree rounds, penalties");
      tree_rounds(plain8.get(), prompt, greedy, "tree rounds, fp8 kv cache");
      tree_rounds(plain.get(), prompt, greedy, "tree rounds, min-p 1 (only the top token qualifies)", {.min_p = 1.f});
      // Each round launched while the one before it is in flight (the gated delta net's replays included).
      tree_rounds(plain.get(), prompt, sampled, "tree rounds two in flight, sampling", {.two_in_flight = true});
      // The drafter's context after tree rounds (their accepted rows moved) is what it is after the same rounds
      // whose rows needed no moving: the MTP rounds after give the same ring entries, drafts included.
      flyx_plan* mtp_round = nullptr;
      for (size_t i = 0; i < mtp->widths().size(); ++i)
        if (mtp->widths()[i] > 0) mtp_round = mtp->round_plan(i);
      std::vector<int> paths;
      const auto moved =
          tree_rounds(mtp.get(), prompt, greedy, "tree rounds, MTP", {.paths = &paths, .then = mtp_round, .after = 6});
      const auto in_place = tree_rounds(mtp.get(), prompt, greedy, "tree rounds, MTP, paths first",
                                        {.paths = &paths, .path_first = true, .then = mtp_round, .after = 6});
      bool same = !moved.empty() && moved.size() == in_place.size();
      for (size_t i = 0; same && i < moved.size(); ++i) {
        const flyx_round_result &x = moved[i], &y = in_place[i];
        same = x.n_tokens == y.n_tokens && x.n_drafts == y.n_drafts &&
               std::equal(x.tokens, x.tokens + x.n_tokens, y.tokens) && std::equal(x.drafts, x.drafts + x.n_drafts, y.drafts);
      }
      check(same, "tree rounds, MTP: the drafter's rounds after them are the rounds after paths that did not move");
      // Relaxed acceptance in the drafters' own rounds (chains): with min-p 1 only the target's top token
      // qualifies, which greedy decoding chooses, so the tokens are plain decoding's.
      auto relaxed_gen = [&](Engine* e, float min_p, int* accepted = nullptr) {
        Session s(e);
        init_checked(s);
        GenerateRequest rq;
        rq.prompt = prompt;
        rq.max_new_tokens = 48;
        rq.ignore_eos = true;
        rq.sampling.accept_min_p = min_p;
        std::vector<int32_t> out;
        GenerateResult res;
        const TextSink collect = [&](std::string_view, const int32_t* t, int nt) {
          out.insert(out.end(), t, t + nt);
          return true;
        };
        if (generate(s, rq, collect, &res, &err) != 0) out.clear();
        if (accepted) *accepted = res.usage.accepted_drafts;
        return out;
      };
      Session sp(plain.get());
      init_checked(sp);
      const auto plain_tokens = gen(sp, prompt, 48).tokens;
      check(relaxed_gen(mtp.get(), 1.f) == plain_tokens && relaxed_gen(spec.get(), 1.f) == plain_tokens,
            "relaxed acceptance, min-p 1 (only the top token qualifies): MTP and DFlash2 give plain decoding's tokens");
      // ... and with min-p 1e-37 nearly every draft qualifies (the tiny models' distributions are sharp: random
      // drafts sit far below 1e-9 of the top): the rule is in force, more drafts are accepted.
      int exact_m = 0, exact_d = 0, loose_m = 0, loose_d = 0;
      relaxed_gen(mtp.get(), 0.f, &exact_m);
      relaxed_gen(spec.get(), 0.f, &exact_d);
      relaxed_gen(mtp.get(), 1e-37f, &loose_m);
      relaxed_gen(spec.get(), 1e-37f, &loose_d);
      check(loose_m + loose_d > exact_m + exact_d,
            "relaxed acceptance, min-p 1e-37: more drafts accepted (MTP " + std::to_string(loose_m) + " against " +
                std::to_string(exact_m) + ", DFlash2 " + std::to_string(loose_d) + " against " +
                std::to_string(exact_d) + ")");
      // DFlash (one candidate a row) and DSpine draft chains only; EAGLE-4 trees on CUDA (cpu_ref drafts its chains)
      if (g_block == "dflash2" || (g_block == "eagle4" && backend == "cuda"))
        drafted_trees(model, backend, prompt, want, oracle);
      if (g_block == "dflash2") dflash2_trees_by_default(model, backend, prompt, want);
      if (backend == "cuda" && (g_block == "dflash2" || g_block == "dflash" || g_block == "dspine"))
        kept_taps_like_each_round(model, prompt);
    }

    // MTP drafter: same tokens; drafts equal to the reference's; state kept
    // right across rollback and checkpoint restore.
    {
      auto good_enough = [&](int same, int total) { return backend == "cpu_ref" ? same == total : same * 5 >= total * 4; };
      Session sm(mtp.get());
      init_checked(sm);
      std::vector<flyx_round_result> tr;
      o = gen(sm, prompt, N, &tr);
      check(o.tokens == want, "MTP decode");
      {
        Session sq(mtp_q.get());
        init_checked(sq);
        check(gen(sq, prompt, N).tokens == want, "MTP decode, NVFP4 draft head");
      }
      int same = 0, total = 0;
      drafts_equal(tr, c["mtp_rounds"], &same, &total);
      check(total > 0 && good_enough(same, total),
            "  MTP drafts equal to the reference: " + std::to_string(same) + " / " + std::to_string(total));

      Session smo(mtp.get());
      init_checked(smo);
      mtp->api()->set_oracle(smo.seq(), oracle.data(), static_cast<int32_t>(oracle.size()));
      tr.clear();
      o = gen(smo, prompt, N, &tr);
      check(o.tokens == want, "MTP with oracle drafts");
      std::vector<int> mn;
      for (size_t i = 1; i < tr.size(); ++i) mn.push_back(tr[i].n_accepted);
      auto want_mn = c["mtp_oracle_n"].get<std::vector<int>>();
      check(std::vector<int>(mn.begin(), mn.begin() + std::min(mn.size(), want_mn.size())) == want_mn,
            "  accepted MTP drafts per round match the reference");
      mtp->api()->set_oracle(smo.seq(), nullptr, 0);

      // Reused session (rollback / checkpoint) vs fresh session: same drafts.
      for (int back : {2, 20}) {
        auto pr = prompt;
        pr.insert(pr.end(), want.begin(), want.begin() + (N - back));
        std::vector<flyx_round_result> a, b;
        auto oa = gen(sm, pr, back, &a);
        Session fresh(mtp.get());
        init_checked(fresh);
        auto ob = gen(fresh, pr, back, &b);
        int sa = 0, ta = 0;
        for (size_t i = 1; i < a.size() && i < b.size(); ++i)
          for (int j = 0; j < a[i].n_drafts; ++j, ++ta) sa += a[i].drafts[j] == b[i].drafts[j];
        check(oa.tokens == ob.tokens && ta > 0 && good_enough(sa, ta),
              "  MTP after reuse (" + std::to_string(oa.usage.reused_tokens) + " reused): drafts as fresh " +
                  std::to_string(sa) + " / " + std::to_string(ta));
      }
    }

    // Both drafters at once: every round updates both drafters' contexts, so either can draft the
    // next one.  Taking turns round by round they give the reference's tokens, and each round's drafts are those a
    // fresh session with that drafter alone drafts from the same point (on the float64 backend exactly; on the GPU
    // the fresh session's prefill passes may round otherwise).  Chosen every round, they give the reference's
    // tokens, greedy, and plain decoding's, sampled.
    // EAGLE-4 keeps its h in the ring MTP keeps the target's in: "all" gives it alone (models/model.cpp:
    // choose_drafters), and the rounds above are its.
    if (g_block == "eagle4") {
      bool alone = !both->round_drafters().empty();
      for (int d : both->round_drafters()) alone = alone && (d < 0 || both->model().drafter_name(d) == g_block);
      check(alone, "all: EAGLE-4 alone (it and MTP share the ring)");
    } else {
      std::vector<size_t> turns;  // the MTP layer's round, then DFlash2's
      for (const std::string name : {std::string("mtp"), g_block})
        for (size_t i = 0; i < both->widths().size(); ++i)
          if (both->round_drafters()[i] >= 0 && name == both->model().drafter_name(both->round_drafters()[i]))
            turns.push_back(i);
      Session sb(both.get());
      init_checked(sb);
      sb.rounds().cycle(turns);
      std::vector<flyx_round_result> tb;
      o = gen(sb, prompt, N, &tb);
      check(turns.size() == 2 && o.tokens == want, "both drafters taking turns: the reference's tokens");
      int same = 0, total = 0;
      size_t done = 1;  // tokens generated before the round: the prefill's, then the rounds'
      for (size_t k = 1; k < tb.size() && k <= 12 && done < want.size(); done += size_t(tb[k].n_tokens), ++k) {
        Engine* alone = (k - 1) % 2 == 0 ? mtp_q.get() : spec.get();
        auto upto = prompt;  // the sequence before the round's anchor: a fresh prefill chooses the anchor
        upto.insert(upto.end(), want.begin(), want.begin() + std::ptrdiff_t(done - 1));
        Session fresh(alone);
        init_checked(fresh);
        std::vector<flyx_round_result> tf;
        gen(fresh, upto, 2, &tf);
        if (tf.size() < 2) continue;
        for (int j = 0; j < tb[k].n_drafts && j < tf[1].n_drafts; ++j, ++total) same += tb[k].drafts[j] == tf[1].drafts[j];
      }
      check(total > 0 && (backend == "cpu_ref" ? same == total : same * 5 >= total * 4),
            "  each round's drafts as a fresh session with its drafter alone drafts them: " + std::to_string(same) +
                " / " + std::to_string(total));
      Session sc(both_chosen.get());
      init_checked(sc);
      check(gen(sc, prompt, N).tokens == want, "both drafters, chosen every round: the reference's tokens");
    }
    if (static_cast<size_t>(k - 1) != behaviour_case) continue;

    // Sampling: for one seed the output does not depend on speculation.
    for (auto sp_cfg : {SamplingParams{0.8f, 1.f, 0, 11}, SamplingParams{1.0f, 0.9f, 40, 12345}}) {
      GenerateRequest rq;
      rq.prompt = prompt;
      rq.max_new_tokens = N;
      rq.ignore_eos = true;
      rq.sampling = sp_cfg;
      auto run = [&](Engine* e) {
        Session s(e);
        init_checked(s);
        std::vector<int32_t> toks;
        GenerateResult res;
        generate(s, rq, [&](std::string_view, const int32_t* t, int nt) {
          toks.insert(toks.end(), t, t + nt);
          return true;
        }, &res, &err);
        if (static_cast<int>(toks.size()) != N)
          std::printf("       generated %d, reported %zu, finish %d\n", res.usage.new_tokens, toks.size(),
                      res.usage.finish_reason);
        return toks;
      };
      auto a = run(plain.get()), b = run(spec.get()), c2 = run(both_chosen.get());
      if (a != b || static_cast<int>(a.size()) != N) {
        size_t d = 0;
        while (d < a.size() && d < b.size() && a[d] == b[d]) ++d;
        std::printf("       plain %zu tokens, DFlash2 %zu, first difference at %zu\n", a.size(), b.size(), d);
      }
      check(a == b && static_cast<int>(a.size()) == N,
            "sampled (T=" + std::to_string(sp_cfg.temperature).substr(0, 3) + "): DFlash2 == plain for one seed");
      check(c2 == a, "  both drafters, chosen every round == plain for one seed");
      {  // MTP alone: its drafts chosen as the sampler chooses (ops::draft_choice) change only how many are accepted
        Session sm(mtp_q.get());
        init_checked(sm);
        std::vector<flyx_round_result> trace;
        sm.trace = &trace;
        std::vector<int32_t> toks;
        GenerateResult res;
        generate(sm, rq, [&](std::string_view, const int32_t* t, int nt) {
          toks.insert(toks.end(), t, t + nt);
          return true;
        }, &res, &err);
        int accepted = 0, drafts = 0;
        for (size_t i = 1; i < trace.size(); ++i) accepted += trace[i].n_accepted, drafts += trace[i].n_drafts;
        check(toks == a, "  MTP, its drafts chosen as the sampler chooses == plain for one seed (" +
                             std::to_string(accepted) + " of " + std::to_string(drafts) + " drafts accepted)");
      }
    }

    // Penalties on the tokens a reply already has: plain
    // decoding gives the reference's tokens, and the choice stays exact under
    // speculation: every drafter, lookup drafts and oracle drafts (long
    // accepted runs, where the rows count the drafts before them) give plain
    // decoding's tokens, greedy and sampled.
    {
      const json& pen = c["penalty"];
      const float presence = pen.is_null() ? 1.5f : pen["presence"].get<float>();
      const float frequency = pen.is_null() ? 0.25f : pen["frequency"].get<float>();
      auto mtp_l = make(model, backend, true, "mtp", KvFormat::binary16, "", true);
      for (auto sp_cfg : {SamplingParams{0.f, 1.f, 0, 0, presence, frequency},
                          SamplingParams{1.0f, 0.9f, 40, 4711, presence, frequency},
                          SamplingParams{0.7f, 0.8f, 20, 99, 1.5f, 0.f}}) {
        const bool greedy = !(sp_cfg.temperature > 0);
        GenerateRequest rq;
        rq.prompt = prompt;
        rq.max_new_tokens = N;
        rq.ignore_eos = true;
        rq.sampling = sp_cfg;
        auto run = [&](Engine* e, bool with_oracle) {
          Session s(e);
          init_checked(s);
          if (with_oracle) e->api()->set_oracle(s.seq(), oracle.data(), static_cast<int32_t>(oracle.size()));
          std::vector<int32_t> toks;
          GenerateResult res;
          if (generate(s, rq, [&](std::string_view, const int32_t* t, int nt) {
                toks.insert(toks.end(), t, t + nt);
                return true;
              }, &res, &err) != 0)
            check(false, "penalties: generate: " + err);
          return toks;
        };
        const auto a = run(plain.get(), false);
        const std::string mode = std::string(greedy ? "greedy" : "sampled") + ", presence " +
                                 std::to_string(sp_cfg.presence_penalty).substr(0, 4) + ", frequency " +
                                 std::to_string(sp_cfg.frequency_penalty).substr(0, 4);
        if (greedy && !pen.is_null()) {
          const auto ref = pen["tokens"].get<std::vector<int32_t>>();
          check(a == ref, "penalties (" + mode + "): plain decoding == the reference" +
                              (pen["differs"].get<bool>() ? " (not the tokens without penalties)" : ""));
        }
        const auto b = run(spec.get(), false), m = run(mtp_q.get(), false), o = run(spec.get(), true),
                   mo = run(mtp.get(), true), l = run(mtp_l.get(), false);
        if (b != a || m != a || o != a || mo != a || l != a)
          std::printf("       plain   %s\n       DFlash2 %s\n       MTP     %s\n       oracle  %s\n", str(a, 24).c_str(),
                      str(b, 24).c_str(), str(m, 24).c_str(), str(o, 24).c_str());
        check(static_cast<int>(a.size()) == N && b == a && m == a && o == a && mo == a && l == a,
              "penalties (" + mode + "): DFlash2, MTP, oracle drafts and lookup == plain");
      }
    }

    // Grammar-constrained decoding: checking each round and
    // choosing a rejected token again under the grammar's mask gives exactly
    // what masking every token gives (the reference), with and without
    // drafts, greedy and sampled.  The random model breaks the grammar often,
    // so the correction path runs many times.
    {
      const std::string tag =
          R"({"type": "structural_tag", "format": {"type": "json_schema", "style": "json", "json_schema":
          {"type": "object", "properties": {"n": {"type": "integer"}, "w": {"type": "string", "enum": ["alpha", "beta"]},
          "s": {"type": "string"}}, "required": ["n", "w", "s"]}}})";
      // With penalties too: a token chosen again makes the reply shorter, and
      // what the penalties count has to follow it back.
      for (auto sp_cfg : {SamplingParams{0.f, 1.f, 0, 0}, SamplingParams{1.0f, 0.9f, 40, 77},
                          SamplingParams{0.f, 1.f, 0, 0, 1.5f, 0.25f}, SamplingParams{1.0f, 0.9f, 40, 77, 1.5f, 0.25f}}) {
        const std::string mode = std::string(sp_cfg.temperature > 0 ? "sampled" : "greedy") +
                                 (sp_cfg.presence_penalty != 0 ? ", penalties" : "");
        auto run = [&](Engine* e, bool reference, int* fixes) {
          std::string gerr;
          auto m = e->grammar().matcher(tag, &gerr);
          std::vector<int32_t> toks;
          if (!m) {
            check(false, "grammar compiles: " + gerr);
            return toks;
          }
          GenerateRequest rq;
          rq.prompt = prompt;
          rq.max_new_tokens = 40;
          rq.sampling = sp_cfg;
          rq.grammar = m.get();
          rq.grammar_reference = reference;
          Session s(e);
          init_checked(s);
          GenerateResult res;
          if (generate(s, rq, [&](std::string_view, const int32_t* t, int nt) {
                toks.insert(toks.end(), t, t + nt);
                return true;
              }, &res, &err) != 0)
            check(false, "constrained generate: " + err);
          if (res.stop_token >= 0) toks.push_back(res.stop_token);  // a finished reply ends with a stop token
          if (fixes) *fixes = res.grammar_fixes;
          return toks;
        };
        int fix_plain = 0, fix_spec = 0, fix_mtp = 0;
        const auto ref = run(plain.get(), true, nullptr);
        const auto a = run(plain.get(), false, &fix_plain), b = run(spec.get(), false, &fix_spec),
                   m = run(mtp.get(), false, &fix_mtp);
        std::string gerr;
        auto replay = plain->grammar().matcher(tag, &gerr);
        bool fits = replay && !ref.empty();
        for (int32_t t : ref) fits = fits && replay->accept(t);
        check(fits, "grammar (" + mode + "): every token of the reference fits it: " + str(ref));
        if (a != ref || b != ref || m != ref)
          std::printf("       reference %s\n       checked   %s\n       DFlash2   %s\n       MTP       %s\n",
                      str(ref).c_str(), str(a).c_str(), str(b).c_str(), str(m).c_str());
        check(a == ref && b == ref && m == ref && fix_plain > 0,
              "grammar (" + mode + "): checked == every token masked, plain, DFlash2 and MTP (" +
                  std::to_string(fix_plain) + ", " + std::to_string(fix_spec) + ", " + std::to_string(fix_mtp) +
                  " tokens corrected)");
      }
    }

    // A request that goes on past the end of its reply (ignore_eos: a measurement's fixed number of tokens) under a
    // grammar.  The grammar holds the reply to its end, the stop token it ends with included, and nothing after
    // it: the matcher has ended there and is not asked about the tokens that follow, nor for a mask where every
    // round's first token is masked (the reference).  With and without drafts.
    {
      const std::string tag = R"({"type": "structural_tag", "format": {"type": "const_string", "value": "a"}})";
      auto run = [&](Engine* e, bool reference = false) {
        std::string gerr;
        auto m = e->grammar().matcher(tag, &gerr);
        std::vector<int32_t> toks;
        if (!m) {
          check(false, "grammar compiles: " + gerr);
          return toks;
        }
        GenerateRequest rq;
        rq.prompt = prompt;
        rq.max_new_tokens = 24;
        rq.ignore_eos = true;
        rq.grammar = m.get();
        rq.grammar_reference = reference;
        Session s(e);
        init_checked(s);
        GenerateResult res;
        if (generate(s, rq, [&](std::string_view, const int32_t* t, int nt) {
              toks.insert(toks.end(), t, t + nt);
              return true;
            }, &res, &err) != 0)
          check(false, "generate past a grammar's end: " + err);
        return toks;
      };
      const auto a = run(plain.get()), b = run(spec.get()), m = run(mtp.get()), ref = run(plain.get(), true);
      const auto& eos = plain->eos();
      check(a.size() == 24 && plain->tokenizer().token_bytes(a[0]) == "a" &&
                std::find(eos.begin(), eos.end(), a[1]) != eos.end() && b == a && m == a && ref == a,
            "grammar, past the reply's end (ignore_eos): the reply, its stop token, then tokens nothing holds; "
            "plain, DFlash2, MTP and every round masked: " + str(a, 6));
    }

    // Drafts looked up in the sequence itself: text that
    // recurs makes rounds take their drafts from where it appeared before;
    // its rounds verify them with no drafter run, up to 15 at once.  MTP,
    // DFlash2 and no drafter with lookup still give plain decoding's tokens,
    // greedy and sampled: with the lookup rounds the chooser rates worth their
    // cost (on cpu_ref how many pay follows the CPU's measured round costs:
    // none in a loaded ctest run, a dozen in a run alone), and with every
    // proposal a lookup round whatever the costs say.
    {
      auto mtp_l = make(model, backend, true, "mtp", KvFormat::binary16, "", true);
      auto spec_l = make(model, backend, true, g_block, KvFormat::binary16, "", true);
      auto plain_l = make(model, backend, true, "none", KvFormat::binary16, "", true);  // no drafter: lookup rounds only
      std::vector<int32_t> twice = prompt;  // a prompt that repeats itself
      twice.insert(twice.end(), prompt.begin(), prompt.end());
      // A session that looks up every proposal: its chooser configured as the generation configures it (core/exec/
      // generation.cpp), but for its lookup rounds' costs `least`, the least a round may cost (kept until the session
      // ends): a lookup round pays wherever the sequence holds a proposal, whatever the CPU's load.
      auto look_up_every_proposal = [](Engine* e, Session& s, const std::vector<double>& least) {
        std::vector<int> chains(size_t(std::max(e->model().drafters(), 0)));
        for (size_t d = 0; d < chains.size(); ++d) chains[d] = e->model().block_drafts(int(d));
        s.rounds().configure(&e->widths(), &e->round_drafters(), &e->round_ms(), &e->lookup_widths(),
                             &e->round_trunks(), &least, &e->adaptive_checkpoints(), e->round_tokens(),
                             &e->round_costs(), nullptr, &chains, e->eos());
      };
      for (auto sp_cfg : {SamplingParams{0.f, 1.f, 0, 0}, SamplingParams{1.0f, 0.9f, 40, 77}}) {
        const std::string mode = sp_cfg.temperature > 0 ? "sampled" : "greedy";
        auto run = [&](Engine* e, int* lookups, bool every_proposal = false) {
          GenerateRequest rq;
          rq.prompt = twice;
          rq.max_new_tokens = 64;
          rq.sampling = sp_cfg;
          const std::vector<double> least(e->lookup_widths().size(), SpecController::kLeastMs);
          Session s(e);
          init_checked(s);
          if (every_proposal) look_up_every_proposal(e, s, least);
          std::vector<int32_t> toks;
          GenerateResult res;
          if (generate(s, rq, [&](std::string_view, const int32_t* t, int nt) {
                toks.insert(toks.end(), t, t + nt);
                return true;
              }, &res, &err) != 0)
            check(false, "lookup: generate: " + err);
          if (lookups) *lookups = res.lookup_rounds;
          return toks;
        };
        int lm = 0, ls = 0, lp = 0, em = 0, es = 0, ep = 0;
        const auto ref = run(plain.get(), nullptr), a = run(mtp_l.get(), &lm), b = run(spec_l.get(), &ls),
                   c = run(plain_l.get(), &lp), ea = run(mtp_l.get(), &em, true), eb = run(spec_l.get(), &es, true),
                   ec = run(plain_l.get(), &ep, true);
        const std::string counts = std::to_string(lm) + ", " + std::to_string(ls) + ", " + std::to_string(lp) +
                                   " lookup rounds rated worth it; " + std::to_string(em) + ", " +
                                   std::to_string(es) + ", " + std::to_string(ep) + " with every proposal looked up";
        if (em + es + ep == 0) std::printf("       plain: %s\n", str(ref, 64).c_str());
        check(a == ref && b == ref && c == ref && ea == ref && eb == ref && ec == ref,
              "lookup drafts (" + mode + "): MTP, DFlash2 and no drafter == plain (" + counts + ")");
        if (mode == "greedy")
          check(em > 0 && es > 0 && ep > 0,
                "lookup drafts (greedy): every proposal looked up, lookup rounds with MTP, DFlash2 and no drafter (" +
                    counts + ")");
      }
      // A plain round and a drafter's behind a lookup round not yet read, the narrowest and the widest (past
      // FLYX_MAX_ROWS rows on CUDA; the reference backend has no wide rows).
      for (const std::string& drafter : {std::string("mtp"), g_block}) {
        auto wide = make(model, backend, true, drafter, KvFormat::binary16, backend == "cuda" ? "wide=1" : "",
                         true, 512, -1);
        const std::vector<size_t> givens = {0, wide->lookup_widths().size() - 1};
        check(wide_lookup_plans(*wide).empty() == (backend != "cuda") && givens[1] > 0,
              "behind a lookup round, " + drafter + ": lookup rounds of up to " +
                  std::to_string(wide->lookup_widths().back()) + " drafts lowered");
        std::vector<size_t> behind;  // the plain round, and the drafter's widest
        for (const bool drafted : {false, true}) {
          size_t at = wide->widths().size();
          for (size_t i = 0; i < wide->widths().size(); ++i) {
            const bool widest = at == wide->widths().size() || wide->widths()[i] > wide->widths()[at];
            if ((wide->widths()[i] > 0) == drafted && widest) at = i;
          }
          if (at < wide->widths().size()) behind.push_back(at);
        }
        check(behind.size() == 2, "behind a lookup round, " + drafter + ": a plain round and a drafter's");
        for (auto sp_cfg : {SamplingParams{0.f, 1.f, 0, 0}, SamplingParams{1.0f, 0.9f, 40, 77}}) {
          Session sr(plain.get());
          init_checked(sr);
          GenerateRequest rq;
          rq.prompt = prompt;
          rq.max_new_tokens = 320;
          rq.ignore_eos = true;
          rq.sampling = sp_cfg;
          std::vector<int32_t> ref;
          GenerateResult res;
          if (generate(sr, rq, [&](std::string_view, const int32_t* t, int nt) {
                ref.insert(ref.end(), t, t + nt);
                return true;
              }, &res, &err) != 0)
            check(false, "behind a lookup round: generate: " + err);
          for (const size_t given : givens)
            for (const size_t b : behind)
              behind_given_chains(wide.get(), prompt, ref, sp_cfg, given, b,
                                  "behind a lookup round, " + drafter +
                                      (sp_cfg.temperature > 0 ? ", sampled" : ", greedy"));
        }
      }
      // The same request again on the same session: its tokens are cut back
      // to the prompt, and the lookup index with them, or the first reply's
      // entries, past the second's end, hide the second's matches and it
      // finds none.  The session looks up every proposal, so the second
      // request takes lookup rounds wherever it finds its matches, whatever
      // the CPU's load.
      {
        const std::vector<double> least(mtp_l->lookup_widths().size(), SpecController::kLeastMs);
        Session s(mtp_l.get());
        init_checked(s);
        look_up_every_proposal(mtp_l.get(), s, least);
        GenerateRequest rq;
        rq.prompt = twice;
        rq.max_new_tokens = 64;
        rq.sampling = SamplingParams{0.f, 1.f, 0, 0};
        std::vector<int32_t> out[2];
        int rounds[2] = {0, 0};
        for (int i = 0; i < 2; ++i) {
          GenerateResult res;
          if (generate(s, rq, [&](std::string_view, const int32_t* t, int nt) {
                out[i].insert(out[i].end(), t, t + nt);
                return true;
              }, &res, &err) != 0)
            check(false, "lookup again: generate: " + err);
          rounds[i] = res.lookup_rounds;
        }
        std::string why;
        if (out[1] != out[0]) {  // which of the two left plain decoding, and where
          Session sr(plain.get());
          init_checked(sr);
          const auto ref = gen(sr, twice, 64).tokens;
          why = "; first: " + first_difference(out[0], ref) + "; again: " + first_difference(out[1], ref);
        }
        check(out[1] == out[0] && rounds[1] > 0,
              "lookup drafts: the same request again finds its matches (" + std::to_string(rounds[0]) + ", " +
                  std::to_string(rounds[1]) + " lookup rounds" + why + ")");
      }
    }

    // A question's checkpoint is kept through the requests that follow it
    // (GenerateRequest::keep_checkpoint): six tool turns later, a prompt that
    // differs right after the question still resumes there, and gives what a
    // fresh session gives.  Without keeping it, later checkpoints replace it.
    {
      auto run = [&](Session& s, const std::vector<int32_t>& p, std::vector<int32_t> cks, int keep,
                     flyx_usage* u) {
        GenerateRequest rq;
        rq.prompt = p;
        rq.max_new_tokens = 4;
        rq.checkpoints = std::move(cks);
        rq.keep_checkpoint = keep;
        std::vector<int32_t> toks;
        GenerateResult res;
        if (generate(s, rq, [&](std::string_view, const int32_t* t, int nt) {
              toks.insert(toks.end(), t, t + nt);
              return true;
            }, &res, &err) != 0)
          check(false, "kept checkpoint: generate: " + err);
        if (u) *u = res.usage;
        return toks;
      };
      std::vector<int32_t> q = prompt;  // the question: long enough for an aligned checkpoint
      while (q.size() < 140) q.insert(q.end(), prompt.begin(), prompt.end());
      const int qn = static_cast<int>(q.size()), at = qn / plain->prefill_align() * plain->prefill_align();
      for (bool keep : {true, false}) {
        Session sk(plain.get());
        init_checked(sk);
        std::vector<int32_t> asked = q;
        asked.insert(asked.end(), {5, 6, 7});  // the generation prompt
        run(sk, asked, {qn}, keep ? qn : -1, nullptr);
        std::vector<int32_t> loop = asked;
        // Each tool turn must advance past at least one prefill_align() boundary before loop.size() - 4 so that aligned
        // backends (e.g. GDN chunk alignment = 32) actually place a distinct message-boundary checkpoint on every turn
        // rather than only prompt-end checkpoints (which value-aware eviction rightly ranks below the question's cut).
        const int turn_step = std::max(9, plain->prefill_align() + 4);
        for (int t = 0; t < 6; ++t) {  // tool turns, two checkpoints each
          for (int j = 0; j < turn_step; ++j) loop.push_back(10 + (t * turn_step + j) * 7 % 250);
          run(sk, loop, {static_cast<int>(loop.size()) - 4, static_cast<int>(loop.size())}, -1, nullptr);
        }
        std::vector<int32_t> next = q;  // the next question: different right after the first
        for (int j = 0; j < 12; ++j) next.push_back(20 + j * 11 % 230);
        flyx_usage u{};
        const auto a = run(sk, next, {}, -1, &u);
        Session fresh(plain.get());
        init_checked(fresh);
        const auto b = run(fresh, next, {}, -1, nullptr);
        const std::string reused = " (reused " + std::to_string(u.reused_tokens) + " of " +
                                   std::to_string(next.size()) + ", checkpoint at " + std::to_string(at) + ")";
        if (keep)
          check(a == b && at > 0 && u.reused_tokens == at,
                "a question's checkpoint is kept through six later requests" + reused);
        else
          check(a == b && u.reused_tokens < at, "without keeping it, later checkpoints replace it" + reused);
      }
    }

    // Two requests taking turns on the GPU thread: each on a
    // session of its own, advanced when the device has its next result.  Each
    // gives the tokens it gives alone: a greedy one, and a sampled one with a
    // longer prompt that arrives while the first is decoding.
    {
      GenerateRequest ra, rb;
      ra.prompt = prompt;
      ra.max_new_tokens = N;
      ra.ignore_eos = true;
      rb.prompt = prompt;
      rb.prompt.insert(rb.prompt.end(), prompt.begin(), prompt.end());
      rb.max_new_tokens = N;
      rb.ignore_eos = true;
      rb.sampling = SamplingParams{1.0f, 0.9f, 40, 12345};
      auto into = [](std::vector<int32_t>* out) {
        return [out](std::string_view, const int32_t* t, int nt) {
          out->insert(out->end(), t, t + nt);
          return true;
        };
      };
      for (Engine* e : {plain.get(), spec.get(), mtp_q.get()}) {
        std::vector<int32_t> alone_b;
        {
          Session s(e);
          init_checked(s);
          GenerateResult res;
          generate(s, rb, into(&alone_b), &res, &err);
        }
        Session sa(e), sb(e);
        init_checked(sa);
        init_checked(sb);
        std::vector<int32_t> ta, tb;
        int both = 0;  // turns in which both were running
        {
          Generation ga(&sa, ra, into(&ta));
          for (int i = 0; i < 6; ++i) ga.advance(true);
          Generation gb(&sb, rb, into(&tb));
          while (!ga.done() || !gb.done()) {
            both += !ga.done() && !gb.done();
            bool worked = false;
            for (Generation* g : {&ga, &gb})
              if (!g->done() && g->advance(false) != Generation::Progress::kBusy) worked = true;
            if (!worked) os::sleep_ms(0);
          }
          check(!ga.failed() && !gb.failed(), "two requests taking turns: both end " + ga.error() + gb.error());
        }
        check(ta == want && tb == alone_b && static_cast<int>(tb.size()) == N && both > 0,
              std::string("two requests taking turns (") + e->drafter() + "): each gives what it gives alone (" +
                  std::to_string(both) + " turns together)");
        // The sessions they ran on are free again and reusable.
        const bool free = !sa.in_use() && !sb.in_use();
        std::vector<flyx_round_result> trace;
        const Out again = gen(sa, prompt, N, &trace);
        const bool ok = free && again.tokens == want;
        std::string rounds;  // the first results the device gave, for a failure
        for (size_t i = 0; !ok && i < trace.size() && i < 4; ++i)
          rounds += " [position " + std::to_string(trace[i].position) + ", " + std::to_string(trace[i].n_tokens) +
                    " tokens, first " + std::to_string(trace[i].n_tokens > 0 ? trace[i].tokens[0] : -1) +
                    (trace[i].stopped ? ", stopped" : "") + ", seq " + std::to_string(trace[i].seq_no) + "]";
        check(ok, "  their sessions go on as usual" +
                      (ok ? std::string()
                          : " (" + std::string(free ? "free" : "still in use") + "; reused " +
                                std::to_string(again.usage.reused_tokens) + " of " + std::to_string(prompt.size()) +
                                "; " + first_difference(again.tokens, want) + ";" + rounds + ")"));
      }
      // Two threads at once, each generating on a session of its own (the C
      // API allows it): prompts of several prefill passes, which take the
      // engine's shared prefill buffers one after the other.  Each gives what
      // it gives alone.
      std::vector<int32_t> long_a, long_b;
      while (long_a.size() < 64) long_a.insert(long_a.end(), prompt.begin(), prompt.end());
      long_b = long_a;
      long_b.insert(long_b.end(), rb.prompt.begin(), rb.prompt.end());
      GenerateRequest qa = ra, qb = rb;
      qa.prompt = long_a;
      qb.prompt = long_b;
      for (Engine* e : {plain.get(), spec.get(), mtp_q.get()}) {
        std::vector<int32_t> alone[2], both[2];
        std::string why[2];
        const GenerateRequest* rq[2] = {&qa, &qb};
        for (int i = 0; i < 2; ++i) {
          Session s(e);
          init_checked(s);
          GenerateResult res;
          generate(s, *rq[i], into(&alone[i]), &res, &err);
        }
        {
          Session s0(e), s1(e);
          init_checked(s0);
          init_checked(s1);
          Session* ss[2] = {&s0, &s1};
          std::atomic<int> started{0};
          auto run = [&](int i) {
            started.fetch_add(1);
            while (started.load() < 2) {
            }
            GenerateResult res;
            if (generate(*ss[i], *rq[i], into(&both[i]), &res, &why[i]) != 0 && why[i].empty()) why[i] = "failed";
          };
          std::thread t0(run, 0), t1(run, 1);
          t0.join();
          t1.join();
        }
        check(why[0].empty() && why[1].empty() && both[0] == alone[0] && both[1] == alone[1] &&
                  static_cast<int>(alone[0].size()) == N,
              std::string("two threads at once (") + e->drafter() + "): each gives what it gives alone (" +
                  first_difference(both[0], alone[0]) + "; " + first_difference(both[1], alone[1]) + why[0] +
                  why[1] + ")");
      }
    }

    // Stop string: the output ends right before its first occurrence.
    {
      const auto& tk = spec->tokenizer();
      std::string full = tk.decode(want);
      std::string stop = tk.decode({want.begin() + 10, want.begin() + 12});
      size_t at = full.find(stop);
      GenerateRequest rq;
      rq.prompt = prompt;
      rq.max_new_tokens = N;
      rq.ignore_eos = true;
      rq.stop = {stop};
      Session s(spec.get());
      init_checked(s);
      std::string shown;
      GenerateResult res;
      generate(s, rq, [&](std::string_view t, const int32_t*, int) {
        shown += t;
        return true;
      }, &res, &err);
      check(!stop.empty() && shown == full.substr(0, at) && res.stop_string == stop &&
                res.usage.finish_reason == FLYX_FINISH_STOP,
            "stop string ends the output before it");
      // The next turn continues from what was shown, not from what was generated.
      std::string how;
      auto ids = s.tokenize(tk.decode(prompt) + shown, nullptr, &how);
      check(ids.size() >= prompt.size() && std::equal(prompt.begin(), prompt.end(), ids.begin()),
            "  history after a stop string keeps the prompt tokens (" + how + ")");
    }
  }
  // Contract: a cancel stops a generation where it is and leaves the session usable.
  if (backend == "cuda" && !g["cases"].empty()) {
    const auto& c0 = g["cases"][0];
    const auto prompt = c0["prompt"].get<std::vector<int32_t>>();
    const auto want = c0["tokens"].get<std::vector<int32_t>>();
    std::string err;
    {
      Session sc(spec.get());
      init_checked(sc);
      Out o;
      GenerateRequest rq;
      rq.prompt = prompt;
      rq.max_new_tokens = static_cast<int>(want.size());
      rq.ignore_eos = true;
      GenerateResult res;
      int pieces = 0;
      generate(sc, rq, [&](std::string_view, const int32_t* t, int nt) {
        o.tokens.insert(o.tokens.end(), t, t + nt);
        return ++pieces < 2;  // cancel after the second piece of text
      }, &res, &err);
      o.usage = res.usage;
      check(o.usage.finish_reason == FLYX_FINISH_CANCEL && o.tokens.size() < want.size() &&
                std::equal(o.tokens.begin(), o.tokens.end(), want.begin()),
            "cancel: stops early, with the reference's tokens so far (" + std::to_string(o.tokens.size()) + ")");
      check(gen(sc, prompt, static_cast<int>(want.size())).tokens == want,
            "cancel: the same session then gives the reference output");
    }
  }

  context_end(model, backend, g["cases"][0]["prompt"].get<std::vector<int32_t>>());
  adaptive_stopping(model, backend, g["cases"][0]["prompt"].get<std::vector<int32_t>>());
  if (backend == "cuda") wide_rounds(model, backend, g["cases"][0]["prompt"].get<std::vector<int32_t>>());
  if (backend == "cuda") mid_pass_checkpoint(model, backend, g["cases"][0]["prompt"].get<std::vector<int32_t>>());
  if (backend == "cuda") snapshot_lag(model, backend, g["cases"][0]["prompt"].get<std::vector<int32_t>>());
  rewind_prefill_rewind(model, backend, g["cases"][0]["prompt"].get<std::vector<int32_t>>());
  if (variant.empty()) {
    dspark_checks(dir, backend);
    dspine_qwen3_checks(dir, backend);
  }
  if (variant.empty()) {
    std::vector<std::vector<int32_t>> prompts;
    for (const auto& c : g["cases"]) prompts.push_back(c["prompt"].get<std::vector<int32_t>>());
    wide_block(dir + "/tiny_block8.flyx", backend, prompts);
    if (backend == "cuda") {
      constexpr int kWidth = 7;
      auto block7 = make(dir + "/tiny_block7.flyx", backend, true, "dflash2", KvFormat::binary16, "", false, 512, kWidth);
      batch_rounds(block7.get(), {prompts[0], prompts[1]}, {0, 0}, "batched DFlash2 chains of 7 on a block of 7",
                   kWidth);
    }
  }
  if (backend == "cuda" && plain->model().model_tree() != nullptr) {
    // Hard zero-legacy-path guard for onboarded tree architectures (PR A invariant):
    // unified skeleton load + unified execution loop + zero legacy shadow/new_planner/offload buffers.
    auto check_zero_legacy = [&](const Engine& e, const std::string& label) {
      check(e.unified_manifest_load(), label + ": took unified manifest load");
      check(e.unified_loop_available(), label + ": runs unified execution loop");
      flyx_memory_info mi{};
      check(e.api()->memory && e.api()->memory(e.bmodel(), &mi) == 0 && !mi.reclaimable_device,
            label + ": zero legacy migration credits");
    };
    check_zero_legacy(*plain, "zero-legacy guard (plain)");
    if (spec) check_zero_legacy(*spec, "zero-legacy guard (spec)");

    // Unified --resource-plan-file (hand plan) guard: must route through UnifiedPlanner + PlanAllocator
    // and must reproduce plain greedy tokens bit-for-bit.
    if (!g["cases"].empty()) {
      const auto& c0 = g["cases"][0];
      const auto prompt = c0["prompt"].get<std::vector<int32_t>>();
      const auto want = c0["tokens"].get<std::vector<int32_t>>();
      const ScratchDir hp_dir("flyx-golden-hand-plan");
      std::filesystem::create_directories(hp_dir.path());
      const auto hp_path = hp_dir.path() /
                           ("hand_plan_guard_" + (variant.empty() ? "default" : variant) + "_" +
                            std::to_string(std::hash<std::string>{}(model)) + ".json");
      {
        std::ofstream f(hp_path, std::ios::binary | std::ios::trunc);
        f << R"({"shape":{"rows":32,"order":"pass_by_pass","pass_rows":32},"default_keep":"resident","rules":[]})";
      }
      EngineOptions hp_opt;
      hp_opt.backend = backend;
      hp_opt.backend_options = plain->options().backend_options;
      hp_opt.kv = plain->options().kv;
      hp_opt.speculative = false;
      hp_opt.drafter = "none";
      hp_opt.max_ctx = 512;
      hp_opt.prefill_chunk = 32;
      hp_opt.resource_plan_file = hp_path.string();
      Engine hp_eng;
      std::string hp_err;
      const bool hp_loaded = hp_eng.load(model, hp_opt, &hp_err);
      check(hp_loaded, "zero-legacy guard (hand plan load): " + hp_err);
      if (hp_loaded) {
        check_zero_legacy(hp_eng, "zero-legacy guard (hand plan pre-gen)");
        Session hs(&hp_eng);
        init_checked(hs);
        const auto got = gen(hs, prompt, static_cast<int>(want.size())).tokens;
        check(got == want, "zero-legacy guard (hand plan): greedy tokens == plain reference");
        check_zero_legacy(hp_eng, "zero-legacy guard (hand plan post-gen)");
      }
    }
  }
  return flyx::test::finish("golden_test");
}
