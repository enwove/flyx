// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a prompt reuses, and the passes it runs, on a backend whose state is K/V by position alone (prefill_align 1
// with prefill_snapshot: CUDA's of a model without recurrent state):
// 1. A message boundary inside a pass takes no pass of its own; its checkpoint and the prompt end's both exist.
// 2. A prompt goes back to where it parts from the session's, however long the reply since, in passes longer than a
//    round's rows, and gives a fresh session's tokens.
// 3. Where the K/V there is gone (a sliding window's ring), the checkpoints serve it.
// 4. No prompt longer than a round's rows ends in a pass of a round's rows or fewer.
// 5. Where the session keeps no state inside a pass (max_snap_lag 0), a boundary ends its pass.
// 6. A conversation given up takes a snapshot for its last message boundary and one for its prompt's end, so that both
//    a next message and the same prompt again go on from it.
// 7. What the template opens every conversation with is kept, and a new session starts from it.
// 8. A client's cache mark inside a pass is kept on disk.
// 9. A conversation given up takes no room of the snapshot the incoming prompt starts from.
// 10. Passes too narrow to split every prompt into longer ones than a round's rows: a restart ends them where a fresh
//    prefill does.
// 11. Where the session keeps no state inside a pass, a rewind's passes run each row as a fresh prefill does past every
//    cut, the last one's or an earlier one's, and it takes none of a fresh prefill's round rows from a longer pass; a
//    round tail prefilled again restarts only where passes can do so too.
// 12. Which conversation a request comes for, by how recently one came for each, where its state is on the device and
//    where it has left it: by its key, its images' hashes and what its last request only prepared; and one whose slot
//    was given up for a session that memory then refused.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "core/session/prefix_cache.h"
#include "core/session/session.h"
#include "core/session/store.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

extern "C" void flyx_test_delegate(const flyx_backend_api*);

namespace {

using Passes = std::vector<std::pair<int, int>>;  // first row, rows

// cpu_ref as such a backend.  A state kept inside a pass is the checkpoint at the pass's end with the position it
// stands for: restored, the sequence goes back to it (cpu_ref's caches hold every position).
struct Positional {
  const flyx_backend_api* cpu = nullptr;
  int32_t lag = INT32_MAX;  // seq_limits' max_snap_lag
  int32_t floor = 0;        // the first position a rewind finds (a ring gone round: those before it overwritten)
  int32_t pos = 0, want = -1, snap = -1;
  int32_t slot_at[FLYX_CHECKPOINTS]{};
  bool refuse_new = false;  // no memory for another sequence
  std::map<const void*, int32_t> saved;  // the position of a snapshot in host memory, by its first byte
  Passes passes;
} g;

void ran(int32_t n) {
  g.passes.emplace_back(g.pos, n);
  g.snap = g.want >= g.pos && g.want < g.pos + n ? g.want : -1;
  g.want = -1;
  g.pos += n;
}
int seq_new_in(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq** out) {
  if (g.refuse_new) return FLYX_ERR_OOM;
  g.pos = 0;
  g.want = g.snap = -1;
  return g.cpu->seq_new_in(m, layout, out);
}
int prefill(flyx_plan* p, flyx_seq* s, const int32_t* t, int32_t n, const flyx_gen_params* gp) {
  const int rc = g.cpu->prefill(p, s, t, n, gp);
  if (rc == 0) ran(n);
  return rc;
}
int prefill_ex(flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* gp) {
  const int rc = g.cpu->prefill_ex(p, s, in, gp);
  if (rc == 0) ran(in->n);
  return rc;
}
int prefill_snapshot(flyx_seq*, int32_t pos) {
  if (pos >= 0 && pos < g.pos) {
    if (pos < g.floor) return 1;
    g.snap = pos;
  } else {
    g.want = pos;
  }
  return 0;
}
int seq_limits(flyx_seq*, int32_t, flyx_seq_limits* out) {
  *out = {INT32_MAX, g.lag, 0};
  return 0;
}
int launch(flyx_plan* p, flyx_seq* s, const flyx_gen_params* gp) {
  g.snap = -1;
  return g.cpu->launch(p, s, gp);
}
int read(flyx_seq* s, flyx_round_result* r) {
  const int rc = g.cpu->read(s, r);
  if (rc == 0) g.pos = r->position;
  return rc;
}
int rewind(flyx_seq* s, int32_t pos, int32_t anchor) {
  const bool held = pos == 0 || pos >= g.floor;
  const int rc = g.cpu->rewind(s, held ? pos : 0, anchor);
  g.snap = -1;
  g.pos = held && rc == 1 ? pos : 0;
  return held ? rc : 0;
}
int checkpoint(flyx_seq* s, int32_t c) {
  const int rc = g.cpu->checkpoint(s, c);
  if (rc < 0) return rc;
  g.slot_at[c] = g.snap >= 0 ? g.snap : rc;
  g.snap = -1;
  return g.slot_at[c];
}
int restore(flyx_seq* s, int32_t c, int32_t anchor) {
  const int rc = g.cpu->restore(s, c, anchor);
  if (rc < 0) return rc;
  if (g.slot_at[c] < rc && g.cpu->rewind(s, g.slot_at[c], anchor) != 1) return -1;
  return g.pos = g.slot_at[c];
}
int snapshot_save(flyx_seq* s, int32_t c, int32_t begin, const flyx_host_pieces* dst, uint64_t bytes) {
  const int rc = g.cpu->snapshot_save(s, c, begin, dst, bytes);
  return rc < 0 ? rc : g.saved[dst->pieces[0]] = g.slot_at[c];
}
int snapshot_load(flyx_seq* s, const flyx_host_pieces* src, uint64_t bytes, int32_t anchor) {
  const int rc = g.cpu->snapshot_load(s, src, bytes, anchor);
  if (rc < 0) return rc;
  const int32_t at = g.saved.at(src->pieces[0]);
  if (at < rc && g.cpu->rewind(s, at, anchor) != 1) return -1;
  return g.pos = at;
}

struct Run {
  std::vector<int32_t> tokens;
  GenerateResult result;
  Passes passes;
};

Run run(Session& s, const std::vector<int32_t>& prompt, int max_new, std::vector<int32_t> boundaries, int keep = -1,
        int system_end = 0, std::vector<int32_t> marks = {}) {
  GenerateRequest rq;
  rq.prompt = prompt;
  rq.max_new_tokens = max_new;
  rq.ignore_eos = true;
  rq.checkpoints = std::move(boundaries);
  rq.keep_checkpoint = keep;
  rq.system_end = system_end;
  rq.cache_prefixes = std::move(marks);
  Run r;
  std::string err;
  g.passes.clear();
  const int rc = generate(s, rq,
                          [&](std::string_view, const int32_t* t, int n) {
                            r.tokens.insert(r.tokens.end(), t, t + n);
                            return true;
                          },
                          &r.result, &err);
  check(rc == 0, "generate: " + err);
  r.passes = g.passes;
  return r;
}

std::string said(const Run& r) {
  std::string out = "reused " + std::to_string(r.result.usage.reused_tokens) + " (" + r.result.reuse + "), passes";
  for (const auto& [pos, rows] : r.passes) out += " " + std::to_string(pos) + "+" + std::to_string(rows);
  return out;
}

std::vector<int> positions(const Session& s) {
  std::vector<int> out;
  for (const auto& [pos, kind] : s.checkpoints()) out.push_back(pos);
  std::sort(out.begin(), out.end());
  return out;
}

// A prompt of n tokens: the first `shared` of any other, then its own.
std::vector<int32_t> prompt_of(int n, int shared, int seed, int vocab) {
  std::vector<int32_t> p;
  for (int i = 0; i < n; ++i) p.push_back(1 + (i < shared ? i * 7 + 3 : i * 11 + seed * 13 + 5) % (vocab - 1));
  return p;
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc != 2) {
    std::fprintf(stderr, "usage: positional_rewind_test TINY_QWEN3.flyx\n");
    return 2;
  }
  EngineOptions probe;
  probe.backend = "cpu_ref";
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(probe, &lib, &g.cpu, &device, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  auto api = *g.cpu;
  api.seq_new_in = seq_new_in;
  api.prefill = prefill;
  api.prefill_ex = prefill_ex;
  api.prefill_snapshot = prefill_snapshot;
  api.seq_limits = seq_limits;
  api.launch = launch;
  api.launch_batch = nullptr;
  api.read = read;
  api.rewind = rewind;
  api.checkpoint = checkpoint;
  api.restore = restore;
  api.snapshot_save = snapshot_save;
  api.snapshot_load = snapshot_load;
  flyx_test_delegate(&api);

  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 1024;
  eo.prefill_chunk = 64;
  eo.speculative = false;
  eo.lookup = false;
  Engine engine;
  if (!engine.load(argv[1], eo, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  const int vocab = engine.model().desc().vocab;
  check(engine.prefill_align() == 1 && engine.prefill_chunk() == 64, "alignment 1, passes of 64 rows");
  // `prompt`'s tokens in a session of its own.
  auto fresh = [&](const std::vector<int32_t>& prompt, std::vector<int32_t> boundaries) {
    const int floor = std::exchange(g.floor, 0);
    Session s(&engine);
    check(s.init(&err), "session init: " + err);
    Run r = run(s, prompt, 8, std::move(boundaries));
    g.floor = floor;
    return r;
  };

  Session s(&engine);
  check(s.init(&err), "session init: " + err);
  const std::vector<int32_t> a = prompt_of(60, 40, 1, vocab), b = prompt_of(60, 40, 2, vocab);

  Run r = run(s, a, 300, {57});
  check(r.passes == Passes{{0, 60}}, "a boundary 3 rows before the prompt's end takes no pass of its own: " + said(r));
  check(positions(s) == std::vector<int>{57, 60}, "its checkpoint and the prompt end's are both taken");

  r = run(s, b, 8, {57});
  check(r.result.usage.reused_tokens == 40 && r.passes == Passes{{40, 20}},
        "300 tokens later, another prompt goes back to where it parts from this one: " + said(r));
  check(r.tokens == fresh(b, {57}).tokens, "with a fresh session's tokens");

  std::vector<int32_t> c = b;
  for (size_t i = 55; i < c.size(); ++i) c[i] = 1 + (c[i] + 5) % (vocab - 1);
  r = run(s, c, 8, {});
  check(r.result.usage.reused_tokens == 60 - FLYX_MAX_ROWS - 1 && r.passes == Passes{{43, 17}},
        "one that parts 5 rows before its end goes back further, to a pass longer than a round's rows: " + said(r));
  check(r.tokens == fresh(c, {}).tokens, "with a fresh session's tokens");

  r = run(s, c, 8, {});
  check(r.result.usage.reused_tokens == 60 && r.passes.empty(), "the same prompt again replays its end: " + said(r));

  // The K/V before the reply gone round a ring: the checkpoints hold their own.
  run(s, a, 300, {57});
  g.floor = 200;
  std::vector<int32_t> next(a.begin(), a.begin() + 57);
  for (int i = 0; i < 30; ++i) next.push_back(1 + (i * 17 + 2) % (vocab - 1));
  r = run(s, next, 300, {84});
  check(r.result.usage.reused_tokens == 57 && r.passes == Passes{{57, 30}},
        "past what a rewind finds, a prompt resumes at the boundary kept inside the pass: " + said(r));
  check(r.tokens.size() == 300 && std::equal(r.tokens.begin(), r.tokens.begin() + 8, fresh(next, {84}).tokens.begin()),
        "with a fresh session's tokens");
  r = run(s, next, 8, {84});
  check(r.result.usage.reused_tokens == 87 && r.passes.empty(),
        "and the same prompt again at its end's checkpoint: " + said(r));
  g.floor = 0;

  // Given up to another prompt, a conversation goes to host memory with its last message boundary and its prompt's end,
  // however few tokens the template puts between them.
  for (const int boundary : {317, 300}) {
    SnapshotStore store(64ull << 20);
    Session t(&engine), u(&engine), v(&engine);
    check(t.init(&err) && u.init(&err) && v.init(&err), "session init: " + err);
    const std::vector<int32_t> p = prompt_of(320, 40, 4, vocab);
    const Run first = run(t, p, 8, {boundary}, boundary);
    std::string why;
    check(t.save_to(store, &why) == 320 && store.size() == 2,
          "a boundary at " + std::to_string(boundary) + " of 320 tokens: " + why);
    u.set_store(&store);
    v.set_store(&store);
    std::vector<int32_t> more(p.begin(), p.begin() + boundary);
    for (int i = 0; i < 30; ++i) more.push_back(1 + (i * 17 + 2) % (vocab - 1));
    r = run(u, more, 8, {});
    check(r.result.usage.reused_tokens == boundary && r.tokens == fresh(more, {}).tokens,
          "another session goes on from the boundary's snapshot with a fresh session's tokens: " + said(r));
    r = run(v, p, 8, {boundary}, boundary);
    check(r.result.usage.reused_tokens == 320 && r.passes.empty() && r.tokens == first.tokens,
          "and one takes the same prompt again from its end's: " + said(r));
  }

  // What the template opens every conversation with is kept a round's rows short of its end, whatever the pass that ran
  // over it, so that a prompt of a few tokens past it resumes there where the rings hold it no longer.
  {
    Session t(&engine), u(&engine);
    check(t.init(&err) && u.init(&err), "session init: " + err);
    const int kept = 40 - FLYX_MAX_ROWS;
    const std::vector<int32_t> p = prompt_of(44, 40, 7, vocab);
    run(t, a, 8, {57}, 57, 40);
    check(positions(t) == std::vector<int>{kept, 57, 60}, "the preamble's, the last message's and the end's states");
    g.floor = 41;
    r = run(t, p, 8, {}, -1, 40);
    check(r.result.usage.reused_tokens == kept && r.passes == Passes{{kept, 44 - kept}},
          "a prompt of 4 tokens past the preamble starts from it: " + said(r));
    check(r.tokens == fresh(p, {}).tokens, "with a fresh session's tokens");
    g.floor = kept + 1;
    run(u, a, 8, {57}, 57, 40);
    check(positions(u) == std::vector<int>{57, 60}, "a preamble the rings no longer hold is not kept");
    g.floor = 0;
  }

  // A preamble of several passes is kept where the pass over its end starts, and a session at rest gives it to a new one.
  {
    SnapshotStore store(64ull << 20);
    Session t(&engine), u(&engine);
    check(t.init(&err) && u.init(&err), "session init: " + err);
    t.set_store(&store);
    u.set_store(&store);
    const std::vector<int32_t> p = prompt_of(330, 300, 5, vocab), q = prompt_of(304, 300, 6, vocab);
    run(t, p, 8, {327}, 327, 300);
    check(positions(t) == std::vector<int>{256, 327, 330}, "the pass's start is the preamble's one checkpoint");
    t.share_system_checkpoint(nullptr);
    check(store.size() == 1, "the preamble goes to the store alone");
    r = run(u, q, 8, {301}, 301, 300);
    check(r.result.usage.reused_tokens == 256 && r.passes == Passes{{256, 48}},
          "a new session's prompt of 4 tokens past the preamble starts from it: " + said(r));
    check(r.tokens == fresh(q, {301}).tokens, "with a fresh session's tokens");
  }

  r = fresh(prompt_of(69, 40, 3, vocab), {});
  check(r.passes == Passes{{0, 52}, {52, 17}}, "69 rows in passes of 64 end in one longer than a round's: " + said(r));
  {
    Session t(&engine);
    check(t.init(&err), "session init: " + err);
    const std::vector<int32_t> p = prompt_of(120, 40, 3, vocab);
    r = run(t, p, 8, {30, 50});
    check(r.passes == Passes{{0, 64}, {64, 56}} && positions(t) == std::vector<int>{30, 50, 120},
          "two boundaries in one pass take none of their own, and both states are kept: " + said(r));
  }
  // A reply shorter than a round's rows: the next prompt goes back to its start, whatever boundaries follow closely.
  {
    Session t(&engine);
    check(t.init(&err), "session init: " + err);
    const std::vector<int32_t> p = prompt_of(60, 40, 8, vocab);
    run(t, p, 8, {57}, 57);
    std::vector<int32_t> more(p.begin(), p.begin() + 58);
    for (int i = 0; i < 60; ++i) more.push_back(1 + (i * 19 + 4) % (vocab - 1));
    r = run(t, more, 8, {66, 115}, 115);
    check(r.result.usage.reused_tokens == 58 && r.passes == Passes{{58, 60}},
          "a boundary 8 tokens past where the prompts part ends no pass: " + said(r));
    check(positions(t) == std::vector<int>{57, 66, 115, 118} && r.tokens == fresh(more, {66, 115}).tokens,
          "its state is kept, with a fresh session's tokens");
  }

  // A prompt of a round's rows or fewer computes them all as a round: it reuses none that the session has from a longer
  // pass (FreshPasses::first_round).
  {
    Session t(&engine);
    check(t.init(&err), "session init: " + err);
    run(t, a, 8, {57}, 57);
    const std::vector<int32_t> short_p(a.begin(), a.begin() + 12);
    r = run(t, short_p, 8, {});
    check(r.result.usage.reused_tokens == 0 && r.passes == Passes{{0, 12}},
          "a 12-token prompt after a 60-token one reuses none of its rows: " + said(r));
    check(r.tokens == fresh(short_p, {}).tokens, "with a fresh session's tokens");
  }

  // A client's cache mark inside a pass: the state there goes to the disk, as one at a pass's start does.
  {
    const auto dir = std::filesystem::temp_directory_path() / ("flyx-rewind-test-" + std::to_string(os::process_id()));
    SnapshotStore store(64ull << 20);
    std::string why;
    check(store.set_disk(os::from_path(dir), 64ull << 20, &why), "a disk store: " + why);
    Session t(&engine);
    check(t.init(&err), "session init: " + err);
    t.set_store(&store);
    r = run(t, a, 8, {30, 57}, 57, 0, {30});
    const auto* got = store.find(a, a.size() - 1, 0);
    check(r.passes == Passes{{0, 60}} && got && got->disk_id && got->prefix.size() == 30 && store.size() == 1,
          "the marked boundary's state is on disk, the other's is not: " + said(r));
    t.set_store(nullptr);
    store.clear();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }

  // A conversation that leaves takes no room of the snapshot the incoming prompt starts from.
  {
    const std::vector<int32_t> p = prompt_of(320, 0, 11, vocab), q = prompt_of(320, 0, 12, vocab);
    SnapshotStore store(64ull << 20, 4096);
    Session t(&engine);
    check(t.init(&err), "session init: " + err);
    run(t, p, 8, {});
    std::string why;
    check(t.save_to(store, &why) == 320 && store.size() == 1, "a parked conversation: " + why);
    store.set_budget(store.reserved());
    for (const bool released : {false, true}) {
      PrefixCache pool(&engine, 2, &store);
      PrefixCache::Choice stays, leaves, none;
      const auto& plan = engine.full_session();
      Session* const keep = pool.acquire(plan, {}, {}, &stays, &err);
      Session* const rest = pool.acquire(plan, {}, {}, &leaves, &err);
      check(keep && rest && keep != rest, "two conversations: " + err);
      if (!keep || !rest) break;
      run(*rest, q, 8, {});
      const auto* const restore = pool.stored(p, {});
      check(restore && restore->prefix.size() == 320, "the snapshot a prompt starts from");
      if (released) pool.release_idle_prefix(keep, restore);
      else pool.make_way(1, keep, plan.layout.max_ctx, &none, restore);
      check(pool.size() == 1 && store.find(p, 320, 0) == restore && !store.find(q, 320, 0),
            released ? "one released for shared pages leaves it there" : "one that makes way leaves it there");
    }
  }

  // The conversations by how recently a request came for each: those at rest and those whose state left the device.
  {
    SnapshotStore store(64ull << 20, 4096);
    PrefixCache pool(&engine, 3, &store);
    const auto& plan = engine.full_session();
    PrefixCache::Choice c;
    const auto text_of = [&](unsigned seed) { return engine.tokenizer().decode(prompt_of(40, 0, seed, vocab)); };
    const auto come = [&](unsigned seed) {  // a request for the conversation of `seed` is admitted, and answered
      interfaces::RenderedChat chat;
      chat.text = text_of(seed);
      pool.history(chat, &c);
      Session* const s = pool.acquire(plan, {}, {}, &c, &err);
      check(s != nullptr, "a conversation's session: " + err);
      if (s) run(*s, prompt_of(40, 0, seed, vocab), 8, {});
      return s;
    };
    const auto came = [&](int rank, int ranked) { return c.came_for == rank && c.ranked == ranked; };
    Session* const first = come(21);
    check(came(0, 0), "the first request begins a conversation");
    Session* const second = come(22);
    check(came(0, 1) && first && second && first != second, "the second passes one and begins another");
    come(21);
    check(came(2, 2), "back to the first: from the second rank");
    come(21);
    check(came(1, 2), "its next message: from the first");
    interfaces::RenderedChat other;
    other.text = text_of(23);
    check(!pool.history(other, &c) && came(0, 2) && pool.rank_beside(first, c) == 2 && pool.rank_beside(second, c) == 3,
          "beside a new conversation those at rest move one rank on");
    other.text = text_of(22);
    check(pool.history(other, &c) == second && came(2, 2) && pool.rank_beside(first, c) == 2,
          "beside one that returns, those come for since move on");
    other.text = text_of(23);
    pool.history(other, &c);
    pool.make_way(2, nullptr, plan.layout.max_ctx, &c);
    Session* const third = pool.acquire(plan, {}, {}, &c, &err);
    check(third && pool.size() == 1 && came(0, 2), "two leave for a new conversation, which passes both");
    if (third) run(*third, prompt_of(40, 0, 23, vocab), 8, {});
    come(22);
    check(came(3, 3), "one that left is known when it returns, from its rank");
    come(24);
    check(came(0, 3), "a fourth begins");
    come(21);
    check(came(0, 3), "one passed by as many as there are sessions for is followed no longer");
    other.text = text_of(25);
    pool.release_idle_prefix(nullptr);
    pool.history(other, &c);
    const std::vector<Session*> rest = pool.at_rest(nullptr);
    std::vector<int> ranks;
    for (const Session* s : rest) ranks.push_back(pool.rank_beside(s, c));
    check(came(0, 3) && ranks == std::vector<int>{3, 2}, "two at rest beside one that left");
    const Session* const ahead = pool.reserve(plan, &err);
    check(ahead != nullptr, "a session made ahead: " + err);
    pool.history(other, &c);
    bool same = came(0, 3);
    for (size_t i = 0; i < rest.size(); ++i) same = same && pool.rank_beside(rest[i], c) == ranks[i];
    check(ahead && pool.rank_beside(ahead, c) == 4 && same, "one made ahead holds no conversation, and passes none");
  }
  // A conversation that left is known again by the rules of one in its slot: its key's before any other, another key's
  // where the prompt goes on with all of it, its images by their hashes.
  {
    PrefixCache pool(&engine, 4);
    const auto& plan = engine.full_session();
    PrefixCache::Choice c;
    const std::vector<int32_t> p = prompt_of(60, 20, 31, vocab), q = prompt_of(60, 20, 32, vocab);
    const auto& tok = engine.tokenizer();
    const auto chat_of = [&](const std::string& text) {
      interfaces::RenderedChat chat;
      chat.text = text;
      chat.first_user_end = tok.decode({p.begin(), p.begin() + 20}).size();
      return chat;
    };
    const auto come = [&](const std::vector<int32_t>& prompt, const std::string& key) {
      pool.history(chat_of(tok.decode(prompt)), &c, 0, key);
      Session* const s = pool.acquire(plan, {}, {}, &c, &err);
      check(s != nullptr, "a keyed conversation's session: " + err);
      if (s) s->publish(prompt, {}, 0, -1);
      return s;
    };
    const auto rank_of = [&](const interfaces::RenderedChat& chat, const std::string& key) {
      pool.history(chat, &c, 0, key);
      return c.came_for;
    };
    come(p, "A");
    pool.discard_idle();
    check(pool.size() == 0 && rank_of(chat_of(tok.decode(q)), "A") == 1 && rank_of(chat_of(tok.decode(q)), "") == 1 &&
              rank_of(chat_of(tok.decode(q)), "B") == 0 && rank_of(chat_of(tok.decode(p) + " more"), "B") == 1,
          "one that left under a key: its own next request's, another key's only with its whole history");
    // Two keys at the same prompt so far, the other key's conversation the first to have left.
    if (Session* const theirs = come(q, "Y")) {
      theirs->set_in_use(true);
      Session* const own = come(q, "X");
      check(own && own != theirs, "another key's running conversation is not taken");
      theirs->set_in_use(false);
    }
    pool.discard_idle();
    check(rank_of(chat_of(tok.decode(q)), "X") == 1 && rank_of(chat_of(tok.decode(q)), "Y") == 2,
          "of two that left with the same text each key's request comes for its own");
    if (Session* const own = come(q, "X")) {
      own->set_in_use(true);
      check(rank_of(chat_of(tok.decode(q)), "Y") == 2, "and leaves the other's to be come for");
      own->set_in_use(false);
    }
    const auto image = [](uint8_t hash) {
      auto in = std::make_shared<interfaces::ImageInput>();
      in->bytes = {1, 2, 3};
      in->sha256.fill(hash);
      return std::vector<interfaces::RenderedImage>{{4, 8, std::move(in)}};
    };
    auto seen = chat_of(tok.decode(prompt_of(60, 0, 33, vocab)));
    seen.first_user_end = 0;
    seen.images = image(7);
    pool.history(seen, &c);
    if (Session* const s = pool.acquire(plan, {}, {}, &c, &err)) {
      const std::vector<interfaces::MediaSpan> media{{.token_pos = 1, .n_tokens = 1}};
      s->publish(prompt_of(60, 0, 33, vocab), {}, 0, -1, &media, &seen.text, &seen.images);
    }
    pool.discard_idle();
    const int with_it = rank_of(seen, "");
    seen.images = image(8);
    check(with_it == 1 && rank_of(seen, "") == 0, "one with an image is known by the image's hash");
  }
  // A request whose session is refused after its conversation's own slot was given up: the conversation is still known,
  // and the request sent again comes back for it.
  {
    PrefixCache pool(&engine, 2);
    PrefixCache::Choice c;
    const std::vector<int32_t> p = prompt_of(60, 0, 41, vocab);
    interfaces::RenderedChat chat;
    chat.text = engine.tokenizer().decode(p);
    const auto small = engine.plan_for_capacity(128);
    pool.history(chat, &c);
    Session* const s = pool.acquire(small, {}, {}, &c, &err);
    check(s && small.layout.max_ctx < engine.full_session().layout.max_ctx, "a short conversation: " + err);
    if (s) s->publish(p, {}, 0, -1);
    g.refuse_new = true;
    check(pool.history(chat, &c) == s && !pool.acquire(engine.full_session(), {}, {}, &c, &err) && c.refused_memory &&
              pool.size() == 0,
          "it grows, its slot is given up, and no memory is had");
    g.refuse_new = false;
    err.clear();
    pool.history(chat, &c);
    check(c.came_for == 1 && c.ranked == 1, "sent again, it returns");
    check(pool.acquire(engine.full_session(), {}, {}, &c, &err) && !pool.history(chat, &c) && c.came_for == 0 &&
              c.ranked == 1,
          "and once it has a session it is followed there alone");
  }
  // A prompt only prepared, then the request that goes on with it: one arrival, unless another came between.
  {
    PrefixCache pool(&engine, 3);
    PrefixCache::Choice c;
    const auto come = [&](unsigned seed, bool prepares) {
      const std::vector<int32_t> p = prompt_of(40, 0, seed, vocab);
      interfaces::RenderedChat chat;
      chat.text = engine.tokenizer().decode(p);
      pool.history(chat, &c);
      c.prepares = prepares;
      if (Session* const s = pool.acquire(engine.full_session(), {}, {}, &c, &err)) s->publish(p, {}, 0, -1);
      return c.goes_on;
    };
    const bool began = come(51, true), longer = come(51, true), asked = come(51, false), next = come(51, false);
    check(!began && longer && asked && !next, "a request goes on with what the last one only prepared");
    come(52, true);
    pool.discard_idle();
    check(come(52, false), "also where its state has left its slot");
    come(53, true), come(51, false);
    check(!come(53, false) && c.came_for == 2, "one that another request came before returns to it");
  }

  // Passes too narrow to split every prompt into ones longer than a round's rows: a fresh prefill of 50 rows by 20
  // ends in a round's, and a restart runs the rows before that one's in longer passes too.
  {
    EngineOptions narrow = eo;
    narrow.prefill_chunk = 20;
    Engine by20;
    check(by20.load(argv[1], narrow, &err), "passes of 20 rows: " + err);
    Session t(&by20);
    check(t.init(&err), "session init: " + err);
    const std::vector<int32_t> p = prompt_of(50, 35, 14, vocab), q = prompt_of(50, 35, 15, vocab);
    r = run(t, p, 8, {});
    check(r.passes == Passes{{0, 20}, {20, 20}, {40, 10}}, "50 rows by 20: " + said(r));
    r = run(t, q, 8, {});
    check(r.result.usage.reused_tokens == 23 && r.passes == Passes{{23, 17}, {40, 10}},
          "one that parts at 35 goes back to where 17 rows lead up to the last pass: " + said(r));
    Session u(&by20);
    check(u.init(&err) && r.tokens == run(u, q, 8, {}).tokens, "with a fresh session's tokens");
  }

  g.lag = 0;
  r = fresh(a, {57});
  check(r.passes == Passes{{0, 57}, {57, 3}}, "a session that keeps none inside a pass ends it there: " + said(r));
  // Without a cut, a 68-token prompt runs in passes longer than a round's rows, 51 and 17: after a 100-token prompt
  // that shares its first 67 tokens, the rewind goes to 17 rows before its end.
  const std::vector<int32_t> long_p = prompt_of(100, 67, 9, vocab), tail_p = prompt_of(68, 67, 10, vocab);
  check(fresh(tail_p, {}).passes == Passes{{0, 51}, {51, 17}}, "68 rows by 64 in passes longer than a round's");
  {
    Session t(&engine);
    check(t.init(&err), "session init: " + err);
    run(t, long_p, 8, {});
    r = run(t, tail_p, 8, {});
    check(r.result.usage.reused_tokens == 51 && r.passes == Passes{{51, 17}},
          "a 68-token prompt after a 100-token one goes back to 17 rows before its end: " + said(r));
    check(r.tokens == fresh(tail_p, {}).tokens, "with a fresh session's tokens");
  }
  // A cut 4 tokens before its end: those rows a round's pass, which the rewind takes none of from the longer pass.
  {
    Session t(&engine);
    check(t.init(&err), "session init: " + err);
    run(t, long_p, 8, {});
    r = run(t, tail_p, 8, {64});
    check(r.result.usage.reused_tokens == 64 && r.passes == Passes{{64, 4}},
          "after a 100-token prompt, a 68-token one with a cut at 64 rewinds to it: " + said(r));
    check(r.tokens == fresh(tail_p, {64}).tokens, "with a fresh session's tokens");
  }
  // Before the prompt's last cut: a rewind 10 rows before a cut whose fresh pass runs from the one before it would
  // run those rows as a round; it goes back to 17 rows before the cut.
  {
    Session t(&engine);
    check(t.init(&err), "session init: " + err);
    const std::vector<int32_t> p = prompt_of(160, 130, 16, vocab), q = prompt_of(145, 130, 17, vocab);
    check(fresh(q, {100, 140}).passes == Passes{{0, 64}, {64, 36}, {100, 40}, {140, 5}}, "145 rows by 64, cut twice");
    run(t, p, 8, {100, 150});
    r = run(t, q, 8, {100, 140});
    check(r.result.usage.reused_tokens == 123 && r.passes == Passes{{123, 17}, {140, 5}},
          "one that parts 10 rows before its last cut goes back to 17 rows before it: " + said(r));
    check(r.tokens == fresh(q, {100, 140}).tokens, "with a fresh session's tokens");
  }
  // A round tail prefilled again where the K/V before it is gone: only from a checkpoint from which passes compute the
  // rest as a fresh prefill does.  The cut's, 11 rows before the next prompt's cut, would run them as a round.
  {
    Session t(&engine);
    check(t.init(&err), "session init: " + err);
    const std::vector<int32_t> longer = prompt_of(80, 66, 18, vocab);
    check(fresh(longer, {75}).passes == Passes{{0, 58}, {58, 17}, {75, 5}}, "80 rows by 64, cut at 75");
    run(t, tail_p, 8, {64});
    g.floor = 70;
    r = run(t, longer, 8, {75});
    g.floor = 0;
    check(r.result.usage.reused_tokens == 0 && r.passes == Passes{{0, 58}, {58, 17}, {75, 5}},
          "a longer prompt after one that ended in a round's pass prefills again from the start: " + said(r));
    check(r.tokens == fresh(longer, {75}).tokens, "with a fresh session's tokens");
  }
  flyx_test_delegate(nullptr);
  return flyx::test::finish("positional_rewind_test");
}
