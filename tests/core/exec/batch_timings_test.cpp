// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The rounds of several sessions a load times (Engine::time_batches, batch_timings()): once, after the load's memory
// plan, as many sessions as the plan seats at once (the placement the shortest request gets, as Scheduler::start places
// it; the device's room, the host's and its pageable room, as admission counts them), at most the load's limit, and
// none where it seats fewer than two; on the load kept, past a recommended drafter tried and set aside and past an
// attempt whose memory plan ran short.  The CPU backend runs the tiny models; its adapter reports a GPU of 8 GiB whose
// room after the weights the test sets (less a DFlash2 drafter's weights and the prefill passes' buffers where a case
// gives them bytes), a session's bytes by its positions on it, the copies trim() gives back, and each launch_batch the
// load makes (its sessions, and the trims and opens before it).  A device whose context fails in the rounds timed fails
// the load with the backend's message, at once where a call's status says so (a batch's launch, a round's read, a
// scratch sequence's allocation or its prompt's prefill); a batch the backend refuses otherwise leaves that timing out.
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/modelfile/readers.h"
#include "core/os/os.h"
#include "core/plan/budget.h"
#include "tests/common/check.h"

using namespace flyx;

extern "C" void flyx_test_delegate(const flyx_backend_api*);

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kTotal = 8ull << 30, kWeights = 1ull << 30, kFixed = 16 * kMiB, kRow = 64 * 1024;
constexpr int kCtx = 8192;

const flyx_backend_api* g_cpu = nullptr;
uint64_t g_room = 0;             // the sessions' room beside the weights and every copy
std::vector<uint64_t> g_copies;  // the copies kept for speed, in the order trim() gives them back
uint64_t g_freed = 0;
int g_trims = 0;
int g_opens = 0;                 // the load's opens: one an attempt
bool g_dflash2 = false;          // the model last opened drafts with DFlash2
uint64_t g_dflash2_bytes = 0;    // what such a model holds of the GPU besides
int g_prefill_rows = 0;          // the most rows of a prefill pass lowered since the last open
uint64_t g_row_bytes = 0;        // the prefill passes' buffers, a row
struct Batch {
  int sessions, trims, opens;  // launch_batch's sequences, and the trims and opens before it
};
std::vector<Batch> g_batches;
// A device whose context fails at the load's first round of several sessions and says so only to memory() (the
// launch and its reads succeed), as the backend's latch answers FLYX_ERR_DEVICE from then on.
bool g_lose_context = false, g_context_lost = false;
constexpr const char* kLostContext = "the GPU's context failed (injected): restart flyx";
// A call of the batch timing that fails (0: none), the status it returns and the message the device gives with it: the
// load's g_batch_fails-th launch_batch, which then runs nothing, or the first read after its g_read_fails_after-th.
// No later call says so (memory() among them): what the load does with it is the status's alone.
int g_batch_fails = 0, g_read_fails_after = 0, g_fail_rc = 0;
std::string g_fail_said;  // the message of the failure injected last ("": none)
// The load's sequences that live, and a call of the batch timing's scratch sequences failing so (0: none): the
// allocation of one while this many live (seq_new: the batch timer makes its sequences one after the other, the
// calibration's live one at a time), or a prefill while this many live (the batch timer's first, its prompt's).
int g_live = 0, g_seq_fails_live = 0, g_prefill_fails_live = 0;

// The device as a GPU's backend reports it (its total and free memory at the probe, a name not cpu_ref's): where the
// host can pin more than it pages, its sessions' host memory is bounded by both (Engine::plan_memory's tiers).
bool g_gpu_like = false;

uint64_t speed() { return std::accumulate(g_copies.begin(), g_copies.end(), uint64_t(0)); }

int fake_memory(flyx_bmodel*, flyx_memory_info* out) {
  *out = {};
  if (g_context_lost) return FLYX_ERR_DEVICE;
  const uint64_t drafter = g_dflash2 ? g_dflash2_bytes : 0;
  const uint64_t passes = uint64_t(g_prefill_rows) * g_row_bytes;
  const uint64_t room = g_room + g_freed, taken = drafter + passes;
  out->weights = kWeights + speed() + drafter;
  out->workspace = passes;
  out->total = kTotal;
  out->free = plan::device_reserve(kTotal, os::gpu_memory_paged()) + (room > taken ? room - taken : 0);
  out->speed = speed();
  return 0;
}

int gpu_probe(flyx_device_info* out) {
  const int rc = g_cpu->probe(out);
  if (rc != 0 || !g_gpu_like) return rc;
  flyx_memory_info mi{};
  fake_memory(nullptr, &mi);
  out->mem_total = mi.total;
  out->mem_free = mi.free;
  return 0;
}

int counted_open(const flyx_model_desc* desc, const flyx_open_options* opts, flyx_bmodel** out) {
  ++g_opens;
  g_prefill_rows = 0;
  g_dflash2 = false;
  for (int i = 0; i < desc->n_blocks; ++i) g_dflash2 = g_dflash2 || desc->blocks[i].kind == FLYX_BLOCK_DFLASH2;
  return g_cpu->open(desc, opts, out);
}

int sized_lower(flyx_bmodel* m, const flyx_program* p, flyx_plan** out) {
  if (p->phase == FLYX_PHASE_PREFILL) g_prefill_rows = std::max(g_prefill_rows, int(p->max_rows));
  return g_cpu->lower(m, p, out);
}

uint64_t fake_trim(flyx_bmodel*, uint64_t bytes) {
  uint64_t freed = 0;
  while (!g_copies.empty() && freed < bytes) {
    freed += g_copies.front();
    g_copies.erase(g_copies.begin());
  }
  g_freed += freed;
  g_trims += freed > 0;
  return freed;
}

// A position on the GPU takes a row; one in host memory a quarter of one on the GPU (its staging) and a row there.
int fake_size(flyx_bmodel*, const flyx_seq_layout* l, flyx_seq_size* out) {
  const int dev = std::min(l->device_positions, l->max_ctx);
  const uint64_t host = uint64_t(l->max_ctx - dev);
  *out = {};
  out->device = kFixed + uint64_t(dev) * kRow + host * kRow / 4;
  out->host = host * kRow;
  out->device_positions = dev;
  out->strata_from = l->max_ctx;
  return 0;
}

int counted_batch(flyx_plan* const* plans, flyx_seq* const* seqs, const flyx_gen_params* const* gens, int32_t n) {
  g_batches.push_back({n, g_trims, g_opens});
  g_context_lost = g_context_lost || g_lose_context;
  if (int(g_batches.size()) == g_batch_fails) {
    g_fail_said = "launch_batch: injected at the load's batch " + std::to_string(g_batch_fails);
    return g_fail_rc;
  }
  return g_cpu->launch_batch(plans, seqs, gens, n);
}

int counted_seq_new(flyx_bmodel* m, int32_t max_ctx, flyx_seq** out) {
  if (g_seq_fails_live > 0 && g_live == g_seq_fails_live) {
    g_fail_said = "seq_new: injected, " + std::to_string(g_live) + " live";
    g_seq_fails_live = 0;
    return g_fail_rc;
  }
  const int rc = g_cpu->seq_new(m, max_ctx, out);
  g_live += rc == 0;
  return rc;
}

int counted_seq_new_in(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq** out) {
  const int rc = g_cpu->seq_new_in(m, layout, out);
  g_live += rc == 0;
  return rc;
}

void counted_seq_free(flyx_seq* s) {
  --g_live;
  g_cpu->seq_free(s);
}

int counted_prefill(flyx_plan* p, flyx_seq* s, const int32_t* tokens, int32_t n, const flyx_gen_params* g) {
  if (g_prefill_fails_live > 0 && g_live >= g_prefill_fails_live) {
    g_fail_said = "prefill: injected, " + std::to_string(g_live) + " live";
    g_prefill_fails_live = 0;
    return g_fail_rc;
  }
  return g_cpu->prefill(p, s, tokens, n, g);
}

int counted_read(flyx_seq* s, flyx_round_result* out) {
  if (g_read_fails_after > 0 && int(g_batches.size()) >= g_read_fails_after) {
    g_fail_said = "read: injected after the load's batch " + std::to_string(g_read_fails_after);
    g_read_fails_after = 0;
    return g_fail_rc;
  }
  return g_cpu->read(s, out);
}

const char* fake_last_error() {
  return g_context_lost ? kLostContext : !g_fail_said.empty() ? g_fail_said.c_str() : g_cpu->last_error();
}

struct Loaded {
  bool ok = false;
  int seated = 0, fit = 0;                // the sessions the plan seats at once; full-context sessions that fit
  // the shortest request's sessions the host's budget holds, and its pageable room (-1: no bound)
  int pinned = -1, paged = -1;
  std::vector<int> timed;                 // each timing's sessions (batch_timings)
  std::vector<int> timed_rows;            // and its rows
  std::vector<Batch> batches;             // the load's launch_batch calls
  int trims = 0, opens = 0;
  std::string drafter;                    // the load's
  int ctx = 0, prefill = 0;               // its context, its prefill passes' rows
  std::string err;                        // a failed load's error
};

// What a case adds to a load: the file's recommended drafters drafting (the context fitted, not given), the bytes a
// DFlash2 drafter's weights and the prefill passes' buffers (a row) take of the room, the positions a session keeps on
// the GPU at most (kv_gpu; -1: as many as fit), and the host memory kept free (ram_reserve; -1: the automatic one).
struct Extra {
  bool drafting = false;
  uint64_t dflash2 = 0, prefill_row = 0;
  int kv_gpu = -1;
  int64_t ram_reserve = -1;
};

// A load of `room` beside the weights and `copies`, its K/V in host memory up to `kv_ram` bytes, `limit` sessions.
Loaded load(const std::string& model, uint64_t room, std::vector<uint64_t> copies, int64_t kv_ram, int limit,
            const Extra& x = {}) {
  g_room = room;
  g_copies = std::move(copies);
  g_freed = 0;
  g_trims = g_opens = g_prefill_rows = 0;
  g_dflash2 = false;
  g_dflash2_bytes = x.dflash2;
  g_row_bytes = x.prefill_row;
  g_batches.clear();
  g_context_lost = false;
  g_fail_said.clear();
  EngineOptions o;
  o.backend = "test-host-kv";
  o.max_ctx = kCtx;
  o.ctx_given = !x.drafting;
  o.speculative = x.drafting;
  o.kv_method = "exact";
  o.kv_ram = kv_ram;
  o.kv_gpu = x.kv_gpu;
  o.ram_reserve = x.ram_reserve;
  Loaded r;
  Engine e;
  std::string err;
  if (!e.load(model, o, &err, limit)) {
    std::fprintf(stderr, "load: %s\n", err.c_str());
    r.err = err;
    r.batches = g_batches;
    r.opens = g_opens;
    return r;
  }
  r.ok = true;
  r.batches = g_batches;
  r.trims = g_trims;
  r.opens = g_opens;
  r.drafter = e.drafter();
  r.ctx = e.options().max_ctx;
  r.prefill = e.prefill_chunk();
  GenerateRequest shortest;  // as Scheduler::start places a request: a prompt of one token, one to generate
  shortest.prompt.assign(1, 0);
  shortest.max_new_tokens = 1;
  const plan::SessionPlan p = e.plan_for_capacity(request_capacity(e, shortest));
  r.seated = p.size.device ? int(e.ledger().available() / p.size.device) : 0;
  r.fit = e.sessions_that_fit();
  if (p.size.host) r.pinned = int((e.host_room() - std::min(e.host_room(), e.host_in_use())) / p.size.host);
  if (const uint64_t unmapped = p.size.host - p.size.host_mapped) {
    const uint64_t pageable = e.host_pageable_room(), used = e.host_unmapped_in_use();
    r.paged = int((pageable > used ? pageable - used : 0) / unmapped);
  }
  for (const BatchCostModel::Timed& t : e.batch_timings()) {
    r.timed.push_back(t.sessions);
    r.timed_rows.push_back(t.rows);
  }
  return r;
}

std::string said(const Loaded& r) {
  int most = 0, before = 0;
  for (const Batch& b : r.batches) {
    most = std::max(most, b.sessions);
    before += b.opens < r.opens;
  }
  return std::to_string(r.seated) + " seated at once, " + std::to_string(r.fit) + " at full context; " +
         std::to_string(r.batches.size()) + " batches of up to " + std::to_string(most) + " sessions (" +
         std::to_string(before) + " before the last of " + std::to_string(r.opens) + " opens), " +
         std::to_string(r.timed.size()) + " timings";
}

// Every timing of `sessions` sessions, and every batch the load ran of as many, after `trims` trims and its last open.
bool timed_as(const Loaded& r, int sessions, int trims) {
  if (r.timed.empty() || r.batches.empty()) return false;
  for (int n : r.timed)
    if (n != sessions) return false;
  for (const Batch& b : r.batches)
    if (b.sessions != sessions || b.trims != trims || b.opens != r.opens) return false;
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc < 2) {
    std::fprintf(stderr, "usage: batch_timings_test TINY_MODEL.flyx\n");
    return 2;
  }
  EngineOptions probe;
  probe.backend = "cpu_ref";
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info info{};
  std::string err;
  if (!open_backend(probe, &lib, &g_cpu, &info, &err)) {
    std::fprintf(stderr, "cannot open cpu_ref: %s\n", err.c_str());
    return 1;
  }
  flyx_backend_api delegated = *g_cpu;
  delegated.open = counted_open;
  delegated.lower = sized_lower;
  delegated.memory = fake_memory;
  delegated.trim = fake_trim;
  delegated.seq_size = fake_size;
  delegated.launch_batch = counted_batch;
  delegated.read = counted_read;
  delegated.seq_new = counted_seq_new;
  delegated.seq_new_in = counted_seq_new_in;
  delegated.seq_free = counted_seq_free;
  delegated.prefill = counted_prefill;
  delegated.last_error = fake_last_error;
  delegated.probe = gpu_probe;
  flyx_test_delegate(&delegated);
  const std::string model = argv[1];
  // A whole session of kCtx positions on the GPU: 528 MiB; the shortest request's (5,120 positions): 336 MiB.  No K/V
  // in host memory (kv_ram 0): every position on the GPU.

  // Room for one session: nothing timed (it would have filled the device with scratch sequences for 8).
  const Loaded one = load(model, 600 * kMiB, {}, 0, 0);
  check(one.ok && one.seated == 1 && one.batches.empty() && one.timed.empty(),
        "a plan that seats one session at once times no rounds of several: " + said(one));

  // Room for three of the shortest request's sessions, two at full context: three timed.
  const Loaded three = load(model, 1058 * kMiB, {}, 0, 0);
  check(three.ok && three.seated == 3 && three.fit == 2 && timed_as(three, 3, 0),
        "a plan that seats three sessions at once (two at full context) times three: " + said(three));

  // Room for one session at full context and two of the shortest request's: two timed.
  const Loaded two = load(model, 700 * kMiB, {}, 0, 0);
  check(two.ok && two.seated == 2 && two.fit == 1 && timed_as(two, 2, 0),
        "a plan that seats two sessions at once (one at full context) times two: " + said(two));

  // The load's limit: two of the eight the plan seats.
  const Loaded limited = load(model, 3000 * kMiB, {}, 0, 2);
  check(limited.ok && limited.seated >= 8 && timed_as(limited, 2, 0),
        "a load for two sessions times two however many the plan seats: " + said(limited));

  // A GPU's host that pins more than it pages (--kv-ram auto, no host memory kept free: 4 GiB pinnable, 600 MiB
  // pageable), each session's K/V past its first 1,024 positions in host memory, none of it mapped (fake_size): the
  // shortest request's sessions take 256 MiB of pageable host memory each, so the pageable room seats two of them where
  // the device and the pinned budget seat eight or more.  Two timed: admission seats no more (PrefixCache::acquire, the
  // leases reserve_session takes).
  {
    const os::ScopedHostMemoryForTest host([] {
      os::HostMemory m;
      m.total = m.host_total = 64ull << 30;
      m.host_available = 4ull << 30;
      m.available = 600 * kMiB;
      return m;
    });
    g_gpu_like = true;
    const char* name = delegated.name;
    delegated.name = "test_gpu";
    const Loaded paged = load(model, 3000 * kMiB, {}, -1, 0, {false, 0, 0, 1024, 0});
    delegated.name = name;
    g_gpu_like = false;
    check(paged.ok && paged.seated >= 8 && paged.pinned >= 8 && paged.paged == 2 && timed_as(paged, 2, 0),
          "a plan whose pageable host room seats two of the shortest request's sessions (the device " +
              std::to_string(paged.seated) + ", the pinned budget " + std::to_string(paged.pinned) +
              ", the pageable room " + std::to_string(paged.paged) + ") times two: " + said(paged) +
              (paged.ok ? std::string() : ": " + paged.err));
  }

  // A copy in the way of the context's K/V given back (Engine::plan_memory, a step at a time): the rounds of several
  // sessions timed once, after it, on the plans lowered again.
  const Loaded given = load(model, 300 * kMiB, {640 * kMiB}, int64_t(2) << 30, 0);
  check(given.ok && given.trims == 1 && given.seated >= 2 && timed_as(given, std::min(given.seated, 8), 1),
        "a copy given back at load: the rounds of several sessions timed once, after it (" + said(given) + ")");

  // A file recommending DFlash2, then MTP: DFlash2's 1,200 MiB leave its sessions 6,144 positions of the 8,192 asked,
  // so the load sets it aside for MTP, which gets them all (Engine::load, the longest context).  The rounds of several
  // sessions timed once, on MTP's load, after its open: none on the drafter set aside.
  const auto assets = std::filesystem::path(model).parent_path();
  const std::string packed = (std::filesystem::temp_directory_path() /
                              ("batch_timings_recommended-" + std::to_string(os::process_id()) + ".flyx"))
                                 .string();
  ModelFile gguf;
  std::string why;
  check(gguf.open((assets / "tiny_gguf.gguf").string(), &why) &&
            gguf.add((assets / "tiny_draft_q8.gguf").string(), &why, {}, ModelFile::CompanionRole::Drafter) &&
            modelfile::write_packed(gguf, {{"recommended", {{"drafter", {"dflash2", "mtp"}}}}}, packed, &why),
        "a packed file recommending DFlash2, then MTP: " + why);
  const Loaded tried = load(packed, 1600 * kMiB, {}, 0, 0, {true, 1200 * kMiB, 0});
  check(tried.ok && tried.opens == 2 && tried.drafter == "mtp" && tried.ctx == kCtx && tried.seated == 3 &&
            timed_as(tried, 3, 0),
        "a recommended drafter tried and set aside: the rounds of several sessions timed once, on the drafter kept (" +
            tried.drafter + ", " + std::to_string(tried.ctx) + " tokens; " + said(tried) + ")");

  // A batch the backend refuses otherwise (for room, for its shape: -1), that load's second timing's first: that
  // timing's price left out, the load going on with the others' (those of the load with nothing refused).
  g_fail_rc = -1;
  g_batch_fails = 6;  // a timing launches five batches
  const Loaded refused = load(packed, 1600 * kMiB, {}, 0, 0, {true, 1200 * kMiB, 0});
  g_batch_fails = g_fail_rc = 0;
  std::vector<int> others = tried.timed_rows;
  if (others.size() > 1) others.erase(others.begin() + 1);
  check(refused.ok && tried.timed_rows.size() > 2 && refused.timed_rows == others,
        "a batch the backend refuses leaves that timing's price out, the load going on (" +
            std::to_string(refused.timed.size()) + " timings of " + std::to_string(tried.timed.size()) + ")" +
            (refused.ok ? std::string() : ": " + refused.err));
  // A batch's launch, or the read of a round of one, that returns FLYX_ERR_DEVICE (the device's context failed, its
  // message the backend's), no later call saying so: the timing ends at that call, no batch launched after it nor a
  // model opened, and the load fails with that message.  The launch that load's first batch's (it runs nothing); the
  // read the first after its first batch (the batch's first sequence's, once two batches are in flight).
  for (const bool at_read : {false, true}) {
    const std::string where = at_read ? "a round's read" : "a batch's launch";
    g_fail_rc = FLYX_ERR_DEVICE;
    (at_read ? g_read_fails_after : g_batch_fails) = 1;
    const Loaded failed = load(packed, 1600 * kMiB, {}, 0, 0, {true, 1200 * kMiB, 0});
    const std::string said = at_read ? "read: injected after the load's batch 1"
                                     : "launch_batch: injected at the load's batch 1";
    g_batch_fails = g_read_fails_after = g_fail_rc = 0;
    check(!failed.ok && failed.opens == tried.opens && failed.batches.size() == (at_read ? 2u : 1u) &&
              failed.err == "timing the rounds at load: " + said,
          where + " that finds the device's context failed fails the load at once with the backend's message (" +
              std::to_string(failed.opens) + " opens, " + std::to_string(failed.batches.size()) +
              " batches launched): " + (failed.ok ? std::string("loaded") : failed.err));
  }
  std::filesystem::remove(packed);

  // The prefill passes' buffers taking the whole room at the first attempt (1,024 rows of 4 MiB): no session fits,
  // and the load again with passes of 512 rows, which leave room for six of the shortest request's sessions (three at
  // full context).  The rounds of several sessions timed once, after the second open: none on the attempt that ran
  // short.
  const Loaded retried = load(model, 4096 * kMiB, {}, 0, 0, {false, 0, 4 * kMiB});
  check(retried.ok && retried.opens == 2 && retried.prefill == 512 && retried.seated == 6 && retried.fit == 3 &&
            timed_as(retried, 6, 0),
        "a load again after its memory plan ran short: the rounds of several sessions timed once, after it (" +
            std::to_string(retried.prefill) + " rows a pass; " + said(retried) + ")");

  // A batch timing's scratch sequence whose allocation returns FLYX_ERR_DEVICE (the second, the first one living), or
  // its prompt's prefill (the first sequence's, all three living), no later call saying so: the timing ends at that
  // call, no batch launched, and the load fails with that message, after one open.
  for (const bool at_prefill : {false, true}) {
    const std::string where = at_prefill ? "a scratch sequence's prompt prefill" : "a scratch sequence's allocation";
    g_fail_rc = FLYX_ERR_DEVICE;
    (at_prefill ? g_prefill_fails_live : g_seq_fails_live) = at_prefill ? 3 : 1;
    const Loaded failed = load(model, 1058 * kMiB, {}, 0, 0);
    const std::string said = at_prefill ? "prefill: injected, 3 live" : "seq_new: injected, 1 live";
    g_seq_fails_live = g_prefill_fails_live = g_fail_rc = 0;
    check(!failed.ok && failed.opens == three.opens && failed.batches.empty() &&
              failed.err == "timing the rounds at load: " + said,
          where + " in the batch timing that finds the device's context failed fails the load at once with the "
                  "backend's message (" + std::to_string(failed.opens) + " opens, " +
              std::to_string(failed.batches.size()) + " batches launched): " + (failed.ok ? std::string("loaded") :
                                                                                       failed.err));
  }

  // A device whose context fails in the first round of several sessions the load times, saying so only to memory():
  // the load fails with the backend's message once those rounds are timed, after one open, as one whose calibration
  // finds it failed does (elastic_load).
  g_lose_context = true;
  const Loaded lost = load(model, 1058 * kMiB, {}, 0, 0);
  g_lose_context = false;
  check(!lost.ok && lost.opens == 1 && !lost.batches.empty() &&
            lost.err == std::string("timing the rounds at load: ") + kLostContext,
        "a load whose device's context fails in a round of several sessions it times fails (" +
            std::to_string(lost.opens) + " opens): " + lost.err);
  return flyx::test::finish("batch_timings_test");
}
