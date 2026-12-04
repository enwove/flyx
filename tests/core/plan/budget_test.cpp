// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::account (core/plan/budget.h): a session that fits keeps its context; one that does not shrinks to the
// longest context that fits, in steps of 1024 and not below the floor given, or, with no floor or
// nothing at or above it, the load is refused naming what would fit. With host memory for K/V, a
// context that does not fit keeps its length: its first positions' K/V on the GPU, the rest in host memory, as much
// as the host budget allows.  A backend that only reports memory and sizes.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "core/os/cgroup_memory.h"
#include "core/os/path.h"
#include "core/plan/budget.h"
#include "core/plan/residency_fitter.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

constexpr uint64_t kMiB = 1ull << 20, kGiB = 1ull << 30;
// 16 GiB, 10 of them weights, 0.5 the workspace; a session 1 GiB plus 64 KiB a token.  g_weights: what the weights
// take after the backend gave some back (trim); g_others: what other programs hold of the GPU; g_runtime: what the
// process's own runtime holds besides the model, which the system counts as the process's where g_split.
uint64_t g_weights = 10 * kGiB, g_others = 0, g_workspace = kGiB / 2, g_runtime = 0;
bool g_split = false;
int memory(flyx_bmodel*, flyx_memory_info* out) {
  *out = {g_weights, g_workspace, 16 * kGiB - g_weights - g_workspace - g_others - g_runtime, 16 * kGiB,
          g_split ? g_weights + g_workspace + g_runtime : 0};
  return 0;
}
int seq_bytes(flyx_bmodel*, int32_t max_ctx, uint64_t* out) {
  *out = kGiB + uint64_t(max_ctx) * 64 * 1024;
  return 0;
}

// The same session with its first device_positions positions on the device and the rest in host memory.
int seq_size(flyx_bmodel*, const flyx_seq_layout* l, flyx_seq_size* out) {
  const int dev = l->device_positions < l->max_ctx ? l->device_positions : l->max_ctx;
  *out = {kGiB + uint64_t(dev) * 64 * 1024, uint64_t(l->max_ctx - dev) * 64 * 1024, dev, 0, 0};
  return 0;
}

flyx_backend_api fake() {
  flyx_backend_api api{};
  api.memory = memory;
  api.seq_bytes = seq_bytes;
  api.seq_size = seq_size;
  return api;
}

// With a low-bit copy: 16 layers' copies, 1 KiB a position each, on the device unless copy_host of
// them are in host memory, read through stagings of a layer each (two at most).
constexpr int kCopies = 16;
int seq_size_copy(flyx_bmodel* bm, const flyx_seq_layout* l, flyx_seq_size* out) {
  seq_size(bm, l, out);
  const int host = l->copy_host < kCopies ? l->copy_host : kCopies;
  const int dev = kCopies - host + (host < 2 ? host : 2);
  out->device += uint64_t(dev) * l->max_ctx * 1024;
  out->host += uint64_t(host) * l->max_ctx * 1024;
  out->copies = kCopies;
  return 0;
}

// FLYX_KV_AUTO: the copy as above; every position exact (its fallback, FLYX_KV_READ_ALL): none.
int seq_size_auto(flyx_bmodel* bm, const flyx_seq_layout* l, flyx_seq_size* out) {
  return l->method == FLYX_KV_READ_ALL ? seq_size(bm, l, out) : seq_size_copy(bm, l, out);
}

void check_request_plans() {
  const plan::SessionPlan full{{8192, 3200, FLYX_KV_AUTO, 3, 2, FLYX_STRATA_INHERIT}, {9000, 8000, 3200, 4000, 4, 6000}};
  auto api = fake();
  api.seq_size = [](flyx_bmodel*, const flyx_seq_layout* l, flyx_seq_size* out) {
    const int d = std::min(l->max_ctx, l->device_positions);
    *out = {uint64_t(l->max_ctx), uint64_t(l->max_ctx - d), d, std::min(4000, l->max_ctx),
            l->max_ctx > 4000 ? 4 : 0};
    return 0;
  };
  auto size = [&](int ctx) { return plan::plan_for_capacity(&api, nullptr, full, ctx, 9000, 8000); };
  const auto low = size(2048), high = size(4096);
  check(low.layout.max_ctx == 2048 && low.size.copies == 0 && high.layout.max_ctx == 4096 &&
            high.size.copies == 4 && high.size.strata_from == 4000 &&
            high.layout.device_positions == 3200 && high.layout.copy_host == 2 && high.layout.method_arg == 3,
        "shortened placement retains the loaded switch, GPU cap, hosted layers and bit precision");
  api.seq_size = [](flyx_bmodel*, const flyx_seq_layout*, flyx_seq_size* out) {
    *out = {1000, 1000, 3200, 3200, 4};
    return 0;
  };
  check(size(4096).layout.max_ctx == 8192, "a backend that moves AUTO's semantic switch keeps the full layout");
  api.seq_size = [](flyx_bmodel*, const flyx_seq_layout*, flyx_seq_size* out) {
    *out = {1000, 9000, 3200, 4000, 4};
    return 0;
  };
  check(size(4096).layout.max_ctx == 8192, "a short layout whose host bill cannot fit uses the verified full bill");
  api.seq_size = [](flyx_bmodel*, const flyx_seq_layout* l, flyx_seq_size* out) {
    *out = {l->max_ctx == 4096 ? 9001u : 8999u, l->max_ctx == 4096 ? 7999u : 8001u, 3200, 4000, 4};
    return 0;
  };
  for (int ctx : {4096, 4160})
    check(plan::plan_for_capacity(&api, nullptr, full, ctx, 20000, 20000).layout.max_ctx == full.layout.max_ctx,
          "a shorter layout cannot cost more on either ledger even with spare budget");
  ResourceLedger unbounded;
  std::string err;
  auto last = unbounded.reserve("session", "1", UINT64_MAX, &err);
  check(last && !unbounded.reserve("session", "2", 1, &err) && unbounded.used() == UINT64_MAX,
        "even an unknown device budget cannot overflow its byte count");
}

const plan::KvTiers kGpuOnly{-1, 0};

// reach: the context the quote is for where host memory cannot hold `wanted` (Budget::ctx_host_cap): --ctx max then
// places at least it.
void check_shortfall_replay(flyx_backend_api api, plan::KvTiers tiers, const plan::Budget& before, int wanted,
                            int min_ctx, bool longest = false, int reach = 0) {
  if (!before.ctx_need_more) return;
  flyx_memory_info memory{};
  api.memory(nullptr, &memory);
  uint64_t room = before.sessions_room;
  if (before.ctx_limit == plan::CtxLimit::kGpu) {
    // A larger fake GPU with exactly the quoted extra session room after its reserve.
    room += before.ctx_need_more;
    memory.total = 64 * kGiB;
    memory.free = memory.total / 40 + room;
  } else {
    tiers.ram = int64_t(before.host_budget + before.ctx_need_more);
  }
  api.memory = [](flyx_bmodel* bm, flyx_memory_info* out) {
    *out = *reinterpret_cast<flyx_memory_info*>(bm);
    return 0;
  };
  ResourceLedger ledger;
  plan::Budget after;
  int ctx = wanted;
  std::string err;
  const bool ok = plan::account(&api, reinterpret_cast<flyx_bmodel*>(&memory), false, false, &ctx, min_ctx, tiers,
                                &ledger, &after, &err, longest);
  const int want = reach > 0 ? reach : wanted;
  check(ok && (reach > 0 ? ctx >= reach && ctx <= wanted : ctx == wanted) && after.layout.max_ctx == ctx &&
            after.sessions_room == room && after.host_budget == uint64_t(tiers.ram) &&
            after.session_bytes <= after.sessions_room && after.session_host_bytes <= after.host_budget,
        "adding the reported " + std::to_string(before.ctx_need_more) + " bytes holds " + std::to_string(want) +
            " positions (" + std::to_string(ctx) + "): " + err);
}

// Qwen3.8-27B as the plain target's description gives it: 48 gated delta nets and 16 full-attention layers of 4 KV
// heads of 256, and its MTP layer's cache (a drafter's).
std::vector<flyx_state> states_27b(bool with_mtp) {
  std::vector<flyx_state> st;
  for (int l = 0; l < 64; ++l) {
    flyx_state s{};
    if (l % 4 == 3) {
      s.kind = FLYX_STATE_KV, s.layers = 1, s.n_kv = 4, s.head_dim = 256;
    } else {
      s.kind = FLYX_STATE_GDN, s.nk = 16, s.nv = 48, s.dk = s.dv = 128, s.conv = 4;
    }
    st.push_back(s);
  }
  if (with_mtp) {
    flyx_state m{};
    m.kind = FLYX_STATE_KV, m.draft = 1, m.layers = 1, m.n_kv = 4, m.head_dim = 256;
    st.push_back(m);
  }
  return st;
}

// Inkling-2-Mini's 48 visits: 8 of global relative attention, 8 KV heads of 128, the others sliding windows of 1,024.
std::vector<flyx_state> states_inkling2() {
  std::vector<flyx_state> st;
  for (int l = 0; l < 48; ++l) {
    flyx_state s{};
    s.kind = FLYX_STATE_KV, s.layers = 1, s.n_kv = 8, s.head_dim = 128, s.window = l % 6 == 5 ? 0 : 1024;
    st.push_back(s);
  }
  return st;
}

flyx_model_desc desc_of(const std::vector<flyx_state>& st) {
  flyx_model_desc d{};
  d.n_states = int32_t(st.size());
  d.states = st.data();
  return d;
}

// The low-bit copy's bytes as the CUDA backend packs them (StrataLayout): core prices a hosted copy's bus traffic,
// and #100's give-back of the head's copies, with them.
void check_copy_bytes() {
  {  // copy_words: the CUDA backend's StrataLayout, its 3-bit codes padded
    const int want[][4] = {{256, 16, 26, 32}, {128, 8, 16, 16}, {64, 4, 8, 8}, {32, 2, 4, 4}};
    bool same = true;
    for (const auto& w : want)
      for (int b = 2; b <= 4; ++b) same = same && plan::copy_words(w[0], b) == w[b - 1];
    check(same && plan::copy_words(256, 1) == 0 && plan::copy_words(256, 5) == 0,
          "a head's code words a position: 16, 26, 32 at head dim 256; 8, 16, 16 at 128; 2, 4, 4 at 32 (2, 3, 4 bits)");
  }
  const auto plain27 = states_27b(false), mtp27 = states_27b(true);
  check(plan::copy_position_bytes(desc_of(plain27), 2) == 544 && plan::copy_position_bytes(desc_of(plain27), 3) == 864 &&
            plan::copy_position_bytes(desc_of(plain27), 4) == 1056 &&
            plan::copy_position_bytes(desc_of(mtp27), 2) == 544,
        "Qwen3.8-27B: 544 bytes a position a layer at 2 bits, 864 at 3 (26 words), 1,056 at 4; the MTP layer's cache "
        "keeps no copy");
  const auto ink = states_inkling2();
  check(plan::copy_position_bytes(desc_of(ink), 2) == 576 && plan::copy_position_bytes(desc_of(ink), 3) == 1088 &&
            plan::copy_position_bytes(desc_of({}), 2) == 0,
        "Inkling-2: a global layer's copy 576 bytes a position at 2 bits, 1,088 at 3 (16 words, as 4 bits); none of a "
        "sliding window's; nothing without a full-attention cache");
}

// A backend as ABI 60 has it, for the load's switch (plan::freeze_auto_switch).  A session of max_ctx positions,
// device_positions of them on the GPU (kv bytes each); with a switch before the context, `copies` low-bit copies
// (copy bytes a position each), copy_host of them in host memory, and a staging of a layer's rows (stage bytes a
// position) for max(window, switch + guard - device positions) positions where some are in host memory (CUDA's
// stage_reach), so a later switch can cost device memory.
// Its switch: a backend option (user), else the layout's (a position; -1: 0; FLYX_STRATA_ADVISE: advise's), else the
// open's (lock).
// `slack`: positions a session holds past max_ctx (CUDA's: a round's rows), so that a device part ending before
// max_ctx + slack (the context itself too) is a layout in tiers, whose copies the backend pools over a workspace the
// session does not bill (`pooled` bytes fewer on the device, as many in host memory: their homes); INT32_MAX places it
// whole.  0: every device part from max_ctx on is whole, as the device part is priced.
struct Strata {
  uint64_t kv = 1000, copy = 100, stage = 50, free = 0, pooled = 0;
  int copies = 4, window = 256, guard = 64, user = -1, lock = INT32_MAX, slack = 0;
  bool keeps_copy = true;  // false: a model the backend keeps no copy for (every position exact, whatever the switch)
  int advice_calls = 0;
  int (*advise)(const flyx_seq_layout&) = nullptr;
} g_b;
// The advice the fake gives: the device's part, at least 1,024 positions (the context, if shorter); every position
// exact where the device holds them; no later than the open's.  (The CUDA backend's own is its business; core takes
// whatever it gives.)
int advise_part(const flyx_seq_layout& l) {
  const int ctx = l.max_ctx, dev = std::clamp(l.device_positions, 0, ctx);
  const int host = dev >= ctx ? ctx : dev >= 1024 ? dev : std::min(ctx, 1024);
  return std::min(g_b.lock, host);
}
int switch_of(const flyx_seq_layout& l) {
  if (g_b.user >= 0) return g_b.user;
  if (l.strata_from > 0) return l.strata_from;
  if (l.strata_from == FLYX_STRATA_AT_ZERO) return 0;
  if (l.strata_from == FLYX_STRATA_ADVISE) return ++g_b.advice_calls, g_b.advise(l);
  return g_b.lock;
}
int seq_size_b(flyx_bmodel*, const flyx_seq_layout* l, flyx_seq_size* out) {
  if (l->strata_from < FLYX_STRATA_ADVISE) return -1;
  *out = {};
  const int ctx = l->max_ctx, dev = std::clamp(l->device_positions, 0, ctx);
  const int from = l->method == FLYX_KV_AUTO ? switch_of(*l) : l->method == FLYX_KV_STRATA ? 0 : ctx;
  const bool copy = from < ctx && g_b.keeps_copy;
  const int hosted = copy ? std::clamp(l->copy_host, 0, g_b.copies) : 0;
  const int stage = copy && dev < ctx ? std::max(g_b.window, from + g_b.guard - dev) : 0;
  out->device = uint64_t(dev) * g_b.kv + uint64_t(stage) * g_b.stage +
                (copy ? uint64_t(g_b.copies - hosted) * g_b.copy * uint64_t(ctx) : 0);
  out->host = uint64_t(ctx - dev) * g_b.kv + uint64_t(hosted) * g_b.copy * uint64_t(ctx);
  if (copy && hosted < g_b.copies && int64_t(l->device_positions) < int64_t(ctx) + g_b.slack) {
    const uint64_t pooled = std::min(g_b.pooled, uint64_t(g_b.copies - hosted) * g_b.copy * uint64_t(ctx));
    out->device -= pooled;
    out->host += pooled;
  }
  out->host_mapped = uint64_t(ctx - dev) * g_b.kv;
  out->device_positions = dev;
  out->strata_from = copy ? from : ctx;
  out->copies = copy ? g_b.copies : 0;
  return 0;
}
int memory_b(flyx_bmodel*, flyx_memory_info* out) {
  *out = {};
  out->total = 16 * kGiB;
  out->free = g_b.free;
  return 0;
}

// A load: account() places the session with the open's switch, then the load freezes one.
struct Loaded {
  bool ok = false;
  ResourceLedger ledger;
  plan::Budget budget;  // its leases are the ledger's: after it
  plan::KvTiers tiers;
  int ctx = 0;
  uint64_t used_before = 0;
};
flyx_backend_api api_b() {
  flyx_backend_api api{};
  api.memory = memory_b;
  api.seq_size = seq_size_b;
  return api;
}
// `room`: what the sessions have after the reserve (no weights: the fake holds none).
void load_b(uint64_t room, int ctx, Loaded* l, const char* method = "auto", int gpu = -1, int64_t ram = 64 * kGiB) {
  const flyx_backend_api api = api_b();
  g_b.free = room + plan::device_reserve(16 * kGiB, false);
  l->tiers = plan::KvTiers{gpu, ram};
  l->tiers.method = std::string(method) == "exact" ? FLYX_KV_READ_ALL : std::string(method) == "strata" ? FLYX_KV_STRATA
                                                                                                        : FLYX_KV_AUTO;
  l->tiers.allow_auto_exact = false;
  std::string err;
  l->ctx = ctx;
  l->ok = plan::account(&api, nullptr, false, false, &l->ctx, 0, l->tiers, &l->ledger, &l->budget, &err);
  l->used_before = l->ledger.used();
  if (l->ok) plan::freeze_auto_switch(&api, nullptr, &l->tiers, &l->budget);
}
// The switch a layout takes, and whether the budget bills what the backend sizes for it.
int effective(const flyx_seq_layout& layout) {
  flyx_seq_size s{};
  return seq_size_b(nullptr, &layout, &s) == 0 ? s.strata_from : -100;
}
bool billed(const Loaded& l) {
  flyx_seq_size s{};
  return seq_size_b(nullptr, &l.budget.layout, &s) == 0 && s.device == l.budget.session_bytes &&
         s.host == l.budget.session_host_bytes && s.host_mapped == l.budget.session_host_mapped &&
         l.budget.session_bytes <= l.budget.sessions_room && l.ledger.used() == l.used_before;
}
void reset_b() {
  g_b = Strata{};
  g_b.advise = advise_part;
}

// FLYX_KV_AUTO's switch for a load (ABI 60): one literal position in the session layout, what the backend recommends
// for the placement that layout takes, priced at it; else the switch account() placed the session with.
void check_frozen_switch() {
  constexpr int kCtx = 16384;
  const uint64_t copies = 4 * 100 * uint64_t(kCtx);  // every copy of the context: 6.55 MB
  {  // the context fits whole, exact, with the open's switch past it: no copy, the switch the context itself
    reset_b();
    Loaded l;
    load_b(20000000, kCtx, &l);
    check(l.ok && l.budget.layout.strata_from == kCtx && effective(l.budget.layout) == kCtx &&
              l.budget.layout.device_positions == INT32_MAX && g_b.advice_calls == 0 && billed(l),
          "a whole context read exactly: frozen exact (" + l.budget.switch_note + "), no advice asked");
  }
  {  // fits whole with the copy where the open's switch is before the context: the advice is no later than it
    reset_b();
    g_b.lock = 8000;
    Loaded l;
    load_b(30000000, kCtx, &l);
    check(l.ok && l.budget.layout.strata_from == 8000 && effective(l.budget.layout) == 8000 &&
              l.budget.layout.device_positions == INT32_MAX && billed(l),
          "a whole context with the copy: the open's 8,000 kept, never later, the session still whole (" +
              l.budget.switch_note + ")");
  }
  {  // spilled: account() placed it with the open's 9,000 past its GPU part, read over the bus; frozen at the part
    reset_b();
    g_b.lock = 9000;
    Loaded l;
    load_b(10000000, kCtx, &l);
    const int dev = l.budget.layout.device_positions;
    check(l.ok && dev > 1024 && dev < 9000 && l.budget.layout.strata_from == dev && effective(l.budget.layout) == dev &&
              l.budget.switch_note == "the backend's for this placement" && billed(l),
          "spilled: the switch frozen at the GPU part " + std::to_string(dev) +
              ", no position read exactly over the bus (the open's: 9,000)");
    // Its sessions, short ones too, read from the same position (plan_for_capacity keeps the layout's literal).
    const plan::SessionPlan full{l.budget.layout, {}};
    plan::SessionPlan f2 = full;
    seq_size_b(nullptr, &f2.layout, &f2.size);
    const flyx_backend_api api = api_b();
    const plan::SessionPlan shorter = plan::plan_for_capacity(&api, nullptr, f2, dev / 2, UINT64_MAX, UINT64_MAX);
    const plan::SessionPlan longer = plan::plan_for_capacity(&api, nullptr, f2, kCtx - 1024, UINT64_MAX, UINT64_MAX);
    check(shorter.layout.strata_from == dev && shorter.size.copies == 0 && shorter.size.strata_from == dev / 2 &&
              longer.layout.strata_from == dev && longer.size.strata_from == dev,
          "a short session below the switch keeps no copy, one past it reads from it: the same literal switch");
  }
  {  // the open's switch past the context, the session spilled (every position exact, those past its GPU part over the
     // bus every round, #103's case): with the copy, no GPU part is left beside it, and the advice's floor (1,024
     // exact, read over the bus for as long as the conversation is that short) is priced with its staging
    reset_b();
    Loaded l;
    load_b(copies + 900000, kCtx, &l);
    check(l.ok && l.budget.layout.strata_from == 1024 && l.budget.layout.device_positions == 0 &&
              effective(l.budget.layout) == 1024 && l.budget.switch_note == "the backend's for this placement" &&
              billed(l),
          "an exact session spilled: the copy and the floor 1,024 (" + l.budget.switch_note + "), its staging billed");
  }
  {  // the advice changes with the placement priced at it, every time: asked twice, then account()'s kept
    reset_b();
    g_b.lock = 9000;
    static int flip = 0;
    flip = 0;
    g_b.advise = [](const flyx_seq_layout& l) { return std::min(l.max_ctx - 1, 2048 + 1024 * (++flip % 3)); };
    Loaded l;
    load_b(10000000, kCtx, &l);
    check(l.ok && g_b.advice_calls <= 4 && l.budget.layout.strata_from == 9000 && effective(l.budget.layout) == 9000 &&
              l.budget.switch_note.find("did not hold") != std::string::npos && billed(l),
          "advice that never holds its placement: two tries, then the open's switch (" + l.budget.switch_note + ")");
  }
  {  // an advice whose placement does not fit (its staging, a layer's rows to a switch near the end): account()'s kept
    reset_b();
    g_b.lock = 3100;
    g_b.stage = 1000;
    g_b.advise = [](const flyx_seq_layout& l) { return l.max_ctx - 1; };
    Loaded l;
    load_b(10000000, kCtx, &l);
    check(l.ok && l.budget.layout.strata_from == 3100 && effective(l.budget.layout) == 3100 && billed(l),
          "an advice that does not fit: the switch account() placed with, 3,100 (" + l.budget.switch_note + ")");
  }
  {  // the user's: a backend option outranks the layouts; --kv-gpu and --kv-ram 0 keep the open's
    reset_b();
    g_b.lock = 9000;
    g_b.user = 5000;
    Loaded opt;
    load_b(10000000, kCtx, &opt);
    check(opt.ok && opt.budget.layout.strata_from == 5000 && opt.budget.switch_note == "a backend option" &&
              g_b.advice_calls == 0 && billed(opt),
          "--backend-opt strata_from=5000: 5,000, no advice asked");
    reset_b();
    g_b.lock = 3072;  // the engine locks --kv-gpu N as the open's switch
    Loaded gpu;
    load_b(10000000, kCtx, &gpu, "auto", 3072);
    check(gpu.ok && gpu.budget.layout.strata_from == 3072 && gpu.budget.switch_note == "--kv-gpu" && billed(gpu),
          "--kv-gpu 3072: its own switch");
    reset_b();
    g_b.lock = 9000;
    Loaded no_host;
    load_b(30000000, kCtx, &no_host, "auto", -1, 0);
    check(no_host.ok && no_host.budget.switch_note == "no host memory for K/V" && g_b.advice_calls == 0,
          "--kv-ram 0: nothing spills, no advice");
    for (const char* m : {"exact", "strata"}) {
      reset_b();
      Loaded e;
      load_b(10000000, kCtx, &e, m);
      check(e.ok && e.budget.layout.strata_from == FLYX_STRATA_INHERIT && e.budget.switch_note.empty() &&
                g_b.advice_calls == 0,
            std::string("--kv-method ") + m + ": no switch frozen, the method's own");
    }
  }
  {  // the encodings: 0 inherits the open's, a position is that position, -1 is 0, -2 the advice, below it refused
    reset_b();
    g_b.lock = 7000;
    flyx_seq_layout l{kCtx, 2048, FLYX_KV_AUTO, 0, 0, FLYX_STRATA_INHERIT};
    const int inherit = effective(l);
    l.strata_from = 3000;
    const int literal = effective(l);
    l.strata_from = FLYX_STRATA_AT_ZERO;
    const int zero = effective(l);
    l.strata_from = FLYX_STRATA_ADVISE;
    const int advised = effective(l);
    l.strata_from = -3;
    check(inherit == 7000 && literal == 3000 && zero == 0 && advised == 2048 && effective(l) == -100,
          "strata_from 0: the open's; 3,000: 3,000; -1: 0; -2: the advice; -3: refused");
  }
  {  // the pair at the frozen switch: automatic sessions decline one that reads more positions over the bus; the
     // sessions asked for take it, at the same switch
    const flyx_backend_api api = api_b();
    for (bool automatic : {true, false}) {
      reset_b();
      g_b.lock = 9000;
      Loaded l;
      load_b(20000000, kCtx, &l);  // the copies and the K/V of 13,312 positions; the open's 9,000 resident
      const int one = l.budget.layout.device_positions, at = l.budget.layout.strata_from;
      check(l.ok && at == 9000 && one > at && billed(l), "the frozen switch 9,000 below the GPU part " +
                                                             std::to_string(one) + " (" + l.budget.switch_note + ")");
      plan::fit_second_session(&api, nullptr, l.tiers, l.ledger, &l.budget, automatic);
      flyx_seq_size pair{};
      seq_size_b(nullptr, &l.budget.layout, &pair);
      if (automatic)
        check(l.budget.declined_pair_host_rows == 9000 - 3072 && l.budget.layout.device_positions == one,
              "automatic sessions: a pair moving " + std::to_string(l.budget.declined_pair_host_rows) +
                  " positions before the switch to host memory is declined");
      else
        check(l.budget.layout.device_positions == 3072 && l.budget.layout.strata_from == at &&
                  effective(l.budget.layout) == at && pair.device == l.budget.session_bytes &&
                  pair.host == l.budget.session_host_bytes,
              "--sessions 2: the pair at the same switch, its GPU part " +
                  std::to_string(l.budget.layout.device_positions) + ", billed as sized");
    }
    // A wholly exact session: a pair that moves positions to host memory reads them over the bus (declined).
    reset_b();
    Loaded whole;
    load_b(20000000, kCtx, &whole);
    plan::fit_second_session(&api, nullptr, whole.tiers, whole.ledger, &whole.budget, true);
    check(whole.ok && whole.budget.layout.strata_from == kCtx && whole.budget.declined_pair_host_rows > 0 &&
              whole.budget.layout.device_positions == INT32_MAX,
          "a wholly exact session: the pair declined (" + std::to_string(whole.budget.declined_pair_host_rows) +
              " positions)");
  }
}

// A backend that measures (ABI 60 prepare_strata_advice): called once, for the placement with the copy, before the
// advice is asked; its answer then the advice for any layout.  rc: what it returns; answer: the switch it measured
// (-1: none, the placement's rule stays).  Called without rounds (req NULL), it forgets them (forgets counts those),
// its report FLYX_STRATA_PINNED where a backend option (user) sets the switch, as CUDA's is.
struct Measures {
  int calls = 0, forgets = 0, rc = 0, answer = -1;
  // The backend turning its measurements down after preparing them (as CUDA's placement check can): only the first
  // advice asked after the preparation is the measured one, every later one the placement's rule.
  bool withdraw = false;
  int advised = 0;
  flyx_seq_layout seen{};
  flyx_strata_request req{};
} g_m;
int prepare_b(flyx_bmodel*, const flyx_seq_layout* l, const flyx_strata_request* r, flyx_strata_report* out) {
  if (!r) {
    ++g_m.forgets;
    g_b.advise = advise_part;
    *out = {};
    out->source = g_b.user >= 0 ? FLYX_STRATA_PINNED : FLYX_STRATA_DEFAULT;
    return 0;
  }
  ++g_m.calls;
  g_m.seen = *l;
  g_m.req = *r;
  if (g_m.rc) return g_m.rc;
  *out = {};
  out->source = g_m.answer >= 0 ? FLYX_STRATA_MEASURED : FLYX_STRATA_DEFAULT;
  out->points = 4;
  out->wall_ms = 87;
  std::snprintf(out->note, sizeof(out->note), "fake measurements");
  if (g_m.answer >= 0)
    g_b.advise = [](const flyx_seq_layout& l) {
      if (g_m.withdraw && g_m.advised++ > 0) return advise_part(l);
      return std::min(g_m.answer, l.max_ctx);
    };
  out->strata_from = std::min(g_b.advise(*l), l->max_ctx);
  return 0;
}
// The rounds the engine would pass: plain decoding's (10 ms) and an 8-row verify round's (20 ms), timed at 64.
flyx_strata_request rounds() {
  flyx_strata_request r{};
  r.n_widths = 2;
  r.rows[0] = 1, r.rows[1] = 8;
  r.round_ms[0] = 10, r.round_ms[1] = 20;
  r.round_at = 64;
  r.plan_id = 42;
  r.cache_dir = "";
  return r;
}
// load_b with a backend that measures (or not: `measures` false leaves the entry null) and the load's rounds.
// session_limit: as Engine::load's (1 one session, 0 the engine decides on a second, 2 two asked for).
void load_m(uint64_t room, int ctx, Loaded* l, bool measures = true, int session_limit = 1,
            const char* method = "auto", int gpu = -1, int64_t ram = 64 * kGiB, bool given = true) {
  flyx_backend_api api = api_b();
  if (measures) api.prepare_strata_advice = prepare_b;
  g_b.free = room + plan::device_reserve(16 * kGiB, false);
  l->tiers = plan::KvTiers{gpu, ram};
  l->tiers.method = std::string(method) == "exact" ? FLYX_KV_READ_ALL : std::string(method) == "strata" ? FLYX_KV_STRATA
                                                                                                        : FLYX_KV_AUTO;
  l->tiers.allow_auto_exact = false;
  std::string err;
  l->ctx = ctx;
  l->ok = plan::account(&api, nullptr, false, false, &l->ctx, 0, l->tiers, &l->ledger, &l->budget, &err);
  l->used_before = l->ledger.used();
  const flyx_strata_request r = rounds();
  if (l->ok)
    plan::freeze_auto_switch(&api, nullptr, &l->tiers, &l->budget, given ? &r : nullptr, &l->ledger, session_limit);
}
void reset_m() {
  reset_b();
  g_m = Measures{};
}

void check_measured_switch() {
  constexpr int kCtx = 16384;
  {  // no entry (cpu_ref, older backends): Phase 1's rule, whatever the engine passes
    reset_m();
    g_b.lock = 9000;
    Loaded l;
    load_m(10000000, kCtx, &l, false);
    const int dev = l.budget.layout.device_positions;
    check(l.ok && !l.budget.switch_measured && l.budget.layout.strata_from == dev &&
              l.budget.switch_note == "the backend's for this placement" && billed(l),
          "no prepare_strata_advice: the GPU part " + std::to_string(dev) + " as before");
    reset_m();
    Loaded whole;
    load_m(20000000, kCtx, &whole, false);
    check(whole.ok && !whole.budget.switch_measured && whole.budget.layout.strata_from == kCtx &&
              g_b.advice_calls == 0 && billed(whole),
          "no prepare_strata_advice: a whole exact context stays exact, no copy tried");
  }
  {  // spilled: measured once, for the placement with the copy, the rounds passed through; the measured switch placed
     // as a literal and frozen
    reset_m();
    g_b.lock = 9000;
    g_m.answer = 3000;
    Loaded l;
    load_m(10000000, kCtx, &l);
    check(g_m.calls == 1 && g_m.seen.method == FLYX_KV_AUTO && g_m.seen.strata_from == FLYX_STRATA_AT_ZERO &&
              g_m.seen.max_ctx == kCtx && g_m.req.n_widths == 2 && g_m.req.rows[1] == 8 && g_m.req.round_ms[1] == 20 &&
              g_m.req.round_at == 64 && g_m.req.plan_id == 42,
          "prepared once, for the copied placement, with the load's rounds");
    check(l.ok && l.budget.switch_measured && l.budget.switch_report.source == FLYX_STRATA_MEASURED &&
              l.budget.layout.strata_from == 3000 && effective(l.budget.layout) == 3000 &&
              l.budget.switch_note == "measured for this placement" && billed(l),
          "spilled: the measured switch 3,000 frozen, priced at it (" + l.budget.switch_note + ")");
  }
  {  // --sessions 2 after a measured switch: the pair placed otherwise takes the switch without the measurements
    reset_m();
    g_b.lock = 9000;
    g_m.answer = 3000;
    Loaded l;
    load_m(10000000, kCtx, &l, true, 2);
    const int one = l.budget.layout.device_positions;
    check(l.ok && l.budget.layout.strata_from == 3000 && l.budget.switch_report.source == FLYX_STRATA_MEASURED,
          "spilled, --sessions 2: the one session's measured 3,000");
    flyx_backend_api api = api_b();
    api.prepare_strata_advice = prepare_b;
    plan::fit_second_session(&api, nullptr, l.tiers, l.ledger, &l.budget, false);
    const int two = l.budget.layout.device_positions, fallback = std::min(g_b.lock, one);
    flyx_seq_size pair{};
    seq_size_b(nullptr, &l.budget.layout, &pair);
    check(two < one && l.budget.layout.strata_from == fallback && effective(l.budget.layout) == fallback &&
              l.budget.switch_report.source == FLYX_STRATA_DEFAULT && l.budget.switch_report.strata_from == fallback &&
              pair.device == l.budget.session_bytes && pair.host == l.budget.session_host_bytes,
          "the pair at " + std::to_string(two) + " positions (the session's " + std::to_string(one) +
              "): the switch without the measurements, " + std::to_string(fallback) + ", billed as sized (" +
              l.budget.switch_note + ")");
  }
  {  // measurements prepared (3,000) and then turned down by the backend for the placement it is asked about: the
     // switch frozen is the placement's rule (its GPU part), and the report never says measured
    reset_m();
    g_b.lock = 9000;
    g_m.answer = 3000;
    g_m.withdraw = true;
    Loaded l;
    load_m(10000000, kCtx, &l);
    const int dev = l.budget.layout.device_positions;
    check(l.ok && g_m.calls == 1 && l.budget.layout.strata_from == dev && dev != 3000 &&
              effective(l.budget.layout) == dev && l.budget.switch_report.source == FLYX_STRATA_DEFAULT &&
              l.budget.switch_report.strata_from == dev && l.budget.switch_note.find("not the measured") !=
              std::string::npos && billed(l),
          "measured 3,000 then withdrawn: frozen at the rule's " + std::to_string(dev) + ", reported " +
              std::string(l.budget.switch_report.source == FLYX_STRATA_DEFAULT ? "as the rule's" : "MEASURED") +
              " (" + l.budget.switch_note + ")");
  }
  {  // the preparation failing, or measuring nothing: the placement's rule
    reset_m();
    g_b.lock = 9000;
    g_m.rc = -1;
    Loaded l;
    load_m(10000000, kCtx, &l);
    const int dev = l.budget.layout.device_positions;
    check(l.ok && g_m.calls == 1 && !l.budget.switch_measured && l.budget.layout.strata_from == dev &&
              l.budget.switch_note == "the backend's for this placement" && billed(l),
          "a preparation that fails: the GPU part " + std::to_string(dev));
    reset_m();
    g_b.lock = 9000;
    Loaded none;
    load_m(10000000, kCtx, &none);
    check(none.ok && g_m.calls == 1 && none.budget.switch_measured &&
              none.budget.switch_report.source == FLYX_STRATA_DEFAULT &&
              none.budget.switch_note == "the backend's for this placement" && billed(none),
          "a preparation that measured nothing: the rule's switch, said so");
  }
  {  // a whole exact context: tried with the copy where the backend measures
    reset_m();
    g_m.answer = 8000;
    Loaded l;
    load_m(30000000, kCtx, &l);  // room for every position and every copy on the GPU
    check(l.ok && g_m.calls == 1 && l.budget.layout.strata_from == 8000 && effective(l.budget.layout) == 8000 &&
              l.budget.layout.device_positions == INT32_MAX && l.budget.layout.copy_host == 0 && billed(l),
          "resident: the copy measured faster from 8,000, taken with every position still on the GPU (" +
              l.budget.switch_note + ")");
    reset_m();
    g_m.answer = kCtx;
    Loaded exact;
    load_m(30000000, kCtx, &exact);
    check(exact.ok && g_m.calls == 1 && exact.budget.layout.strata_from == kCtx && effective(exact.budget.layout) == kCtx &&
              exact.budget.switch_note == "every position on the GPU, read exactly" && billed(exact),
          "resident: exact measured faster to the end: kept exact, no copy");
    check(g_m.forgets == 2 && exact.budget.switch_report.source == FLYX_STRATA_DEFAULT &&
              exact.budget.switch_report.strata_from == kCtx,
          "... the measurements forgotten, the report the frozen layout's (" +
              std::string(exact.budget.switch_report.note) + ")");
    reset_m();
    g_m.answer = 8000;
    Loaded tight;
    load_m(20000000, kCtx, &tight);  // every position fits, not beside every copy
    check(tight.ok && g_m.calls == 0 && tight.budget.layout.strata_from == kCtx &&
              tight.budget.layout.device_positions == INT32_MAX && billed(tight),
          "resident: copies that would move positions to host memory: kept exact, nothing measured");
    // The second session, as fit_second_session would seat it for each layout.  Room for the sessions 40 MB (a
    // session's share 20): two exact sessions fit as placed (16.4 MB), two copied ones (22.9 MB) not.
    for (int limit : {0, 2}) {
      reset_m();
      g_m.answer = 8000;
      Loaded pair;
      load_m(40000000, kCtx, &pair, true, limit);
      check(pair.ok && g_m.calls == 0 && pair.budget.layout.strata_from == kCtx && billed(pair),
            "resident, session limit " + std::to_string(limit) +
                ": copies that would cost a second session that fits exact: kept exact, nothing measured");
    }
    // Room 30 MB (a share of 15): --sessions 2 re-places the exact pair with 14,336 of its positions on the GPU and the
    // copied pair with 8,192 (the copies take 6.5 MB of each share): kept exact.  The engine deciding (limit 0)
    // declines that exact pair anyway (positions read over the bus a single session did not): the copy taken.
    reset_m();
    g_m.answer = 8000;
    Loaded asked;
    load_m(30000000, kCtx, &asked, true, 2);
    check(asked.ok && g_m.calls == 0 && asked.budget.layout.strata_from == kCtx && billed(asked),
          "resident, --sessions 2: a copied pair with fewer positions on the GPU than the exact pair: kept exact");
    reset_m();
    g_m.answer = 8000;
    Loaded decided;
    load_m(30000000, kCtx, &decided, true, 0);
    check(decided.ok && g_m.calls == 1 && decided.budget.layout.strata_from == 8000 && billed(decided),
          "resident, the engine deciding: the exact pair declined anyway, the copy taken");
    // ... and the second session the engine then seats (Engine::plan_memory: fit_second_session after the freeze):
    // the measured switch stays only with the placement it was measured on.  The copied pair would move to 8,192
    // positions on the GPU; with the switch the one session's placement has without the measurements (every position
    // exact) the pair reads positions over the bus a single session did not: declined, the measured session kept.
    {
      flyx_backend_api api = api_b();
      api.prepare_strata_advice = prepare_b;
      const int forgets = g_m.forgets;
      plan::fit_second_session(&api, nullptr, decided.tiers, decided.ledger, &decided.budget, true);
      check(decided.budget.layout.device_positions == INT32_MAX && decided.budget.layout.strata_from == 8000 &&
                effective(decided.budget.layout) == 8000 &&
                decided.budget.switch_report.source == FLYX_STRATA_MEASURED && g_m.forgets == forgets + 1 &&
                billed(decided),
            "after the second session's fit: the session placed as measured, its measured 8,000 (D " +
                std::to_string(decided.budget.layout.device_positions) + ")");
    }
    reset_m();
    g_m.answer = 8000;
    Loaded alone;
    load_m(30000000, kCtx, &alone, true, 1, "auto", -1, 64 * kGiB, false);
    check(alone.ok && g_m.calls == 0 && alone.budget.layout.strata_from == kCtx,
          "no rounds from the engine: nothing measured, a whole exact context stays exact");
  }
  {  // set or fixed switches: nothing measured
    reset_m();
    g_b.lock = 9000;
    g_b.user = 5000;
    g_m.answer = 3000;
    Loaded opt;
    load_m(10000000, kCtx, &opt);
    // Asked once all the same (the backend loads what reads past the switch: CUDA's probe kernels), the switch the
    // option's whatever it answers.
    check(opt.ok && g_m.calls == 1 && opt.budget.layout.strata_from == 5000,
          "a backend option's switch: the backend asked once, the option's switch kept");
    reset_m();
    g_b.lock = 3072;
    g_m.answer = 3000;
    Loaded gpu;
    load_m(10000000, kCtx, &gpu, true, 1, "auto", 3072);
    check(gpu.ok && g_m.calls == 0 && gpu.budget.layout.strata_from == 3072, "--kv-gpu: not measured");
    reset_m();
    g_b.lock = 9000;
    g_m.answer = 3000;
    Loaded no_host;
    load_m(30000000, kCtx, &no_host, true, 1, "auto", -1, 0);
    check(no_host.ok && g_m.calls == 0, "--kv-ram 0: not measured");
    for (const char* m : {"exact", "strata"}) {
      reset_m();
      g_m.answer = 3000;
      Loaded e;
      load_m(10000000, kCtx, &e, true, 1, m);
      check(e.ok && g_m.calls == 0, std::string("--kv-method ") + m + ": not measured");
    }
  }
  {  // no copy kept: a backend option at or past the context names the switch (the log's "(the switch: a backend
     // option)"), a model the backend keeps no copy for is the backend's; seq_size alone answers the same for both
    for (const int user : {kCtx, 2 * kCtx}) {
      reset_m();
      g_b.lock = 9000;
      g_b.user = user;
      Loaded opt;
      load_m(10000000, kCtx, &opt);
      check(opt.ok && g_m.calls == 0 && effective(opt.budget.layout) == kCtx &&
                opt.budget.switch_note == "a backend option",
            "strata_from=" + std::to_string(user) + " (the context " + std::to_string(kCtx) + "): no copy, " +
                "the switch a backend option's (" + opt.budget.switch_note + ")");
    }
    reset_m();
    g_b.lock = 9000;
    g_b.keeps_copy = false;
    Loaded none;
    load_m(10000000, kCtx, &none);
    check(none.ok && g_m.calls == 0 && effective(none.budget.layout) == kCtx &&
              none.budget.switch_note == "the backend keeps no copy for this model",
          "a model the backend keeps no copy for: said so (" + none.budget.switch_note + ")");
  }
}

// A context that fits whole with the copy and a switch before its end (v0.2.3's RTX 4090 at --ctx 262144): the load
// freezes the session placed whole (INT32_MAX), as account() placed it and as a backend option's switch keeps it, not a
// device part ending at the context, which a backend whose sessions hold positions past max_ctx keeps in tiers (its
// copies pooled over a workspace and moved around every prefill: the same switch, a session 1 GB smaller and prefill
// 4-9% slower).  That layout stays where it alone fits: the one session's, or a second session's beside it.
void check_whole_layout() {
  constexpr int kCtx = 16384;
  constexpr uint64_t kPooled = 2000000;
  const uint64_t whole = uint64_t(kCtx) * 1000 + 4 * 100 * uint64_t(kCtx);  // its K/V and every copy: 22.9 MB
  const auto setup = [] {
    reset_m();
    g_b.slack = 64;
    g_b.pooled = kPooled;
  };
  {  // room for it whole: whole, at the open's switch
    setup();
    g_b.lock = 8000;
    Loaded l;
    load_b(30000000, kCtx, &l);
    check(l.ok && l.budget.layout.device_positions == INT32_MAX && l.budget.layout.copy_host == 0 &&
              l.budget.layout.strata_from == 8000 && effective(l.budget.layout) == 8000 &&
              l.budget.session_bytes == whole && l.budget.session_host_bytes == 0 && billed(l),
          "a context that fits whole with the copy: frozen whole at the open's 8,000, its " +
              std::to_string(l.budget.session_bytes) + " bytes all on the GPU (" + l.budget.switch_note + ")");
  }
  {  // measured: the placement prepared is the whole one too, and the measured switch frozen with it
    setup();
    g_m.answer = 6000;
    Loaded l;
    load_m(30000000, kCtx, &l);
    check(l.ok && g_m.calls == 1 && g_m.seen.device_positions == INT32_MAX && l.budget.switch_measured &&
              l.budget.layout.device_positions == INT32_MAX && l.budget.layout.strata_from == 6000 &&
              l.budget.session_bytes == whole && l.budget.switch_note == "measured for this placement" && billed(l),
          "resident, measured: prepared and frozen whole at the measured 6,000 (" + l.budget.switch_note + ")");
  }
  {  // room for the layout in tiers alone: that one, the load placed and billed as sized
    setup();
    g_b.lock = 8000;
    Loaded l;
    load_b(whole - 1000000, kCtx, &l);
    check(l.ok && l.budget.layout.device_positions == kCtx && l.budget.layout.copy_host == 0 &&
              l.budget.layout.strata_from == 8000 && effective(l.budget.layout) == 8000 &&
              l.budget.session_bytes == whole - kPooled && l.budget.session_host_bytes == kPooled && billed(l),
          "whole does not fit, the layout in tiers does: the GPU part ends at the context (" +
              std::to_string(l.budget.layout.device_positions) + "), " + std::to_string(l.budget.session_bytes) +
              " bytes on the GPU (" + l.budget.switch_note + ")");
  }
  {  // two sessions: one whole fits, two do not, two in tiers do: the second session's fit takes the layout in tiers
    const flyx_backend_api api = api_b();
    for (const bool automatic : {true, false}) {
      setup();
      g_b.lock = 8000;
      Loaded l;
      load_b(43000000, kCtx, &l);
      const bool one_whole = l.ok && l.budget.layout.device_positions == INT32_MAX && l.budget.session_bytes == whole;
      plan::fit_second_session(&api, nullptr, l.tiers, l.ledger, &l.budget, automatic);
      check(one_whole && l.budget.layout.device_positions == kCtx && l.budget.layout.strata_from == 8000 &&
                effective(l.budget.layout) == 8000 && l.budget.session_bytes == whole - kPooled &&
                l.budget.session_bytes <= l.ledger.available() / 2 && l.budget.declined_pair_host_rows == 0 &&
                billed(l),
            std::string(automatic ? "automatic sessions" : "--sessions 2") +
                ": one session whole, the pair in tiers at the same switch (" +
                std::to_string(l.budget.session_bytes) + " bytes each)");
    }
  }
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  // Isolate unit tests from the runner's physical RAM, CMA, cgroup limits, and /proc/zoneinfo.
  const os::ScopedHostMemoryForTest default_host_mem([] {
    os::HostMemory m;
    m.total = m.host_total = 64 * kGiB;
    m.available = m.host_available = 32 * kGiB;
    m.min_free = 64 * kMiB;
    m.watermark_headroom = 16 * kMiB;
    m.process_rss = 128 * kMiB;
    m.process_anon = 96 * kMiB;
    m.process_file = 32 * kMiB;
    return m;
  });
  {  // a lease resized (the weights' after a residency change at a request's boundary)
    ResourceLedger ledger;
    ledger.set_budget(10 * kGiB);
    std::string why;
    Lease weights = ledger.reserve("weights", "model", 6 * kGiB, &why);
    Lease session = ledger.reserve("session", "1", 3 * kGiB, &why);
    check(ledger.resize(&weights, 4 * kGiB, &why) && weights.bytes() == 4 * kGiB && ledger.used() == 7 * kGiB,
          "a lease resized down gives the difference back");
    const bool refused = !ledger.resize(&weights, 8 * kGiB, &why);
    check(refused && weights.bytes() == 4 * kGiB && ledger.used() == 7 * kGiB && !why.empty(),
          "up past the budget: refused, the lease as it was (" + why + ")");
    check(ledger.resize(&weights, 7 * kGiB, &why) && ledger.available() == 0, "up to the budget's end");
    Lease other;
    check(!ledger.resize(&other, kGiB, &why), "a lease of no ledger: refused");
    weights.release();
    session.release();
    check(ledger.used() == 0, "released after resizing: nothing held");
  }
  {
    plan::ResidencyFitter fitter;
    using Caps = plan::ResidencyFitter::Caps;
    auto chosen = fitter.fit({8, 8}, {8, 8}, false, [](Caps c) { return c[0] == 5 && c[1] == 3; });
    check(chosen && *chosen == Caps{5, 3}, "joint fit across non-monotonic cap costs");
    Caps current{8, 0};
    for (int expected : {7, 5, 1, 0}) {
      chosen = fitter.fit(current, {8, 0}, true, [](Caps) { return true; });
      check(chosen && (*chosen)[0] == expected, "allocator backoff doubles on repeated refusals");
      current = *chosen;
    }
  }
  check_request_plans();
  check_copy_bytes();
  check_frozen_switch();
  check_measured_switch();
  check_whole_layout();
  const flyx_backend_api api = fake();
  // The budget: 16 GiB less the reserve (16 GiB / 40) = 15.6 GiB; 5.1 GiB after weights and workspace, so a context
  // of up to (5.1 GiB - 1 GiB) / 64 KiB = 65,536 tokens' worth less a little.
  const uint64_t left = 16 * kGiB - 16 * kGiB / 40 - 10 * kGiB - kGiB / 2;
  const int longest = int((left - kGiB) / (64 * 1024)) / 1024 * 1024;
  {
    ResourceLedger ledger;
    plan::Budget b;
    std::string err;
    int ctx = 8192;
    check(plan::account(&api, nullptr, false, false, &ctx, 4096, kGpuOnly, &ledger, &b, &err) && ctx == 8192 &&
              b.ctx_limit == plan::CtxLimit::kNone && plan::ctx_limit_note(b).empty(),
          "a session that fits keeps its context");
  }
  {  // One 64K session fits on the GPU. Two need host K/V; each must fit half of both remaining budgets.
    for (int host_gib : {0, 4, 5}) {
      ResourceLedger ledger;
      plan::Budget b;
      std::string err;
      const plan::KvTiers tiers{-1, host_gib * int64_t(kGiB)};
      int ctx = 65536;
      check(plan::account(&api, nullptr, false, false, &ctx, 0, tiers, &ledger, &b, &err) &&
                b.session_bytes == 5 * kGiB && !b.session_host_bytes,
            "the single-session layout fits all 65536 positions on the GPU");
      plan::fit_second_session(&api, nullptr, tiers, ledger, &b);
      if (host_gib == 5) {
        check(b.layout.max_ctx == ctx && b.layout.device_positions == 24576 && b.session_bytes <= left / 2 &&
                  b.session_host_bytes * 2 == b.host_budget && ledger.used() == 10 * kGiB + kGiB / 2,
              "two full contexts fit, with weights and workspace charged once");
      } else {
        check(b.layout.max_ctx == ctx && b.session_bytes == 5 * kGiB && !b.session_host_bytes,
              "too little host memory for the pair keeps the original single-session layout");
      }
    }
  }
  {  // A backend whose own AUTO switch moves with device_positions (32768 past them): the load freezes one, and a
     // second session reads from it, wherever its own device part ends.
    auto automatic = fake();
    automatic.seq_size = [](flyx_bmodel* bm, const flyx_seq_layout* l, flyx_seq_size* s) {
      seq_size(bm, l, s);
      const int own = std::min(l->max_ctx, s->device_positions + 32768);
      s->strata_from = l->method != FLYX_KV_AUTO          ? l->max_ctx
                       : l->strata_from > 0               ? std::min(l->max_ctx, l->strata_from)
                       : l->strata_from == FLYX_STRATA_AT_ZERO ? 0
                                                          : own;
      return 0;
    };
    for (int ctx : {8192, 65536, 131072}) {
      ResourceLedger ledger;
      plan::Budget b;
      plan::KvTiers tiers{-1, int64_t(64 * kGiB)};
      tiers.method = FLYX_KV_AUTO;
      std::string err;
      check(plan::account(&automatic, nullptr, false, false, &ctx, 0, tiers, &ledger, &b, &err), "AUTO budget: " + err);
      plan::freeze_auto_switch(&automatic, nullptr, &tiers, &b);
      const int dev = b.layout.device_positions, frozen = b.layout.strata_from;
      plan::fit_second_session(&automatic, nullptr, tiers, ledger, &b);
      flyx_seq_size pair{};
      automatic.seq_size(nullptr, &b.layout, &pair);
      if (ctx == 8192) {
        check(b.layout.method == FLYX_KV_AUTO && b.layout.device_positions == dev,
              "two sessions already fit: keep the original layout");
      } else if (ctx == 65536) {
        check(frozen == ctx && b.layout.strata_from == ctx && pair.strata_from == ctx && b.session_bytes <= left / 2 &&
                  b.session_host_bytes > 0,
              "two sessions keep an originally exact context exact even when moving K/V to host");
      } else {
        check(b.layout.strata_from == frozen && pair.strata_from == std::min(ctx, frozen) &&
                  b.layout.device_positions < dev,
              "the pair reads from the load's frozen switch (" + std::to_string(frozen) + "), not its own (" +
                  std::to_string(b.layout.device_positions + 32768) + ")");
      }
    }
  }
  {  // Two caches with different mapping granularities report their common device boundary.
    auto rounded = fake();
    rounded.memory = [](flyx_bmodel*, flyx_memory_info* m) {
      *m = {0, 0, 384 * kMiB + 6344, kGiB, 0};
      return 0;
    };
    rounded.seq_size = [](flyx_bmodel*, const flyx_seq_layout* l, flyx_seq_size* s) {
      const int asked = std::min(l->max_ctx, l->device_positions);
      const int a = asked / 1024 * 1024, b = asked / 4096 * 4096;
      *s = {uint64_t(100 + a + b), uint64_t(2 * l->max_ctx - a - b), std::min(a, b), l->max_ctx, 0};
      return 0;
    };
    const plan::KvTiers tiers{-1, 26624};
    ResourceLedger ledger;
    plan::Budget b;
    std::string err;
    int ctx = 8192;
    check(plan::account(&rounded, nullptr, false, false, &ctx, 0, tiers, &ledger, &b, &err) &&
              b.layout.device_positions == 0 && b.session_host_bytes == 16384,
          "a single session is charged for the selected layout after rounding");
    plan::fit_second_session(&rounded, nullptr, tiers, ledger, &b);
    check(b.session_bytes == 100 && b.session_host_bytes == 16384 && b.host_budget / b.session_host_bytes == 1,
          "two rounded layouts cannot claim the host bytes of two larger device prefixes");
  }
  {  // A pair that keeps more layers' copies in host memory than one session: declined for automatic sessions (#100),
     // taken where two are asked for, at the load's frozen switch.
    auto automatic = fake();
    automatic.seq_size = [](flyx_bmodel* bm, const flyx_seq_layout* l, flyx_seq_size* s) {
      seq_size_auto(bm, l, s);
      s->strata_from = l->strata_from > 0 ? std::min(l->max_ctx, l->strata_from)
                       : l->strata_from == FLYX_STRATA_AT_ZERO ? 0
                                                               : std::min(l->max_ctx, s->device_positions + 32768);
      return 0;
    };
    ResourceLedger ledger;
    plan::Budget b;
    plan::KvTiers tiers{-1, int64_t(64 * kGiB)};
    tiers.method = FLYX_KV_AUTO;
    int ctx = 262144;
    std::string err;
    check(plan::account(&automatic, nullptr, false, false, &ctx, 0, tiers, &ledger, &b, &err), "AUTO copy budget: " + err);
    plan::freeze_auto_switch(&automatic, nullptr, &tiers, &b);
    const int dev = b.layout.device_positions, frozen = b.layout.strata_from;
    const uint64_t solo_bytes = b.session_bytes;
    plan::fit_second_session(&automatic, nullptr, tiers, ledger, &b, true);
    check(b.layout.copy_host == 0 && b.layout.device_positions == dev && b.session_bytes == solo_bytes &&
              b.declined_pair_copies > 0,
          "automatic sessions decline a pair that keeps " + std::to_string(b.declined_pair_copies) +
              " more copies in host memory");
    plan::fit_second_session(&automatic, nullptr, tiers, ledger, &b);
    check(b.layout.copy_host > 0 && b.layout.strata_from == frozen && b.session_bytes <= left / 2 &&
              b.declined_pair_copies == 0,
          "two sessions asked for: the pair at the frozen switch " + std::to_string(frozen) + " with " +
              std::to_string(b.layout.copy_host) + " host copies");
  }
  {  // A pair that keeps as many copies in host memory as one session: automatic sessions take it.
    auto copies = fake();
    copies.seq_size = seq_size_copy;
    ResourceLedger ledger;
    plan::Budget b;
    plan::KvTiers tiers{-1, int64_t(64 * kGiB)};
    tiers.method = FLYX_KV_STRATA;
    tiers.copy_gpu = 0;  // every copy in host memory, one session or two
    int ctx = 65536;
    std::string err;
    check(plan::account(&copies, nullptr, false, false, &ctx, 0, tiers, &ledger, &b, &err) && b.layout.copy_host == 16,
          "every copy in host memory: " + err);
    plan::fit_second_session(&copies, nullptr, tiers, ledger, &b, true);
    check(b.layout.copy_host == 16 && b.declined_pair_copies == 0 && b.session_bytes <= left / 2,
          "automatic sessions take a pair that keeps no more copies in host memory");
  }
  {
    ResourceLedger ledger;
    plan::Budget b;
    std::string err;
    int ctx = 262144;
    const bool ok = plan::account(&api, nullptr, false, false, &ctx, 4096, kGpuOnly, &ledger, &b, &err);
    check(ok && ctx == longest && b.session_bytes <= ledger.available() && b.layout.max_ctx == ctx &&
              b.ctx_limit == plan::CtxLimit::kGpu && b.ctx_need_more > 0,
          "one that does not shrinks to the longest multiple of 1024 that fits (" + std::to_string(ctx) + ", want " +
              std::to_string(longest) + "), and says the GPU cut it: " + plan::ctx_limit_note(b));
    uint64_t wanted_gpu = 0;
    seq_bytes(nullptr, 262144, &wanted_gpu);
    check(b.ctx_need_more == wanted_gpu - ledger.available(),
          "GPU-only shortfall matches exact bytes needed for max context");
    check_shortfall_replay(api, kGpuOnly, b, 262144, 4096);
    uint64_t next = 0;
    seq_bytes(nullptr, ctx + 1024, &next);
    check(next > ledger.available(), "and 1024 more would not fit");
  }
  {  // Under memory pressure, no fixed allocation may disappear from the accounting.
    auto low = fake();
    low.memory = [](flyx_bmodel* bm, flyx_memory_info* out) {
      *out = *reinterpret_cast<const flyx_memory_info*>(bm);
      return 0;
    };
    low.seq_size = [](flyx_bmodel*, const flyx_seq_layout* l, flyx_seq_size* out) {
      *out = {16 * kMiB, 0, l->max_ctx, 0, 0};
      return 0;
    };
    for (auto reported : {flyx_memory_info{8 * kMiB, 4 * kMiB, 64 * kMiB, 16 * kGiB, 0},
                          flyx_memory_info{10 * kGiB, 64 * kMiB, 32 * kMiB, 16 * kGiB, 0},
                          flyx_memory_info{4 * kGiB, kGiB, 32 * kMiB, 16 * kGiB, 0}}) {
      ResourceLedger ledger;
      plan::Budget b;
      std::string err;
      int ctx = 8192;
      const bool ok = plan::account(&low, reinterpret_cast<flyx_bmodel*>(&reported), false, false, &ctx, 0,
                                    kGpuOnly, &ledger, &b, &err);
      check(!ok && !err.empty(), "refuse a load that cannot cover the reserve, weights or workspace");
    }
  }
  {  // where Windows pages GPU memory out of the backend's sight (WSL2), reserve is max(base, 832 MiB), not base + 512
    ResourceLedger ledger;
    plan::Budget b;
    std::string err;
    int ctx = 262144;
    plan::KvTiers paged = kGpuOnly;
    paged.gpu_paged = true;
    const bool ok = plan::account(&api, nullptr, false, false, &ctx, 4096, paged, &ledger, &b, &err);
    const uint64_t paged_left = 16 * kGiB - 832 * kMiB - 10 * kGiB - kGiB / 2;
    const int want = int((paged_left - kGiB) / (64 * 1024)) / 1024 * 1024;
    check(ok && ctx == want, "GPU memory Windows pages unseen (WSL2): 832 MiB reserve floor (" + std::to_string(ctx) + ", want " +
                                 std::to_string(want) + ")");
    check_shortfall_replay(api, paged, b, 262144, 4096);
  }
  {  // on a large GPU where base reserve (total / 40) already exceeds 832 MiB, gpu_paged adds nothing extra
    auto large = fake();
    large.memory = [](flyx_bmodel*, flyx_memory_info* out) {
      *out = {10 * kGiB, kGiB / 2, 37 * kGiB + kGiB / 2, 48 * kGiB, 0};
      return 0;
    };
    ResourceLedger l0, l1;
    plan::Budget b0, b1;
    std::string e0, e1;
    int c0 = 8192, c1 = 8192;
    plan::KvTiers paged = kGpuOnly;
    paged.gpu_paged = true;
    check(plan::account(&large, nullptr, false, false, &c0, 0, kGpuOnly, &l0, &b0, &e0) &&
              plan::account(&large, nullptr, false, false, &c1, 0, paged, &l1, &b1, &e1) &&
              b0.sessions_room == b1.sessions_room,
          "large GPU (>33 GiB) does not stack paged reserve on top of total/40");
  }
  {
    ResourceLedger ledger;
    plan::Budget b;
    std::string err;
    int ctx = 262144;
    check(!plan::account(&api, nullptr, false, false, &ctx, 0, kGpuOnly, &ledger, &b, &err) && ctx == 262144 &&
              err.find("Max supported context:") != std::string::npos,
          "a context asked for is refused, naming one that fits: " + err);
  }
  {
    ResourceLedger ledger;
    plan::Budget b;
    std::string err;
    int ctx = 262144;
    check(!plan::account(&api, nullptr, true, false, &ctx, 131072, kGpuOnly, &ledger, &b, &err) && ctx == 262144 &&
              err.find("Disable speculative decoding") != std::string::npos,
          "nothing at or above the floor fits: refused: " + err);
  }
  {
    ResourceLedger ledger;
    plan::Budget b;
    std::string err;
    int ctx = 262144;
    const plan::KvTiers tiers{-1, int64_t(64 * kGiB)};
    const bool ok = plan::account(&api, nullptr, false, false, &ctx, 4096, tiers, &ledger, &b, &err);
    const int dev = b.layout.device_positions;
    check(ok && ctx == 262144 && dev == longest && b.session_bytes <= ledger.available() &&
              b.session_host_bytes == uint64_t(262144 - dev) * 64 * 1024 && b.host_budget == 64 * kGiB,
          "with host memory it keeps its context: the GPU holds " + std::to_string(dev) + " positions (want " +
              std::to_string(longest) + "), host memory the rest");
  }
  {
    ResourceLedger ledger;
    plan::Budget b;
    std::string err;
    int ctx = 262144;
    const plan::KvTiers tiers{-1, int64_t(kGiB)};
    check(plan::account(&api, nullptr, false, false, &ctx, 4096, tiers, &ledger, &b, &err) && ctx == longest &&
              b.layout.device_positions >= ctx && !b.session_host_bytes,
          "too little host memory for the rest: it shrinks as before (" + std::to_string(ctx) + ")");
    check(b.ctx_limit == plan::CtxLimit::kGpu && b.ctx_need_more == 0,
          "1 GiB of host RAM can cover K/V on reload: the GPU-only shortfall is unknown");
  }
  {
    // A session with any position in host memory keeps a staging on the GPU besides its device part (4.5 GiB here,
    // more than the room): no tiered placement holds even the shortest context, a short one wholly on the GPU does.
    // --ctx max takes that one and quotes what the GPU lacks for the context asked for in tiers, so the load can trade
    // experts for it (Inkling-2-Mini NVFP4's default plain server, an RTX 5070 Ti: 2,048 tokens, every longer prompt
    // refused, where 0.1 GB more held the model's 1M).
    auto staged = fake();
    staged.seq_size = [](flyx_bmodel*, const flyx_seq_layout* l, flyx_seq_size* out) {
      const int dev = l->device_positions < l->max_ctx ? l->device_positions : l->max_ctx;
      const uint64_t staging = dev < l->max_ctx ? 9 * kGiB / 2 : 0;
      *out = {kGiB + staging + uint64_t(dev) * 64 * 1024, uint64_t(l->max_ctx - dev) * 64 * 1024, dev, 0, 0};
      return 0;
    };
    ResourceLedger ledger;
    plan::Budget b;
    std::string err;
    int ctx = 262144;
    const plan::KvTiers tiers{-1, int64_t(64 * kGiB)};
    const bool ok = plan::account(&staged, nullptr, false, false, &ctx, 1024, tiers, &ledger, &b, &err, true);
    check(ok && ctx < 262144 && b.layout.device_positions >= ctx && !b.session_host_bytes &&
              b.ctx_limit == plan::CtxLimit::kGpu && b.ctx_need_more > 0 && !b.ctx_host_cap,
          "a host part whose staging outgrows the room: the context wholly on the GPU (" + std::to_string(ctx) +
              "), the GPU's shortfall for the context asked for quoted (" + std::to_string(b.ctx_need_more) + ")");
    check_shortfall_replay(staged, tiers, b, 262144, 1024, true);
  }
  {
    ResourceLedger ledger;
    plan::Budget b;
    std::string err;
    int ctx = 8192;
    const plan::KvTiers tiers{2048, int64_t(64 * kGiB)};
    check(plan::account(&api, nullptr, false, false, &ctx, 4096, tiers, &ledger, &b, &err) && ctx == 8192 &&
              b.layout.device_positions == 2048 && b.session_host_bytes == uint64_t(8192 - 2048) * 64 * 1024,
          "--kv-gpu 2048 keeps 2048 positions on the GPU though all would fit");
  }
  {
    ResourceLedger ledger;
    plan::Budget b;
    std::string err;
    int ctx = 8192;
    const plan::KvTiers tiers{0, int64_t(64 * kGiB)};
    check(plan::account(&api, nullptr, false, false, &ctx, 4096, tiers, &ledger, &b, &err) &&
              b.layout.device_positions == 0 && b.session_host_bytes == uint64_t(8192) * 64 * 1024,
          "--kv-gpu 0: every position in host memory");
  }
  {  // too little host memory for the rest of a context asked for: refused, naming the longest that the GPU and the
     // host memory hold together (here 4 GiB of host memory beside the GPU's 4.1 GiB: about 131,000 positions)
    ResourceLedger ledger;
    plan::Budget b;
    std::string err;
    int ctx = 262144;
    const plan::KvTiers tiers{-1, int64_t(4 * kGiB)};
    const bool ok = plan::account(&api, nullptr, false, false, &ctx, 0, tiers, &ledger, &b, &err);
    const size_t at = err.find("Max supported context: ");
    int named = at == std::string::npos ? 0 : std::atoi(err.c_str() + at + 23);
    check(!ok && named > 120000 && named < 140000,
          "a context host memory cannot take is refused, naming one the GPU and host memory hold (" +
              std::to_string(named) + "): " + err);
    // --ctx max: the same machine takes that context instead of refusing; one step longer would not fit.
    ResourceLedger ledger2;
    plan::Budget b2;
    std::string err2;
    int longest = 262144;
    const bool ok2 = plan::account(&api, nullptr, false, false, &longest, 0, tiers, &ledger2, &b2, &err2, true);
    ResourceLedger ledger3;
    plan::Budget b3;
    std::string err3;
    int one_more = longest + 1024;
    check(ok2 && longest == named && b2.layout.max_ctx == longest && b2.session_host_bytes <= uint64_t(4 * kGiB) &&
              !plan::account(&api, nullptr, false, false, &one_more, 0, tiers, &ledger3, &b3, &err3),
          "--ctx max: the longest context the GPU and host memory hold (" + std::to_string(longest) + ") " + err2);
    const std::string why = plan::ctx_limit_note(b2);
    check(b2.ctx_limit == plan::CtxLimit::kHost && b2.ctx_need_more > 0 &&
              why.find("host memory limits the context to " + std::to_string(longest) +
                       " tokens: a longer one does not fit the 4.29 GB of it that can be spared") !=
                  std::string::npos &&
              why.find("more RAM needed for max context") != std::string::npos,
          "and says host memory cut it with max-context shortfall: " + why);
    check_shortfall_replay(api, tiers, b2, 262144, 0, true);
  }
  {  // --ctx max with --kv-method auto: 14 GiB of host memory hold 262,144 positions every one exact (each step then
     // reads the K/V past the GPU's part over the bus), not with the copy: --ctx 262144 takes the first, --ctx max a
     // shorter context with the copy
    flyx_backend_api api_auto = fake();
    api_auto.seq_size = seq_size_auto;
    plan::KvTiers tiers{-1, int64_t(14 * kGiB)};
    tiers.method = FLYX_KV_AUTO;
    ResourceLedger l1, l2;
    plan::Budget asked, most;
    std::string e1, e2;
    int ctx = 262144, most_ctx = 262144;
    const bool ok1 = plan::account(&api_auto, nullptr, false, false, &ctx, 0, tiers, &l1, &asked, &e1);
    const bool ok2 = plan::account(&api_auto, nullptr, false, false, &most_ctx, 0, tiers, &l2, &most, &e2, true);
    check(ok1 && ctx == 262144 && asked.auto_exact, "--ctx 262144 with auto: every position exact " + e1);
    check(ok2 && most_ctx > 131072 && most_ctx < 262144 && !most.auto_exact &&
              most.session_host_bytes <= uint64_t(14 * kGiB),
          "--ctx max with auto: the longest with the copy (" + std::to_string(most_ctx) + ") " + e2);
    check_shortfall_replay(api_auto, tiers, most, 262144, 0, true);
    tiers.allow_auto_exact = false;
    ResourceLedger locked_ledger;
    plan::Budget locked;
    check(!plan::account(&api_auto, nullptr, false, false, &ctx, 0, tiers, &locked_ledger, &locked, &e1) &&
              locked.oom && !locked.auto_exact && e1.find("AUTO attention switch") != std::string::npos,
          "a locked target switch refuses an exact-only fallback");
  }
  {  // GPU-only session with fixed state (no host tiering, 0 Strata copies, e.g., QSA): OOM reports exact 1024-aligned
     // max context (accounting for fixed state, not naive linear scaling) and does not append the AUTO switch suffix.
    flyx_backend_api api_gpu = fake();
    api_gpu.seq_size = [](flyx_bmodel*, const flyx_seq_layout* l, flyx_seq_size* out) {
      *out = {kGiB + uint64_t(l->max_ctx) * 64 * 1024, 0, l->max_ctx, l->max_ctx, 0, 0};
      return 0;
    };
    plan::KvTiers tiers{-1, int64_t(14 * kGiB)};
    tiers.method = FLYX_KV_AUTO;
    tiers.allow_auto_exact = false;
    ResourceLedger ledger;
    plan::Budget b;
    std::string err;
    int ctx = 262144;
    const bool ok = plan::account(&api_gpu, nullptr, false, false, &ctx, 0, tiers, &ledger, &b, &err);
    const size_t at = err.find("Max supported context: ");
    const int named = at == std::string::npos ? 0 : std::atoi(err.c_str() + at + 23);
    const uint64_t at_named = kGiB + uint64_t(named) * 64 * 1024;
    const uint64_t at_next = kGiB + uint64_t(named + 1024) * 64 * 1024;
    check(!ok && b.oom && named > 0 && named % 1024 == 0 && at_named <= b.sessions_room && at_next > b.sessions_room &&
              err.find("AUTO attention switch") == std::string::npos,
          "GPU-only session OOM names exact 1024-aligned max context without AUTO switch suffix (" +
              std::to_string(named) + "): " + err);
  }
  {  // Host-RAM-limited explicit --ctx (e.g., Qwen3.8-27B 512K on tight RAM): GPU holds the tiered layout but host
     // memory cannot hold max_ctx; account() sets CtxLimit::kHost, records the host shortfall, and names the max
     // supported context without blaming VRAM.
    flyx_backend_api api_host = fake();
    plan::KvTiers tiers{-1, int64_t(4 * kGiB)};
    ResourceLedger ledger;
    plan::Budget b;
    std::string err;
    int ctx = 262144;
    const bool ok = plan::account(&api_host, nullptr, false, false, &ctx, 0, tiers, &ledger, &b, &err);
    const size_t at = err.find("Max supported context: ");
    const int named = at == std::string::npos ? 0 : std::atoi(err.c_str() + at + 23);
    check(!ok && b.oom && b.ctx_limit == plan::CtxLimit::kHost && b.ctx_need_more > 0 && named > 0 &&
              named < 262144 && err.find("Not enough host memory") != std::string::npos &&
              err.find("Not enough VRAM") == std::string::npos,
          "host-RAM-limited explicit --ctx reports CtxLimit::kHost and max context (" + std::to_string(named) + "): " +
              err);
  }
  {  // A session that pins more than the process may still pin (flyx_seq_size::pinned_short; Windows' WDDM budget left
     // beside the offloaded weights): no session of it can be made, whatever host memory is free (Qwen4-35B
     // UD-Q5_K_XL under `flyx serve` defaults on an RTX 5070 Ti with 32 GB published 391K-1M tokens, every request
     // then 500).  Here 64 GiB of host memory hold 262,144 positions, but every host byte is pinned and 3 GiB are
     // left to pin: about 49,000 positions past the GPU's.
    flyx_backend_api api_pin = fake();
    api_pin.seq_size = [](flyx_bmodel* bm, const flyx_seq_layout* l, flyx_seq_size* out) {
      seq_size(bm, l, out);
      out->pinned_short = out->host > 3 * kGiB ? out->host - 3 * kGiB : 0;
      return 0;
    };
    const plan::KvTiers tiers{-1, int64_t(64 * kGiB)};
    ResourceLedger ledger;
    plan::Budget b;
    std::string err;
    int longest = 262144;
    const bool ok = plan::account(&api_pin, nullptr, false, false, &longest, 0, tiers, &ledger, &b, &err, true);
    flyx_seq_size at{}, next{};
    flyx_seq_layout more = b.layout;
    more.max_ctx += 1024;
    api_pin.seq_size(nullptr, &b.layout, &at);
    api_pin.seq_size(nullptr, &more, &next);
    const std::string why = plan::ctx_limit_note(b);
    check(ok && longest < 262144 && longest > 65536 && b.layout.max_ctx == longest && at.pinned_short == 0 &&
              next.pinned_short > 0 && b.ctx_limit == plan::CtxLimit::kHost && b.pinned_limited &&
              why.find("the host memory the process may pin limits the context to " + std::to_string(longest)) !=
                  std::string::npos &&
              why.find("--kv-ram") == std::string::npos,
          "--ctx max: the longest context whose session the process can pin (" + std::to_string(longest) + "): " +
              why);
    // Asked for, the whole context is refused naming the pinned budget and the context that pins.
    ResourceLedger ledger2;
    plan::Budget b2;
    std::string err2;
    int ctx = 262144;
    const bool ok2 = plan::account(&api_pin, nullptr, false, false, &ctx, 0, tiers, &ledger2, &b2, &err2);
    const size_t named_at = err2.find("Max supported context: ");
    const int named = named_at == std::string::npos ? 0 : std::atoi(err2.c_str() + named_at + 23);
    check(!ok2 && b2.ctx_limit == plan::CtxLimit::kHost && b2.pinned_limited && named == longest &&
              err2.find("Not enough pinned host memory for 262144-token context") != std::string::npos &&
              err2.find("--kv-ram") == std::string::npos,
          "an explicit context past the pinned budget is refused naming it (" + std::to_string(named) + "): " + err2);
    // A request's own placement (place_in_room, request plans) keeps the backend's word for the session it replaces,
    // whose pins the backend counts as held: the pinned shortfall is not its refusal.
    flyx_seq_layout placed{};
    flyx_seq_size size{};
    check(plan::place_in_room(&api_pin, nullptr, tiers, b, b.sessions_room, 64 * kGiB, &placed, &size, 131072,
                              b.layout.strata_from, std::nullopt) &&
              placed.max_ctx == 131072 && size.pinned_short > 0,
          "a request plan's placement does not count the pinned shortfall");
  }
  {  // the copy: 300,000 positions' copies take 4.6 GiB on the GPU, more than the 4.1 GiB left beside
     // the fixed state; with 4 in host memory the other 12 and two stagings take 4.0 GiB, with 3 4.3 GiB
    flyx_backend_api api_copy = fake();
    api_copy.seq_size = seq_size_copy;
    ResourceLedger ledger;
    plan::Budget b;
    std::string err;
    int ctx = 300000;
    plan::KvTiers tiers{-1, int64_t(64 * kGiB)};
    tiers.method = FLYX_KV_STRATA;
    const bool ok = plan::account(&api_copy, nullptr, false, false, &ctx, 4096, tiers, &ledger, &b, &err);
    flyx_seq_size three{};
    const flyx_seq_layout l3{ctx, 0, FLYX_KV_STRATA, 0, 3, FLYX_STRATA_INHERIT};
    seq_size_copy(nullptr, &l3, &three);
    check(ok && ctx == 300000 && b.layout.copy_host == 4 && b.session_bytes <= ledger.available() &&
              three.device > ledger.available() && b.layout.device_positions == 1024,
          "a copy the GPU does not hold: the fewest layers' copies in host memory (" +
              std::to_string(b.layout.copy_host) + ", want 4), the GPU's room left to K/V positions (" +
              std::to_string(b.layout.device_positions) + ", want 1024)");
    // The head's copies kept for speed against those 4 in host memory (Engine::plan_memory gives them back first):
    // 1 GiB more room holds every copy on the GPU, 100 MiB not one more (a copy is 293 MiB).
    const uint64_t round = plan::kCopyRoundFloor;
    check(plan::speed_frees_copies(&api_copy, nullptr, tiers, b, kGiB, round) &&
              plan::speed_frees_copies(&api_copy, nullptr, tiers, b, 300 * kMiB, round) &&
              !plan::speed_frees_copies(&api_copy, nullptr, tiers, b, 100 * kMiB, round),
          "a copy kept for speed goes where its room keeps another low-bit copy on the GPU, and only there");
    check(!plan::speed_frees_copies(&api_copy, nullptr, tiers, b, kGiB, round - 1) &&
              !plan::speed_frees_copies(&api_copy, nullptr, tiers, b, 0, round),
          "not for a copy that costs a round less than the head's copies save, nor with nothing to give");
    plan::KvTiers users = tiers;
    users.copy_gpu = 12;
    plan::KvTiers capped = tiers;
    capped.gpu = 1024;
    const bool kept = !plan::speed_frees_copies(&api_copy, nullptr, users, b, kGiB, round) &&
                      !plan::speed_frees_copies(&api_copy, nullptr, capped, b, kGiB, round);
    b.layout.method = FLYX_KV_READ_ALL;
    const bool exact = !plan::speed_frees_copies(&api_copy, nullptr, tiers, b, kGiB, round);
    b.layout.method = FLYX_KV_STRATA;
    check(kept && exact, "--kv-copy-gpu and --kv-gpu keep the user's placement; an exact layout has no copy to keep");
    {
      // copy_position_bytes: the first full-attention target cache (a drafter's and a sliding window's skipped), K's
      // and V's codes in StrataLayout's words (copy_words: 3 bits pad to 4's 16 words at head dim 128) and two
      // binary16 pairs a KV head.
      flyx_state st[4]{};
      st[0].kind = FLYX_STATE_KV, st[0].layers = 1, st[0].n_kv = 8, st[0].head_dim = 128, st[0].window = 1024;
      st[1].kind = FLYX_STATE_KV, st[1].layers = 1, st[1].n_kv = 8, st[1].head_dim = 128, st[1].draft = 1;
      st[2].kind = FLYX_STATE_GDN;
      st[3].kind = FLYX_STATE_KV, st[3].layers = 1, st[3].n_kv = 8, st[3].head_dim = 128;
      flyx_model_desc d{};
      d.n_states = 4;
      d.states = st;
      flyx_state q27[1]{};
      q27[0].kind = FLYX_STATE_KV, q27[0].layers = 1, q27[0].n_kv = 4, q27[0].head_dim = 256;
      flyx_model_desc d27{};
      d27.n_states = 1;
      d27.states = q27;
      flyx_model_desc none{};
      check(plan::copy_position_bytes(d, 2) == 576 && plan::copy_position_bytes(d, 3) == 1088 &&
                plan::copy_position_bytes(d, 4) == 1088 && plan::copy_position_bytes(d27, 2) == 544 &&
                plan::copy_position_bytes(d27, 3) == 864 && plan::copy_position_bytes(d, 5) == 0 &&
                plan::copy_position_bytes(none, 2) == 0,
            "a copy's bytes a position: Inkling-2's global layer 576 at 2 bits, 1088 at 3 (padded as at 4), the 27B's "
            "544 and 864");
    }
    ResourceLedger ledger2;
    plan::Budget b2;  // its leases are ledger2's: after it
    tiers.copy_gpu = 10;
    ctx = 300000;
    check(plan::account(&api_copy, nullptr, false, false, &ctx, 4096, tiers, &ledger2, &b2, &err) &&
              b2.layout.copy_host == 6,
          "--kv-copy-gpu 10: the copies of the other 6 layers in host memory");
  }
  {  // the engine's second call, after the backend gave memory back (trim): the leases of the first are not counted
    ResourceLedger ledger;
    plan::Budget b;
    std::string err;
    int ctx = 131072;  // 1 GiB + 8 GiB: no room beside 10 GiB of weights
    const bool first = plan::account(&api, nullptr, false, false, &ctx, 0, kGpuOnly, &ledger, &b, &err);
    check(!first && ledger.report().find("weights: model 10.74 GB") != std::string::npos,
          "a session that does not fit beside 10 GiB of weights is refused: " + ledger.report());
    g_weights -= 4 * kGiB;  // a copy kept for speed given back
    const bool second = plan::account(&api, nullptr, false, false, &ctx, 0, kGpuOnly, &ledger, &b, &err);
    check(second && ctx == 131072 && ledger.used() == 6 * kGiB + kGiB / 2 &&
              ledger.report().find("weights: model 6.44 GB") != std::string::npos,
          "after 4 GiB given back it fits, the weights counted once: " + ledger.report());
    g_weights += 4 * kGiB;
  }
  {  // the GPU's free memory below the reserve: the weights' lease is not held, which is not enough for one session
    ResourceLedger ledger;
    plan::Budget b;
    std::string err;
    int ctx = 4096;
    g_others = 16 * kGiB - 10 * kGiB - kGiB / 2 - 64 * kMiB;  // 64 MiB free
    const bool ok = plan::account(&api, nullptr, false, false, &ctx, 0, kGpuOnly, &ledger, &b, &err);
    check(!ok && err.find("Not enough VRAM: 5.84 / 17.18 GB used by other apps.") != std::string::npos &&
              err.find("Close other apps to free at least 0.36 GB VRAM") != std::string::npos,
          "no room for the weights' own lease: refused, not granted with the weights uncounted: " + err);
    g_others = 0;
  }
  {  // free memory, weights and workspace together under the reserve: refused, naming what other programs hold
    ResourceLedger ledger;
    plan::Budget b;
    std::string err;
    int ctx = 4096;
    g_weights = 128 * kMiB, g_workspace = 64 * kMiB;
    g_others = 16 * kGiB - g_weights - g_workspace - 64 * kMiB;  // 64 MiB free: 256 MiB in all, the reserve 410
    const bool ok = plan::account(&api, nullptr, false, false, &ctx, 0, kGpuOnly, &ledger, &b, &err);
    check(!ok && err.find("Not enough VRAM: 16.91 / 17.18 GB used by other apps.") != std::string::npos &&
              err.find("Close other apps to free at least 0.36 GB VRAM") != std::string::npos,
          "under the reserve altogether: refused, saying what other programs hold: " + err);
    g_weights = 10 * kGiB, g_workspace = kGiB / 2, g_others = 0;
  }
  {  // what holds the GPU besides the model: the process's own runtime told from other programs where the system
     // counts the process's share, in one figure with them where it does not
    g_others = 3 * kGiB, g_runtime = kGiB / 2;
    for (bool split : {false, true}) {
      g_split = split;
      ResourceLedger ledger;
      plan::Budget b;
      std::string err;
      int ctx = 262144;
      const bool ok = plan::account(&api, nullptr, false, false, &ctx, 0, kGpuOnly, &ledger, &b, &err);
      check(!ok && err.find("Close other apps, or use a smaller quantization.") != std::string::npos &&
                b.held.runtime_known == split && b.held.others == 3 * kGiB + (split ? 0 : kGiB / 2) &&
                b.held.runtime == (split ? kGiB / 2 : 0),
            std::string(split ? "the process's share counted" : "no share counted") + ": " + err);
    }
    g_others = g_runtime = 0, g_split = false;
  }
  {  // not even the shortest session fits: the refusal says what that one keeps on the GPU and how much is missing,
     // not what the context asked for would take
    g_split = true;
    g_others = left - kGiB + 100 * kMiB;  // the sessions' room 100 MiB under the fixed gigabyte
    const plan::KvTiers host{-1, int64_t(64 * kGiB)};
    for (bool longest : {false, true}) {
      ResourceLedger ledger;
      plan::Budget b;
      std::string err;
      int ctx = 262144;
      const bool ok =
          plan::account(&api, nullptr, true, false, &ctx, longest ? 1024 : 0, host, &ledger, &b, &err, longest);
      check(!ok &&
                err.find("used by other apps. Loading needs at least ") != std::string::npos &&
                err.find("1.07 GB session") != std::string::npos &&
                err.find("Close other apps to free at least 0.10 GB VRAM, disable speculative decoding") != std::string::npos &&
                err.find("-token context") == std::string::npos,
            std::string(longest ? "--ctx max" : "a context asked for") + ", no session fits: " + err);
    }
    // FLYX_KV_AUTO with Strata overhead at 1024 must still report the exact fallback floor in the OOM error.
    auto strata_auto = fake();
    strata_auto.seq_size = [](flyx_bmodel* bm, const flyx_seq_layout* l, flyx_seq_size* out) {
      seq_size(bm, l, out);
      if (l->method == FLYX_KV_AUTO) out->device += 256 * kMiB;  // Strata overhead when kStrataHostExact == 0
      return 0;
    };
    {
      ResourceLedger ledger;
      plan::Budget b;
      std::string err;
      int ctx = 262144;
      plan::KvTiers host_auto = host;
      host_auto.method = FLYX_KV_AUTO;
      const bool ok = plan::account(&strata_auto, nullptr, true, false, &ctx, 1024, host_auto, &ledger, &b, &err, true);
      check(!ok && err.find("1.07 GB session") != std::string::npos &&
                err.find("free at least 0.10 GB VRAM") != std::string::npos,
            "FLYX_KV_AUTO OOM floor uses exact fallback size, not Strata overhead: " + err);
    }
    ResourceLedger ledger;
    plan::Budget b;
    std::string err;
    int ctx = 262144;
    const bool ok = plan::account(&api, nullptr, false, false, &ctx, 4096, kGpuOnly, &ledger, &b, &err);
    check(!ok && err.find("1.14 GB session") != std::string::npos &&
              err.find("Close other apps to free at least 0.17 GB VRAM") != std::string::npos,
          "no session fits the GPU alone: " + err);
    g_others = 0, g_split = false;
  }
  {  // --ctx max where what stays on the GPU grows with the context (two stagings of the copy): the longest the GPU
     // holds, the load saying it was the GPU and what would give more
    flyx_backend_api api_copy = fake();
    api_copy.seq_size = seq_size_copy;
    g_split = true;
    g_others = left - kGiB - kGiB / 4;  // the sessions' room: a quarter of a gigabyte past the fixed state
    plan::KvTiers tiers{-1, int64_t(64 * kGiB)};
    tiers.method = FLYX_KV_STRATA;
    ResourceLedger ledger;
    plan::Budget b;
    std::string err;
    int ctx = 262144;
    const bool ok = plan::account(&api_copy, nullptr, false, false, &ctx, 1024, tiers, &ledger, &b, &err, true);
    const std::string why = plan::ctx_limit_note(b);
    check(ok && ctx > 120000 && ctx <= 131072 && b.ctx_limit == plan::CtxLimit::kGpu && b.ctx_need_more == kGiB / 4 &&
              b.sessions_room == kGiB + kGiB / 4 &&
              why.find("does not fit the GPU: the sessions have 1.34 GB of it after the weights; other programs and "
                       "the driver hold") != std::string::npos &&
              why.find("more VRAM needed for max context") != std::string::npos &&
              why.find("(closing other programs gives a longer context)") != std::string::npos,
          "--ctx max cut by the GPU (" + std::to_string(ctx) + "): " + why + " " + err);
    check_shortfall_replay(api_copy, tiers, b, 262144, 1024, true);
    {  // 15 GiB of host memory hold no 262,144 positions past the GPU: the GPU's shortfall for the longest they hold
       // (a smaller split trades for it), where the load said nothing and kept its 1,024-token cut
      ctx = 262144;
      tiers.ram = int64_t(15 * kGiB);
      const bool placed = plan::account(&api_copy, nullptr, false, false, &ctx, 1024, tiers, &ledger, &b, &err, true);
      const std::string note = plan::ctx_limit_note(b);
      check(placed && ctx < 262144 && b.ctx_limit == plan::CtxLimit::kGpu && b.ctx_need_more > 0 &&
                b.ctx_host_cap > ctx && b.ctx_host_cap < 262144 && b.ctx_host_cap % 1024 == 0 &&
                note.find(" tokens, the longest host memory holds") != std::string::npos,
            "262144 positions with 1.25 GiB of GPU room and 15 GiB of host RAM: the GPU's shortfall for " +
                std::to_string(b.ctx_host_cap) + " positions, the longest the host holds (" + note + ")");
      check_shortfall_replay(api_copy, tiers, b, 262144, 1024, true, b.ctx_host_cap);
      ctx = 262144;
      tiers.ram = int64_t(1 * kGiB);
      check(plan::account(&api_copy, nullptr, false, false, &ctx, 1024, tiers, &ledger, &b, &err, true) &&
                ctx < 262144 && b.ctx_limit == plan::CtxLimit::kHost && b.ctx_need_more == 0 && b.ctx_host_cap == 0,
            "262144 positions with 1.25 GiB of GPU room and 1 GiB of host RAM: the GPU cannot hold the candidate "
            "layout");
    }
    g_others = 0, g_split = false;
  }
  {  // FLYX_KV_AUTO falls back to exact at a short context (when Strata has a fixed staging floor), yet at max_ctx
     // Strata needs far less VRAM than exact: need_more_for must report Strata's smaller shortfall, not exact's.
    flyx_backend_api api_auto = fake();
    api_auto.seq_size = [](flyx_bmodel*, const flyx_seq_layout* l, flyx_seq_size* out) -> int {
      const int dev = std::min(l->device_positions, l->max_ctx);
      out->device_positions = dev;
      out->copies = kCopies;
      if (l->method == FLYX_KV_AUTO) {
        // Strata: fixed 1.5 GiB floor (fails at 1.2 GiB room even at 1024 ctx), small growth to 2.0 GiB at 262144.
        out->device = kGiB + 512 * kMiB + uint64_t(dev) * 64 * 1024 + uint64_t(l->max_ctx) * 2048;
        out->host = uint64_t(l->max_ctx - dev) * 64 * 1024;
        out->strata_from = dev;
      } else {
        // Exact: 1.0 GiB floor (fits at 1.2 GiB room for short ctx), but non-windowed staging grows to 5.0 GiB at 262144.
        out->device = kGiB + uint64_t(dev) * 64 * 1024 + uint64_t(l->max_ctx) * 16 * 1024;
        out->host = uint64_t(l->max_ctx - dev) * 64 * 1024;
        out->strata_from = l->max_ctx;
      }
      return 0;
    };
    g_split = true;
    g_others = left - (kGiB + 256 * kMiB);  // 1.25 GiB sessions_room: exact fits ~16K, Strata needs ~2.0 GiB at 262K
    plan::KvTiers tiers{-1, int64_t(64 * kGiB)};
    tiers.method = FLYX_KV_AUTO;
    ResourceLedger ledger;
    plan::Budget b;
    std::string err;
    int ctx = 262144;
    const bool ok = plan::account(&api_auto, nullptr, false, false, &ctx, 1024, tiers, &ledger, &b, &err, true);
    const uint64_t want_strata_need = (kGiB + 512 * kMiB + uint64_t(262144) * 2048) - (kGiB + 256 * kMiB);
    check(ok && ctx > 0 && ctx < 262144 && b.ctx_limit == plan::CtxLimit::kGpu && b.ctx_need_more == want_strata_need,
          "FLYX_KV_AUTO exact-fallback shortfall reports Strata VRAM need (" + std::to_string(b.ctx_need_more) +
              " vs want " + std::to_string(want_strata_need) + ")");
    check_shortfall_replay(api_auto, tiers, b, 262144, 1024, true);
    for (int wanted : {32768, 36864}) {
      // At 32768 the exact quote keeps Strata below its staging floor. At 36864 it would admit a shorter Strata
      // context, which --ctx max would select, so only the Strata quote can deliver wanted.
      ctx = wanted;
      const uint64_t need = wanted == 32768 ? 256 * kMiB : 256 * kMiB + uint64_t(wanted) * 2048;
      check(plan::account(&api_auto, nullptr, false, false, &ctx, 1024, tiers, &ledger, &b, &err, true) &&
                ctx < wanted && b.ctx_limit == plan::CtxLimit::kGpu && b.ctx_need_more == need,
            "AUTO reports the replayable shortfall for " + std::to_string(wanted) + " positions");
      check_shortfall_replay(api_auto, tiers, b, wanted, 1024, true);
    }
    ctx = 262144;
    tiers.ram = int64_t(15 * kGiB);
    const bool auto_placed =
        plan::account(&api_auto, nullptr, false, false, &ctx, 1024, tiers, &ledger, &b, &err, true);
    check(auto_placed && ctx < 262144 && b.ctx_limit == plan::CtxLimit::kGpu && b.ctx_need_more > 0 &&
              b.ctx_host_cap > ctx && b.ctx_host_cap < 262144,
          "AUTO, both candidates past the host budget at 262144: the GPU's shortfall for the longest the host holds (" +
              std::to_string(b.ctx_host_cap) + ")");
    check_shortfall_replay(api_auto, tiers, b, 262144, 1024, true, b.ctx_host_cap);
    g_others = 0, g_split = false;
  }
  // Measured host_keep: zero hardcoded RAM fractions (does not scale as total/16 across 16..256 GiB),
  // physical cold-start floor (watermark_headroom + exec_ws + load_runtime_growth), Linux CmaFree exclusion,
  // nested cgroup v2 cap, Windows accounting, lazy K/V non-double-count, retry-safe observe_lower,
  // downward healing, v2 key validation, corrupt cache rejection, and concurrent atomic persistence.
  {
    os::HostMemory m32, m128, m256;
    m32.total = m32.host_total = 32 * kGiB;
    m32.available = m32.host_available = 24 * kGiB;
    m32.min_free = 64 * kMiB;
    m32.watermark_headroom = 64 * kMiB;
    m32.process_file = 300 * kMiB;
    m128 = m32;
    m128.total = m128.host_total = 128 * kGiB;
    m128.available = m128.host_available = 110 * kGiB;
    m256 = m32;
    m256.total = m256.host_total = 256 * kGiB;
    m256.available = m256.host_available = 220 * kGiB;

    plan::HostKeepProfile cold;
    cold.exec_working_set = 300 * kMiB;
    cold.load_runtime_growth = 420 * kMiB;
    const uint64_t expected_cold = 64 * kMiB + 300 * kMiB + 420 * kMiB;
    check(plan::physical_host_floor(m32, cold) == 64 * kMiB + 300 * kMiB &&
              plan::host_keep(m32, cold) == expected_cold &&
              plan::host_keep(m128, cold) == expected_cold &&
              plan::host_keep(m256, cold) == expected_cold,
          "cold-start host_keep uses watermark_headroom and does not scale as total/16 across 32..256 GiB");

    // When watermark_headroom is absent (0), fallback uses kernel minimum step min_free / 4 (not 2 * min_free).
    os::HostMemory m_fallback = m32;
    m_fallback.watermark_headroom = 0;
    check(plan::physical_host_floor(m_fallback, cold) == (64 * kMiB) / 4 + 300 * kMiB,
          "physical_host_floor falls back to min_free / 4 when watermark_headroom is 0");

    // Roomy host (64/128 GiB) gets MORE host K/V budget than old total/16 (4/8 GiB) reserve.
    plan::KvTiers roomy_tiers{-1, -1};
    roomy_tiers.host_keep_profile = cold;
    check(plan::host_budget(roomy_tiers, m128) == m128.host_available - expected_cold &&
              plan::host_budget(roomy_tiers, m128) > m128.host_available - 8 * kGiB,
          "roomy 128 GiB host does not shorten context with a 1/16 RAM fraction");

    // Linux 7.0 CmaFree is counted inside MemAvailable but unclaimable by pinned K/V allocations.
    os::HostMemory m_cma = m32;
    m_cma.cma_free = 3 * kGiB;
    check(plan::host_pinnable_available(m_cma, cold) == m32.host_available - 3 * kGiB &&
              plan::host_budget(roomy_tiers, m_cma) == m32.host_available - 3 * kGiB - expected_cold,
          "CmaFree is excluded from pinnable host memory");

    // Nested cgroup v2: child 16 GiB (2 GiB used, 1 GiB kernel) under parent 64 GiB (60 GiB used, 12 GiB kernel)
    // has 4 GiB headroom; host_pinnable_available must return 4 GiB, NEVER 0 from mixing child limit with parent current.
    {
      std::map<std::string, std::string> fs;
      fs["/sys/fs/cgroup/a/b/memory.max"] = std::to_string(16 * kGiB);
      fs["/sys/fs/cgroup/a/b/memory.current"] = std::to_string(2 * kGiB);
      fs["/sys/fs/cgroup/a/b/memory.stat"] = "kernel " + std::to_string(1 * kGiB) + "\n";
      fs["/sys/fs/cgroup/a/memory.max"] = std::to_string(64 * kGiB);
      fs["/sys/fs/cgroup/a/memory.current"] = std::to_string(60 * kGiB);
      fs["/sys/fs/cgroup/a/memory.stat"] = "kernel " + std::to_string(12 * kGiB) + "\n";
      const os::CgroupMemory cg = os::cgroup_memory("0::/a/b\n", [&](const std::string& p) {
        const auto it = fs.find(p);
        return it == fs.end() ? std::string() : it->second;
      });
      os::HostMemory nested = m128;
      nested.cgroup_v2 = cg.v2;
      nested.cgroup_limit = cg.limit;
      nested.cgroup_available = cg.available;
      nested.cgroup_non_file_available = cg.non_file_available;
      nested.cgroup_current = cg.current;
      nested.cgroup_anon = cg.anon;
      nested.cgroup_shmem = cg.shmem;
      nested.cgroup_kernel = cg.kernel;
      nested.cgroup_active_file = cg.active_file;
      nested.cgroup_inactive_file = cg.inactive_file;
      nested.total = std::min(nested.total, cg.limit);
      nested.available = std::min(nested.available, cg.available);
      plan::HostKeepProfile p_cg;
      p_cg.cgroup_kernel_accounted = true;
      check(plan::host_pinnable_available(nested, p_cg) == 4 * kGiB,
            "nested cgroup v2 host_pinnable_available preserves 4 GiB parent headroom instead of clamping to 0");
    }

    // Linux >= 7.0 warm driver pool inside a memory-limited cgroup v2: cuMemCreate(HOST) reuses the idle pool
    // (cgroup_pinnable_available = 24 GiB) without raising memory.current, while pageable/anon allocations stay capped
    // by cgroup_available (6 GiB) so they cannot OOM-kill the container when global MemFree is high.
    {
      os::HostMemory warm = m128;
      warm.host_total = 64 * kGiB;
      warm.host_available = 31 * kGiB;
      warm.cma_free = 300 * kMiB;
      warm.cgroup_v2 = true;
      warm.cgroup_limit = 45 * kGiB;
      warm.cgroup_current = 39 * kGiB;
      warm.cgroup_anon = 20 * kGiB;
      warm.cgroup_kernel = 18 * kGiB + 512 * kMiB;
      warm.cgroup_kernel_reclaimable = 18 * kGiB;
      warm.cgroup_available = 6 * kGiB;
      warm.cgroup_non_file_available = 6 * kGiB;
      warm.cgroup_pinnable_available = 24 * kGiB;
      warm.total = warm.cgroup_limit;
      warm.available = warm.cgroup_available;

      plan::HostKeepProfile p_warm;
      p_warm.cgroup_kernel_accounted = true;
      p_warm.exec_working_set = 256 * kMiB;
      const uint64_t keep = plan::host_keep(warm, p_warm);
      check(plan::host_pinnable_available(warm, p_warm) == 24 * kGiB,
            "warm driver pool: host_pinnable_available exposes reusable pool headroom (24 GiB)");
      const auto rooms = plan::ResidencyFitter::host_rooms(warm, 0, -1, p_warm);
      check(rooms.pinned == 24 * kGiB - keep && rooms.pageable == 6 * kGiB - keep,
            "warm driver pool: host_rooms separates pinned (24 GiB - keep) from pageable (6 GiB - keep)");
      check(rooms.fits(16 * kGiB, 0),
            "warm driver pool: 16 GiB pinned cuMemCreate(HOST) offload fits via idle pool");
      check(rooms.fits(16 * kGiB, 2 * kGiB),
            "warm driver pool: 16 GiB pinned + 2 GiB pageable fits within both ceilings");
      check(!rooms.fits(0, 8 * kGiB),
            "warm driver pool: 8 GiB pageable malloc offload is rejected to prevent cgroup OOM");
      check(!rooms.fits(22 * kGiB, 2 * kGiB),
            "warm driver pool: combined pinned + pageable past pinned ceiling is rejected");
      check(rooms.limiting(0, 8 * kGiB) == rooms.pageable && rooms.limiting(25 * kGiB, 0) == rooms.pinned,
            "warm driver pool: HostRoom::limiting reports the ceiling that actually rejected the split");
      const auto after_mapped_8 = rooms.minus_mapped(8 * kGiB);
      check(after_mapped_8.pinned == 16 * kGiB - keep && after_mapped_8.pageable == 6 * kGiB - keep &&
                after_mapped_8.fits(8 * kGiB, 1 * kGiB),
            "warm driver pool: HostRoom::minus_mapped(8 GiB) preserves pageable room for small pageable offload");
      const auto after_mapped_20 = rooms.minus_mapped(20 * kGiB);
      check(after_mapped_20.pinned == 4 * kGiB - keep && after_mapped_20.pageable == after_mapped_20.pinned,
            "warm driver pool: HostRoom::minus_mapped(20 GiB) clamps pageable <= pinned");
      check(plan::ResidencyFitter::ple_host_room(warm, 0, -1, p_warm) == rooms.pageable,
            "warm driver pool: pageable PLE host room stays capped by pageable headroom");

      // Reusing 6 GiB from an 18 GiB warm driver pool keeps cgroup_kernel flat while reducing cgroup_kernel_reclaimable
      // by 6 GiB (live kernel grows by 6 GiB); observe_open still detects cgroup_kernel_accounted.
      os::HostMemory after_reuse = warm;
      after_reuse.cgroup_kernel_reclaimable -= 6 * kGiB;
      after_reuse.cgroup_pinnable_available -= 6 * kGiB;
      after_reuse.host_available -= 6 * kGiB;
      plan::HostKeepProfile cold_detect;
      check(plan::observe_open(&cold_detect, warm, after_reuse, 6 * kGiB, 0) && cold_detect.cgroup_kernel_accounted,
            "warm driver pool: observe_open detects cgroup_kernel_accounted when cuMemCreate reuses pool in place");

      // host_budget(pageable_host=true) and host_pageable_budget() never leak warm driver pool headroom.
      plan::KvTiers warm_tiers{-1, -1};
      warm_tiers.host_keep_profile = p_warm;
      check(plan::host_budget(warm_tiers, warm) == 24 * kGiB - keep &&
                plan::host_pageable_budget(warm_tiers, warm) == 6 * kGiB - keep,
            "warm driver pool: host_budget exposes 24 GiB - keep while host_pageable_budget stays at 6 GiB - keep");
      plan::KvTiers pg_tiers = warm_tiers;
      pg_tiers.pageable_host = true;
      check(plan::host_budget(pg_tiers, warm) == 6 * kGiB - keep,
            "warm driver pool: pageable_host=true (CPU backend / --kv-ram 0) caps host_budget at 6 GiB - keep");

      // plan::account() enforces host_pageable_budget on unmapped host bytes (s.host - s.host_mapped) while permitting
      // cuMemCreate(HOST) mapped bytes (s.host_mapped) to reuse the warm driver pool.
      {
        const os::ScopedHostMemoryForTest scoped_warm([&] { return warm; });
        static uint64_t s_mapped_num = 1, s_mapped_den = 1;
        auto api_warm = fake();
        api_warm.seq_size = [](flyx_bmodel*, const flyx_seq_layout* l, flyx_seq_size* out) {
          const int dev = std::min(l->device_positions, l->max_ctx);
          const uint64_t host = uint64_t(l->max_ctx - dev) * (64ull << 10);  // 64 KiB/pos -> 196608 host pos = 12 GiB
          out->device = kGiB + uint64_t(dev) * (64ull << 10);
          out->host = host;
          out->device_positions = dev;
          out->strata_from = l->max_ctx;
          out->copies = 0;
          out->host_mapped = (host * s_mapped_num) / s_mapped_den;
          return 0;
        };
        g_weights = 10 * kGiB;
        g_workspace = kGiB / 2;
        g_others = g_runtime = 0;

        // 1) All-mapped (cuMemCreate(HOST), 12 GiB host_mapped): fits in 24 GiB - keep.
        {
          s_mapped_num = 1;
          s_mapped_den = 1;
          ResourceLedger led;
          plan::Budget b;
          std::string e;
          int ctx = 262144;  // ~4 GiB on GPU + 12 GiB in host RAM
          const bool ok = plan::account(&api_warm, nullptr, false, false, &ctx, 0, warm_tiers, &led, &b, &e);
          check(ok && ctx == 262144 && b.host_budget == 24 * kGiB - keep &&
                    b.host_pageable_budget == 6 * kGiB - keep && b.session_host_mapped == b.session_host_bytes,
                "warm driver pool: account() accepts 12 GiB cuMemCreate(HOST) mapped K/V: " + e);
        }
        // 2) All-unmapped (pageable K/V / checkpoints, host_mapped = 0): 12 GiB exceeds 6 GiB - keep -> refused!
        {
          s_mapped_num = 0;
          s_mapped_den = 1;
          ResourceLedger led;
          plan::Budget b;
          std::string e;
          int ctx = 262144;
          const bool ok = plan::account(&api_warm, nullptr, false, false, &ctx, 0, warm_tiers, &led, &b, &e);
          check(!ok && b.ctx_limit == plan::CtxLimit::kHost,
                "warm driver pool: account() rejects 12 GiB unmapped host K/V past 6 GiB pageable ceiling");
        }
        // 3) Hybrid (12 GiB total, 4 GiB mapped + 8 GiB unmapped): 8 GiB unmapped > 6 GiB - keep -> refused!
        {
          s_mapped_num = 1;
          s_mapped_den = 3;
          ResourceLedger led;
          plan::Budget b;
          std::string e;
          int ctx = 262144;
          const bool ok = plan::account(&api_warm, nullptr, false, false, &ctx, 0, warm_tiers, &led, &b, &e);
          check(!ok && b.ctx_limit == plan::CtxLimit::kHost,
                "warm driver pool: account() rejects hybrid session whose unmapped host bytes (8 GiB) exceed pageable room");
        }
        // 4) Hybrid (12 GiB total, 10 GiB mapped + 2 GiB unmapped): 2 GiB <= 6 GiB - keep and 12 GiB <= 24 GiB - keep -> ok!
        {
          s_mapped_num = 5;
          s_mapped_den = 6;
          ResourceLedger led;
          plan::Budget b;
          std::string e;
          int ctx = 262144;
          const bool ok = plan::account(&api_warm, nullptr, false, false, &ctx, 0, warm_tiers, &led, &b, &e);
          check(ok && ctx == 262144,
                "warm driver pool: account() accepts hybrid session with 10 GiB mapped + 2 GiB unmapped: " + e);
        }
      }

      // ResidencyFitter::classify_offload & fit_weights: only cuMemCreate(HOST) mapped experts may use warm driver pool;
      // streamed dense layers (cudaHostAlloc) and CPU cold experts (cudaHostAlloc + malloc) are bounded by pageable room.
      {
        using Fitter = plan::ResidencyFitter;
        const Fitter::HostRoom hr{24 * kGiB, 6 * kGiB};
        const auto after_reopen = Fitter::host_after_reopen({4 * kGiB, kGiB}, {0, 3 * kGiB}, {7 * kGiB, 0});
        check(after_reopen && after_reopen->pinned == 0 && after_reopen->pageable == 0,
              "reopen: releasing 3 GiB of CPU archives leaves room for 7 GiB of mapped pages");
        check(!Fitter::host_after_reopen({7 * kGiB, kGiB}, {7 * kGiB, 0}, {0, 3 * kGiB}),
              "reopen: releasing mapped pages cannot fund ordinary host allocations");
        const auto capped = Fitter::host_after_reopen({0, 0}, {0, 3 * kGiB}, {}, /*kv_ram=*/0);
        check(capped && capped->pinned == 0 && capped->pageable == 0,
              "reopen: released archives do not increase a fixed K/V host budget");
        const Fitter::HostRoom before{4 * kGiB, kGiB / 2};
        const auto released = Fitter::host_after_reopen(before, {0, 3 * kGiB}, {2 * kGiB, 0});
        const auto api = fake();
        plan::Budget b;
        b.layout = {32768, 0, FLYX_KV_READ_ALL};
        b.host_budget = before.pinned;
        b.host_pageable_budget = before.pageable;
        flyx_seq_layout layout{};
        flyx_seq_size size{};
        check(released && plan::place_in_room(&api, nullptr, {}, b, kGiB, released->pinned, &layout, &size, 0,
                                               FLYX_STRATA_ADVISE, released->pageable) && size.host == 2 * kGiB,
              "reopen: the session can use the ordinary room released by closing the old archive");
        flyx_load_estimate e_stream{};
        e_stream.experts_per_layer = 8;
        e_stream.dense_layers = 8;
        e_stream.offload_pinned_bytes = 9 * kGiB;  // cudaHostAlloc streamed dense layers
        const auto cs = Fitter::classify_offload(e_stream, {8, 2}, {8, 8});
        check(cs.pool_pinned == 0 && cs.non_pool == 9 * kGiB && !hr.fits(cs.pool_pinned, cs.non_pool),
              "classify_offload: streamed dense layers (cudaHostAlloc) are non_pool and rejected past 6 GiB pageable");

        flyx_load_estimate e_cpu{};
        e_cpu.experts_per_layer = 8;
        e_cpu.dense_layers = 8;
        e_cpu.cpu_experts = 1;
        e_cpu.offload_pinned_bytes = 9 * kGiB;  // cold.pinned_bytes() via cudaHostAlloc
        const auto cc = Fitter::classify_offload(e_cpu, {2, 8}, {8, 8});
        check(cc.pool_pinned == 0 && cc.non_pool == 9 * kGiB && !hr.fits(cc.pool_pinned, cc.non_pool),
              "classify_offload: CPU cold experts' pinned bytes are non_pool and rejected past 6 GiB pageable");

        // q8x CPU experts use the GPU's arithmetic, but their pinned archive still needs ordinary host room.
        flyx_load_estimate e_q8x = e_cpu;
        e_q8x.cpu_experts = 0;
        e_q8x.cold_path = plan::kCpuPath;
        e_q8x.offload_pinned_bytes = 4 * kGiB;
        Fitter f_q8x;
        const auto res_q8x = f_q8x.fit_weights(
            {8, 8}, {8, 8}, false,
            [&](Fitter::Caps c) -> std::optional<flyx_load_estimate> {
              if (c == Fitter::Caps{2, 8}) return e_q8x;
              return std::nullopt;
            },
            [] { return Fitter::HostRoom{8 * kGiB, 2 * kGiB}; }, [] {});
        check(!res_q8x && f_q8x.host_limited() && f_q8x.last_host_room() == 2 * kGiB,
              "fit_weights: q8x CPU archives cannot reuse warm driver pool pages");

        flyx_load_estimate e_map{};
        e_map.experts_per_layer = 8;
        e_map.dense_layers = 8;
        e_map.cold_path = plan::kMapped;
        e_map.cold_pad = FLYX_ESTIMATE_COLD_PATH_RESOLVED;
        e_map.offload_pinned_bytes = 9 * kGiB;  // mapped experts via cuMemCreate(HOST)
        const auto cm = Fitter::classify_offload(e_map, {2, 8}, {8, 8});
        check(cm.pool_pinned == 9 * kGiB && cm.non_pool == 0 && hr.fits(cm.pool_pinned, cm.non_pool),
              "classify_offload: mapped experts (cuMemCreate(HOST)) are pool_pinned and fit in 24 GiB warm pool");

        auto legacy = e_map;
        legacy.cold_pad = 0;  // ABI 75 CUDA reported its configured path even after a CPU fallback.
        const auto legacy_bytes = Fitter::classify_offload(legacy, {2, 8}, {8, 8});
        check(legacy_bytes.pool_pinned == 0 && legacy_bytes.non_pool == 9 * kGiB &&
                  !hr.fits(legacy_bytes.pool_pinned, legacy_bytes.non_pool) &&
                  !Fitter::host_after_reopen({8 * kGiB, kGiB}, legacy_bytes, {0, 2 * kGiB}),
              "classify_offload: legacy CUDA estimates cannot claim reusable pages with an unresolved allocator");

        // Dual-axis (mapped experts + streamed dense layers): split via mapped_only_pinned.
        flyx_load_estimate e_both{};
        e_both.experts_per_layer = 8;
        e_both.dense_layers = 8;
        e_both.cold_path = plan::kHybrid;
        e_both.cold_pad = FLYX_ESTIMATE_COLD_PATH_RESOLVED;
        e_both.offload_pinned_bytes = 12 * kGiB;
        const auto cb_bad = Fitter::classify_offload(e_both, {2, 4}, {8, 8}, 5 * kGiB);   // 7 GiB streamed > 6 GiB
        const auto cb_ok = Fitter::classify_offload(e_both, {2, 4}, {8, 8}, 8 * kGiB);    // 4 GiB streamed <= 6 GiB
        check(cb_bad.pool_pinned == 5 * kGiB && cb_bad.non_pool == 7 * kGiB && !hr.fits(cb_bad.pool_pinned, cb_bad.non_pool) &&
                  cb_ok.pool_pinned == 8 * kGiB && cb_ok.non_pool == 4 * kGiB && hr.fits(cb_ok.pool_pinned, cb_ok.non_pool),
              "classify_offload: dual-axis separates mapped experts (pool_pinned) from streamed layers (non_pool)");

        // End-to-end ResidencyFitter::fit_weights rejects 9 GiB streamed dense layers under warm pool.
        Fitter f_stream;
        const auto res_stream = f_stream.fit_weights(
            {8, 8}, {8, 8}, false,
            [&](Fitter::Caps c) -> std::optional<flyx_load_estimate> {
              if (c == Fitter::Caps{8, 2}) return e_stream;
              return std::nullopt;
            },
            [&] { return hr; }, [] {});
        check(!res_stream.has_value() && f_stream.host_limited() && f_stream.last_host_room() == 6 * kGiB,
              "fit_weights: rejects 9 GiB cudaHostAlloc streamed dense layers past 6 GiB pageable room");

        // End-to-end ResidencyFitter::fit_weights accepts 9 GiB mapped experts under the same warm pool.
        Fitter f_map;
        const auto res_map = f_map.fit_weights(
            {8, 8}, {8, 8}, false,
            [&](Fitter::Caps c) -> std::optional<flyx_load_estimate> {
              if (c == Fitter::Caps{2, 8}) return e_map;
              return std::nullopt;
            },
            [&] { return hr; }, [] {});
        check(res_map.has_value() && *res_map == Fitter::Caps{2, 8},
              "fit_weights: accepts 9 GiB cuMemCreate(HOST) mapped experts inside 24 GiB warm pool");
      }
    }

    // Cgroup v2 kernel-accounted pinned memory detection (at open and first session) and cgroup ceiling.
    os::HostMemory cg_before = m128;
    cg_before.cgroup_v2 = true;
    cg_before.cgroup_limit = 30 * kGiB;
    cg_before.cgroup_current = 8 * kGiB;
    cg_before.cgroup_active_file = 1 * kGiB;
    cg_before.cgroup_inactive_file = 2 * kGiB;
    cg_before.cgroup_anon = 1 * kGiB;
    cg_before.cgroup_shmem = 512 * kMiB;
    cg_before.cgroup_kernel = 3500 * kMiB;
    cg_before.cgroup_available = 25 * kGiB;
    cg_before.cgroup_non_file_available = 25 * kGiB;
    cg_before.total = cg_before.cgroup_limit;
    cg_before.available = cg_before.cgroup_available;

    os::HostMemory cg_after = cg_before;
    const uint64_t planned_kv = 18 * kGiB;
    const uint64_t real_extra = 480 * kMiB;
    cg_after.cgroup_kernel += planned_kv;
    cg_after.cgroup_anon += 180 * kMiB;
    cg_after.cgroup_shmem += 300 * kMiB;
    cg_after.cgroup_current += planned_kv + real_extra;
    cg_after.process_anon += 180 * kMiB;
    cg_after.process_shmem += 300 * kMiB;
    // Simulate +1.2% proportional pinning overhead in MemAvailable drop beyond cgroup delta.
    const uint64_t pin_overhead = (planned_kv * 12) / 1000;
    cg_after.host_available -= (planned_kv + real_extra + pin_overhead);

    plan::HostKeepProfile measured;
    measured.exec_working_set = 300 * kMiB;
    check(plan::observe_first_session(&measured, cg_before, cg_after, planned_kv, planned_kv) &&
              measured.has_measurement && measured.cgroup_kernel_accounted &&
              measured.measured_extra == real_extra &&
              measured.pin_overhead_ppm >= 11000 && measured.pin_overhead_ppm <= 13000,
          "observe_first_session detects cgroup v2 kernel accounting, exact overshoot, and pin overhead ppm");

    // Planning on the cgroup v2 host caps K/V at what the cgroup can pin (not 110 GiB machine RAM) and accounts for
    // measured_extra + physical floor + pin_overhead_ppm.
    plan::KvTiers cg_tiers{-1, -1};
    cg_tiers.host_keep_profile = measured;
    const uint64_t cg_budget = plan::host_budget(cg_tiers, cg_before);
    const uint64_t expected_cg_keep = 64 * kMiB + 300 * kMiB + real_extra;
    const uint64_t raw_cg_spare = cg_before.cgroup_available - expected_cg_keep;
    check(cg_budget < raw_cg_spare && cg_budget > raw_cg_spare - 512 * kMiB && cg_budget < cg_before.cgroup_limit,
          "cgroup v2 kernel-accounted host caps K/V to cgroup pinnable room minus measured keep and pin overhead");

    // observe_open detects cgroup v2 kernel accounting and pin overhead on Load #1 from offloaded weights,
    // and observe_lower tracks per-attempt open + lower without summing across retries!
    {
      os::HostMemory bo = cg_before, ao = cg_before;
      const uint64_t off_pin = 6 * kGiB;
      ao.cgroup_kernel += off_pin;
      ao.cgroup_current += off_pin + 128 * kMiB;
      ao.process_anon += 128 * kMiB;
      ao.host_available -= off_pin + 128 * kMiB + (off_pin * 10) / 1000;
      plan::HostKeepProfile load1;
      load1.exec_working_set = 300 * kMiB;
      check(plan::observe_open(&load1, bo, ao, off_pin, 0) && load1.cgroup_kernel_accounted &&
                load1.load_runtime_growth == 128 * kMiB &&
                load1.pin_overhead_ppm >= 9000 && load1.pin_overhead_ppm <= 11000,
            "observe_open detects cgroup v2 kernel accounting, open runtime growth, and pin overhead on Load #1");
      os::HostMemory al = ao;
      al.process_anon += 200 * kMiB;
      al.cgroup_anon += 200 * kMiB;
      al.cgroup_current += 200 * kMiB;
      plan::observe_lower(&load1, ao, al);
      check(load1.load_runtime_growth == 328 * kMiB,
            "observe_lower combines current attempt open + lower growth (328 MiB)");
      // Same-open re-lower (give_back / widen_prefill) and fresh retry open + lower must NOT sum across retries!
      plan::observe_lower(&load1, ao, al);
      check(load1.load_runtime_growth == 328 * kMiB,
            "repeated observe_lower in same open does not accumulate via +=");
      plan::observe_open(&load1, bo, ao, off_pin, 0);
      plan::observe_lower(&load1, ao, al);
      plan::observe_open(&load1, bo, ao, off_pin, 0);
      plan::observe_lower(&load1, ao, al);
      check(load1.load_runtime_growth == 328 * kMiB,
            "multi-retry open + lower keeps peak single-attempt growth (328 MiB, not 928 MiB)");
    }

    // Windows-shaped HostMemory: min_free=0, watermark_headroom=0, process_shmem=0, pinned allocations appear in
    // PrivateWorkingSetSize (process_anon), shared DLL/exe working set in process_file.
    {
      os::HostMemory win_before;
      win_before.total = win_before.host_total = 32 * kGiB;
      win_before.available = win_before.host_available = 20 * kGiB;
      win_before.process_anon = 120 * kMiB;
      win_before.process_file = 180 * kMiB;
      win_before.process_rss = 300 * kMiB;
      plan::HostKeepProfile win_prof;
      win_prof.exec_working_set = plan::sample_exec_working_set(win_before);
      check(win_prof.exec_working_set == 180 * kMiB && plan::physical_host_floor(win_before, win_prof) == 180 * kMiB,
            "Windows physical_host_floor preserves executable/DLL working set");

      // observe_open with 6 GiB pinned offloaded weights raising PrivateWorkingSetSize (process_anon, shmem=0):
      os::HostMemory win_after_open = win_before;
      win_after_open.process_anon += 6 * kGiB + 140 * kMiB;
      win_after_open.process_rss += 6 * kGiB + 140 * kMiB;
      win_after_open.host_available -= 6 * kGiB + 140 * kMiB;
      win_after_open.available = win_after_open.host_available;
      plan::observe_open(&win_prof, win_before, win_after_open, 6 * kGiB, 0);
      check(win_prof.load_runtime_growth == 140 * kMiB,
            "Windows observe_open subtracts pinned weights from process_anon instead of inflating load_runtime_growth");

      // observe_first_session with 10 GiB mapped K/V raising PrivateWorkingSetSize (process_anon, shmem=0):
      os::HostMemory win_after_sess = win_after_open;
      win_after_sess.process_anon += 10 * kGiB + 210 * kMiB;
      win_after_sess.process_rss += 10 * kGiB + 210 * kMiB;
      win_after_sess.host_available -= 10 * kGiB + 210 * kMiB;
      win_after_sess.available = win_after_sess.host_available;
      check(plan::observe_first_session(&win_prof, win_after_open, win_after_sess, 10 * kGiB, 10 * kGiB) &&
                win_prof.has_measurement && win_prof.measured_extra == 210 * kMiB,
            "Windows observe_first_session subtracts mapped K/V from process_anon instead of recording 10.2 GiB extra");
    }

    // Windows after an open that pinned 13.5 GB of expert pages and read a 27 GB model file through a mapping (Qwen4-35B
    // UD-Q5_K_XL on an RTX 5070 Ti, driver 610.88, as measured): the shared commit holds the pins, the shared working
    // set 5.7 GB of the file's pages, so process_shmem (the shared commit, at most the shared working set) grew by the
    // file's pages, under half the pins.  The counters booked 5.6 GB as runtime; the process's commit grew by the
    // weights and 1.2 GB, and a mapped file's pages are charged none.
    {
      os::HostMemory before;
      before.total = before.host_total = 32 * kGiB;
      before.available = before.host_available = 15061 * kMiB;
      before.process_anon = 319 * kMiB;
      before.process_shmem = 5 * kMiB;
      before.process_file = 251 * kMiB;
      before.process_rss = before.process_anon + before.process_shmem + before.process_file;
      before.process_commit = 864 * kMiB;
      constexpr uint64_t kPinned = 13522 * kMiB, kPageable = 70 * kMiB;
      os::HostMemory after = before;
      after.available = after.host_available = 355 * kMiB;
      after.process_anon = 225 * kMiB;
      after.process_shmem = 5695 * kMiB;
      after.process_file = 0;
      after.process_rss = after.process_anon + after.process_shmem;
      after.process_commit = 15674 * kMiB;
      plan::HostKeepProfile prof;
      plan::observe_open(&prof, before, after, kPinned, kPageable);
      const uint64_t commit_past_weights = (15674 - 864 - 13522 - 70) * kMiB;
      check(prof.load_runtime_growth == commit_past_weights && prof.attempt_open_growth == commit_past_weights,
            "Windows observe_open with a mapped file's pages in the shared working set: runtime growth is the commit "
            "past the weights (1.2 GB), not the 5.6 GB the working set counters show");
      // A commit that does not hold the pins says nothing about them: the counters' runtime as before.
      os::HostMemory after2 = before;
      after2.process_anon += 300 * kMiB;
      after2.process_rss += 300 * kMiB;
      after2.process_commit += 300 * kMiB;
      plan::HostKeepProfile prof2;
      plan::observe_open(&prof2, before, after2, kPinned, kPageable);
      check(prof2.load_runtime_growth == 230 * kMiB,
            "observe_open whose commit does not hold the pins keeps the counters' runtime (300 MiB less the 70 MiB "
            "pageable)");
    }

    // Linux < 5.18 cgroup v2 (e.g. Linux 5.15) omits `kernel` from memory.stat, yet still charges cuMemCreate(HOST)
    // mapped K/V to memory.current. observe_first_session must detect that via non-file growth beyond anon + shmem
    // and NOT misattribute the planned mapped K/V or lazily-faulted checkpoints/pageable K/V as measured_extra.
    {
      os::HostMemory l515_before = cg_before;
      l515_before.cgroup_kernel = 0;
      l515_before.cgroup_current = 6 * kGiB;
      l515_before.cgroup_anon = 900 * kMiB;
      l515_before.cgroup_shmem = 500 * kMiB;
      os::HostMemory l515_after = l515_before;
      const uint64_t planned_total = 23 * kGiB;
      const uint64_t planned_mapped = 17 * kGiB;
      const uint64_t planned_shmem = planned_total - planned_mapped;
      const uint64_t real_extra = 250 * kMiB;
      l515_after.cgroup_kernel = 0;  // Linux 5.15 omits `kernel` from memory.stat
      l515_after.cgroup_anon += 50 * kMiB;
      l515_after.cgroup_shmem += planned_shmem + 200 * kMiB;
      l515_after.cgroup_current += planned_total + real_extra;
      // Linux /proc/self/status RssShmem counts BOTH cuMemCreate(HOST) mapped K/V and cudaHostAlloc.
      l515_after.process_anon += 50 * kMiB;
      l515_after.process_shmem += planned_total + 200 * kMiB;
      l515_after.host_available -= planned_total + real_extra;

      plan::HostKeepProfile p515;
      check(plan::observe_first_session(&p515, l515_before, l515_after, planned_total, planned_mapped) &&
                p515.has_measurement && p515.cgroup_kernel_accounted && p515.measured_extra == real_extra,
            "Linux < 5.18 cgroup v2 with RssShmem covering mapped K/V detects accounting and measures exact extra");

      // Even when NVIDIA driver KReclaimable pool reuse keeps cgroup_current delta equal to shmem alone,
      // RssShmem covering full planned_total must still report exact real_extra (~250 MiB), not planned_mapped!
      os::HostMemory reuse_after = l515_after;
      reuse_after.cgroup_current = l515_before.cgroup_current + planned_shmem + real_extra;
      plan::HostKeepProfile p_reuse;
      check(plan::observe_first_session(&p_reuse, l515_before, reuse_after, planned_total, planned_mapped) &&
                p_reuse.has_measurement && p_reuse.measured_extra == real_extra,
            "RssShmem covering cuMemCreate(HOST) mapped K/V does not inflate measured_extra under driver pool reuse");

      // Lazy checkpoints / pageable K/V already budgeted in planned_total (6 GiB non-mapped): faulting 4 GiB of them
      // plus 200 MiB runtime during request execution stays within planned_total (21.2 GiB < 23 GiB) and must NOT
      // double-count the 4 GiB of planned lazy allocations into measured_extra!
      os::HostMemory lazy_peak = l515_before;
      lazy_peak.process_shmem += planned_mapped + 4 * kGiB;
      lazy_peak.process_anon += 200 * kMiB;
      lazy_peak.cgroup_shmem += 4 * kGiB;
      lazy_peak.cgroup_anon += 200 * kMiB;
      lazy_peak.cgroup_current += planned_mapped + 4 * kGiB + 200 * kMiB;
      plan::HostKeepProfile p_lazy;
      check(plan::observe_first_session(&p_lazy, l515_before, lazy_peak, planned_total, planned_mapped) &&
                p_lazy.has_measurement && p_lazy.measured_extra == 0,
            "lazy checkpoints and pageable K/V budgeted in planned_host_bytes are not double-counted into measured_extra");

      // Downward healing on clean completed first request: cached 2 GiB extra + 25,000 ppm heals down to 250 MiB +
      // 10,000 ppm when allow_decrease=true, while allow_decrease=false preserves cached values.
      plan::HostKeepProfile p_heal;
      p_heal.has_measurement = true;
      p_heal.measured_extra = 2 * kGiB;
      p_heal.pin_overhead_ppm = 25000;
      p_heal.cgroup_kernel_accounted = true;
      os::HostMemory heal_after = l515_after;
      heal_after.host_available = l515_before.host_available - planned_total - real_extra - (planned_total * 10) / 1000;
      check(!plan::observe_first_session(&p_heal, l515_before, heal_after, planned_total, planned_mapped, false) &&
                p_heal.measured_extra == 2 * kGiB && p_heal.pin_overhead_ppm == 25000,
            "allow_decrease=false does not lower cached host_keep before first request completes");
      check(plan::observe_first_session(&p_heal, l515_before, heal_after, planned_total, planned_mapped, true) &&
                p_heal.measured_extra == real_extra && p_heal.pin_overhead_ppm >= 9000 &&
                p_heal.pin_overhead_ppm <= 11000 && p_heal.cgroup_kernel_accounted,
            "allow_decrease=true heals measured_extra and pin_overhead_ppm downward on clean completed first request");

      // cgroup_kernel_accounted downward healing guard: warm driver pool (before.cgroup_kernel >= mapped / 2) must
      // NOT clear true when dk==0; cold pool (before.cgroup_kernel < mapped / 2) with dk==0 DOES clear it.
      os::HostMemory warm_before = cg_before;
      warm_before.cgroup_kernel = 10 * kGiB;  // >= mapped/2 (8.5 GiB)
      os::HostMemory warm_after = warm_before;
      warm_after.process_shmem += planned_total + real_extra;
      warm_after.cgroup_shmem += planned_shmem + real_extra;
      warm_after.cgroup_current += planned_shmem + real_extra;  // dk == 0 (driver pool reuse)
      plan::HostKeepProfile p_warm = p_heal;
      plan::observe_first_session(&p_warm, warm_before, warm_after, planned_total, planned_mapped, true);
      check(p_warm.cgroup_kernel_accounted,
            "warm NVIDIA driver pool (before.cgroup_kernel >= mapped/2) never falsely clears cgroup_kernel_accounted");
      os::HostMemory cold_before = cg_before;
      cold_before.cgroup_kernel = 512 * kMiB;  // < mapped/2 (8.5 GiB)
      os::HostMemory cold_after = cold_before;
      cold_after.process_shmem += planned_total + real_extra;
      cold_after.cgroup_shmem += planned_shmem + real_extra;
      cold_after.cgroup_current += planned_shmem + real_extra;  // dk == 0
      plan::HostKeepProfile p_cold = p_heal;
      check(plan::observe_first_session(&p_cold, cold_before, cold_after, planned_total, planned_mapped, true) &&
                !p_cold.cgroup_kernel_accounted,
            "cold cgroup with dk==0 heals stale cgroup_kernel_accounted back to false");
    }

    // Hybrid pinned + lazy pageable session where planned_in_proc > mapped (e.g. 2 GiB mapped + 6 GiB lazy pageable):
    // when mapped is counted in process counters and only part of the lazy pageable budget is faulted (e.g. 4.5 GiB,
    // so p_delta = 6.5 GiB lies in (planned_in_proc, planned_in_proc + mapped / 2)), measured_extra must stay 0 on
    // both Linux and Windows (never miscounting up to mapped / 2 as extra). Same for observe_open with hybrid weights.
    {
      constexpr uint64_t kMapped = 2 * kGiB;
      constexpr uint64_t kPageable = 6 * kGiB;
      constexpr uint64_t kTotal = kMapped + kPageable;  // 8 GiB, planned_in_proc (6 GiB) > mapped (2 GiB)
      constexpr uint64_t kFaulted = 4500 * kMiB;        // 2 + 4.5 = 6.5 GiB in (6 GiB, 7 GiB)

      os::HostMemory hyb_base = m128;
      os::HostMemory hyb_linux = hyb_base;
      hyb_linux.process_shmem += kMapped;
      hyb_linux.process_anon += kFaulted;
      hyb_linux.process_rss += kMapped + kFaulted;
      plan::HostKeepProfile p_hyb_linux;
      check(plan::observe_first_session(&p_hyb_linux, hyb_base, hyb_linux, kTotal, kMapped) &&
                p_hyb_linux.has_measurement && p_hyb_linux.measured_extra == 0,
            "hybrid planned_in_proc > mapped (Linux RssShmem) does not miscount mapped/2 into measured_extra");

      os::HostMemory hyb_win = hyb_base;
      hyb_win.process_anon += kMapped + kFaulted;
      hyb_win.process_rss += kMapped + kFaulted;
      plan::HostKeepProfile p_hyb_win;
      check(plan::observe_first_session(&p_hyb_win, hyb_base, hyb_win, kTotal, kMapped) &&
                p_hyb_win.has_measurement && p_hyb_win.measured_extra == 0,
            "hybrid planned_in_proc > mapped (Windows PrivateWS) does not miscount mapped/2 into measured_extra");

      os::HostMemory hyb_extra = hyb_base;
      hyb_extra.process_shmem += kMapped;
      hyb_extra.process_anon += kPageable + 250 * kMiB;
      hyb_extra.process_rss += kTotal + 250 * kMiB;
      plan::HostKeepProfile p_hyb_extra;
      check(plan::observe_first_session(&p_hyb_extra, hyb_base, hyb_extra, kTotal, kMapped) &&
                p_hyb_extra.measured_extra == 250 * kMiB,
            "hybrid planned_in_proc > mapped still measures real overshoot above total planned bytes");

      plan::HostKeepProfile p_hyb_open;
      plan::observe_open(&p_hyb_open, hyb_base, hyb_win, kMapped, kPageable);
      check(p_hyb_open.load_runtime_growth == 0,
            "hybrid observe_open with pageable > pinned does not miscount pinned/2 into load_runtime_growth");

      // GPU-only session (planned_host_bytes == 0) must not modify or heal down a cached profile.
      plan::HostKeepProfile p_gpu_only;
      p_gpu_only.has_measurement = true;
      p_gpu_only.measured_extra = 512 * kMiB;
      p_gpu_only.pin_overhead_ppm = 12000;
      p_gpu_only.cgroup_kernel_accounted = true;
      check(!plan::observe_first_session(&p_gpu_only, hyb_base, hyb_base, 0, 0, /*allow_decrease=*/true) &&
                p_gpu_only.measured_extra == 512 * kMiB && p_gpu_only.pin_overhead_ppm == 12000 &&
                p_gpu_only.cgroup_kernel_accounted,
            "observe_first_session ignores GPU-only session (planned_host_bytes == 0)");
    }

    // Atomic per-machine persistence round-trip, v2 key differentiation (driver + backend build), strict read/write
    // validation of corrupt/truncated/out-of-range files, concurrent writes, and cache opt-out checks.
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / ("flyx_hk_test_" + std::to_string(os::process_id()));
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    const std::string key = plan::host_keep_key("Linux 7.0.0-43-generic", "570.124.06", "cuda",
                                                "libflyx-cuda.so 100 200", "RTX 5060 Ti", cg_before);
    const std::string key_other_drv = plan::host_keep_key("Linux 7.0.0-43-generic", "580.00.01", "cuda",
                                                          "libflyx-cuda.so 100 200", "RTX 5060 Ti", cg_before);
    const std::string key_other_bld = plan::host_keep_key("Linux 7.0.0-43-generic", "570.124.06", "cuda",
                                                          "libflyx-cuda.so 100 201", "RTX 5060 Ti", cg_before);
    check(key.rfind("v2|", 0) == 0 && key != key_other_drv && key != key_other_bld,
          "v2 host_keep_key distinguishes driver version and backend build");
    check(plan::host_keep_cache_enabled(tmp_dir.string(), "") &&
              plan::host_keep_cache_enabled(tmp_dir.string(), "strata_profile=auto") &&
              plan::host_keep_cache_enabled(tmp_dir.string(), "strata_profile=off,strata_profile=auto") &&
              !plan::host_keep_cache_enabled(tmp_dir.string(), "strata_profile=off") &&
              !plan::host_keep_cache_enabled(tmp_dir.string(), "STRATA_PROFILE=OFF") &&
              !plan::host_keep_cache_enabled(tmp_dir.string(), "expert_direct=1, strata_profile=nocache") &&
              !plan::host_keep_cache_enabled(tmp_dir.string(), "strata_profile=auto,strata_profile=nocache") &&
              !plan::host_keep_cache_enabled("", ""),
          "host_keep_cache_enabled honors empty/off dir, case-insensitive strata_profile=off|nocache, and last-wins");
    check(plan::write_host_keep(tmp_dir.string(), key, measured, m128.host_total / 2),
          "write_host_keep writes atomically");
    int file_count = 0;
    for (const auto& entry : std::filesystem::directory_iterator(tmp_dir, ec)) {
      (void)entry;
      ++file_count;
    }
    check(file_count == 1, "write_host_keep leaves no stray temp files beside the record");
    const auto reloaded = plan::read_host_keep(tmp_dir.string(), key, m128.host_total / 2);
    check(reloaded.has_value() && reloaded->has_measurement && reloaded->measured_extra == measured.measured_extra &&
              reloaded->pin_overhead_ppm == measured.pin_overhead_ppm &&
              reloaded->cgroup_kernel_accounted == measured.cgroup_kernel_accounted,
          "read_host_keep round-trips measured_extra, pin_overhead_ppm, and cgroup_kernel_accounted");

    // Out-of-range write rejected; corrupt/truncated/out-of-range files on disk rejected by read_host_keep.
    plan::HostKeepProfile insane = measured;
    insane.measured_extra = 20 * kGiB;
    check(!plan::write_host_keep(tmp_dir.string(), key, insane, 8 * kGiB),
          "write_host_keep refuses out-of-range measured_extra");
    const std::filesystem::path rec_path = os::to_path(plan::host_keep_path(tmp_dir.string(), key));
    auto write_raw = [&](const std::string& content) {
      std::ofstream out(rec_path, std::ios::binary | std::ios::trunc);
      out << content;
    };
    write_raw(key + "\nmeasured_extra=12345\n");  // truncated: missing ppm & cg
    check(!plan::read_host_keep(tmp_dir.string(), key, 8 * kGiB).has_value(),
          "read_host_keep rejects truncated record missing required fields");
    write_raw(key + "\nmeasured_extra=12345\npin_overhead_ppm=100\ncgroup_kernel_accounted=0\ngarbage\n");
    check(!plan::read_host_keep(tmp_dir.string(), key, 8 * kGiB).has_value(),
          "read_host_keep rejects record containing malformed line");
    write_raw(key + "\nmeasured_extra=12345\npin_overhead_ppm=999999\ncgroup_kernel_accounted=0\n");
    check(!plan::read_host_keep(tmp_dir.string(), key, 8 * kGiB).has_value(),
          "read_host_keep rejects out-of-range pin_overhead_ppm");
    write_raw(key + "\nmeasured_extra=12345\npin_overhead_ppm=100\ncgroup_kernel_accounted=2\n");
    check(!plan::read_host_keep(tmp_dir.string(), key, 8 * kGiB).has_value(),
          "read_host_keep rejects cgroup_kernel_accounted outside {0, 1}");
    write_raw(key + "\nmeasured_extra=" + std::to_string(10 * kGiB) +
              "\npin_overhead_ppm=100\ncgroup_kernel_accounted=0\n");
    check(!plan::read_host_keep(tmp_dir.string(), key, 8 * kGiB).has_value(),
          "read_host_keep rejects measured_extra above max_measured_extra");
    {
      std::string oversize = key + "\nmeasured_extra=12345\npin_overhead_ppm=100\ncgroup_kernel_accounted=0\n";
      oversize.append((64u << 10) + 16, '\n');
      write_raw(oversize);
      check(!plan::read_host_keep(tmp_dir.string(), key, 8 * kGiB).has_value(),
            "read_host_keep rejects oversize file (> 64 KiB)");
    }

    // Concurrent writers leave a valid record and zero stray staging files, and leave any pre-existing .part alone.
    {
      auto fixed_part = rec_path;
      fixed_part += ".part";
      {
        std::ofstream pf(fixed_part, std::ios::binary | std::ios::trunc);
        pf << "sentinel";
      }
      std::filesystem::permissions(fixed_part,
                                   std::filesystem::perms::owner_read | std::filesystem::perms::group_read |
                                       std::filesystem::perms::others_read,
                                   std::filesystem::perm_options::replace, ec);
      std::vector<std::thread> writers;
      for (int t = 0; t < 4; ++t) {
        writers.emplace_back([&, t]() {
          for (int iter = 0; iter < 15; ++iter) {
            plan::HostKeepProfile p = measured;
            p.measured_extra = uint64_t(t * 100 + iter + 1) * kMiB;
            plan::write_host_keep(tmp_dir.string(), key, p, 8 * kGiB);
          }
        });
      }
      for (auto& w : writers) w.join();
      int after_files = 0;
      for (const auto& entry : std::filesystem::directory_iterator(tmp_dir, ec)) {
        (void)entry;
        ++after_files;
      }
      std::string part_text;
      {
        std::ifstream pf(fixed_part, std::ios::binary);
        std::getline(pf, part_text);
      }
      std::filesystem::permissions(fixed_part, std::filesystem::perms::owner_all,
                                   std::filesystem::perm_options::replace, ec);
      std::filesystem::remove(fixed_part, ec);
      const auto final_rec = plan::read_host_keep(tmp_dir.string(), key, 8 * kGiB);
      check(after_files == 2 && part_text == "sentinel" && final_rec.has_value() && final_rec->has_measurement,
            "concurrent write_host_keep leaves one valid record, zero temp files, and read-only .part untouched");
    }
    // Non-ASCII nested missing directory round-trips cleanly via write_file_atomic.
    {
      const std::filesystem::path uni_root =
          std::filesystem::temp_directory_path() / std::u8string(u8"flyx_host_keep_测试_日本語");
      const std::filesystem::path uni_dir = uni_root / std::u8string(u8"子目录");
      std::filesystem::remove_all(uni_root, ec);
      const std::string uni_utf8 = os::from_path(uni_dir);
      check(plan::write_host_keep(uni_utf8, key, measured, m128.host_total / 2),
            "write_host_keep creates missing nested non-ASCII directory");
      const auto uni_rec = plan::read_host_keep(uni_utf8, key, m128.host_total / 2);
      check(uni_rec.has_value() && uni_rec->measured_extra == measured.measured_extra &&
                uni_rec->pin_overhead_ppm == measured.pin_overhead_ppm &&
                uni_rec->cgroup_kernel_accounted == measured.cgroup_kernel_accounted,
            "read_host_keep reads back record from non-ASCII directory");
      std::filesystem::remove_all(uni_root, ec);
    }
    std::filesystem::remove_all(tmp_dir, ec);
  }

  // seq_size() failure must fail plan::account() with the backend's error instead of succeeding with session_bytes == 0,
  // and distinguish FLYX_ERR_OOM from generic non-OOM failures.
  {
    flyx_backend_api api_fail = fake();
    api_fail.seq_size = [](flyx_bmodel*, const flyx_seq_layout*, flyx_seq_size*) -> int { return FLYX_ERR_OOM; };
    api_fail.last_error = []() -> const char* { return "sizing the round graphs: out of GPU memory"; };
    ResourceLedger ledger;
    plan::Budget b;
    std::string err;
    int ctx = 8192;
    const bool ok = plan::account(&api_fail, nullptr, false, false, &ctx, 4096, kGpuOnly, &ledger, &b, &err);
    check(!ok && b.oom && err.find("sizing the round graphs") != std::string::npos,
          "seq_size OOM fails plan::account with b.oom=true and backend error: " + err);
    api_fail.seq_size = [](flyx_bmodel*, const flyx_seq_layout*, flyx_seq_size*) -> int { return -1; };
    api_fail.last_error = []() -> const char* { return "unsupported layout"; };
    err.clear();
    const bool ok2 = plan::account(&api_fail, nullptr, false, false, &ctx, 4096, kGpuOnly, &ledger, &b, &err);
    check(!ok2 && !b.oom && err.find("unsupported layout") != std::string::npos,
          "seq_size non-OOM fails plan::account with b.oom=false: " + err);
  }

  // fit_second_session() must preserve non-1024-aligned device_positions (e.g. 512-token VMM granularity -> 1536)
  // rather than truncating min_device_positions / pair.gpu down to 1024.
  {
    flyx_backend_api api_vmm = fake();
    api_vmm.seq_size = [](flyx_bmodel*, const flyx_seq_layout* l, flyx_seq_size* out) -> int {
      // 512-token VMM rounding, 16 copies of 160 MiB each (at 64K): 1 session fits 1536 dev + 16 dev copies (3.6 GiB),
      // 2 sessions have 2.55 GiB/session so preserving dev=1536 requires moving 11 copies to host (<= 2.55 GiB).
      const int dev = (std::min(l->device_positions, l->max_ctx) / 512) * 512;
      const int host_c = std::min(l->copy_host, kCopies);
      const int dev_c = kCopies - host_c + std::min(host_c, 2);
      out->device = kGiB + uint64_t(dev) * 64 * 1024 + uint64_t(dev_c) * 160 * kMiB;
      out->host = uint64_t(l->max_ctx - dev) * 64 * 1024 + uint64_t(host_c) * 160 * kMiB;
      out->device_positions = dev;
      out->strata_from = dev;
      out->copies = kCopies;
      return 0;
    };
    ResourceLedger ledger;
    plan::Budget b;
    std::string err;
    int ctx = 65536;
    plan::KvTiers tiers{1536, int64_t(64 * kGiB)};
    tiers.method = FLYX_KV_AUTO;
    const bool ok = plan::account(&api_vmm, nullptr, false, false, &ctx, 0, tiers, &ledger, &b, &err);
    check(ok && b.layout.device_positions == 1536 && b.layout.copy_host == 0,
          "non-1024-aligned --kv-gpu 1536 keeps 1536 device positions (" + std::to_string(b.layout.device_positions) +
              ")");
    plan::fit_second_session(&api_vmm, nullptr, tiers, ledger, &b);
    check(b.layout.device_positions == 1536 && b.layout.copy_host > 0 && b.session_bytes <= ledger.available() / 2,
          "fit_second_session preserves non-1024-aligned device_positions=1536 via copy_host=" +
              std::to_string(b.layout.copy_host) + ", dev=" + std::to_string(b.layout.device_positions));
  }

  // Explicit --vram-reserve and --ram-reserve overrides: 0 lets a dedicated host use all available VRAM/RAM.
  {
    ResourceLedger ledger_auto, ledger_zero, ledger_big;
    plan::Budget b_auto, b_zero, b_big;
    std::string err;
    int ctx_auto = 8192, ctx_zero = 8192, ctx_big = 8192;
    plan::KvTiers t_auto = kGpuOnly;
    plan::KvTiers t_zero = kGpuOnly;
    t_zero.vram_reserve = 0;
    plan::KvTiers t_big = kGpuOnly;
    t_big.vram_reserve = int64_t(2 * kGiB);
    check(plan::account(&api, nullptr, false, false, &ctx_auto, 4096, t_auto, &ledger_auto, &b_auto, &err),
          "auto vram_reserve accounts: " + err);
    check(plan::account(&api, nullptr, false, false, &ctx_zero, 4096, t_zero, &ledger_zero, &b_zero, &err),
          "zero vram_reserve accounts: " + err);
    check(plan::account(&api, nullptr, false, false, &ctx_big, 4096, t_big, &ledger_big, &b_big, &err),
          "explicit 2 GiB vram_reserve accounts: " + err);
    check(ledger_zero.budget() == 16 * kGiB && ledger_zero.budget() > ledger_auto.budget(),
          "vram_reserve=0 unlocks full device VRAM (" + std::to_string(ledger_zero.budget()) + " > " +
              std::to_string(ledger_auto.budget()) + ")");
    check(ledger_big.budget() == 14 * kGiB && ledger_big.budget() < ledger_auto.budget(),
          "explicit vram_reserve=2 GiB reserves exactly 2 GiB (" + std::to_string(ledger_big.budget()) + ")");
  }
  {
    // Platform VRAM floor (min_vram_reserve, e.g. native Windows 256 MiB WDDM pieces floor) clamps lower overrides.
    const uint64_t floor = 256 * kMiB;
    check(plan::effective_device_reserve(16 * kGiB, false, 0, 0) == 0,
          "effective_device_reserve honors 0 when min_floor=0 (Linux)");
    check(plan::effective_device_reserve(16 * kGiB, false, 0, floor) == floor,
          "effective_device_reserve clamps 0 to 256 MiB floor");
    check(plan::effective_device_reserve(16 * kGiB, false, int64_t(100 * kMiB), floor) == floor,
          "effective_device_reserve clamps 100 MiB to 256 MiB floor");
    check(plan::effective_device_reserve(16 * kGiB, false, int64_t(512 * kMiB), floor) == 512 * kMiB,
          "effective_device_reserve preserves 512 MiB above 256 MiB floor");
    ResourceLedger l_zero, l_small, l_above;
    plan::Budget b_zero, b_small, b_above;
    std::string err;
    int c0 = 8192, c1 = 8192, c2 = 8192;
    plan::KvTiers t_zero = kGpuOnly;
    t_zero.vram_reserve = 0;
    t_zero.min_vram_reserve = floor;
    plan::KvTiers t_small = kGpuOnly;
    t_small.vram_reserve = int64_t(100 * kMiB);
    t_small.min_vram_reserve = floor;
    plan::KvTiers t_above = kGpuOnly;
    t_above.vram_reserve = int64_t(512 * kMiB);
    t_above.min_vram_reserve = floor;
    check(plan::account(&api, nullptr, false, false, &c0, 4096, t_zero, &l_zero, &b_zero, &err) &&
              l_zero.budget() == 16 * kGiB - floor && b_zero.device_reserve == floor,
          "min_vram_reserve=256 MiB clamps vram_reserve=0 in account()");
    check(plan::account(&api, nullptr, false, false, &c1, 4096, t_small, &l_small, &b_small, &err) &&
              l_small.budget() == 16 * kGiB - floor && b_small.device_reserve == floor,
          "min_vram_reserve=256 MiB clamps vram_reserve=100 MiB in account()");
    check(plan::account(&api, nullptr, false, false, &c2, 4096, t_above, &l_above, &b_above, &err) &&
              l_above.budget() == 16 * kGiB - 512 * kMiB && b_above.device_reserve == 512 * kMiB,
          "min_vram_reserve=256 MiB preserves vram_reserve=512 MiB in account()");

    // Backend-reported flyx_memory_info::reserve_floor enforces the floor even when KvTiers::min_vram_reserve is 0.
    flyx_backend_api api_floor = fake();
    api_floor.memory = [](flyx_bmodel* bm, flyx_memory_info* out) -> int {
      const int rc = memory(bm, out);
      out->reserve_floor = 256 * kMiB;
      return rc;
    };
    ResourceLedger l_be;
    plan::Budget b_be;
    int c_be = 8192;
    plan::KvTiers t_be = kGpuOnly;
    t_be.vram_reserve = 0;
    check(plan::account(&api_floor, nullptr, false, false, &c_be, 4096, t_be, &l_be, &b_be, &err) &&
              l_be.budget() == 16 * kGiB - floor && b_be.device_reserve == floor,
          "backend flyx_memory_info::reserve_floor clamps vram_reserve=0 and reports b.device_reserve");
  }
  {
    // Auto host RAM budget (--kv-ram auto) honors --ram-reserve: 0 >= auto > large explicit reserve.
    ResourceLedger l0, l1, l2;
    plan::Budget b0, b1, b2;
    std::string err;
    int c0 = 65536, c1 = 65536, c2 = 65536;
    plan::KvTiers t_zero{-1, -1};
    t_zero.ram_reserve = 0;
    plan::KvTiers t_auto{-1, -1};
    plan::KvTiers t_large{-1, -1};
    t_large.ram_reserve = int64_t(4 * kGiB);
    check(plan::account(&api, nullptr, false, false, &c0, 0, t_zero, &l0, &b0, &err), "ram_reserve=0: " + err);
    check(plan::account(&api, nullptr, false, false, &c1, 0, t_auto, &l1, &b1, &err), "ram_reserve=auto: " + err);
    check(plan::account(&api, nullptr, false, false, &c2, 0, t_large, &l2, &b2, &err), "ram_reserve=4GiB: " + err);
    check(b0.host_budget == 32 * kGiB && b1.host_budget == 32 * kGiB - 48 * kMiB && b2.host_budget == 28 * kGiB,
          "injected host memory gives exact deterministic host_budget for ram_reserve=0/auto/4GiB (" +
              std::to_string(b0.host_budget) + ", " + std::to_string(b1.host_budget) + ", " +
              std::to_string(b2.host_budget) + ")");

    // Nested 8 GiB tight host with 1.5 GiB CMA and 256 MiB /proc/zoneinfo watermark headroom.
    {
      const os::ScopedHostMemoryForTest tight_8g([] {
        os::HostMemory m;
        m.total = m.host_total = 8 * kGiB;
        m.available = m.host_available = 6 * kGiB;
        m.cma_free = 1536 * kMiB;
        m.min_free = 64 * kMiB;
        m.watermark_headroom = 256 * kMiB;
        m.process_rss = 192 * kMiB;
        m.process_anon = 128 * kMiB;
        m.process_file = 64 * kMiB;
        return m;
      });
      const auto sm = os::system_memory();
      ResourceLedger lt0, lt1;
      plan::Budget bt0, bt1;
      int ct0 = 65536, ct1 = 65536;
      check(sm.total == 8 * kGiB && sm.available == 6 * kGiB &&
                plan::account(&api, nullptr, false, false, &ct0, 0, t_zero, &lt0, &bt0, &err) &&
                plan::account(&api, nullptr, false, false, &ct1, 0, t_auto, &lt1, &bt1, &err) &&
                bt0.host_budget == 6 * kGiB - 1536 * kMiB &&
                bt1.host_budget == 6 * kGiB - 1536 * kMiB - (256 * kMiB + 64 * kMiB),
            "8 GiB tight-host override applies CMA and zoneinfo watermark headroom deterministically");
    }
    check(os::system_memory().total == 64 * kGiB,
          "ScopedHostMemoryForTest restores outer host memory override on scope exit");
  }
  {
    // Without per-process accounting (Linux), ~0.65 GiB of CUDA context is not misreported as closable other apps.
    const flyx_memory_info linux_ctx{0, 0, 16 * kGiB - 650 * kMiB, 16 * kGiB, 0};
    const flyx_memory_info linux_other{0, 0, 16 * kGiB - 1500 * kMiB, 16 * kGiB, 0};
    const flyx_memory_info win_other{10 * kGiB, 0, 16 * kGiB - 10 * kGiB - 500 * kMiB - 512 * kMiB, 16 * kGiB,
                                     10 * kGiB + 500 * kMiB};
    check(!plan::closable(plan::held_of(linux_ctx)),
          "0.65 GiB without process accounting is not blamed on other apps");
    check(plan::closable(plan::held_of(linux_other)),
          "1.5 GiB without process accounting is reported as other apps");
    check(plan::closable(plan::held_of(win_other)),
          "0.5 GiB with process accounting is reported as other apps");
  }

  return flyx::test::finish("budget_test");
}
