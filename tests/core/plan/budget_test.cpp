// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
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
#include "core/exec/budget.h"
#include "core/plan/budget.h"
#include "core/plan/host_keep.h"
#include "flyx/kv_storage.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

constexpr uint64_t kMiB = 1ull << 20, kGiB = 1ull << 30;

void check_request_plans() {
  const plan::SessionPlan full{{8192, 3200, FLYX_KV_AUTO, 3, 2, FLYX_STRATA_INHERIT}, {9000, 8000, 3200, 4000, 4, 6000}};
  flyx_backend_api api{};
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
  api.seq_size = [](flyx_bmodel*, const flyx_seq_layout*, flyx_seq_size* out) {
    *out = {1000, 7000, 3200, 4000, 4, 5000};
    return 0;
  };
  auto fits = [&](uint64_t pageable) {
    return plan::plan_for_capacity(&api, nullptr, full, 4096, 9000, 8000, pageable).layout.max_ctx == 4096;
  };
  check(!fits(1999) && fits(2000), "only the unmapped part of a short session needs pageable room");
  api.seq_size = [](flyx_bmodel*, const flyx_seq_layout*, flyx_seq_size*) { return -1; };
  check(!fits(8000), "failed sizing keeps the verified full layout");
  ResourceLedger unbounded;
  std::string err;
  auto last = unbounded.reserve("session", "1", UINT64_MAX, &err);
  check(last && !unbounded.reserve("session", "2", 1, &err) && unbounded.used() == UINT64_MAX,
        "even an unknown device budget cannot overflow its byte count");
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

  auto wide = plain27;
  flyx_state first{};
  first.kind = FLYX_STATE_KV;
  first.layers = 1;
  first.n_kv = 2;
  first.head_dim = 512;
  wide.insert(wide.begin(), first);
  check(plan::copy_position_bytes(desc_of({first}), 2) == 0 && plan::copy_position_bytes(desc_of(wide), 3) == 864 &&
            plan::copy_position_bytes(desc_of(ink), 5) == 0,
        "a wide head (512) has no copy, which lays out 256 at most, and leaves the first eligible cache in charge");
}

// Gemma 4 31B's caches as its description gives them (one global layer of 4 KV heads of 512 per five sliding ones of
// 16 KV heads of 256, a ring of 1,024), and, with its assistant, the kv-shared MTP block whose 2 layers read the last
// global and the last sliding cache (blocks first_layer + 2 i: attention, + 1: MLP).
struct Gemma4Desc {
  std::vector<flyx_state> states;
  std::vector<flyx_block> blocks;
  int last_global = -1, last_sliding = -1;
  flyx_model_desc desc() const {
    flyx_model_desc d{};
    d.n_states = int32_t(states.size());
    d.states = states.data();
    d.n_blocks = int32_t(blocks.size());
    d.blocks = blocks.data();
    return d;
  }
};

Gemma4Desc gemma4_31b(bool assistant) {
  Gemma4Desc g;
  for (int l = 0; l < 12; ++l) {
    const bool global = l % 6 == 5;
    flyx_state s{};
    s.kind = FLYX_STATE_KV, s.layers = 1;
    s.n_kv = global ? 4 : 16, s.head_dim = global ? 512 : 256, s.window = global ? 0 : 1024;
    g.states.push_back(s);
    flyx_block b{};
    b.kind = FLYX_BLOCK_ATTN;
    b.attn.kv = l;
    b.attn.head_dim = s.head_dim;
    b.attn.window = s.window;
    g.blocks.push_back(b);
    (global ? g.last_global : g.last_sliding) = l;
  }
  if (assistant) {
    flyx_block head{};
    head.kind = FLYX_BLOCK_KV_SHARED_MTP;
    head.kv_shared_mtp.layers = 2;
    head.kv_shared_mtp.first_layer = int32_t(g.blocks.size()) + 1;
    g.blocks.push_back(head);
    for (const int kv : {g.last_sliding, g.last_global}) {
      flyx_block a{};
      a.kind = FLYX_BLOCK_ATTN;
      a.attn.kv = kv;
      a.attn.kv_shared = 1;
      a.attn.head_dim = g.states[size_t(kv)].head_dim;
      g.blocks.push_back(a);
      flyx_block mlp{};
      mlp.kind = FLYX_BLOCK_MLP;
      g.blocks.push_back(mlp);
    }
  }
  return g;
}

// The rule the backend places a cache in tiers by and the core prices it by (kv_storage::tier_candidate): what keeps a
// cache on the device is a drafter reading it apart from the pass, never the width of its heads.
void check_tier_candidates() {
  static_assert(kv_storage::tier_candidate(1, false, 0, false, false), "a target's full-context cache: a candidate");
  static_assert(!kv_storage::tier_candidate(1, false, 0, false, true), "one a drafter reads: none");
  static_assert(!kv_storage::tier_candidate(1, true, 0, false, false), "a drafter's own cache: none");
  static_assert(!kv_storage::tier_candidate(1, false, 1024, false, false), "a sliding window's ring: none");
  static_assert(!kv_storage::tier_candidate(1, false, 0, true, false), "a QSA layer's indexed cache: none");
  static_assert(!kv_storage::tier_candidate(2, false, 0, false, false), "a cache of several layers: none");

  const Gemma4Desc plain = gemma4_31b(false), drafted = gemma4_31b(true);
  const flyx_model_desc pd = plain.desc(), dd = drafted.desc();
  check(plan::tier_candidate_state(pd, plain.last_global) && plan::tier_candidate_state(pd, 5),
        "Gemma 4 alone: its global caches of head dim 512 are candidates for tiers in host memory");
  check(!plan::drafter_reads_state(pd, plain.last_global) && plan::drafter_reads_state(dd, drafted.last_global) &&
            plan::drafter_reads_state(dd, drafted.last_sliding),
        "its assistant's layers read the last global and the last sliding cache, nothing reads them without it");
  check(!plan::tier_candidate_state(dd, drafted.last_global) && plan::tier_candidate_state(dd, 5),
        "beside its assistant the global cache the assistant reads stays on the device; the other global one does not");
  check(!plan::tier_candidate_state(pd, plain.last_sliding) && !plan::tier_candidate_state(dd, drafted.last_sliding),
        "a sliding layer's ring is never in tiers");
  check(plan::copy_position_bytes(pd, 2) == 0 && plan::copy_position_bytes(dd, 2) == 0,
        "no copy of Gemma 4's caches: the low-bit copy lays out heads of 256 at most");

  // The same rule at the width a copy takes: a drafter reading a 256-wide cache keeps it out of tiers and off the
  // copy's price, and the next candidate prices the copy.
  std::vector<flyx_state> st = states_27b(false);
  std::vector<flyx_block> blocks;
  for (int i = 0; i < int(st.size()); ++i) {
    if (st[size_t(i)].kind != FLYX_STATE_KV) continue;
    flyx_block a{};
    a.kind = FLYX_BLOCK_ATTN;
    a.attn.kv = i;
    blocks.push_back(a);
  }
  flyx_block head{};
  head.kind = FLYX_BLOCK_KV_SHARED_MTP;
  head.kv_shared_mtp.layers = 1;
  head.kv_shared_mtp.first_layer = int32_t(blocks.size()) + 1;
  blocks.push_back(head);
  flyx_block reader{};
  reader.kind = FLYX_BLOCK_ATTN;
  reader.attn.kv = 3;  // the first full-attention layer's cache
  reader.attn.kv_shared = 1;
  blocks.push_back(reader);
  flyx_block mlp{};
  mlp.kind = FLYX_BLOCK_MLP;
  blocks.push_back(mlp);
  flyx_model_desc d27 = desc_of(st);
  d27.n_blocks = int32_t(blocks.size());
  d27.blocks = blocks.data();
  check(!plan::tier_candidate_state(d27, 3) && plan::tier_candidate_state(d27, 7) &&
            plan::copy_position_bytes(d27, 2) == 544,
        "Qwen3.8-27B with a drafter reading its first cache: that cache stays on the device, the next one prices the "
        "copy (544 bytes a position at 2 bits)");
  blocks[0].attn.has_indexer = 1;  // the first cache's own attention keeps an indexer (a QSA layer's)
  d27.blocks = blocks.data();
  check(!plan::tier_candidate_state(d27, 3), "an indexed cache is no candidate either");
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
  check_request_plans();
  check_copy_bytes();
  check_tier_candidates();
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
    check(plan::kv_host_budget(m128, -1, 0, -1, cold).total == m128.host_available - expected_cold &&
              plan::kv_host_budget(m128, -1, 0, -1, cold).total > m128.host_available - 8 * kGiB,
          "roomy 128 GiB host does not shorten context with a 1/16 RAM fraction");

    // Linux 7.0 CmaFree is counted inside MemAvailable but unclaimable by pinned K/V allocations.
    os::HostMemory m_cma = m32;
    m_cma.cma_free = 3 * kGiB;
    check(plan::host_pinnable_available(m_cma, cold) == m32.host_available - 3 * kGiB &&
              plan::kv_host_budget(m_cma, -1, 0, -1, cold).total == m32.host_available - 3 * kGiB - expected_cold,
          "CmaFree is excluded from pinnable host memory");
    check(plan::ple_host_room(m_cma, 0, -1, cold) == m32.host_available - 3 * kGiB - expected_cold,
          "the pinnable ceiling also limits PLE tables");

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
      check(plan::ple_host_room(warm, 0, -1, p_warm) == 6 * kGiB - keep,
            "warm driver pool: pageable PLE host room stays capped by pageable headroom");
      check(plan::ple_host_room(warm, kGiB, 0, p_warm) == 5 * kGiB,
            "an explicit zero reserve still leaves previously reserved bytes untouched");
      check(plan::ple_host_room({}, 0, -1) == 0, "unknown host memory cannot admit a PLE table");

      // Reusing 6 GiB from an 18 GiB warm driver pool keeps cgroup_kernel flat while reducing cgroup_kernel_reclaimable
      // by 6 GiB (live kernel grows by 6 GiB); observe_open still detects cgroup_kernel_accounted.
      os::HostMemory after_reuse = warm;
      after_reuse.cgroup_kernel_reclaimable -= 6 * kGiB;
      after_reuse.cgroup_pinnable_available -= 6 * kGiB;
      after_reuse.host_available -= 6 * kGiB;
      plan::HostKeepProfile cold_detect;
      check(plan::observe_open(&cold_detect, warm, after_reuse, 6 * kGiB, 0) && cold_detect.cgroup_kernel_accounted,
            "warm driver pool: observe_open detects cgroup_kernel_accounted when cuMemCreate reuses pool in place");

      const auto budget = plan::kv_host_budget(warm, -1, 0, -1, p_warm);
      const auto cpu = plan::kv_host_budget(warm, 0, 0, -1, p_warm);
      const auto fixed = plan::kv_host_budget(warm, 5 * kGiB, 0, -1, p_warm);
      check(budget.total == 24 * kGiB - keep && budget.pageable == 6 * kGiB - keep,
            "only pinned memory can reuse the warm driver pool");
      check(cpu.total == budget.pageable && cpu.pageable == cpu.total, "no K/V offload uses the pageable cap");
      check(fixed.total == 5 * kGiB && fixed.pageable == fixed.total, "an explicit cap applies to both budgets");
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
    const uint64_t cg_budget = plan::kv_host_budget(cg_before, -1, 0, -1, measured).total;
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
              !plan::host_keep_cache_enabled(tmp_dir.string(), "fusion=0, strata_profile=nocache") &&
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

  {
    // Platform VRAM floor (e.g. native Windows 256 MiB WDDM pieces floor) clamps lower overrides.
    const uint64_t floor = 256 * kMiB;
    check(plan::effective_device_reserve(16 * kGiB, false, 0, 0) == 0,
          "effective_device_reserve honors 0 when min_floor=0 (Linux)");
    check(plan::effective_device_reserve(16 * kGiB, false, 0, floor) == floor,
          "effective_device_reserve clamps 0 to 256 MiB floor");
    check(plan::effective_device_reserve(16 * kGiB, false, int64_t(100 * kMiB), floor) == floor,
          "effective_device_reserve clamps 100 MiB to 256 MiB floor");
    check(plan::effective_device_reserve(16 * kGiB, false, int64_t(512 * kMiB), floor) == 512 * kMiB,
          "effective_device_reserve preserves 512 MiB above 256 MiB floor");
  }
  {
    // Auto host RAM budget (--kv-ram auto) honors --ram-reserve: 0 >= auto > large explicit reserve.
    const auto host = os::host_memory();
    check(plan::host_room_for(host, 0, 0, {}, true) == 32 * kGiB &&
              plan::host_room_for(host, 0, -1, {}, true) == 32 * kGiB - 48 * kMiB &&
              plan::host_room_for(host, 0, 4 * kGiB, {}, true) == 28 * kGiB,
          "explicit and automatic host reserves use the injected memory report");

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
      const auto sm = os::host_memory();
      check(sm.total == 8 * kGiB && sm.available == 6 * kGiB &&
                plan::host_room_for(sm, 0, 0, {}, true) == 6 * kGiB - 1536 * kMiB &&
                plan::host_room_for(sm, 0, -1, {}, true) == 6 * kGiB - 1536 * kMiB - (256 * kMiB + 64 * kMiB),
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
