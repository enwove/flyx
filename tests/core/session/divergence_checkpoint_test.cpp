// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit + e2e cpu_ref verification and benchmark for:
// 1. DivergenceTable: bounded LRU, reverse scan for last occurrence, expiration, zero-overhead empty check.
// 2. CkptValueStats: Bayesian smoothed per-kind hit-rate estimation and online adaptation.
// 3. SnapshotStore: value-aware eviction, lineage/parent safety, atomic staging, and disk bit-flip integrity check.
// 4. Multi-step coding-agent simulation on tiny.flyx (cpu_ref): signature learning on step 2, dynamic cut
//    placement, steps 3..N resuming right at the divergence point, Gate 4 bit-identical tokens (greedy + sampled),
//    and exact re-prefilled token + wall-time measurements WITH vs WITHOUT divergence signatures.
// 5. Alignment / recurrent-model edge cases (align=32 with prefill_snapshot, checkpoint_floor, short trailing edit).
// 6. Session in-memory value-aware checkpoint eviction and parked-session SnapshotStore divergence preservation.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "core/session/ckpt_value.h"
#include "core/session/divergence.h"
#include "core/session/prefix_cache.h"
#include "core/session/session.h"
#include "core/session/store.h"
#include "tests/common/check.h"

extern "C" void flyx_test_delegate(const flyx_backend_api*);

struct flyx_seq {
  int pos = 0;
  std::vector<int32_t> rows;
  int load_calls = 0;
};

namespace {

using namespace flyx;
using flyx::test::check;

// ---- 1. DivergenceTable unit tests ---------------------------------------------------------------
void test_divergence_table() {
  DivergenceTable dt;
  check(dt.empty() && dt.size() == 0, "DivergenceTable starts empty");
  dt.advance_turn();
  check(dt.empty(), "advance_turn on empty table stays empty");

  const int32_t s1[4] = {10, 11, 12, 13};
  const int32_t s2[4] = {20, 21, 22, 23};
  const int32_t s3[4] = {30, 31, 32, 33};
  const int32_t s4[4] = {40, 41, 42, 43};
  const int32_t s5[4] = {50, 51, 52, 53};

  dt.record(s1);
  dt.record(s2);
  dt.record(s3);
  dt.record(s4);
  check(!dt.empty() && dt.size() == DivergenceTable::kMaxEntries, "DivergenceTable holds up to kMaxEntries");

  // Touch s1 so s2 becomes the least-recently-diverged entry; inserting s5 must evict s2, not s1.
  dt.advance_turn();
  dt.record(s1);
  dt.record(s5);
  check(dt.size() == DivergenceTable::kMaxEntries, "DivergenceTable stays bounded at kMaxEntries");
  check(dt.contains(s1) && !dt.contains(s2) && dt.contains(s3) && dt.contains(s4) && dt.contains(s5),
        "DivergenceTable LRU evicts least-recently-used signature while preserving refreshed entry");

  // Reverse scan must return the LAST occurrence in (after, end), ignoring earlier quotes and <= after.
  std::vector<int32_t> prompt(200, 1);
  // Place s1 at pos 10 (<= after=20), pos 50 (earlier quote), and pos 150 (live trailing block).
  for (int i = 0; i < 4; ++i) {
    prompt[10 + i] = s1[i];
    prompt[50 + i] = s1[i];
    prompt[150 + i] = s1[i];
    prompt[120 + i] = s5[i];
  }
  const auto matches = dt.find_last_matches(prompt, /*after=*/20, /*end=*/200);
  check(matches == std::vector<int>({120, 150}),
        "find_last_matches returns sorted last occurrence of each active signature strictly past after");

  // Matches strictly at or before `after` are ignored.
  const auto after_last = dt.find_last_matches(prompt, /*after=*/150, /*end=*/200);
  check(after_last.empty(), "find_last_matches skips occurrences at or before `after`");

  // Clean idle expiration after kMaxIdleTurns turns without divergence.
  for (uint64_t t = 0; t <= DivergenceTable::kMaxIdleTurns + 2; ++t) dt.advance_turn();
  check(dt.empty() && dt.size() == 0, "DivergenceTable expires idle signatures cleanly");
}

// ---- 2. CkptValueStats unit tests ----------------------------------------------------------------
void test_ckpt_value_stats() {
  CkptValueStats stats;
  check(stats.hit_rate(CkptKind::kSystem) > stats.hit_rate(CkptKind::kMessage) &&
            stats.hit_rate(CkptKind::kDivergence) > stats.hit_rate(CkptKind::kPromptEnd),
        "Bayesian priors favor system and divergence checkpoints over prompt-end before observations");

  // Observe 12 hits out of 12 for PromptEnd and 0 hits out of 12 for Divergence: data must dominate prior.
  for (int i = 0; i < 12; ++i) {
    stats.note_created(CkptKind::kPromptEnd);
    stats.note_hit(CkptKind::kPromptEnd);
    stats.note_created(CkptKind::kDivergence);
  }
  check(stats.hit_rate(CkptKind::kPromptEnd) > stats.hit_rate(CkptKind::kDivergence),
        "observed hits/misses override priors cleanly");

  // Sliding decay keeps hit rate bounded in (0, 1) and adapts to workload shifts.
  for (int i = 0; i < 80; ++i) {
    stats.note_created(CkptKind::kDivergence);
    stats.note_hit(CkptKind::kDivergence);
  }
  const double adapted = stats.hit_rate(CkptKind::kDivergence);
  check(adapted > 0.8 && adapted < 1.0, "sliding decay adapts to workload shift and keeps rate in (0, 1)");
}

// ---- 3. SnapshotStore value-aware eviction, lineage safety, and disk integrity -------------------
struct FakeHeader {
  int begin, end;
};

int fake_bytes(flyx_seq* seq, int32_t, int32_t begin, uint64_t* size) {
  *size = sizeof(FakeHeader) + sizeof(int32_t) * static_cast<size_t>(seq->pos - begin);
  return 0;
}

int fake_save(flyx_seq* seq, int32_t, int32_t begin, const flyx_host_pieces* dst, uint64_t bytes) {
  FakeHeader h{begin, seq->pos};
  std::vector<uint8_t> data(bytes);
  std::memcpy(data.data(), &h, sizeof h);
  std::memcpy(data.data() + sizeof h, seq->rows.data() + begin, bytes - sizeof h);
  for (int i = 0; i < dst->n; ++i) {
    const size_t start = static_cast<size_t>(i) * dst->piece_bytes;
    if (dst->pieces[i])
      std::memcpy(dst->pieces[i], data.data() + start, std::min<size_t>(dst->piece_bytes, bytes - start));
  }
  return h.end;
}

int fake_load(flyx_seq* seq, const flyx_host_pieces* src, uint64_t bytes, int32_t) {
  ++seq->load_calls;
  FakeHeader h;
  std::memcpy(&h, src->pieces[0], sizeof h);
  if (h.begin && seq->pos != h.begin && seq->pos != h.end) return -1;
  seq->rows.resize(static_cast<size_t>(h.end));
  for (int i = 0; i < src->n; ++i) {
    if (!src->pieces[i]) continue;
    const size_t start = static_cast<size_t>(i) * src->piece_bytes;
    const size_t skip = i ? 0 : sizeof h;
    std::memcpy(reinterpret_cast<uint8_t*>(seq->rows.data() + h.begin) + (start + skip - sizeof h),
                static_cast<const uint8_t*>(src->pieces[i]) + skip,
                std::min<size_t>(src->piece_bytes, bytes - start) - skip);
  }
  return seq->pos = h.end;
}

void test_store_value_eviction_and_integrity() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("flyx-divsig-store-" + std::to_string(os::process_id()));
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir, ec);

  flyx_backend_api api{};
  api.snapshot_bytes = fake_bytes;
  api.snapshot_save = fake_save;
  api.snapshot_load = fake_load;
  api.last_error = [] { return "fake backend error"; };

  // 3a. RAM value-aware eviction: high-value Divergence/System checkpoints survive churn of low-value PromptEnd ones.
  {
    SnapshotStore store(3 * 4096, 4096);  // fits 3 single-piece snapshots in RAM
    std::string why;
    flyx_seq src, dst;
    src.rows.resize(900);

    // Build strong empirical signal: Divergence hits, PromptEnd misses.
    for (int i = 0; i < 6; ++i) {
      store.value_stats().note_created(CkptKind::kDivergence);
      store.value_stats().note_hit(CkptKind::kDivergence);
      store.value_stats().note_created(CkptKind::kPromptEnd);
    }

    auto make_prefix = [&](int tag, int len) {
      std::vector<int32_t> p(static_cast<size_t>(len));
      for (int i = 0; i < len; ++i) p[static_cast<size_t>(i)] = tag * 10000 + i;
      return p;
    };

    const auto p_sys = make_prefix(1, 800);
    src.rows = p_sys;
    src.pos = 800;
    check(store.put(&api, &src, 0, p_sys, &why, {.kind = CkptKind::kSystem}), "store puts high-value system ckpt");

    const auto p_div = make_prefix(2, 800);
    src.rows = p_div;
    src.pos = 800;
    check(store.put(&api, &src, 0, p_div, &why, {.kind = CkptKind::kDivergence}),
          "store puts high-value divergence ckpt");

    // Churn 6 newer low-value PromptEnd entries: pure LRU would evict p_sys and p_div; value-aware keeps both!
    for (int k = 0; k < 6; ++k) {
      const auto p_churn = make_prefix(10 + k, 800);
      src.rows = p_churn;
      src.pos = 800;
      check(store.put(&api, &src, 0, p_churn, &why, {.kind = CkptKind::kPromptEnd}), "store puts churn prompt-end");
    }
    const auto* got_sys = store.find(p_sys, p_sys.size(), 0);
    const auto* got_div = store.find(p_div, p_div.size(), 0);
    check(got_sys != nullptr && got_div != nullptr,
          "value-aware RAM eviction keeps high-value System and Divergence snapshots under PromptEnd churn");
    check(got_div && store.load(&api, &dst, *got_div, 0, &why) == 800 && dst.rows == p_div,
          "surviving Divergence snapshot restores exact rows");
  }

  // 3b. Disk lineage safety under value-aware eviction: a low-score parent with a child must NEVER be evicted before
  // its leaf descendant!
  {
    SnapshotStore store(0, 4096);
    std::string why;
    check(store.set_disk(os::from_path(dir), 22000, &why), "open disk tier for lineage test");
    flyx_seq src, dst;
    src.rows.resize(4000);
    for (int i = 0; i < 4000; ++i) src.rows[static_cast<size_t>(i)] = i * 7 + 3;

    uint64_t tip = 0;
    src.pos = 1500;
    const std::vector<int32_t> p_root(src.rows.begin(), src.rows.begin() + 1500);
    // Deliberately mark parent as low-value PromptEnd and child as high-value Divergence.
    check(store.put(&api, &src, 0, p_root, &why, {.disk_tip = &tip, .kind = CkptKind::kPromptEnd}),
          "disk puts low-score root");
    const uint64_t root_id = tip;

    src.pos = 3000;
    const std::vector<int32_t> p_child(src.rows.begin(), src.rows.begin() + 3000);
    check(store.put(&api, &src, 0, p_child, &why, {.disk_tip = &tip, .kind = CkptKind::kDivergence}),
          "disk puts child depending on root");

    // Put an unrelated branch that forces eviction on disk: only leaf (p_child) may go first, never root while child
    // depends on it!
    tip = 0;
    std::vector<int32_t> p_other(3500, 999);
    src.rows = p_other;
    src.pos = 3500;
    check(store.put(&api, &src, 0, p_other, &why, {.disk_tip = &tip, .kind = CkptKind::kSystem}),
          "disk makes room by evicting leaf child first without breaking lineage");
    check(store.ancestor(root_id, 1500) == root_id, "parent root outlives its evicted child");
    const auto* got_root = store.find(p_root, p_root.size(), 0);
    check(got_root != nullptr && store.load(&api, &dst, *got_root, 0, &why) == 1500 && dst.rows == p_root,
          "surviving root remains intact and restorable");
  }

  // 3c. Disk integrity check: atomic staging leaves no .tmp files and same-size byte corruption is detected BEFORE
  // calling api->snapshot_load!
  {
    SnapshotStore store(0, 4096);
    std::string why;
    check(store.set_disk(os::from_path(dir), 64000, &why), "open disk tier for integrity test");
    flyx_seq src, dst;
    src.rows.resize(2500);
    for (int i = 0; i < 2500; ++i) src.rows[static_cast<size_t>(i)] = i * 31 + 5;
    src.pos = 2500;
    check(store.put(&api, &src, 0, src.rows, &why, {.kind = CkptKind::kDivergence}), "direct-to-disk multi-piece put");
    store.settle();
    const auto* e = store.find(src.rows, src.rows.size(), 0);
    check(e != nullptr && !e->file.empty(), "disk entry present after settle");
    if (e) {
      // No leftover .tmp staging file.
      check(!fs::exists(os::to_path(e->file + ".tmp")), "atomic rename leaves no .snapshot.tmp staging file");

      // Corrupt 1 byte inside piece 1 WITHOUT changing file size!
      const uint64_t orig_size = fs::file_size(os::to_path(e->file));
      {
        std::fstream f(os::to_path(e->file), std::ios::in | std::ios::out | std::ios::binary);
        f.seekg(5000);
        char b = 0;
        f.read(&b, 1);
        b ^= 0x5A;
        f.seekp(5000);
        f.write(&b, 1);
      }
      check(fs::file_size(os::to_path(e->file)) == orig_size, "corrupted file keeps exact same byte length");
      dst.load_calls = 0;
      const int rc = store.load(&api, &dst, *e, 0, &why);
      check(rc < 0 && why.find("integrity") != std::string::npos && dst.load_calls == 0,
            "same-size disk corruption rejected by piece checksum before backend snapshot_load (" + why + ")");
    }
  }

  // Also test spilled RAM -> disk integrity check (the single-read load path).
  {
    SnapshotStore store(4096, 4096);  // 1 piece in RAM
    std::string why;
    check(store.set_disk(os::from_path(dir), 64000, &why), "open disk tier for spilled integrity test");
    flyx_seq src, dst;
    src.rows.assign(400, 77);
    src.pos = 400;
    check(store.put(&api, &src, 0, src.rows, &why, {.kind = CkptKind::kSystem}), "put entry 1 in RAM");
    // Shrink RAM budget to 0 to force spill of entry 1 to disk (protected by restore pointer).
    const auto* e1 = store.find(src.rows, src.rows.size(), 0);
    check(e1 && store.set_budget(0, e1) && !e1->file.empty(), "entry 1 spilled cleanly to disk");
    check(store.set_budget(8192), "restore RAM budget to read back spilled file");
    if (e1 && !e1->file.empty()) {
      check(!fs::exists(os::to_path(e1->file + ".tmp")), "spilled rename leaves no .tmp file");
      {
        std::fstream f(os::to_path(e1->file), std::ios::in | std::ios::out | std::ios::binary);
        f.seekg(64);
        char b = 0;
        f.read(&b, 1);
        b ^= 0xFF;
        f.seekp(64);
        f.write(&b, 1);
      }
      dst.load_calls = 0;
      const int rc = store.load(&api, &dst, *e1, 0, &why);
      check(rc < 0 && why.find("integrity") != std::string::npos && dst.load_calls == 0,
            "spilled same-size corruption rejected before backend snapshot_load (" + why + ")");
    }
  }

  fs::remove_all(dir, ec);
}

// ---- Helpers for e2e cpu_ref coding-agent transcript simulation ----------------------------------
struct AgentStep {
  std::vector<int32_t> prompt;
  std::vector<int32_t> checkpoints;  // explicit message boundaries ONLY (never the mid-message dynamic block!)
  int32_t system_end = 0;
  int32_t div_pos = 0;  // true token index where the stripped/re-appended dynamic block begins in this prompt
};

// Build a deterministic 12-turn coding-agent transcript using valid vocabulary tokens of `engine`:
//   - Static system prompt + tool definitions [0 .. sys_len) with explicit boundary at sys_len.
//   - Each turn t = 1..n_steps keeps all prior static turns, strips the previous turn's trailing dynamic block
//     from the previous message, appends a realistic ~140-token message (assistant reply + tool file readout),
//     and appends a ~45-token dynamic block starting with a 4-token marker strictly INSIDE the last message!
std::vector<AgentStep> build_agent_transcript(const Engine& engine, int n_steps) {
  const int vocab = engine.model().desc().vocab;
  auto tok = [&](int raw) -> int32_t {
    // Keep strictly inside [10, vocab - 10) to avoid EOS/BOS/special IDs.
    const int span = std::max(32, vocab - 20);
    return static_cast<int32_t>(10 + (raw % span));
  };

  std::vector<int32_t> static_prefix;
  // System prompt (120 tokens).
  for (int i = 0; i < 120; ++i) static_prefix.push_back(tok(100 + i * 7));
  const int32_t sys_end = static_cast<int32_t>(static_prefix.size());

  // Dynamic block opening marker (pure token IDs, never hardcoded in flyx!).
  const int32_t dyn_marker[4] = {tok(9001), tok(9002), tok(9003), tok(9004)};

  std::vector<int32_t> msg_bounds = {sys_end};
  std::vector<AgentStep> steps;
  for (int t = 0; t < n_steps; ++t) {
    // Static body of this turn's message (user task on turn 0, tool output / diff on turns 1..n-1): 140 tokens.
    if (t > 0) msg_bounds.push_back(static_cast<int32_t>(static_prefix.size()));
    for (int i = 0; i < 140; ++i) static_prefix.push_back(tok(300 + t * 257 + i * 13));

    AgentStep step;
    step.prompt = static_prefix;
    step.div_pos = static_cast<int32_t>(step.prompt.size());
    // Append dynamic reminder/state block INSIDE the last message (45 tokens, changing every step).
    for (int m = 0; m < 4; ++m) step.prompt.push_back(dyn_marker[m]);
    for (int i = 0; i < 41; ++i) step.prompt.push_back(tok(7000 + t * 97 + i * 11));
    step.checkpoints = msg_bounds;  // message boundaries end BEFORE this last message's 140-token body!
    step.system_end = sys_end;
    steps.push_back(std::move(step));
  }
  return steps;
}

struct RunOut {
  std::vector<std::vector<int32_t>> outputs;
  std::vector<int> reused;
  std::vector<int> reprefilled;
  size_t learned_signatures = 0;
  int64_t total_prompt = 0;
  int64_t total_reprefilled = 0;
  int64_t steady_reprefilled = 0;  // steps 3..N (index 2..N-1)
  double total_prefill_ms = 0.0;
  double steady_prefill_ms = 0.0;
};

RunOut run_agent_loop(Engine& engine, const std::vector<AgentStep>& steps, bool use_div, bool prefix_reuse,
                      const SamplingParams& sp, int max_new = 4) {
  Session s(&engine);
  std::string err;
  check(s.init(&err), "agent session init: " + err);
  RunOut out;
  for (size_t i = 0; i < steps.size(); ++i) {
    GenerateRequest rq;
    rq.prompt = steps[i].prompt;
    rq.checkpoints = steps[i].checkpoints;
    rq.system_end = steps[i].system_end;
    rq.max_new_tokens = max_new;
    rq.ignore_eos = true;
    rq.sampling = sp;
    rq.prefix_reuse = prefix_reuse;
    rq.divergence_checkpoints = use_div;
    std::vector<int32_t> toks;
    GenerateResult res;
    const int rc = generate(
        s, rq,
        [&](std::string_view, const int32_t* ids, int n) {
          toks.insert(toks.end(), ids, ids + n);
          return true;
        },
        &res, &err);
    check(rc == 0, "agent step " + std::to_string(i + 1) + " generate: " + err);
    const int repf = res.usage.prompt_tokens - res.usage.reused_tokens;
    out.outputs.push_back(std::move(toks));
    out.reused.push_back(res.usage.reused_tokens);
    out.reprefilled.push_back(repf);
    out.total_prompt += res.usage.prompt_tokens;
    out.total_reprefilled += repf;
    out.total_prefill_ms += res.usage.prefill_ms;
    if (i >= 2) {
      out.steady_reprefilled += repf;
      out.steady_prefill_ms += res.usage.prefill_ms;
    }
  }
  out.learned_signatures = s.divergence_signatures().size();
  return out;
}

// ---- 4. E2E multi-step coding-agent simulation + benchmark + Gate 4 ------------------------------
void test_agent_loop_e2e_and_gate4(const char* model) {
  EngineOptions eo;
  eo.backend = "cpu_ref";
  eo.max_ctx = 4096;
  eo.prefill_chunk = 512;
  eo.speculative = false;
  eo.lookup = false;

  Engine engine;
  std::string err;
  if (!engine.load(model, eo, &err)) {
    check(false, "load cpu_ref engine: " + err);
    return;
  }

  constexpr int kSteps = 12;
  const auto steps = build_agent_transcript(engine, kSteps);
  const SamplingParams greedy{};
  const SamplingParams sampled{0.8f, 0.9f, 16, 424242ull};

  const RunOut cold_greedy = run_agent_loop(engine, steps, /*use_div=*/false, /*prefix_reuse=*/false, greedy);
  const RunOut base_greedy = run_agent_loop(engine, steps, /*use_div=*/false, /*prefix_reuse=*/true, greedy);
  const RunOut div_greedy = run_agent_loop(engine, steps, /*use_div=*/true, /*prefix_reuse=*/true, greedy);

  const RunOut cold_sampled = run_agent_loop(engine, steps, /*use_div=*/false, /*prefix_reuse=*/false, sampled);
  const RunOut base_sampled = run_agent_loop(engine, steps, /*use_div=*/false, /*prefix_reuse=*/true, sampled);
  const RunOut div_sampled = run_agent_loop(engine, steps, /*use_div=*/true, /*prefix_reuse=*/true, sampled);

  check(div_greedy.learned_signatures == 1 && div_sampled.learned_signatures == 1,
        "agent loop learned exactly 1 divergence signature (greedy=" +
            std::to_string(div_greedy.learned_signatures) + ", sampled=" +
            std::to_string(div_sampled.learned_signatures) + ")");

  // Steps 3..12 (indices 2..11) MUST resume right at the previous step's divergence point!
  for (size_t i = 2; i < steps.size(); ++i) {
    check(div_greedy.reused[i] == steps[i - 1].div_pos,
          "step " + std::to_string(i + 1) + " resumes right at prev div_pos=" +
              std::to_string(steps[i - 1].div_pos) + " (got reused=" + std::to_string(div_greedy.reused[i]) +
              ", baseline reused=" + std::to_string(base_greedy.reused[i]) + ")");
    check(div_greedy.reprefilled[i] < base_greedy.reprefilled[i],
          "step " + std::to_string(i + 1) + " re-prefills fewer tokens with divergence signatures");
  }

  // Gate 4: 100% bit-identical generated tokens across all 12 steps (both greedy and fixed-seed sampled!).
  for (size_t i = 0; i < steps.size(); ++i) {
    check(div_greedy.outputs[i] == cold_greedy.outputs[i] && div_greedy.outputs[i] == base_greedy.outputs[i],
          "Gate 4 greedy exact match on step " + std::to_string(i + 1));
    check(div_sampled.outputs[i] == cold_sampled.outputs[i] && div_sampled.outputs[i] == base_sampled.outputs[i],
          "Gate 4 fixed-seed sampled exact match on step " + std::to_string(i + 1));
  }

  const double all_pct = 100.0 * double(base_greedy.total_reprefilled - div_greedy.total_reprefilled) /
                         double(std::max<int64_t>(1, base_greedy.total_reprefilled));
  const double steady_pct = 100.0 * double(base_greedy.steady_reprefilled - div_greedy.steady_reprefilled) /
                            double(std::max<int64_t>(1, base_greedy.steady_reprefilled));
  const double all_speedup = base_greedy.total_prefill_ms / std::max(1e-6, div_greedy.total_prefill_ms);
  const double steady_speedup = base_greedy.steady_prefill_ms / std::max(1e-6, div_greedy.steady_prefill_ms);

  std::printf("\n=== Coding-Agent 12-Step Simulation (tiny.flyx, cpu_ref, greedy) ===\n");
  std::printf("step | prompt | prev_div | base_reused | div_reused | base_reprefill | div_reprefill\n");
  for (size_t i = 0; i < steps.size(); ++i) {
    std::printf("%4zu | %6zu | %8d | %11d | %10d | %14d | %13d\n", i + 1, steps[i].prompt.size(),
                i > 0 ? steps[i - 1].div_pos : 0, base_greedy.reused[i], div_greedy.reused[i],
                base_greedy.reprefilled[i], div_greedy.reprefilled[i]);
  }
  std::printf("ALL  (steps 1..12): reprefilled %lld -> %lld (%.1f%% reduction), prefill %.2f ms -> %.2f ms (%.2fx)\n",
              static_cast<long long>(base_greedy.total_reprefilled),
              static_cast<long long>(div_greedy.total_reprefilled), all_pct, base_greedy.total_prefill_ms,
              div_greedy.total_prefill_ms, all_speedup);
  std::printf("STEADY (steps 3..12): reprefilled %lld -> %lld (%.1f%% reduction), prefill %.2f ms -> %.2f ms (%.2fx)\n",
              static_cast<long long>(base_greedy.steady_reprefilled),
              static_cast<long long>(div_greedy.steady_reprefilled), steady_pct, base_greedy.steady_prefill_ms,
              div_greedy.steady_prefill_ms, steady_speedup);
  std::printf("Gate 4 exact token match (12/12 steps): greedy=PASS, sampled(seed=424242)=PASS\n\n");
}

// ---- 5. Aligned / recurrent-model edge cases (align=32, prefill_snapshot, checkpoint_floor) -------
constexpr int kTestAlign = 32;
const flyx_backend_api* g_align_cpu = nullptr;
int32_t g_align_floor = 0;
int32_t g_align_snap_lag = 1024;
std::vector<int32_t> g_align_passes;

struct AlignSeqState {
  std::vector<int32_t> tokens;
  std::vector<int32_t> slot_tokens[FLYX_CHECKPOINTS];
  int32_t pos = 0, anchor = 0;
  int32_t want = -1, snap = -1;
};
struct AlignEnv {
  std::map<flyx_seq*, AlignSeqState> seqs;
  flyx_plan* plan = nullptr;
} g_align;

int32_t al_prefill_align(flyx_bmodel*) { return kTestAlign; }
int al_seq_limits(flyx_seq*, int32_t, flyx_seq_limits* out) {
  out->max_rows = 4096;
  out->max_snap_lag = g_align_snap_lag;
  out->checkpoint_floor = g_align_floor;
  return 0;
}
int al_seq_new(flyx_bmodel* m, int32_t max_ctx, flyx_seq** out) {
  const int rc = g_align_cpu->seq_new(m, max_ctx, out);
  if (rc == 0) g_align.seqs[*out] = {};
  return rc;
}
int al_seq_new_in(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq** out) {
  const int rc = g_align_cpu->seq_new_in(m, layout, out);
  if (rc == 0) g_align.seqs[*out] = {};
  return rc;
}
void al_seq_free(flyx_seq* s) {
  g_align.seqs.erase(s);
  g_align_cpu->seq_free(s);
}
int al_prefill_snapshot(flyx_seq* s, int32_t pos) {
  g_align.seqs[s].want = pos;
  return 0;
}
int al_prefill(flyx_plan* p, flyx_seq* s, const int32_t* t, int32_t n, const flyx_gen_params* g) {
  AlignSeqState& k = g_align.seqs[s];
  const int32_t from = k.pos, want = k.want;
  const bool wanted = want >= from && want < from + n && want % kTestAlign == 0;
  const int32_t boundary = want == FLYX_PREFILL_SNAP_NONE ? -1 : wanted ? want : (from + n) / kTestAlign * kTestAlign;
  k.want = -1;
  g_align_passes.push_back(n);
  const int rc = g_align_cpu->prefill(p, s, t, n, g);
  if (rc != 0) return rc;
  g_align.plan = p;
  k.tokens.resize(static_cast<size_t>(from));
  k.tokens.insert(k.tokens.end(), t, t + n);
  k.pos = from + n;
  k.snap = boundary >= from && boundary < from + n ? boundary : -1;
  return 0;
}
int al_prefill_ex(flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* g) {
  return al_prefill(p, s, in->tokens, in->n, g);  // the prompts here are text
}
int al_launch(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  g_align.seqs[s].snap = -1;
  return g_align_cpu->launch(p, s, g);
}
int al_read(flyx_seq* s, flyx_round_result* r) {
  const int rc = g_align_cpu->read(s, r);
  if (rc != 0 || r->n_tokens < 1) return rc;
  AlignSeqState& k = g_align.seqs[s];
  if (r->position > k.pos) {
    k.tokens.push_back(k.anchor);
    k.tokens.insert(k.tokens.end(), r->tokens, r->tokens + r->n_tokens - 1);
  }
  k.pos = r->position;
  k.anchor = r->tokens[r->n_tokens - 1];
  return rc;
}
int al_rewind(flyx_seq* s, int32_t pos, int32_t anchor) {
  const int rc = g_align_cpu->rewind(s, pos, anchor);
  AlignSeqState& k = g_align.seqs[s];
  k.snap = -1;
  k.pos = rc == 1 ? pos : 0;
  k.tokens.resize(std::min(k.tokens.size(), static_cast<size_t>(k.pos)));
  k.anchor = anchor;
  return rc;
}
int al_restore(flyx_seq* s, int32_t c, int32_t anchor) {
  const int rc = g_align_cpu->restore(s, c, anchor);
  if (rc < 0) return rc;
  AlignSeqState& k = g_align.seqs[s];
  k.snap = -1;
  k.pos = rc;
  k.tokens = k.slot_tokens[c];
  k.anchor = anchor;
  return rc;
}
int al_checkpoint(flyx_seq* s, int32_t c) {
  AlignSeqState& k = g_align.seqs[s];
  const int32_t at = k.snap, end = k.pos;
  if (at < 0 || at >= end) {
    const int rc = g_align_cpu->checkpoint(s, c);
    if (rc >= 0) k.slot_tokens[c].assign(k.tokens.begin(), k.tokens.begin() + std::min(k.tokens.size(), size_t(rc)));
    return rc;
  }
  const std::vector<int32_t> all = k.tokens;
  auto prefill_chunked = [&](const int32_t* data, int32_t len) {
    for (int32_t off = 0; off < len; off += 512) {
      if (g_align_cpu->prefill(g_align.plan, s, data + off, std::min<int32_t>(512, len - off), nullptr) != 0)
        return false;
    }
    return true;
  };
  if (g_align_cpu->rewind(s, 0, all[0]) != 1 || (at > 0 && !prefill_chunked(all.data(), at))) return -1;
  const int rc = g_align_cpu->checkpoint(s, c);
  if (rc != at || !prefill_chunked(all.data() + at, end - at) || g_align_cpu->rewind(s, end, k.anchor) != 1)
    return -1;
  k.slot_tokens[c].assign(all.begin(), all.begin() + at);
  return rc;
}

void test_aligned_recurrent_and_floor(const char* model, const flyx_backend_api* cpu) {
  g_align_cpu = cpu;
  g_align = {};
  g_align_floor = 0;
  g_align_snap_lag = 1024;
  g_align_passes.clear();

  auto delegated = *cpu;
  delegated.seq_new = al_seq_new;
  delegated.seq_new_in = cpu->seq_new_in ? al_seq_new_in : nullptr;
  delegated.seq_free = al_seq_free;
  delegated.prefill_align = al_prefill_align;
  delegated.seq_limits = al_seq_limits;
  delegated.prefill_snapshot = al_prefill_snapshot;
  delegated.prefill = al_prefill;
  delegated.prefill_ex = al_prefill_ex;
  delegated.launch = al_launch;
  delegated.launch_batch = nullptr;
  delegated.read = al_read;
  delegated.rewind = al_rewind;
  delegated.restore = al_restore;
  delegated.checkpoint = al_checkpoint;
  delegated.replay_head = nullptr;
  flyx_test_delegate(&delegated);

  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 4096;
  eo.prefill_chunk = 512;
  eo.speculative = false;
  eo.lookup = false;

  Engine engine;
  std::string err;
  if (!engine.load(model, eo, &err)) {
    flyx_test_delegate(nullptr);
    check(false, "aligned engine load: " + err);
    return;
  }

  // 5a. 6-step agent loop under align=32: dynamic cuts snap cleanly to multiples of 32 and Gate 4 holds!
  const auto steps = build_agent_transcript(engine, 6);
  const RunOut cold = run_agent_loop(engine, steps, /*use_div=*/false, /*prefix_reuse=*/false, {});
  const RunOut aligned = run_agent_loop(engine, steps, /*use_div=*/true, /*prefix_reuse=*/true, {});
  for (size_t i = 2; i < steps.size(); ++i) {
    const int expected_aligned = (steps[i - 1].div_pos / kTestAlign) * kTestAlign;
    check(aligned.reused[i] == expected_aligned && aligned.reused[i] % kTestAlign == 0,
          "align=32 step " + std::to_string(i + 1) + " resumes cleanly at aligned cut " +
              std::to_string(expected_aligned) + " (got " + std::to_string(aligned.reused[i]) + ")");
    check(aligned.outputs[i] == cold.outputs[i],
          "align=32 Gate 4 exact match on step " + std::to_string(i + 1));
  }

  // 5b. checkpoint_floor above the dynamic cut: cut below floor must NOT be injected or split a pass!
  {
    g_align_snap_lag = 0;  // force cuts to split passes so we can observe whether a cut was placed
    Session s(&engine);
    check(s.init(&err), "floor session init: " + err);
    // Pre-seed the learned signature from step 0's dynamic block.
    s.divergence_signatures().record(steps[0].prompt.data() + steps[0].div_pos);

    const int aligned_div = (steps[1].div_pos / kTestAlign) * kTestAlign;
    g_align_floor = aligned_div + kTestAlign;  // strictly above the dynamic cut
    g_align_passes.clear();
    GenerateRequest rq;
    rq.prompt = steps[1].prompt;
    rq.max_new_tokens = 2;
    rq.ignore_eos = true;
    rq.divergence_checkpoints = true;
    GenerateResult res;
    check(generate(s, rq, [](std::string_view, const int32_t*, int) { return true; }, &res, &err) == 0,
          "checkpoint_floor above dynamic cut generates cleanly");
    bool has_div = false;
    for (const auto& [pos, kind] : s.checkpoints())
      if (kind == CkptKind::kDivergence) has_div = true;
    check(!has_div, "dynamic cut strictly below checkpoint_floor is cleanly dropped");

    // Now lower checkpoint_floor to aligned_div: dynamic cut IS placed at aligned_div!
    g_align_floor = aligned_div;
    rq.prefix_reuse = true;
    Session s2(&engine);
    check(s2.init(&err), "floor session 2 init: " + err);
    s2.divergence_signatures().record(steps[0].prompt.data() + steps[0].div_pos);
    check(generate(s2, rq, [](std::string_view, const int32_t*, int) { return true; }, &res, &err) == 0,
          "checkpoint_floor at dynamic cut generates cleanly");
    bool found_at = false;
    for (const auto& [pos, kind] : s2.checkpoints())
      if (pos == aligned_div && kind == CkptKind::kDivergence) found_at = true;
    check(found_at, "dynamic cut at checkpoint_floor is cleanly placed at multiple of align");
    g_align_floor = 0;
    g_align_snap_lag = 1024;
  }

  flyx_test_delegate(nullptr);

  // 5c. Short dynamic block (10 tokens <= FLYX_MAX_ROWS=16) at prompt end on align=1 with base=512:
  // Dynamic cut must clamp back to <= n - (FLYX_MAX_ROWS + 1) so no pass of <= FLYX_MAX_ROWS rows is created,
  // preserving Class K long-pass equivalence while still recovering almost the entire prefix!
  {
    EngineOptions eo1;
    eo1.backend = "cpu_ref";
    eo1.max_ctx = 2048;
    eo1.prefill_chunk = 512;
    eo1.speculative = false;
    eo1.lookup = false;
    Engine e1;
    check(e1.load(model, eo1, &err), "short-tail engine load: " + err);
    const int vocab = e1.model().desc().vocab;
    auto tok = [&](int raw) -> int32_t { return static_cast<int32_t>(10 + (raw % std::max(32, vocab - 20))); };
    const int32_t marker[4] = {tok(8101), tok(8102), tok(8103), tok(8104)};
    std::vector<int32_t> p1(200), p2(320), p3(440);
    for (int i = 0; i < 190; ++i) p1[i] = p2[i] = p3[i] = tok(100 + i * 3);
    for (int i = 0; i < 4; ++i) p1[190 + i] = marker[i];
    for (int i = 194; i < 200; ++i) p1[i] = tok(500 + i);  // 10-token dynamic block
    for (int i = 190; i < 310; ++i) p2[i] = p3[i] = tok(900 + i * 5);
    for (int i = 0; i < 4; ++i) p2[310 + i] = marker[i];
    for (int i = 314; i < 320; ++i) p2[i] = tok(600 + i);  // 10-token dynamic block (n - raw = 10 <= 16!)
    for (int i = 310; i < 430; ++i) p3[i] = tok(1300 + i * 7);
    for (int i = 0; i < 4; ++i) p3[430 + i] = marker[i];
    for (int i = 434; i < 440; ++i) p3[i] = tok(700 + i);

    Session s(&e1);
    check(s.init(&err), "short-tail session init: " + err);
    auto run_p = [&](const std::vector<int32_t>& pr, GenerateResult* r) {
      GenerateRequest rq;
      rq.prompt = pr;
      rq.max_new_tokens = 4;
      rq.ignore_eos = true;
      std::vector<int32_t> toks;
      check(generate(
                s, rq,
                [&](std::string_view, const int32_t* ids, int n) {
                  toks.insert(toks.end(), ids, ids + n);
                  return true;
                },
                r, &err) == 0,
            "short-tail generate: " + err);
      return toks;
    };
    GenerateResult r1, r2, r3;
    run_p(p1, &r1);
    run_p(p2, &r2);
    // Cut for p2 (len 320, raw=310) must clamp to 320 - 17 = 303 so tail [303, 320) has 17 > FLYX_MAX_ROWS rows!
    const int expected_clamped = 320 - (FLYX_MAX_ROWS + 1);
    const auto got3 = run_p(p3, &r3);
    check(r3.usage.reused_tokens == expected_clamped,
          "short trailing block clamps dynamic cut to " + std::to_string(expected_clamped) +
              " keeping tail > FLYX_MAX_ROWS (got reused=" + std::to_string(r3.usage.reused_tokens) + ")");
    Session cold(&e1);
    check(cold.init(&err), "short-tail cold init");
    GenerateRequest rqc;
    rqc.prompt = p3;
    rqc.max_new_tokens = 4;
    rqc.ignore_eos = true;
    rqc.prefix_reuse = false;
    rqc.divergence_checkpoints = false;
    std::vector<int32_t> want3;
    GenerateResult rc3;
    check(generate(
              cold, rqc,
              [&](std::string_view, const int32_t* ids, int n) {
                want3.insert(want3.end(), ids, ids + n);
                return true;
              },
              &rc3, &err) == 0,
          "short-tail cold generate");
    check(got3 == want3, "short trailing block Gate 4 exact match");
  }
}

// ---- 6. Session in-memory value-aware checkpoint eviction & parked-session SnapshotStore ---------
void test_session_eviction_and_parked_divergence(const char* model) {
  EngineOptions eo;
  eo.backend = "cpu_ref";
  eo.max_ctx = 2048;
  eo.prefill_chunk = 512;
  eo.speculative = false;
  eo.lookup = false;

  Engine engine;
  std::string err;
  if (!engine.load(model, eo, &err)) {
    check(false, "load cpu_ref engine for session eviction: " + err);
    return;
  }

  // 6a. Session in-memory value-aware slot eviction:
  {
    Session s(&engine);
    check(s.init(&err), "eviction session init: " + err);
    // Train CkptValueStats so Divergence has high hit rate and PromptEnd has low hit rate.
    for (int i = 0; i < 8; ++i) {
      s.ckpt_value_stats().note_created(CkptKind::kDivergence);
      s.ckpt_value_stats().note_hit(CkptKind::kDivergence);
      s.ckpt_value_stats().note_created(CkptKind::kPromptEnd);
    }
    std::vector<int32_t> p(400, 15);
    auto prefill_to = [&](int len) {
      std::vector<int32_t> sub(p.begin(), p.begin() + len);
      GenerateRequest rq;
      rq.prompt = sub;
      rq.prefill_only = true;
      rq.divergence_checkpoints = false;
      GenerateResult res;
      check(generate(s, rq, {}, &res, &err) == 0, "prefill_only to " + std::to_string(len) + ": " + err);
    };
    // Fill all 4 slots: System@100 (protected), Divergence@200 (high value), PromptEnd@220 (low), PromptEnd@240 (low).
    prefill_to(100);
    check(s.take_checkpoint(p, 100, false, Session::Anchor::System, false, nullptr, CkptKind::kSystem), "sys ckpt");
    prefill_to(200);
    check(s.take_checkpoint(p, 200, false, Session::Anchor::None, false, nullptr, CkptKind::kDivergence), "div ckpt");
    prefill_to(220);
    check(s.take_checkpoint(p, 220, false, Session::Anchor::None, false, nullptr, CkptKind::kPromptEnd), "pe1 ckpt");
    prefill_to(240);
    check(s.take_checkpoint(p, 240, false, Session::Anchor::None, false, nullptr, CkptKind::kPromptEnd), "pe2 ckpt");

    // Take 2 more low-value PromptEnd checkpoints: pure LRU would evict Divergence@200 (oldest non-system slot);
    // value-aware eviction MUST keep System@100 AND Divergence@200!
    prefill_to(260);
    check(s.take_checkpoint(p, 260, false, Session::Anchor::None, false, nullptr, CkptKind::kPromptEnd), "pe3 ckpt");
    prefill_to(280);
    check(s.take_checkpoint(p, 280, false, Session::Anchor::None, false, nullptr, CkptKind::kPromptEnd), "pe4 ckpt");

    bool has_sys = false, has_div = false;
    for (const auto& [pos, kind] : s.checkpoints()) {
      if (pos == 100 && kind == CkptKind::kSystem) has_sys = true;
      if (pos == 200 && kind == CkptKind::kDivergence) has_div = true;
    }
    check(has_sys && has_div,
          "Session value-aware eviction retains System@100 and high-value Divergence@200 under PromptEnd churn");
  }

  // 6b. Parked-session SnapshotStore preservation of Divergence checkpoints:
  // Run Conv A steps 1 & 2 (so step 2 places a Divergence checkpoint >= kSnapshotFloorTokens=256), park Conv A into
  // SnapshotStore via Conv B on a single Session, then resume Conv A step 3 from SnapshotStore right at step 2's
  // divergence point!
  {
    const auto steps = build_agent_transcript(engine, 4);
    // Step 1's div_pos is 120+140=260 (>= kSnapshotFloorTokens=256); step 2's div_pos is 400.
    SnapshotStore store(4 * SnapshotStore::kPieceBytes);
    Session s(&engine);
    check(s.init(&err), "parked div session init: " + err);
    s.set_store(&store);

    auto run_one = [&](const AgentStep& st, GenerateResult* out_res) {
      GenerateRequest rq;
      rq.prompt = st.prompt;
      rq.checkpoints = st.checkpoints;
      rq.system_end = st.system_end;
      rq.max_new_tokens = 4;
      rq.ignore_eos = true;
      std::vector<int32_t> toks;
      check(generate(
                s, rq,
                [&](std::string_view, const int32_t* ids, int n) {
                  toks.insert(toks.end(), ids, ids + n);
                  return true;
                },
                out_res, &err) == 0,
            "parked div generate: " + err);
      return toks;
    };

    GenerateResult r1, r2, r3;
    run_one(steps[0], &r1);
    run_one(steps[1], &r2);  // learns signature and places Divergence checkpoint at steps[1].div_pos (= 400)

    // Park Conv A into SnapshotStore, then overwrite Session with unrelated Conv B.
    std::string why;
    const int saved = s.save_to(store, &why);
    check(saved >= steps[1].div_pos, "save_to parked Conv A including divergence checkpoint (" + why + ")");
    {
      GenerateRequest other;
      other.prompt.assign(300, 25);
      other.max_new_tokens = 4;
      other.ignore_eos = true;
      GenerateResult ro;
      check(generate(s, other, {}, &ro, &err) == 0, "unrelated Conv B overwrote resident session");
    }

    // Bring Conv A back on step 3: MUST restore steps[1].div_pos from SnapshotStore!
    const auto got3 = run_one(steps[2], &r3);
    check(r3.usage.reused_tokens == steps[1].div_pos && r3.reuse.find("loaded a snapshot") != std::string::npos,
          "parked Conv A restores Divergence checkpoint at " + std::to_string(steps[1].div_pos) + " from SnapshotStore (got " +
              std::to_string(r3.usage.reused_tokens) + ", " + r3.reuse + ")");

    // Verify Gate 4 exact token match against cold start.
    Session cold(&engine);
    check(cold.init(&err), "cold session init: " + err);
    GenerateRequest rq_cold;
    rq_cold.prompt = steps[2].prompt;
    rq_cold.checkpoints = steps[2].checkpoints;
    rq_cold.system_end = steps[2].system_end;
    rq_cold.max_new_tokens = 4;
    rq_cold.ignore_eos = true;
    rq_cold.prefix_reuse = false;
    rq_cold.divergence_checkpoints = false;
    std::vector<int32_t> want3;
    GenerateResult rc3;
    check(generate(
              cold, rq_cold,
              [&](std::string_view, const int32_t* ids, int n) {
                want3.insert(want3.end(), ids, ids + n);
                return true;
              },
              &rc3, &err) == 0,
          "cold step 3 generate");
    check(got3 == want3, "parked Divergence restore matches cold output bit-identically (Gate 4)");
  }

  // 6c. PrefixCache session-group sharing: signatures learned on slot 1 are shared with a new sibling slot 2
  // (e.g., sub-agent or context-tier growth) without leaking into unrelated standalone Sessions!
  {
    const auto steps = build_agent_transcript(engine, 3);
    PrefixCache cache(&engine, /*max_sessions=*/2);
    PrefixCache::Choice c1{}, c2{};
    Session* s1 = cache.acquire(engine.full_session(), steps[0].prompt, {}, &c1, &err);
    check(s1 != nullptr, "PrefixCache acquire slot 1: " + err);
    if (s1) {
      GenerateRequest rq;
      rq.prompt = steps[0].prompt;
      rq.checkpoints = steps[0].checkpoints;
      rq.system_end = steps[0].system_end;
      rq.max_new_tokens = 2;
      rq.ignore_eos = true;
      GenerateResult r;
      check(generate(*s1, rq, {}, &r, &err) == 0, "PrefixCache slot 1 step 1");
      rq.prompt = steps[1].prompt;
      rq.checkpoints = steps[1].checkpoints;
      check(generate(*s1, rq, {}, &r, &err) == 0, "PrefixCache slot 1 step 2 learns signature");
      check(s1->divergence_signatures().size() == 1, "PrefixCache slot 1 learned 1 signature");

      // Acquire sibling slot 2: it immediately sees slot 1's learned signature and places a Divergence checkpoint on
      // its very first turn!
      Session* s2 = cache.acquire(engine.full_session(), steps[2].prompt, {}, &c2, &err);
      check(s2 != nullptr && s2 != s1, "PrefixCache acquire sibling slot 2");
      if (s2) {
        check(s2->divergence_signatures().size() == 1, "sibling slot 2 shares PrefixCache DivergenceTable");
        rq.prompt = steps[2].prompt;
        rq.checkpoints = steps[2].checkpoints;
        check(generate(*s2, rq, {}, &r, &err) == 0, "PrefixCache slot 2 generates cleanly");
        bool placed_div = false;
        for (const auto& [pos, kind] : s2->checkpoints())
          if (pos == steps[2].div_pos && kind == CkptKind::kDivergence) placed_div = true;
        check(placed_div, "sibling slot 2 immediately places dynamic checkpoint on turn 1 via shared table");
      }

      // Meanwhile an independent standalone Session on the same Engine remains isolated.
      Session standalone(&engine);
      check(standalone.divergence_signatures().empty(), "standalone Session stays isolated from PrefixCache table");
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc != 2) {
    std::fprintf(stderr, "usage: divergence_checkpoint_test TINY.flyx\n");
    return 2;
  }
  test_divergence_table();
  test_ckpt_value_stats();
  test_store_value_eviction_and_integrity();

  EngineOptions probe;
  probe.backend = "cpu_ref";
  std::unique_ptr<os::DynLib> cpu_lib;
  const flyx_backend_api* cpu = nullptr;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(probe, &cpu_lib, &cpu, &device, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }

  test_agent_loop_e2e_and_gate4(argv[1]);
  test_aligned_recurrent_and_floor(argv[1], cpu);
  test_session_eviction_and_parked_divergence(argv[1]);
  return flyx::test::finish("divergence_checkpoint_test");
}
