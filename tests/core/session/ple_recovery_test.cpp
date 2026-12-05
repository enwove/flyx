// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include <atomic>
#include <deque>
#include <string>
#include <vector>

#include "backends/cuda/loader/ple_budget.h"
#include "backends/cuda/runtime/ple_io.h"
#include "core/exec/generation.h"
#include "core/interfaces/options.h"
#include "core/session/session.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
extern "C" void flyx_test_delegate(const flyx_backend_api*);

namespace {
const flyx_backend_api* backend;
flyx_tensor_view table;
decltype(table.read_at) read_row;
std::atomic<bool> fail_next{false};
std::atomic<int> reads{0};
std::atomic<int> fail_after{-1};  // the reads to let through before one fails (negative: none fails)
bool observed_reset = false;
std::atomic<bool> read_failed{false};

int open_table(const flyx_model_desc* d, const flyx_open_options* opts, flyx_bmodel** model) {
  auto desc = *d;
  std::vector<flyx_weight> weights(d->weights, d->weights + d->n_weights);
  for (int i = 0; i < d->n_blocks; ++i) {
    if (d->blocks[i].kind != FLYX_BLOCK_PLE) continue;
    auto& weight = weights[d->blocks[i].ple.table];
    table = *weight.t;
    read_row = table.read_at;
    table.read_at = [](const void* file, uint64_t at, void* dst, size_t bytes) {
      ++reads;
      if (fail_next.exchange(false) || fail_after.fetch_sub(1) == 0) {
        read_failed = true;
        return -1;
      }
      return read_row(file, at, dst, bytes);
    };
    weight.t = &table;
  }
  desc.weights = weights.data();
  return backend->open(&desc, opts, model);
}

int rewind_checked(flyx_seq* seq, int32_t pos, int32_t anchor) {
  const int result = backend->rewind(seq, pos, anchor);
  if (pos == 0 && result == 1 && read_failed) observed_reset = true;
  return result;
}

void queued_failure() {
  struct Sequence {
    std::atomic<bool> ple_failed{true};
    std::deque<int> pending{41, 42};
    std::atomic<unsigned long long> read_no{40};  // flyx_seq's: a batch graph's drop reads it on another thread
    unsigned long long seq_no = 42;
  } seq;
  int waits = 0;
  auto finish_callbacks = [&](Sequence* s) {
    ++waits;
    check(s->pending.size() == 2 && s->read_no == 40, "callback storage lives until both rounds finish");
    s->ple_failed = true;  // the second queued callback also failed
  };
  check(cuda::drain_failed_ple(&seq, finish_callbacks), "failed graph is reported");
  check(waits == 1 && seq.pending.empty() && seq.read_no == seq.seq_no && seq.ple_failed,
        "all failed rounds retired, with the error latched until reset");
  seq.ple_failed = false;
  check(!cuda::drain_failed_ple(&seq, finish_callbacks) && waits == 1, "healthy round has no stream wait");
}

void budget_boundaries() {
  constexpr uint64_t gib = 1ull << 30, mib = 1ull << 20;
  for (uint64_t total : {8 * gib, 80 * gib}) {
    const uint64_t weights = total / 2;
    const uint64_t required = weights + std::max(384 * mib, total / 40) + cuda::min_runtime(weights) + 8192 * 131072ull;
    check(cuda::ple_fits_gpu(required, total, weights, 131072, 8192), "GPU fits weights, both reserves and full K/V");
    check(!cuda::ple_fits_gpu(required - 1, total, weights, 131072, 8192), "one byte short falls back");
  }
  check(!cuda::ple_fits_gpu(UINT64_MAX, UINT64_MAX, 1, UINT64_MAX, 2), "oversized K/V does not wrap");

  // Off the GPU: a whole table on the host only where it fits the host room and the pinned memory the plan's pinned
  // pages leave.  The owner's 16 GB card and 32 GB desktop with Qwen4-35B-A3B UD-IQ4_XS: an 11.52 GB table, 6.63 GB of
  // pinned expert pages, Windows' page-locked budget 15.92 GB less its reserve; 12.4 GB of host room left.
  constexpr uint64_t gb = 1000000000ull;
  const uint64_t table = 11520 * (gb / 1000), experts = 6630 * (gb / 1000), budget = 14920 * (gb / 1000);
  const uint64_t room = cuda::ple_pinned_room(budget, 0, experts);
  check(room == budget - experts, "the experts' pinned pages come out of the table's pinned room");
  check(interfaces::host_ple_placement(table, true, 12400 * (gb / 1000), 64 * mib, room) == FLYX_PLE_HYBRID,
        "a table past the pinned room is read from its file, through its row cache");
  check(interfaces::host_ple_placement(table, true, 12400 * (gb / 1000), 0, room) == FLYX_PLE_DISK,
        "and without a row cache, from its file alone");
  check(interfaces::host_ple_placement(table, false, 12400 * (gb / 1000), 64 * mib, room) == FLYX_PLE_HOST,
        "a table with no file to read stays whole on the host");
  check(interfaces::host_ple_placement(table, true, table, 0, cuda::ple_pinned_room(budget, 0, 0)) == FLYX_PLE_HOST,
        "with no pinned experts it fits both rooms whole");
  check(interfaces::host_ple_placement(table, true, table - 1, 0, UINT64_MAX) == FLYX_PLE_DISK,
        "the host room still bounds it where no pinned budget does");
  check(cuda::ple_pinned_room(UINT64_MAX, 0, experts) == UINT64_MAX, "no pinned budget: no pinned bound");
  check(cuda::ple_pinned_room(budget, experts, experts) == budget, "pins the open releases come back first");
  check(cuda::ple_pinned_room(budget, 0, UINT64_MAX) == 0, "owing more than the budget leaves none");
  check(cuda::ple_pinned_room(UINT64_MAX - 1, UINT64_MAX, 0) == UINT64_MAX - 1, "released pins do not wrap");
}

bool batch_recovery(Engine& engine, bool cuda_backend, std::string* err) {
  Session healthy(&engine), faulted(&engine), reference(&engine);
  for (Session* s : {&healthy, &faulted, &reference})
    if (!s->init(err)) return false;
  const int32_t prompt[] = {42, 43, 44};
  flyx_gen_params gen{};
  auto* plan = engine.round_plan(0);
  flyx_round_result result{};
  for (Session* s : {&healthy, &reference}) {
    if (backend->prefill(engine.prefill_plan(), s->seq(), prompt, 3, &gen) ||
        backend->read(s->seq(), &result)) return *err = backend->last_error(), false;
  }
  // A batch with a member the backend refuses (a prefill plan in a round's place).  CUDA validates every member before
  // the first goes out, so the batch runs none of its rounds.  The reference backend runs each member's round in turn
  // and refuses the batch only at its first member: with the first member's round gone out, the second keeps its
  // state, and its refusal for its read, where its round would be read: its reads give the round it launched alone
  // before the batch first, then the refusal, once, then the round it launched after the batch (before any read), the
  // one it gets alone.
  {
    flyx_plan* mixed_plans[] = {plan, engine.prefill_plan()};
    flyx_seq* mixed[] = {healthy.seq(), reference.seq()};
    const flyx_gen_params* mixed_gens[] = {&gen, &gen};
    if (cuda_backend) {
      check(backend->launch_batch(mixed_plans, mixed, mixed_gens, 2) != 0, "a batch with a prefill plan is refused");
      check(backend->read(healthy.seq(), &result) != 0, "a refused batch ran no round of its first member");
    } else {
      flyx_round_result first{}, earlier{}, second{}, later{};
      if (backend->launch(plan, reference.seq(), &gen)) return *err = backend->last_error(), false;
      check(backend->launch_batch(mixed_plans, mixed, mixed_gens, 2) == 0,
            "a batch whose second member is refused once its first ran returns 0 (that round would run again)");
      if (backend->launch(plan, reference.seq(), &gen)) return *err = backend->last_error(), false;
      check(backend->read(healthy.seq(), &first) == 0 && backend->read(healthy.seq(), &result) != 0,
            "its first member reads its round, once");
      if (backend->launch(plan, healthy.seq(), &gen) || backend->read(healthy.seq(), &second))
        return *err = backend->last_error(), false;  // the first member's next round alone
      check(backend->read(reference.seq(), &earlier) == 0 && earlier.position == first.position &&
                earlier.n_tokens == 1 && earlier.tokens[0] == first.tokens[0],
            "the refused member's read gives the round it launched before the batch first");
      check(backend->read(reference.seq(), &result) != 0 &&
                std::string(backend->last_error()).find("not a round plan") != std::string::npos,
            "then its refusal, before the round it launched after the batch");
      check(backend->read(reference.seq(), &later) == 0 && later.position == second.position &&
                later.n_tokens == 1 && later.tokens[0] == second.tokens[0],
            "then that round, the one it gets alone");
      check(backend->read(reference.seq(), &result) != 0 &&
                std::string(backend->last_error()).find("no round in flight") != std::string::npos,
            "and its refusal once");
    }
  }
  fail_next = true;
  const bool fault = backend->prefill(engine.prefill_plan(), faulted.seq(), prompt, 3, &gen) != 0;
  check(fault && !fail_next, "second sequence experienced a real disk fault");
  flyx_plan* plans[] = {plan, plan};
  flyx_seq* seqs[] = {healthy.seq(), faulted.seq()};
  const flyx_gen_params* gens[] = {&gen, &gen};
  // cpu_ref completes reads synchronously. Exercise the CUDA fallback with the same live CPU
  // sequences and known failure; on CUDA the host callback owns the actual sticky error.
  std::vector<int> failed;
  int rc = cuda_backend ? backend->launch_batch(plans, seqs, gens, 2) :
      cuda::launch_serial_batch(2, [&](int i) { return i == 1 && fault ? -1 : 0; },
                                [&](int i) { return backend->launch(plans[i], seqs[i], gens[i]); },
                                [&](int i) { failed.push_back(i); });
  check(rc != 0 && failed.empty(), "latched error rejects the two-sequence batch");
  check(backend->read(healthy.seq(), &result) != 0, "batch rejection queued no round on the healthy sequence");
  // Once its first member's round went out a batch goes out: a member whose submission fails then is its own failure,
  // and the others' rounds go out and read once, each what it gets alone.
  {
    const int sent = cuda::launch_serial_batch(
        2, [](int) { return 0; }, [&](int i) { return i == 0 ? backend->launch(plan, healthy.seq(), &gen) : -1; },
        [&](int i) { failed.push_back(i); });
    flyx_round_result expected{};
    check(sent == 0 && failed == std::vector<int>{1},
          "a member whose submission fails after another's went out fails alone");
    if (backend->read(healthy.seq(), &result) || backend->launch(plan, reference.seq(), &gen) ||
        backend->read(reference.seq(), &expected))
      return *err = backend->last_error(), false;
    check(result.position == expected.position && result.n_tokens == 1 && result.tokens[0] == expected.tokens[0],
          "the round that went out is the one it gets alone");
    check(backend->read(healthy.seq(), &result) != 0, "the batch launched one round of the member that went out");
  }
  for (int round = 0; round < 6; ++round) {
    flyx_round_result expected{};
    for (auto* seq : {healthy.seq(), reference.seq()})
      if (backend->launch(plan, seq, &gen)) return *err = backend->last_error(), false;
    if (backend->read(healthy.seq(), &result) || backend->read(reference.seq(), &expected))
      return *err = backend->last_error(), false;
    check(result.position == expected.position && result.n_tokens == 1 && result.tokens[0] == expected.tokens[0],
          "individual retry matches the control sequence");
  }
  return true;
}

// A batch member whose round fails after another member's ran (cpu_ref computes each in turn: the second one's row
// read fails): the batch is not refused, since the scheduler launches a refused batch's rounds again one by one and
// the round that ran would run twice; the failure is the member's own, read from it.
bool late_member_failure(Engine& engine, std::string* err) {
  Session a(&engine), b(&engine), reference(&engine);
  for (Session* s : {&a, &b, &reference})
    if (!s->init(err)) return false;
  const int32_t prompt[] = {42, 43, 44};
  flyx_gen_params gen{};
  auto* plan = engine.round_plan(0);
  flyx_round_result want{};
  for (Session* s : {&a, &b, &reference})
    if (backend->prefill(engine.prefill_plan(), s->seq(), prompt, 3, &gen) || backend->read(s->seq(), &want))
      return *err = backend->last_error(), false;
  reads = 0;  // the reads one round makes: the reference's, as a's will be
  if (backend->launch(plan, reference.seq(), &gen) || backend->read(reference.seq(), &want))
    return *err = backend->last_error(), false;
  const int per_round = reads.load();
  check(per_round > 0, "a round reads its rows from the table's file");
  read_failed = false;
  fail_after = per_round;  // a's reads go through, b's first one fails
  flyx_plan* plans[] = {plan, plan};
  flyx_seq* seqs[] = {a.seq(), b.seq()};
  const flyx_gen_params* gens[] = {&gen, &gen};
  const int rc = backend->launch_batch(plans, seqs, gens, 2);
  fail_after = -1;
  check(read_failed, "the second member's row read failed");
  check(rc == 0, "a member failing after another ran does not refuse the batch (its rounds would run again)");
  flyx_round_result got{};
  check(backend->read(a.seq(), &got) == 0 && got.position == want.position && got.n_tokens == want.n_tokens &&
            got.tokens[0] == want.tokens[0],
        "the member that ran reads its round");
  check(backend->read(a.seq(), &got) != 0, "and that round only");
  const bool b_failed = backend->read(b.seq(), &got) != 0;
  check(b_failed && std::string(backend->last_error()).find("PLE") != std::string::npos,
        "the member that failed reads its own failure");
  return true;
}

// CUDA's serial batch (offloaded and PLE models) with its second member's submission failing after the first one's
// round went out, as a refused graph, an expert page move or the launch itself can (a fake failure here): the batch is
// not refused, since the scheduler launches a refused batch's rounds again one by one and the first member's would run
// twice; the failure is kept for the failing member's read, and the member after it goes out as it would alone.
bool serial_late_submit_failure(Engine& engine, std::string* err) {
  Session a(&engine), b(&engine), c(&engine);
  for (Session* s : {&a, &b, &c})
    if (!s->init(err)) return false;
  const int32_t prompt[] = {42, 43, 44};
  flyx_gen_params gen{};
  auto* plan = engine.round_plan(0);
  flyx_round_result got{};
  for (Session* s : {&a, &b, &c})
    if (backend->prefill(engine.prefill_plan(), s->seq(), prompt, 3, &gen) || backend->read(s->seq(), &got))
      return *err = backend->last_error(), false;
  flyx_seq* seqs[] = {a.seq(), b.seq(), c.seq()};
  std::vector<int> submitted, kept;
  auto no_refusal = [](int) { return 0; };
  auto keep = [&](int i) { kept.push_back(i); };
  const int rc = cuda::launch_serial_batch(
      3, no_refusal,
      [&](int i) {
        submitted.push_back(i);
        return i == 1 ? -1 : backend->launch(plan, seqs[i], &gen);
      },
      keep);
  check(rc == 0, "a member failing after another's round went out does not refuse the batch (it would run twice)");
  check(submitted == std::vector<int>{0, 1, 2}, "the member after the failing one is submitted as it would be alone");
  check(kept == std::vector<int>{1}, "the failure is kept for the failing member's own read");
  for (Session* s : {&a, &c}) {
    check(backend->read(s->seq(), &got) == 0, "a member that went out reads its round");
    check(backend->read(s->seq(), &got) != 0, "and that round only");
  }
  check(backend->read(b.seq(), &got) != 0, "the failing member has no round to read");
  submitted.clear();
  kept.clear();
  check(cuda::launch_serial_batch(
            3, no_refusal,
            [&](int i) {
              submitted.push_back(i);
              return -1;
            },
            keep) != 0 &&
            submitted == std::vector<int>{0} && kept.empty(),
        "the first member's failure refuses the batch before the next goes out");
  return true;
}

// A round's failure its sequence keeps, at the backend's public entry points: a batch of two whose first member's
// packed PLE row read fails once the batch passed its checks (cpu_ref runs the members in turn; on the CUDA backend the
// failed one is the member whose row read came first).  Until a recovery the failed sequence's read() and launches
// report it, and so do the calls that read or build on its state: checkpoint() (which would keep that state: a new
// checkpoint saved then has nothing to restore), the load of a delta (begin > 0: the healthy member's [3, 4), saved
// after the batch), prefill(), replay_head's choice (its query finds no head) and logits(); a batch with it is refused
// and runs nothing.  It recovers only from a known state: a restore of the checkpoint taken at the prompt's end before
// the batch (a checkpoint a round past the position it failed at is refused, and goes), a rewind to the position it
// read (0: reset) or to the start (1), each leaving no checkpoint, or a whole snapshot's load, which leaves none
// either; each time its next round is a sequence's own.
bool latched_failure(Engine& engine, std::string* err) {
  Session first(&engine), second(&engine), reference(&engine);
  for (Session* s : {&first, &second, &reference})
    if (!s->init(err)) return false;
  const int32_t prompt[] = {42, 43, 44};
  flyx_gen_params gen{};
  flyx_plan* pf = engine.prefill_plan();
  flyx_plan* rd = engine.round_plan(0);
  flyx_round_result r{}, want_prompt{}, want_round{};
  auto refused = [&](const std::string& what) { return *err = what + ": " + backend->last_error(), false; };
  if (backend->prefill(pf, reference.seq(), prompt, 3, &gen) || backend->read(reference.seq(), &want_prompt) ||
      backend->launch(rd, reference.seq(), &gen) || backend->read(reference.seq(), &want_round))
    return refused("the reference sequence's prompt and round");
  auto same = [](const flyx_round_result& a, const flyx_round_result& b) {
    return a.position == b.position && a.n_tokens == b.n_tokens && a.n_tokens > 0 && a.tokens[0] == b.tokens[0];
  };
  auto reports = [&](int rc) { return rc < 0 && std::string(backend->last_error()).find("PLE") != std::string::npos; };
  auto at_prompt = [&](flyx_seq* q) {  // the prompt's pass from the start, its token read
    return backend->rewind(q, 0, 0) == 1 && backend->prefill(pf, q, prompt, 3, &gen) == 0 &&
           backend->read(q, &r) == 0 && same(r, want_prompt);
  };
  enum Recovery { kRestore, kRewindHere, kRewindStart, kSnapshotLoad };
  const char* const names[] = {"a restore", "a rewind to its read position", "a rewind to the start",
                               "a whole snapshot's load"};
  flyx_plan* plans[] = {rd, rd};
  const flyx_gen_params* gens[] = {&gen, &gen};
  std::vector<float> row(size_t(engine.model().desc().vocab));
  for (int how = kRestore; how <= kSnapshotLoad; ++how) {
    const std::string of = std::string("recovery by ") + names[how] + ": ";
    flyx_seq* seqs[] = {first.seq(), second.seq()};
    // Each member at the prompt's end, its state there in checkpoint 0 and that checkpoint's whole snapshot, and
    // checkpoint 2 a round past it, the member back at the prompt's end after (a rewind).
    std::vector<uint8_t> snaps[2];
    for (int i = 0; i < 2; ++i) {
      flyx_seq* q = seqs[i];
      uint64_t bytes = 0;
      if (!at_prompt(q) || backend->checkpoint(q, 0) != 3 || backend->snapshot_bytes(q, 0, 0, &bytes) != 0)
        return refused("a member's checkpoint at the prompt's end");
      snaps[i].resize(size_t(bytes));
      void* piece = snaps[i].data();
      const flyx_host_pieces pieces{&piece, 1, 0, bytes};
      if (backend->snapshot_save(q, 0, 0, &pieces, bytes) != 3) return refused("a member's whole snapshot");
      if (backend->launch(rd, q, &gen) || backend->read(q, &r) || !same(r, want_round) ||
          backend->checkpoint(q, 2) != 4 || backend->rewind(q, 3, want_prompt.tokens[0]) != 1)
        return refused("a member's checkpoint a round past the prompt's end");
    }
    fail_next = true;
    if (backend->launch_batch(plans, seqs, gens, 2) != 0) return refused("a batch past its checks");
    flyx_round_result got{};
    const int read_first = backend->read(seqs[0], &got);
    const int f = reports(read_first) ? 0 : 1;  // the failed member; the other, h, read its round
    flyx_seq *failed = seqs[f], *healthy = seqs[1 - f];
    if (f == 1) check(reports(backend->read(failed, &r)), of + "the failed member's read() reports the failure");
    if ((f == 0 && backend->read(healthy, &got) != 0) || !same(got, want_round))
      return refused("the healthy member's round of the batch");
    check(!fail_next, of + "a member's packed PLE row read failed in the batch");
    check(reports(backend->checkpoint(failed, 1)), of + "checkpoint() reports the failure, keeping no state");
    // A new checkpoint saved on the failed member, then restored (checkpoint 3: none of either member's before): no
    // state kept to restore, the failure standing.
    check(reports(backend->checkpoint(failed, 3)) && backend->restore(failed, 3, want_prompt.tokens[0]) < 0 &&
              reports(backend->launch(rd, failed, &gen)),
          of + "a new checkpoint saved on it keeps no state: its restore is refused, the failure standing");
    uint64_t delta_bytes = 0;  // the healthy member's state at 4 past the prompt's end it shares: [3, 4)
    if (backend->checkpoint(healthy, 1) != 4 || backend->snapshot_bytes(healthy, 1, 3, &delta_bytes) != 0)
      return refused("the healthy member's checkpoint after the batch");
    std::vector<uint8_t> delta(static_cast<size_t>(delta_bytes));
    void* delta_piece = delta.data();
    const flyx_host_pieces delta_pieces{&delta_piece, 1, 0, delta_bytes};
    if (backend->snapshot_save(healthy, 1, 3, &delta_pieces, delta_bytes) != 4)
      return refused("the healthy member's delta from the prompt's end");
    check(reports(backend->snapshot_load(failed, &delta_pieces, delta_bytes, 0)),
          of + "the load of the healthy member's [3, 4) delta is refused, naming the failure");
    check(reports(backend->launch(rd, failed, &gen)) && reports(backend->read(failed, &r)),
          of + "launch() and read() still report the failure");
    check(reports(backend->prefill(pf, failed, prompt, 3, &gen)), of + "prefill() reports the failure");
    check(backend->replay_head(pf, failed, nullptr) == 0, of + "replay_head's query finds no head to replay");
    check(reports(backend->replay_head(pf, failed, &gen)), of + "replay_head's choice reports the failure");
    check(backend->logits(failed, 0, row.data()) < 0, of + "logits() is refused");
    check(reports(backend->launch_batch(plans, seqs, gens, 2)) && backend->read(healthy, &r) != 0,
          of + "a batch with the failed member is refused and runs nothing");
    // The recovery, then its next round.
    const std::vector<uint8_t>& snap = snaps[f];
    int rc = -1;
    bool reset = false;
    if (how == kRestore) {
      check(backend->restore(failed, 2, want_round.tokens[0]) < 0,
            of + "the checkpoint a round past the position it failed at is refused");
      rc = backend->restore(failed, 0, want_prompt.tokens[0]);
      check(rc == 3, of + "the checkpoint at the prompt's end taken before the batch restores it (" +
                         std::to_string(rc) + ")");
    } else if (how == kSnapshotLoad) {
      void* piece = const_cast<uint8_t*>(snap.data());
      const flyx_host_pieces pieces{&piece, 1, 0, uint64_t(snap.size())};
      rc = backend->snapshot_load(failed, &pieces, snap.size(), want_prompt.tokens[0]);
      check(rc == 3, of + "the whole snapshot of the prompt's end loads (" + std::to_string(rc) + ")");
    } else {
      const int32_t to = how == kRewindHere ? 3 : 0;
      rc = backend->rewind(failed, to, 0);
      check(rc == int(to == 0), of + "the rewind resets it, 1 only at the start (" + std::to_string(rc) + ")");
      reset = true;
    }
    if (reset && (backend->prefill(pf, failed, prompt, 3, &gen) || backend->read(failed, &r) || !same(r, want_prompt)))
      return refused(of + "the prompt's pass after the reset");
    check(backend->launch(rd, failed, &gen) == 0 && backend->read(failed, &r) == 0 && same(r, want_round),
          of + "its next round is a sequence's own");
    if (how == kRestore)
      check(backend->restore(failed, 2, 0) == -1, of + "no checkpoint past the position restored stands");
    else
      check(backend->restore(failed, 0, 0) == -1 && backend->restore(failed, 2, 0) == -1,
            of + "no checkpoint of the failed state's sequence stands");
  }
  return true;
}

bool session_recovery(const char* file, const char* backend_name, std::string* err) {
  EngineOptions options;
  options.backend = backend_name;
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  if (!open_backend(options, &lib, &backend, &device, err)) return false;
  auto delegated = *backend;
  delegated.open = open_table;
  delegated.rewind = rewind_checked;
  flyx_test_delegate(&delegated);
  options.backend = "test-host-kv";
  options.max_ctx = 128;
  options.speculative = false;
  options.ple_placement = FLYX_PLE_DISK;
  Engine engine;
  if (!engine.load(file, options, err)) return false;
  Session session(&engine), fresh(&engine);
  if (!session.init(err) || !fresh.init(err)) return false;
  GenerateRequest request;
  request.prompt = {42, 43, 44};
  request.max_new_tokens = 6;
  request.ignore_eos = true;
  auto run = [&](Session& s, std::vector<int32_t>& tokens, bool fail_decode = false) {
    GenerateResult r;
    return generate(s, request, [&](std::string_view, const int32_t* t, int n) {
      tokens.insert(tokens.end(), t, t + n);
      if (fail_decode && n) fail_next = true;
      return true;
    }, &r, err);
  };
  std::vector<int32_t> failed, recovered, expected;
  const auto* original_seq = session.seq();
  observed_reset = false;
  fail_next = true;
  check(run(session, failed) != 0 && err->find("PLE") != std::string::npos, "positioned read error reaches the caller");
  check(!fail_next && failed.empty() && observed_reset && session.state_pos() == 0,
        "failed read yields no token and Generation resets the session");
  read_failed = false;
  observed_reset = false;
  check(run(session, failed, true) != 0 && err->find("PLE") != std::string::npos,
        "transient failure after emitting the prefill anchor reaches the caller");
  check(read_failed && observed_reset && !failed.empty() && failed.size() < 6,
        "failed decode drops remaining rounds and resets the same sequence");
  if (run(session, recovered) || run(fresh, expected)) return false;
  check(session.seq() == original_seq && recovered.size() == 6 && recovered == expected,
        "a subsequent request on the original sequence matches a fresh session");
  const bool cuda_backend = std::string(backend_name) == "cuda";
  if (!batch_recovery(engine, cuda_backend, err) || !serial_late_submit_failure(engine, err) ||
      !latched_failure(engine, err))
    return false;
  // CUDA reads a round's rows on its own stream after the launch (a failure latched for its read): no launch fails.
  return cuda_backend || late_member_failure(engine, err);
}

// The engine resolves AUTO itself (the backend's estimate, or the host's room where the backend has none) and opens
// with AUTO where that put the table in host memory: the backend then pins it where page-locked memory has room and
// otherwise reads it from its file, where a table the options keep in host memory is copied whole (CUDA's bind.cpp).
int open_placement = -1;
int open_recording(const flyx_model_desc* d, const flyx_open_options* opts, flyx_bmodel** model) {
  open_placement = opts ? opts->ple_placement : -1;
  return open_table(d, opts, model);
}
// A device short of room for the table: AUTO's estimate puts it in host memory.
int estimate_on_host(const flyx_model_desc* d, const flyx_open_options* opts, uint64_t free, uint64_t total,
                     flyx_load_estimate* out) {
  const int rc = backend->estimate_load(d, opts, free, total, out);
  if (rc == 0 && opts && opts->ple_placement == FLYX_PLE_AUTO) out->ple_placement = FLYX_PLE_HOST;
  return rc;
}
bool auto_keeps_fallback(const char* file, const char* backend_name, std::string* err) {
  EngineOptions options;
  options.backend = backend_name;
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  if (!open_backend(options, &lib, &backend, &device, err)) return false;
  auto delegated = *backend;
  delegated.open = open_recording;
  if (delegated.estimate_load) delegated.estimate_load = estimate_on_host;
  flyx_test_delegate(&delegated);
  options.backend = "test-host-kv";
  options.max_ctx = 128;
  options.speculative = false;
  fail_after = -1;
  for (const int placement : {int(FLYX_PLE_AUTO), int(FLYX_PLE_HOST)}) {
    options.ple_placement = placement;
    open_placement = -1;
    Engine engine;
    if (!engine.load(file, options, err)) return false;
    check(open_placement == placement, placement == FLYX_PLE_AUTO
                                           ? "a table AUTO puts in host memory opens as AUTO, its file the fallback"
                                           : "a table the options keep in host memory opens as HOST");
    Session session(&engine);
    if (!session.init(err)) return false;
    GenerateRequest request;
    request.prompt = {42, 43, 44};
    request.max_new_tokens = 2;
    request.ignore_eos = true;
    GenerateResult result;
    int n = 0;
    auto count = [&](std::string_view, const int32_t*, int tokens) {
      n += tokens;
      return true;
    };
    if (generate(session, request, count, &result, err)) return false;
    check(n == 2, "and it generates");
  }
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  queued_failure();
  budget_boundaries();
  std::string err;
  const bool ok = session_recovery(argv[1], argv[2], &err);
  check(ok, err);
  err.clear();
  check(auto_keeps_fallback(argv[1], argv[2], &err), err);
  return test::finish("ple_recovery");
}
