// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include <atomic>
#include <deque>
#include <string>
#include <vector>

#include "backends/cuda/loader/ple_budget.h"
#include "backends/cuda/runtime/ple_io.h"
#include "core/exec/generation.h"
#include "core/interfaces/options.h"
#include "core/os/os.h"
#include "core/plan/budget.h"
#include "core/session/session.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
extern "C" void flyx_test_delegate(const flyx_backend_api*);

namespace {
const flyx_backend_api* backend;
flyx_tensor_view table;
decltype(table.read_at) read_row;
decltype(table.read_batch) read_rows;  // ABI 122: where the file reads pages in batches (Windows)
std::atomic<bool> fail_next{false};
std::atomic<int> reads{0};  // read_at and read_batch calls, a batch one
std::atomic<int> fail_after{-1};  // the reads to let through before one fails (negative: none fails)
bool observed_reset = false;
std::atomic<bool> read_failed{false};

int open_placement = -1;
std::string open_options;  // the options the engine opened the model with
uint64_t qsa_bytes = 0;    // the host bytes a position of QSA K/V takes, as the backend reports them (0: its own)

template <class Open>
int with_table_reader(const flyx_model_desc* d, const flyx_open_options* opts, Open open) {
  open_placement = opts ? opts->ple_placement : -1;
  open_options = opts && opts->options ? opts->options : "";
  auto desc = *d;
  std::vector<flyx_weight> weights(d->weights, d->weights + d->n_weights);
  for (int i = 0; i < d->n_blocks; ++i) {
    if (d->blocks[i].kind != FLYX_BLOCK_PLE) continue;
    auto& weight = weights[d->blocks[i].ple.table];
    if (weight.t == &table) continue;  // shared table, wrap its file reader only once
    table = *weight.t;
    read_row = table.read_at;
    read_rows = table.read_batch;
    table.read_at = [](const void* file, uint64_t at, void* dst, size_t bytes) {
      ++reads;
      if (fail_next.exchange(false) || fail_after.fetch_sub(1) == 0) {
        read_failed = true;
        return -1;
      }
      return read_row(file, at, dst, bytes);
    };
    if (read_rows)
      table.read_batch = [](const void* file, const flyx_page_read* reqs, size_t count) {
        ++reads;
        if (fail_next.exchange(false) || fail_after.fetch_sub(1) == 0) {
          read_failed = true;
          return -1;
        }
        return read_rows(file, reqs, count);
      };
    weight.t = &table;
  }
  desc.weights = weights.data();
  return open(&desc);
}

void intercept_opens(flyx_backend_api& api) {
  api.open = [](const flyx_model_desc* d, const flyx_open_options* opts, flyx_bmodel** out) {
    return with_table_reader(d, opts, [&](const auto* desc) { return backend->open(desc, opts, out); });
  };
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
    unsigned read_no = 40, seq_no = 42;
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
  check(interfaces::host_ple_placement(table, true, 12400 * (gb / 1000), 96 * mib, room) == FLYX_PLE_DISK &&
            interfaces::ple_host_bytes(FLYX_PLE_DISK, table, 96 * mib) == 96 * mib,
        "a table past the pinned room is read from its file, through its row cache");
  check(interfaces::host_ple_placement(table, true, 12400 * (gb / 1000), 0, room) == FLYX_PLE_DISK &&
            interfaces::ple_host_bytes(FLYX_PLE_DISK, table, 0) == 0,
        "and without a row cache, from its file alone");
  check(interfaces::ple_host_bytes(FLYX_PLE_DISK, 4 * mib, 96 * mib) == 4 * mib,
        "a row cache is never counted past the table it caches");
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
  fail_next = true;
  const bool fault = backend->prefill(engine.prefill_plan(), faulted.seq(), prompt, 3, &gen) != 0;
  check(fault && !fail_next, "second sequence experienced a real disk fault");
  flyx_plan* plans[] = {plan, plan};
  flyx_seq* seqs[] = {healthy.seq(), faulted.seq()};
  const flyx_gen_params* gens[] = {&gen, &gen};
  // cpu_ref completes reads synchronously. Exercise the CUDA fallback with the same live CPU
  // sequences and known failure; on CUDA the host callback owns the actual sticky error.
  int rc = cuda_backend ? backend->launch_batch(plans, seqs, gens, 2) :
      cuda::launch_serial_batch(2, [&](int i) { return i == 1 && fault ? -1 : 0; },
                                [&](int i) { return backend->launch(plans[i], seqs[i], gens[i]); }, [](int) {});
  check(rc != 0, "latched error rejects the two-sequence batch");
  check(backend->read(healthy.seq(), &result) != 0, "batch rejection queued no round on the healthy sequence");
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
// the round that ran would run twice; the failure is the member's own, read from it where its round would be.  A
// first batch, with nothing else of the member's to read.  A second with a round of its own before the batch unread
// (two rounds launched and unread, the failed one among them: FLYX_MAX_IN_FLIGHT): it reads that round, launches its
// next one with the failure unread, and reads the failure ahead of it.  Each round read is the reference's.
bool late_member_failure(Engine& engine, std::string* err) {
  Session a(&engine), b(&engine), reference(&engine);
  for (Session* s : {&a, &b, &reference})
    if (!s->init(err)) return false;
  const int32_t prompt[] = {42, 43, 44};
  flyx_gen_params gen{};
  auto* plan = engine.round_plan(0);
  flyx_round_result want{}, next{};  // the reference's first two rounds
  for (Session* s : {&a, &b, &reference})
    if (backend->prefill(engine.prefill_plan(), s->seq(), prompt, 3, &gen) || backend->read(s->seq(), &want))
      return *err = backend->last_error(), false;
  // A round of the reference's, and the reads it makes: a's will make as many.
  auto reference_round = [&](flyx_round_result* round) {
    reads = 0;
    return backend->launch(plan, reference.seq(), &gen) == 0 && backend->read(reference.seq(), round) == 0;
  };
  if (!reference_round(&want)) return *err = backend->last_error(), false;
  const int per_round = reads.load();
  check(per_round > 0, "a round reads its rows from the table's file");
  flyx_plan* plans[] = {plan, plan};
  flyx_seq* seqs[] = {a.seq(), b.seq()};
  const flyx_gen_params* gens[] = {&gen, &gen};
  // The batch of a and b after `through` reads: a's go through, b's first one fails.
  auto batch_failing_b = [&](int through) {
    read_failed = false;
    fail_after = through;
    const int rc = backend->launch_batch(plans, seqs, gens, 2);
    fail_after = -1;
    return rc;
  };
  flyx_round_result got{};
  auto reads_round = [&](Session& s, const flyx_round_result& round) {
    return backend->read(s.seq(), &got) == 0 && got.position == round.position && got.n_tokens == round.n_tokens &&
           got.tokens[0] == round.tokens[0];
  };
  auto reads_error = [&](Session& s, const char* text) {
    return backend->read(s.seq(), &got) != 0 && std::string(backend->last_error()).find(text) != std::string::npos;
  };
  int rc = batch_failing_b(per_round);
  check(read_failed, "the second member's row read failed");
  check(rc == 0, "a member failing after another ran does not refuse the batch (its rounds would run again)");
  check(reads_round(a, want), "the member that ran reads its round");
  check(backend->read(a.seq(), &got) != 0, "and that round only");
  check(reads_error(b, "PLE"), "the member that failed reads its own failure");
  check(reads_error(b, "no round in flight"), "and its failure once");

  if (!reference_round(&next)) return *err = backend->last_error(), false;
  const int per_next = reads.load();
  if (backend->launch(plan, b.seq(), &gen)) return *err = backend->last_error(), false;  // (unread at the batch)
  rc = batch_failing_b(per_next);
  check(read_failed && rc == 0, "a member with a round of its own unread fails the same way");
  check(reads_round(a, next), "the member that ran reads that batch's round");
  check(reads_round(b, want), "the member that failed reads the round it launched before the batch first");
  if (backend->launch(plan, b.seq(), &gen)) return *err = backend->last_error(), false;  // (the failure unread)
  check(reads_error(b, "PLE"), "then its own failure, before the round it launched after the batch");
  check(reads_round(b, next), "then that round, the one it gets alone");
  check(reads_error(b, "no round in flight"), "and that failure once");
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

bool session_recovery(const char* file, const char* backend_name, std::string* err) {
  EngineOptions options;
  options.backend = backend_name;
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  if (!open_backend(options, &lib, &backend, &device, err)) return false;
  auto delegated = *backend;
  intercept_opens(delegated);
  delegated.rewind = rewind_checked;
  flyx_test_delegate(&delegated);
  options.backend = "test-host-kv";
  options.max_ctx = 128;
  options.speculative = false;
  options.ple_placement = FLYX_PLE_DISK;
  options.ple_hot_bytes = 0;  // no row cache: every row a read of the file, so each injected fault meets one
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
  if (!batch_recovery(engine, cuda_backend, err) || !serial_late_submit_failure(engine, err)) return false;
  // CUDA reads a round's rows on its own stream after the launch (a failure latched for its read): no launch fails.
  return cuda_backend || late_member_failure(engine, err);
}

// The engine resolves AUTO itself, before the open: a file-backed table this small goes whole into host memory, which
// holds it beside every weight, but stays in its file on WDDM memory, where page-locked memory has no room for it
// (pinned_host_mb=0) and where the K/V may take the host memory first (--kv-ram's bytes; positions past --kv-gpu under
// --kv-ram auto; QSA K/V the backend may host, unless --kv-ram 0).  A table the options keep in host memory that finds
// no page-locked room is a pageable copy, or read from its file with ple_unpinned=file, which the engine gives CUDA for
// a table auto keeps there and for none other.  Each load generates, and reads rows from the file only where the table
// is read from it.
bool auto_keeps_fallback(const char* file, const char* backend_name, std::string* err) {
  EngineOptions options;
  options.backend = backend_name;
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  if (!open_backend(options, &lib, &backend, &device, err)) return false;
  auto delegated = *backend;
  intercept_opens(delegated);
  delegated.qsa_host_bytes_per_position = [](const flyx_model_desc* d, const flyx_open_options* opts, uint64_t* out) {
    *out = qsa_bytes;
    return qsa_bytes || !backend->qsa_host_bytes_per_position ? 0 : backend->qsa_host_bytes_per_position(d, opts, out);
  };
  flyx_test_delegate(&delegated);
  options.backend = "test-host-kv";
  options.max_ctx = 128;
  options.speculative = false;
  options.ple_hot_bytes = 0;  // no row cache: a table read from its file reads each row a generation takes there
  fail_after = -1;
  const bool wddm = plan::wddm_device_memory(os::gpu_memory_paged(), device.reserve_floor);
  const int auto_home = wddm ? FLYX_PLE_DISK : FLYX_PLE_HOST;
  struct Case {
    std::string what;
    int placement, expected;
    bool reads_file;  // a generation reads the table's rows from its file
    std::string backend_options;
    int64_t kv_ram = -1;
    int kv_gpu = -1;
    uint64_t qsa = 0;  // a position's QSA K/V the backend reports it may host
  };
  const uint64_t ram = os::host_memory().total;
  const bool cuda = std::string(backend_name) == "cuda";
  std::vector<Case> cases = {
      {"auto", FLYX_PLE_AUTO, auto_home, wddm, ""},
      {"host", FLYX_PLE_HOST, FLYX_PLE_HOST, false, ""},
      {"auto beside --kv-ram of the machine's RAM", FLYX_PLE_AUTO, FLYX_PLE_DISK, true, "", int64_t(ram)},
      {"auto beside QSA K/V the backend may host, the machine's RAM a position", FLYX_PLE_AUTO, FLYX_PLE_DISK, true, "",
       -1, -1, ram},
      {"auto beside that QSA K/V under --kv-ram 0, which hosts none", FLYX_PLE_AUTO, auto_home, wddm, "", 0, -1, ram},
  };
  if (cuda) {
    cases.push_back({"auto with nothing to pin", FLYX_PLE_AUTO, FLYX_PLE_DISK, true, "pinned_host_mb=0"});
    cases.push_back({"host with nothing to pin: a pageable copy", FLYX_PLE_HOST, FLYX_PLE_HOST, false,
                     "pinned_host_mb=0"});
    cases.push_back({"host with nothing to pin and ple_unpinned=file: its file", FLYX_PLE_HOST, FLYX_PLE_HOST, true,
                     "pinned_host_mb=0,ple_unpinned=file"});
  } else {
    // The reference backend holds every position in its own memory whatever the tiers: this checks the engine's choice.
    cases.push_back({"auto beside positions past --kv-gpu under --kv-ram auto", FLYX_PLE_AUTO, FLYX_PLE_DISK, true, "",
                     -1, 64});
  }
  for (const Case& c : cases) {
    options.ple_placement = c.placement;
    options.backend_options = c.backend_options;
    options.kv_ram = c.kv_ram;
    options.kv_gpu = c.kv_gpu;
    options.kv_method = c.kv_gpu >= 0 ? "exact" : "auto";
    open_placement = -1;
    qsa_bytes = c.qsa;
    Engine engine;
    if (!engine.load(file, options, err)) return *err = c.what + ": " + *err, false;
    check(open_placement == c.expected, c.what + ": the table opens at " + std::to_string(open_placement) +
                                            " (expected " + std::to_string(c.expected) + ")");
    // The engine names the file for CUDA where auto keeps the table in host memory, and nowhere else.
    const bool file_named = c.backend_options.find("ple_unpinned=file") != std::string::npos ||
                            (cuda && c.placement == FLYX_PLE_AUTO && c.expected == FLYX_PLE_HOST);
    check((open_options.find("ple_unpinned=file") != std::string::npos) == file_named,
          c.what + (file_named ? ": the open reads ple_unpinned=file" : ": no ple_unpinned=file in the open"));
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
    reads = 0;
    if (generate(session, request, count, &result, err)) return *err = c.what + ": " + *err, false;
    check(n == 2, c.what + ": it generates");
    check((reads > 0) == c.reads_file,
          c.what + (c.reads_file ? ": its rows read from the file" : ": no row read from the file"));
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
