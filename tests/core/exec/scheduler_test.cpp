// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The Scheduler (core/exec/scheduler.h) on the tiny model: requests that run at
// once take turns on the GPU thread and each gives what it gives alone; a
// request whose session is busy waits without holding up the ones behind it;
// the same conversation again cancels the running one, while raw prompts of
// different clients that are the same or extend one another all run (raw-clients);
// a queued job can be cancelled; a prompt longer than the context is refused
// when it starts.  With `dv`, a DV file's rounds in requests at once (dv_main).
//
//   scheduler_test MODEL.flyx BACKEND [dv | queue | history | raw-clients | session-keys | newcomer | batch-limits
//                                     | ...]
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/exec/generation.h"
#include "core/exec/scheduler.h"
#include "core/os/os.h"
#include "nlohmann/json.hpp"
#include "tests/common/check.h"

using namespace flyx;

extern "C" void flyx_test_delegate(const flyx_backend_api*);

namespace {

// A job's events, read on a thread of their own as an HTTP handler would.
struct Reply {
  std::shared_ptr<Job> job;
  std::string text, error;
  std::string reuse;  // how its prompt's prefix was reused
  int reused = 0;
  bool done = false;
  bool superseded = false;
  bool unavailable = false;
  int finish = 0;
  int new_tokens = 0;
  int grammar_fixes = 0;
  double first_ms = 0, last_ms = 0;  // the first piece of text, the last event
  std::atomic<bool> started{false};  // text has arrived: the request is running
  std::thread reader;

  void read() {
    JobEvent ev;
    while (job->next(&ev, 120000)) {
      last_ms = os::now_ms();
      if (ev.kind == JobEvent::kContent) {
        if (first_ms == 0) first_ms = last_ms;
        text += ev.text;
        started.store(true);
      } else if (ev.kind == JobEvent::kDone) {
        done = true;
        superseded = ev.superseded;
        finish = ev.result.usage.finish_reason;
        new_tokens = ev.result.usage.new_tokens;
        grammar_fixes = ev.result.grammar_fixes;
        reuse = ev.result.reuse;
        reused = ev.result.usage.reused_tokens;
        return;
      } else if (ev.kind == JobEvent::kError) {
        error = ev.text;
        superseded = ev.superseded;
        unavailable = ev.unavailable;
        return;
      }
    }
    error = "no event for two minutes";
  }
  void wait() {
    if (reader.joinable()) reader.join();
  }
  // Until its first text is here (or it ended without any).
  void wait_started() {
    while (!started.load() && !job->finished()) std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  ~Reply() { wait(); }
};

// Greedy, a fixed number of tokens (as many as the context leaves): the same text every time.
Request raw(const Scheduler& sched, const std::string& label, const std::string& text, int n) {
  Request rq;
  rq.chat = false;
  rq.text = text;
  rq.label = label;
  rq.gen.max_new_tokens = std::max(1, std::min(n, sched.max_ctx() - sched.count_text_tokens(text) - 24));
  rq.gen.ignore_eos = true;
  return rq;
}

std::unique_ptr<Reply> send(Scheduler& sched, const Request& rq, double arrived_at = -1) {
  auto r = std::make_unique<Reply>();
  std::string err;
  int status = 0;
  r->job = sched.submit(rq, &err, &status, arrived_at);
  if (!r->job) {
    r->error = "submit: " + err;
    return r;
  }
  r->reader = std::thread([p = r.get()] { p->read(); });
  return r;
}

std::string words(const char* word, int n) {
  std::string s;
  for (int i = 0; i < n; ++i) s += std::string(word) + " ";
  return s;
}

// The labels of the last n finished requests, oldest first.
std::vector<std::string> finished(const Scheduler& sched, size_t n) {
  TelemetrySnapshot t;
  flyx_device_stats d{};
  bool device_ok = false;
  sched.telemetry(&t, &d, &device_ok);
  std::vector<std::string> out;
  for (size_t i = std::min(n, t.recent.size()); i-- > 0;) out.push_back(t.recent[i].label);
  return out;
}

// What the scheduler recorded of the newest finished request with this label, and how many requests finished after
// it (-1: none with the label).
struct Finished {
  RequestRecord record;
  int after = -1;
};
Finished finished_as(const Scheduler& sched, const std::string& label) {
  TelemetrySnapshot t;
  flyx_device_stats d{};
  bool device_ok = false;
  sched.telemetry(&t, &d, &device_ok);
  for (size_t i = 0; i < t.recent.size(); ++i)
    if (t.recent[i].label == label) return {t.recent[i], int(i)};
  return {};
}

void check_queue(Scheduler& sched) {
  auto busy = send(sched, raw(sched, "busy", "Keep generating.", 1500));
  busy->wait_started();
  Request again = raw(sched, "replaced", "Wait here.", 1);
  again.conversation_id = "queued client";  // a raw prompt is replaced only by its own conversation
  auto replaced = send(sched, again);
  again.label = "front";
  auto head = send(sched, again);
  auto cancelled = send(sched, raw(sched, "cancelled", "Cancel this.", 1));
  cancelled->job->cancel();
  cancelled->wait();
  replaced->wait();
  check(replaced->superseded && replaced->error == "cancelled", "a newer request replaced the queued original");
  check(!cancelled->superseded && cancelled->error == "cancelled" && !busy->job->finished() && !head->job->finished(),
        "a cancellation behind the queue head returns while the only slot remains busy");
  head->wait();
  busy->wait();
  check(head->error.rfind("timed out waiting in the queue", 0) == 0 && busy->done,
        "the queued request reaches its timeout while the running one completes");
  TelemetrySnapshot t;
  flyx_device_stats device{};
  bool device_ok = false;
  sched.telemetry(&t, &device, &device_ok);
  bool saw_cancel = false, saw_timeout = false, saw_replaced = false;
  for (const auto& r : t.recent) {
    if (r.session || r.output_tokens) continue;
    if (r.label == "replaced") saw_replaced = r.status == "cancelled" && r.superseded;
    if (r.label == "cancelled") saw_cancel = r.status == "cancelled" && !r.superseded;
    if (r.label == "front") saw_timeout = r.status == "error" && r.error == head->error && r.queue_ms >= 100;
  }
  check(saw_replaced && saw_cancel && saw_timeout && t.totals.requests == 4 && t.totals.cancelled == 2 && t.totals.errors == 1,
        "recent requests and totals include a queue cancellation and timeout without a session");
}

// Raw prompts of different clients: the same text, or a text that extends another client's, is another request, and
// each reaches its own token limit; only a shared conversation id makes the later one replace the earlier.  One
// session (main sets max_sessions 1), so a later request waits in the queue while the earlier one runs.
void check_raw_clients(Scheduler& sched, int long_reply) {
  auto own_end = [](const Reply& r, const Request& rq) {
    return r.done && !r.superseded && r.finish == FLYX_FINISH_LENGTH && r.new_tokens == rq.gen.max_new_tokens;
  };
  auto superseded = [](const Reply& r) { return r.done && r.superseded && r.finish == FLYX_FINISH_CANCEL; };
  // Both queued behind a third client's request.
  {
    const Request busy_rq = raw(sched, "busy", "Keep generating.", long_reply);
    const Request cat = raw(sched, "cat", "cat", 6), catalog = raw(sched, "catalog", "catalog", 6);
    auto busy = send(sched, busy_rq);
    busy->wait_started();
    auto first = send(sched, cat);
    auto second = send(sched, catalog);
    const bool queued = !busy->job->finished();
    busy->wait();
    first->wait();
    second->wait();
    check(queued && own_end(*busy, busy_rq) && own_end(*first, cat) && own_end(*second, catalog),
          "two queued raw prompts, one extending the other's: both reach their own limits (" + first->error +
              second->error + ")");
  }
  // The first running when the second arrives.
  {
    const Request cat = raw(sched, "cat", "cat", long_reply), catalog = raw(sched, "catalog", "catalog", 6);
    auto first = send(sched, cat);
    first->wait_started();
    auto second = send(sched, catalog);
    const bool running = !first->job->finished();
    first->wait();
    second->wait();
    check(running && own_end(*first, cat) && own_end(*second, catalog),
          "a raw prompt extending another client's running one leaves it running: both reach their own limits (" +
              first->error + second->error + ")");
  }
  // The same anonymous prompt, sampled with another seed: queued, and while the first runs.
  {
    Request one = raw(sched, "seed 1", "Pick a number:", long_reply);
    one.gen.sampling = SamplingParams{0.9f, 0.9f, 40, 1};
    Request two = one;
    two.label = "seed 2";
    two.gen.sampling.seed = 2;
    two.gen.max_new_tokens = 6;
    Request three = two;
    three.label = "seed 3";
    three.gen.sampling.seed = 3;
    auto first = send(sched, one);
    first->wait_started();
    auto second = send(sched, two);
    auto third = send(sched, three);
    const bool running = !first->job->finished();
    first->wait();
    second->wait();
    third->wait();
    check(running && own_end(*first, one) && own_end(*second, two) && own_end(*third, three),
          "the same anonymous raw prompt with other seeds, running and queued: each reaches its own limit (" +
              first->error + second->error + third->error + ")");
  }
  // Another client's id: the same prompt is still another request.
  {
    Request mine = raw(sched, "mine", "Tell the story.", long_reply);
    mine.conversation_id = "client 1";
    Request theirs = raw(sched, "theirs", "Tell the story.", 6);
    theirs.conversation_id = "client 2";
    auto first = send(sched, mine);
    first->wait_started();
    auto second = send(sched, theirs);
    first->wait();
    second->wait();
    check(own_end(*first, mine) && own_end(*second, theirs),
          "the same raw prompt under two conversation ids: both reach their own limits");
  }
  // The documented replacement: the same conversation id, the same prompt or one that extends it.
  for (const char* next : {"Tell the story.", "Tell the story. Then another."}) {
    Request told = raw(sched, "told", "Tell the story.", long_reply);
    told.conversation_id = "client 1";
    Request retold = raw(sched, "retold", next, 6);
    retold.conversation_id = told.conversation_id;
    auto first = send(sched, told);
    first->wait_started();
    auto second = send(sched, retold);
    first->wait();
    second->wait();
    check(superseded(*first) && own_end(*second, retold),
          std::string("a raw prompt with the running one's conversation id replaces it (") + next + ")");
  }
}

void check_prewarmed_history(Scheduler& sched) {
  const std::string prefix = words("Shared input", 31);
  auto branch = send(sched, raw(sched, "long branch", prefix + "Alpha " + words("Detailed old branch", 55), 4));
  branch->wait();
  Request warm = raw(sched, "warm prefix", prefix, 1);
  warm.gen.prefill_only = true;
  auto ready = send(sched, warm);
  ready->wait();
  const double arrived_at = os::now_ms() - 1000;  // time spent in a caller before submit
  auto follow = send(sched, raw(sched, "follow", prefix + "Beta and a new detail.", 4), arrived_at);
  follow->wait();
  check(branch->done && ready->done && follow->done && follow->reused == sched.count_text_tokens(prefix),
        "an extension of an entire prewarmed history uses its live state even when an older branch matches as many "
        "bytes (" + std::to_string(follow->reused) + " reused, " + follow->reuse + ")");
  TelemetrySnapshot t;
  flyx_device_stats device{};
  bool device_ok = false;
  sched.telemetry(&t, &device, &device_ok);
  check(t.recent.size() == 3 && t.recent[0].ttft_ms >= 1000 && t.recent[0].ttft_ms <= follow->first_ms - arrived_at &&
            t.recent[1].ttft_ms < 0 && t.recent[2].ttft_ms >= t.recent[2].queue_ms,
        "TTFT includes time before submit, is absent on prewarm, and defaults to submit for a direct caller");
}

// Requests that name their session (Request::session_key): two sessions with the same system prompt and the same
// first question stay on slots of their own, where requests without a key share the slot by prefix as before; an
// unrelated request of a session takes the place of another key's slot rather than its own; a request continuing the
// whole history of another key's idle slot takes it over; a session that outgrows its request-sized slot moves to a
// larger one of its own and leaves the other session's slot as it was.
void check_session_keys(const char* model, EngineOptions eo, SchedulerOptions so) {
  // A template whose generation prompt is the same for every conversation: a follow-up extends the whole history.
  eo.chat_template = "{% for m in messages %}{{ m.role }}:{{ m.content }}|{% endfor %}"
                     "{% if add_generation_prompt %}assistant:{% endif %}";
  // A short reply by default, so that the session the load reserves (sized for a request with no max_tokens) is a
  // request-sized slot like the ones this reads, not the whole context's.  Every request here names its own length.
  eo.max_new_tokens = 64;
  const std::string kS(32, 'a'), kT(32, 'b'), kR(32, 'c');
  auto chat = [](const std::string& label, const std::string& key, std::vector<ChatMessage> messages, int n) {
    Request rq;
    rq.label = label;
    rq.session_key = key;
    rq.messages = std::move(messages);
    rq.gen.max_new_tokens = n;
    rq.gen.ignore_eos = true;
    return rq;
  };
  auto ran = [](Scheduler& sched, const Request& rq, std::string* reply = nullptr) {
    auto r = send(sched, rq);
    r->wait();
    if (reply) *reply = r->text;
    const RequestRecord rec = finished_as(sched, rq.label).record;
    check(r->done, rq.label + " ends " + r->error);
    return std::make_pair(rec, r->reused);
  };
  const std::vector<ChatMessage> opening = {{"system", words("shared agent instructions", 24), std::nullopt, {}, ""},
                                            {"user", "Start the task.", std::nullopt, {}, ""}};
  {
    so.max_sessions = 2;
    Scheduler sched(model, eo, so);
    std::string err;
    if (!sched.ok(&err)) return check(false, err);
    // Without keys, the same opening continues the slot that holds it (prefix matching as before).
    std::string reply;
    const auto [plain1, plain1_reused] = ran(sched, chat("plain 1", "", opening, 6), &reply);
    const auto [plain2, plain2_reused] = ran(sched, chat("plain 2", "", opening, 6));
    check(plain1.session && plain2.session == plain1.session && plain2_reused > plain1_reused &&
              plain1.session_key.empty() && plain1.keyed == RequestRecord::Keyed::kNone,
          "without session keys, the same opening continues the slot that holds it");
    // With keys: T's opening, the same as S's, does not take S's slot, and each follow-up continues its own.
    const auto [s1, rs1] = ran(sched, chat("S 1", kS, opening, 6), &reply);
    const auto [t1, rt1] = ran(sched, chat("T 1", kT, opening, 6));
    check(s1.session && t1.session && s1.session != t1.session && s1.session_key == kS.substr(0, 8) &&
              t1.keyed == RequestRecord::Keyed::kOther,
          "two sessions with the same system prompt and first question get slots of their own");
    auto follow = opening;
    follow.push_back({"assistant", reply, std::nullopt, {}, ""});
    follow.push_back({"user", "Continue with the next step.", std::nullopt, {}, ""});
    const auto [s2, rs2] = ran(sched, chat("S 2", kS, follow, 6), &reply);
    const auto [t2, rt2] = ran(sched, chat("T 2", kT, follow, 6));
    check(s2.session == s1.session && t2.session == t1.session && s2.keyed == RequestRecord::Keyed::kOwn &&
              t2.keyed == RequestRecord::Keyed::kOwn && rs2 > rs1 && rt2 > rt1,
          "each session's identical follow-up continues its own slot (" + std::to_string(rs2) + " and " +
              std::to_string(rt2) + " tokens reused)");
    // S's slot is now the least recently used.  S's unrelated request (a title, say) takes the place of T's slot,
    // not of S's own: S's conversation is the one about to come back.
    std::vector<ChatMessage> aside = {{"system", "Name the conversation in three words.", std::nullopt, {}, ""},
                                      {"user", "A request of its own.", std::nullopt, {}, ""}};
    const auto [title, rti] = ran(sched, chat("S title", kS, aside, 4));
    check(title.session == t2.session && title.session != s2.session,
          "a session's unrelated request reclaims another key's idle slot before its own");
    follow.push_back({"assistant", reply, std::nullopt, {}, ""});
    follow.push_back({"user", "And the last step.", std::nullopt, {}, ""});
    const auto [s3, rs3] = ran(sched, chat("S 3", kS, follow, 6), &reply);
    check(s3.session == s2.session && s3.keyed == RequestRecord::Keyed::kOwn && rs3 > rs2,
          "and S's next turn continues its live slot (" + std::to_string(rs3) + " tokens reused)");
    // A conversation resent under a new key continues the whole history of the slot that holds it (a prewarm's: its
    // history is its prompt, which the resent conversation extends byte for byte).
    follow.push_back({"assistant", reply, std::nullopt, {}, ""});
    follow.push_back({"user", "Summarize.", std::nullopt, {}, ""});
    Request warm = chat("S warm", kS, follow, 4);
    warm.gen.prefill_only = true;
    const auto [s4, rs4] = ran(sched, warm);
    follow.push_back({"assistant", "Done.", std::nullopt, {}, ""});
    follow.push_back({"user", "And then?", std::nullopt, {}, ""});
    const auto [r1, rr1] = ran(sched, chat("R 1", kR, follow, 4));
    check(s4.session == s3.session && r1.session == s3.session && r1.keyed == RequestRecord::Keyed::kAdopted &&
              rr1 > rs4,
          "a request extending another key's whole idle history continues that slot (" + std::to_string(rr1) +
              " tokens reused)");
    TelemetrySnapshot t;
    flyx_device_stats device{};
    bool device_ok = false;
    sched.telemetry(&t, &device, &device_ok);
    bool tagged = t.sessions.size() == 2;
    for (const auto& slot : t.sessions) tagged = tagged && slot.session_key.size() == 8;
    check(tagged && t.totals.keyed == 8 && t.totals.keyed_own == 4 && t.totals.keyed_adopted == 1 &&
              t.totals.keyed_other == 3,
          "telemetry tags each slot with its key's first digits and counts where keyed requests ran");
  }
  {
    // Request-sized slots (PR #98's budgets): S outgrows its slot and moves to a larger one of its own; T's slot
    // and its live state stay as they were.
    eo.max_ctx = 16384;
    eo.ctx_given = true;
    eo.speculative = false;  // a drafter's attention windows take the full layout
    so.max_sessions = 3;
    Scheduler sched(model, eo, so);
    std::string err;
    if (!sched.ok(&err)) return check(false, err);
    std::string reply_s, reply_t;
    const auto [s1, rs1] = ran(sched, chat("S 1", kS, opening, 6), &reply_s);
    const auto [t1, rt1] = ran(sched, chat("T 1", kT, opening, 6), &reply_t);
    TelemetrySnapshot t;
    flyx_device_stats device{};
    bool device_ok = false;
    sched.telemetry(&t, &device, &device_ok);
    int small = 0;
    for (const auto& slot : t.sessions) small = slot.id == s1.session ? slot.capacity : small;
    auto grown = opening;
    grown.push_back({"assistant", reply_s, std::nullopt, {}, ""});
    grown.push_back({"user", "", std::nullopt, {}, ""});
    Request big;
    int needed = 0;
    for (int n = 16; n < 65536 && needed <= small + 512; n += n / 2) {
      grown.back().content = words("a long pasted log line", n);
      big = chat("S grows", kS, grown, 6);
      needed = sched.count_tokens(big, &err) + 6;
    }
    const auto [s2, rs2] = ran(sched, big);
    auto again = opening;
    again.push_back({"assistant", reply_t, std::nullopt, {}, ""});
    again.push_back({"user", "Continue with the next step.", std::nullopt, {}, ""});
    const auto [t2, rt2] = ran(sched, chat("T 2", kT, again, 6));
    sched.telemetry(&t, &device, &device_ok);
    int capacity = 0;
    bool old_gone = true;
    for (const auto& slot : t.sessions) {
      capacity = slot.id == s2.session ? slot.capacity : capacity;
      old_gone = old_gone && slot.id != s1.session;
    }
    check(small > 0 && needed > small && s2.session != s1.session && old_gone && capacity >= needed &&
              s2.keyed == RequestRecord::Keyed::kOwn,
          "a session outgrowing its slot (" + std::to_string(small) + " < " + std::to_string(needed) +
              " tokens) moves to a larger slot of its own (" + std::to_string(capacity) + ")");
    check(t2.session == t1.session && t2.keyed == RequestRecord::Keyed::kOwn && rt2 > rt1,
          "while the other session's slot keeps its live state (" + std::to_string(rt2) + " tokens reused)");
  }
}

// At 4096 tokens a full session holds eight 1 MiB layer copies and 4 MiB of exact rows.
// At the fixed AUTO switch (3072) the exact prefix takes 3 MiB. Moving one copy would free 1024 rows.
void check_session_budget(const char* model, EngineOptions eo) {
  std::unique_ptr<os::DynLib> lib;
  const flyx_backend_api* api = nullptr;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(eo, &lib, &api, &device, &err)) return check(false, err);
  auto backend = *api;
  constexpr uint64_t mib = 1u << 20;
  backend.memory = [](flyx_bmodel*, flyx_memory_info* out) {
    *out = {0, 0, 24 * mib, 24 * mib, 0};
    return 0;
  };
  backend.seq_size = [](flyx_bmodel*, const flyx_seq_layout* l, flyx_seq_size* out) {
    constexpr int strata_from = 3072;
    const bool wholly_exact = l->method == FLYX_KV_READ_ALL || (l->method == FLYX_KV_AUTO && l->max_ctx <= strata_from);
    const int copies = wholly_exact ? 0 : 8;
    const int host = std::min(int(l->copy_host), copies);
    const int dev = std::min(l->max_ctx, l->device_positions);
    *out = {(copies - host) * mib + uint64_t(dev) * 1024, host * mib + uint64_t(l->max_ctx - dev) * 1024,
            dev, strata_from, copies};
    return 0;
  };
  flyx_test_delegate(&backend);
  eo.backend = "test-host-kv";
  eo.max_ctx = 4096;
  eo.ctx_given = true;
  eo.speculative = false;
  eo.kv_ram = 16 * mib;
  SchedulerOptions so;
  so.host_cache_bytes = 0;
  auto run = [&](int room_mib, int requested, int sessions, int prefix, int declined_rows, const char* why,
                 int copy_host = 0, int declined_copies = 0) {
    eo.vram_reserve = (24 - room_mib) * mib;
    so.max_sessions = requested;
    Scheduler sched(model, eo, so);
    if (!sched.ok(&err)) return check(false, err);
    const auto& b = sched.engine()->budget();
    // The load's own count of full-context sessions (published before the session reserved at load takes its lease).
    TelemetrySnapshot t;
    flyx_device_stats d{};
    bool device_ok = false;
    sched.telemetry(&t, &d, &device_ok);
    check(sched.max_sessions() == (requested ? requested : SchedulerOptions::kDefaultSessions) &&
              t.model.full_context_sessions == sessions &&
              std::min(b.layout.device_positions, eo.max_ctx) == prefix && b.layout.copy_host == copy_host &&
              b.declined_pair_host_rows == declined_rows && b.declined_pair_copies == declined_copies,
          why);
  };
  run(20, 0, 1, 4096, 1024, "automatic sessions decline the pair that would spill 1024 exact rows");
  run(22, 0, 2, 3072, 0, "automatic sessions accept the pair that fits the exact prefix up to the switch");
  run(20, 2, 2, 2048, 0, "explicit concurrency keeps the original pair layout and all eight copies on GPU");
  run(10, 1, 1, 2048, 0, "a single session keeps all eight copies on GPU even when moving one would cover the switch");
  // One session reads positions 2048 to 3072 over the bus; the pair would read 0 to 3072: 2048 more.
  run(10, 0, 1, 2048, 2048, "when one session already spills, automatic sizing preserves its 2048 resident rows", 0,
      3);
  eo.max_ctx = 3072;
  // A wholly exact context too: a pair that moves 1024 of its positions to host memory reads them over the bus.
  run(4, 0, 1, 3072, 1024, "at the switch the whole context is exact and automatic sizing keeps it on the GPU");
  run(4, 2, 2, 2048, 0, "two sessions asked for: the pair, 1024 positions read over the bus");
  eo.max_ctx = 4096;
  eo.kv_ram = 0;
  run(20, 0, 1, 4096, 0, "with host KV disabled only one full session fits");
  eo.kv_ram = 16 * mib;
  eo.kv_method = "strata";
  run(20, 0, 2, 2048, 0, "explicit Strata has no exact prefix to protect");
  // 12 MiB hold one session's eight copies and every row; two sessions' 6 MiB each, with two copies in host memory.
  run(12, 0, 1, 4096, 0, "automatic sessions decline the pair that would move two layers' copies to host memory", 0, 2);
  run(12, 2, 2, 0, 0, "explicit concurrency takes the pair with two copies in host memory", 2, 0);
}

// Pause the fourth pass while a retry replaces the prewarm. Its next request must find all four
// completed passes in the original slot even when a second slot is available.
const flyx_backend_api* cpu = nullptr;
std::promise<void> fourth_pass, resume_pass;
int passes_until_pause = 0;
int gate_prefill(flyx_plan* plan, flyx_seq* seq, const int32_t* tokens, int32_t n, const flyx_gen_params* params) {
  if (passes_until_pause > 0 && --passes_until_pause == 0) {
    fourth_pass.set_value();
    resume_pass.get_future().wait();
  }
  return cpu->prefill(plan, seq, tokens, n, params);
}

// A synthetic 5090-shaped placement. The CPU backend executes the visited rows, while the real
// planner, leases, admission queue, checkpoint store and sequence lifetime see the full quoted bill.
constexpr int kMillion = 1 << 20, kSwitch = 130944;
constexpr uint64_t kRoom = 12620000000ull, kWeights = 17050000000ull, kWorkspace = 1250000000ull;
int live_sequences = 0, freed_sequences = 0, rejected_reads = 0;
std::atomic<int> sequence_attempts{0};
bool reject_snapshot = false;

int mixed_bill(flyx_bmodel*, const flyx_seq_layout* l, flyx_seq_size* out) {
  const int dev = std::min(l->device_positions, l->max_ctx);
  const int copies = l->method == FLYX_KV_READ_ALL || (l->method == FLYX_KV_AUTO && l->max_ctx <= kSwitch) ? 0 : 8;
  const int host = std::min(copies, l->copy_host);
  const uint64_t copy = uint64_t(l->max_ctx) * 512;
  const uint64_t tail = uint64_t(l->max_ctx - dev) * 16384;
  *out = {400000000 + uint64_t(dev) * 16384 + (copies - host) * copy, tail + host * copy + 4096,
          dev, copies ? kSwitch : l->max_ctx, copies, tail};
  return 0;
}

// Pause at the first two passes of a marked prompt. Each release gives the scheduler an admission
// opportunity before the next pass, so the queue assertions do not race token generation.
struct PassGate {
  std::mutex mu;
  std::condition_variable cv;
  int seen = 0, released = 0;
  void pass() {
    std::unique_lock lock(mu);
    if (seen >= 2) return;
    int at = ++seen;
    cv.notify_all();
    cv.wait_for(lock, std::chrono::seconds(20), [&] { return released >= at; });
  }
  bool wait(int n) {
    std::unique_lock lock(mu);
    return cv.wait_for(lock, std::chrono::seconds(10), [&] { return seen >= n; });
  }
  void allow(int n) {
    std::lock_guard lock(mu);
    released = n;
    cv.notify_all();
  }
};
PassGate eight_gate, short_gate, long_gate, foreground_gate;

void check_byte_queue(const char* model, EngineOptions eo, flyx_backend_api mock) {
  mock.prefill = [](flyx_plan* p, flyx_seq* s, const int32_t* t, int32_t n, const flyx_gen_params* g) {
    if (n && t[0] == 66) eight_gate.pass();
    if (n && t[0] == 68) short_gate.pass();
    if (n && t[0] == 69) long_gate.pass();
    if (n && t[0] == 84) foreground_gate.pass();
    return cpu->prefill(p, s, t, n, g);
  };
  flyx_test_delegate(&mock);
  SchedulerOptions options;
  options.queue_timeout_ms = 1500;
  Scheduler sched(model, eo, options);
  std::string err;
  if (!sched.ok(&err)) return check(false, err);
  auto job = [&](int token, int limit, bool prewarm = false) {
    Request r;
    r.label = std::to_string(token);
    r.chat = false;
    r.tokens.assign(64, token);
    r.gen.max_new_tokens = limit;
    r.gen.prefill_only = prewarm;
    r.gen.ignore_eos = true;
    return send(sched, r);
  };
  {
    std::vector<std::unique_ptr<Reply>> eight;
    eight.push_back(job(66, 32768 - 64));
    check(eight_gate.wait(1), "lead 32K request reached prefill");
    for (int i = 0; i < 7; ++i) eight.push_back(job(87 + i, 32768 - 64));
    eight_gate.allow(1);
    check(eight_gate.wait(2), "32K requests reached their next scheduling boundary");
    TelemetrySnapshot t;
    flyx_device_stats d{};
    bool ok = false;
    sched.telemetry(&t, &d, &ok);
    check(t.running == 8 && t.sessions.size() == 8 && t.model.full_context_sessions == 1 &&
              std::all_of(t.sessions.begin(), t.sessions.end(), [](auto s) { return s.capacity == 33792; }) &&
              t.ledger_used <= kRoom + kWeights + kWorkspace,
          "eight simultaneous exact-32K requests fit with 33,792 positions each on the 12.62 GB mock budget");
    for (auto& r : eight) r->job->cancel();
    eight_gate.allow(2);
  }
  auto foreground = job(84, 2);
  check(foreground_gate.wait(1), "foreground job holds a short sequence");
  auto prewarm = job(85, kMillion, true);
  auto interactive = job(86, 2);
  foreground_gate.allow(1);
  check(foreground_gate.wait(2) && !prewarm->job->has_started() && interactive->job->has_started(),
        "a memory-blocked prewarm yields admission to younger real work");
  prewarm->job->cancel();
  foreground_gate.allow(2);
  foreground->wait();
  interactive->wait();
  prewarm->wait();
  auto first = job(68, 2);
  check(short_gate.wait(1), "first bounded request running");
  auto older = job(69, kMillion);
  std::vector<std::unique_ptr<Reply>> younger;
  for (int i = 0; i < 8; ++i) younger.push_back(job(70 + i, 2));
  short_gate.allow(1);
  check(short_gate.wait(2) && sched.queued() == 9 && !older->job->has_started() &&
            sched.engine()->host_in_use() == 8 * 4096, "older long waiter preserves all idle slots and blocks younger grants");
  short_gate.allow(2);
  check(long_gate.wait(1) && !younger.front()->job->has_started(), "the oldest long request acquires the freed budget");
  auto cancelled = job(80, kMillion);
  auto timeout = job(81, kMillion);
  cancelled->job->cancel();
  long_gate.allow(1);
  check(long_gate.wait(2), "first long request still owns its full completion envelope");
  cancelled->wait();
  check(cancelled->error == "cancelled" && !timeout->job->has_started(),
        "a second 1M request queues and a cancellation behind the blocked head completes");
  // Force the queue deadline while the first long request is still inside its prefill.
  std::this_thread::sleep_for(std::chrono::milliseconds(options.queue_timeout_ms + 20));
  older->job->cancel();
  long_gate.allow(2);
  first->wait();
  older->wait();
  timeout->wait();
  check(timeout->error.rfind("timed out waiting in the queue", 0) == 0 && timeout->unavailable && older->done,
        "full-context wait times out without blocking the active request's cancellation (" + timeout->error + ")");
  auto next = job(82, 2);
  next->wait();
  check(next->done, "new work completes after queued expiry and active cancellation");
}

// A request whose session the room cannot take while nothing runs (the room taken after the load, as a request plan's
// residency once took it): no running request will free memory, so it is refused at once.  It waited out the queue's
// limit before, the scheduler's thread spinning on it meanwhile (a core at 100%, the GPU idle).
void check_no_room(const char* model, EngineOptions eo, flyx_backend_api mock) {
  flyx_test_delegate(&mock);
  SchedulerOptions options;
  options.queue_timeout_ms = 20000;
  Scheduler sched(model, eo, options);
  std::string err;
  if (!sched.ok(&err)) return check(false, err);
  auto job = [&](int token, int limit) {
    Request r;
    r.label = std::to_string(token);
    r.chat = false;
    r.tokens.assign(64, token);
    r.gen.max_new_tokens = limit;
    r.gen.ignore_eos = true;
    return send(sched, r);
  };
  ResourceLedger& ledger = sched.engine()->ledger();
  std::string why;
  Lease taken = ledger.reserve("test", "the room taken", ledger.available(), &why);
  // The room taken after the load (another program's, on a desktop): a short request still runs, in a session made in
  // the GPU memory the load held for the first request (the 1M context's session has host K/V: check_first_unbounded).
  // Before, every request was refused until the room came back.
  auto reserved = job(96, 2);
  reserved->wait();
  check(taken && reserved->done && finished_as(sched, "96").record.session == 1,
        "the room taken after the load: the first request runs in the memory held at load " + reserved->error);
  // What the held memory had beyond that request's session taken too; then one that needs a larger session than any
  // it could free: refused at once.
  Lease rest = ledger.reserve("test", "the rest taken", ledger.available(), &why);
  const double asked = os::now_ms();
  auto none = job(97, 32768);
  none->wait();
  const double took = os::now_ms() - asked;
  check(!none->done && none->unavailable && took < options.queue_timeout_ms / 4.0 &&
            none->error.find("no running request would free any") != std::string::npos,
        "no room while nothing runs: refused at once (" + std::to_string(int(took)) + " ms: " + none->error + ")");
  taken.release();
  rest.release();
  auto again = job(98, 2);
  again->wait();
  check(again->done, "the room back: the next request completes");
}

// The room taken after the load, then a chat request with no max_tokens, the first: the engine's default output limit,
// here to the context's end, so its session is the whole context's.  It runs: at 32K in the session the load reserved
// (every position on the GPU: made with the load, no new sequence), at 1M in a session made in the GPU memory the load
// held (the K/V past the GPU's part is host memory, which the load does not pin: the held session has none).  Before,
// the load reserved a session for a one-token reply, which such a request outgrew: refused at once.
void check_first_unbounded(const char* model, EngineOptions eo, flyx_backend_api mock, int ctx) {
  flyx_test_delegate(&mock);
  eo.max_ctx = ctx;
  eo.max_new_tokens = 0;
  eo.chat_template = "{% for m in messages %}{{ m.role }}:{{ m.content }}|{% endfor %}"
                     "{% if add_generation_prompt %}assistant:{% endif %}";
  SchedulerOptions options;
  options.queue_timeout_ms = 20000;
  Scheduler sched(model, eo, options);
  std::string err;
  if (!sched.ok(&err)) return check(false, err);
  const plan::SessionPlan& full = sched.engine()->full_session();
  const bool whole = full.size.device_positions >= full.layout.max_ctx;
  ResourceLedger& ledger = sched.engine()->ledger();
  const uint64_t loaded = ledger.used(), loaded_host = sched.engine()->host_in_use();
  std::string why;
  Lease taken = ledger.reserve("test", "the room taken", ledger.available(), &why);
  const int made = sequence_attempts;
  Request chat;
  chat.label = "unbounded";
  chat.messages = {{"user", "Tell me about two birds and their nests"}};
  chat.gen.ignore_eos = true;  // no max_tokens
  auto first = send(sched, chat);
  first->wait_started();
  first->job->cancel();
  first->wait();
  const std::string at = " (context " + std::to_string(ctx) + "): ";
  check(taken && first->started && first->done && finished_as(sched, "unbounded").record.session == 1 &&
            sequence_attempts == made + (whole ? 0 : 1),
        std::string("the room taken after the load: a chat request with no max_tokens runs in ") +
            (whole ? "the session reserved at load" : "a session made in the GPU memory held at load") + at +
            first->error);
  // mixed_bill's for a position on the GPU with its low-bit copies: the held session's positions are the fewest whose
  // bill reaches the whole context's session's GPU part.
  constexpr uint64_t kPositionBill = 16384 + 8 * 512;
  const uint64_t held = loaded - kWeights - kWorkspace;
  check(whole == (ctx == 32768) && held >= full.size.device && held < full.size.device + kPositionBill &&
            loaded_host < kPositionBill,
        "at 32K the context's whole session on the GPU, at 1M a host part: its GPU memory taken with the load, to a "
        "position, and no host K/V" + at + std::to_string(held) + " of " + std::to_string(full.size.device) + " held");
}

// --idle-unload with only the GPU memory the load held (the context's session has a host part: at most 1,024 of its
// 4,096 positions on the GPU), no session made: freed after the idle time, as sessions are (it is in no slot, and the
// idle unload looked at the slots only: it was never freed).  A keep-alive reload holds it again.
void check_idle_hold(const char* model, EngineOptions eo, flyx_backend_api mock) {
  flyx_test_delegate(&mock);
  eo.max_ctx = 4096;
  eo.kv_gpu = 1024;
  eo.max_new_tokens = 0;
  SchedulerOptions so;
  so.idle_unload_ms = 1000;
  so.keep_alive_ms = 3500;
  Scheduler sched(model, eo, so);
  std::string err;
  if (!sched.ok(&err)) return check(false, err);
  auto state = [&] {
    TelemetrySnapshot t;
    flyx_device_stats device{};
    bool device_ok = false;
    sched.telemetry(&t, &device, &device_ok);
    return t;
  };
  constexpr uint64_t kModel = kWeights + kWorkspace;
  const uint64_t loaded = sched.engine()->ledger().used();
  const bool sessionless = state().sessions.empty();
  // The idle unload's tick is the scheduler's second; the keep-alive unload comes 2.5 s after it.
  const double t0 = os::now_ms();
  uint64_t idle = loaded;
  while (os::now_ms() - t0 < 3000 && (idle = sched.engine()->ledger().used()) > kModel)
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  check(sessionless && loaded > kModel && idle == kModel && sched.is_loaded(),
        "--idle-unload frees the GPU memory held at load, no session made (" + std::to_string(loaded - kModel) +
            " bytes held, " + std::to_string(idle - kModel) + " left)");
  while (sched.is_loaded() && os::now_ms() - t0 < 8000) std::this_thread::sleep_for(std::chrono::milliseconds(50));
  const bool unloaded = !sched.is_loaded();
  // The model described still (the dashboard names it), but nothing of it for a switch to give back: its memory is
  // free again, which the next load's room reads.  Before, its budget and host memory were counted a second time.
  const TelemetrySnapshot gone = state();
  check(unloaded && !gone.loaded && gone.model.ledger_budget > 0 && gone.host_held == 0 && !switch_release(gone),
        "a keep-alive unload: nothing left for a switch to give back");
  // A request the context cannot take reloads the model and is refused before it asks for a session.
  Request too_long;
  too_long.chat = false;
  too_long.label = "too long";
  too_long.text = words("overflow", 5000);
  too_long.gen.max_new_tokens = 1;
  auto r = send(sched, too_long);
  r->wait();
  check(unloaded && !r->done && sched.is_loaded() && sched.engine()->ledger().used() == loaded &&
            state().sessions.empty(),
        "a keep-alive reload holds that memory again: " + r->error);
  // A session made with host K/V (no max_tokens: the context's, 3,072 of its positions in host memory): what a switch
  // gives back grows by its host lease.  Before, the figure was the load's, taken before any session was made.
  const uint64_t at_load = state().host_held;
  auto whole = send(sched, raw(sched, "host K/V", "Tell me about two birds", 4000));
  whole->wait_started();
  whole->job->cancel();
  whole->wait();
  const uint64_t now = sched.engine()->host_weight_bytes() + sched.engine()->host_in_use();
  TelemetrySnapshot held = state();
  for (const double t1 = os::now_ms(); held.host_held != now && os::now_ms() - t1 < 2000; held = state())
    std::this_thread::sleep_for(std::chrono::milliseconds(20));  // published as the request ends
  check(whole->done && sched.engine()->host_in_use() > 0 && held.host_held == now && now > at_load &&
            switch_release(held) && switch_release(held)->host_held == now,
        "a session's host lease made after the load: a switch gives it back too (" + std::to_string(held.host_held) +
            " of " + std::to_string(now) + " bytes counted)");
}

void check_mixed_capacity(const char* model, EngineOptions eo) {
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(eo, &lib, &cpu, &device, &err)) return check(false, err);
  auto mock = *cpu;
  mock.memory = [](flyx_bmodel*, flyx_memory_info* out) {
    *out = {kWeights, kWorkspace, kRoom, kRoom + kWeights + kWorkspace, 0};
    return 0;
  };
  mock.seq_size = mixed_bill;
  mock.seq_new_in = [](flyx_bmodel* m, const flyx_seq_layout* l, flyx_seq** out) {
    ++sequence_attempts;
    const int rc = cpu->seq_new(m, std::min(8192, l->max_ctx), out);
    if (!rc) ++live_sequences;
    return rc;
  };
  // The model-open calibration also creates sequences through seq_new, outside this accounting.
  mock.seq_new = [](flyx_bmodel* m, int n, flyx_seq** out) {
    const int rc = cpu->seq_new(m, n, out);
    if (!rc) ++live_sequences;
    return rc;
  };
  mock.seq_free = [](flyx_seq* s) {
    --live_sequences;
    ++freed_sequences;
    cpu->seq_free(s);
  };
  mock.snapshot_load = [](flyx_seq* s, const flyx_host_pieces* src, uint64_t bytes, int anchor) {
    if (!reject_snapshot) return cpu->snapshot_load(s, src, bytes, anchor);
    ++rejected_reads;
    return -1;  // the backend rejects a snapshot with another copy-presence/layout hash
  };
  flyx_test_delegate(&mock);
  eo.backend = "test-host-kv";
  eo.max_ctx = kMillion;
  eo.ctx_given = true;
  eo.speculative = false;
  eo.vram_reserve = 0;
  eo.kv_ram = 48000000000ll;
  Engine engine;
  if (!engine.load(model, eo, &err, 0)) return check(false, err);
  GenerateRequest rq;
  rq.prompt.assign(320, 7);
  rq.ignore_eos = true;
  const auto full = engine.plan_for_capacity(request_capacity(engine, rq));
  rq.max_new_tokens = 32768 - int(rq.prompt.size());
  const auto small = engine.plan_for_capacity(request_capacity(engine, rq));
  check(full.layout.max_ctx == kMillion && full.size.device_positions >= full.size.strata_from &&
            full.size.strata_from == kSwitch && full.size.copies == 8 && engine.sessions_that_fit() == 1,
        "unbounded solo request keeps the loaded 1M layout and the entire exact AUTO prefix");
  check(small.layout.max_ctx == 33792 && small.size.copies == 0 && small.size.device <= kRoom / 8 &&
            engine.ledger().used() == kWeights + kWorkspace, "side-effect-free 32K quotes share one workspace");
  SnapshotStore store(8 << 20, 4096);
  PrefixCache cache(&engine, 8, &store);
  auto acquire = [&](const plan::SessionPlan& plan) {
    PrefixCache::Choice choice;
    return cache.acquire(plan, rq.prompt, {}, &choice, &err);
  };
  auto* first = acquire(full);
  if (!first) return check(false, err);
  rq.prefill_only = true;
  GenerateResult result;
  if (generate(*first, rq, {}, &result, &err)) return check(false, err);
  const int before = freed_sequences;
  std::vector<Session*> active;
  for (int i = 0; i < 8; ++i) {
    auto* s = acquire(small);
    if (!s) return check(false, err);
    s->set_in_use(true);
    active.push_back(s);
  }
  check(live_sequences == 8 && freed_sequences == before + 1 && store.size() > 0 &&
            engine.ledger().used() == kWeights + kWorkspace + 8 * small.size.device &&
            engine.host_in_use() == 8 * small.size.host,
        "idle million-token sequence checkpointed and destroyed before eight 32K grants");
  PrefixCache::Choice waits;
  check(!cache.acquire(full, rq.prompt, {}, &waits, &err) && waits.pressure && engine.host_in_use() == 8 * small.size.host,
        "a waiting long request holds neither an allocation nor a partial host lease");
  for (auto* s : active) s->set_in_use(false);
  // Replace the earlier (large-layout) checkpoint by a short conversation's own history.
  rq.prompt.assign(340, 8);
  rq.max_new_tokens = 32768 - int(rq.prompt.size());
  if (generate(*active.front(), rq, {}, &result, &err)) return check(false, err);
  auto* long_again = acquire(full);
  if (!long_again) return check(false, err);
  check(cache.size() == 1 && live_sequences == 1 && freed_sequences == before + 9 &&
            engine.host_in_use() == full.size.host && engine.host_mapped_in_use() == full.size.host_mapped &&
            engine.ledger().used() == kWeights + kWorkspace + full.size.device,
        "all eight idle sequences reclaimed; the long request receives the original solo bill");
  rq.prompt.push_back(9);
  reject_snapshot = true;
  check(generate(*long_again, rq, {}, &result, &err) == 0 && rejected_reads > 0 &&
            result.usage.reused_tokens == 0 && result.reuse.find("recomputed from the start") != std::string::npos,
        "an incompatible exact-only checkpoint on a longer turn falls back to canonical cold prefill");
  reject_snapshot = false;
  cache.clear();
  check(live_sequences == 0 && engine.host_in_use() == 0 && engine.ledger().used() == kWeights + kWorkspace,
        "destroying the last resident gives back both leases");
  // Two real requests with different bounds in one tier and a prewarm whose default reply crosses a tier.
  // Disable snapshots so a claimed live hit cannot be a parked checkpoint restored behind the scenes.
  {
    eo.max_new_tokens = 4096;
    SchedulerOptions options;
    options.host_cache_bytes = 0;
    Scheduler sched(model, eo, options);
    if (!sched.ok(&err)) return check(false, err);
    const std::string first_prompt = "A short conversation about two birds";
    auto first = send(sched, raw(sched, "first", first_prompt, 2));
    first->wait();
    const int count = sequence_attempts;
    auto follow = send(sched, raw(sched, "second", first_prompt + first->text + " and their nests", 2048));
    follow->wait_started();
    follow->job->cancel();
    follow->wait();
    check(first->done && follow->done && follow->reused >= sched.count_text_tokens(first_prompt) &&
              follow->reuse == "continued the live state" && sequence_attempts == count,
          "turn two continues live across linear 1K boundaries with zero new allocations: " + follow->reuse);

    const std::string warm_prompt = "Prepare these facts for a question later";
    auto warm = raw(sched, "warm", warm_prompt, 1);
    warm.gen.prefill_only = true;
    warm.gen.max_new_tokens = 0;
    auto ready = send(sched, warm);
    ready->wait();
    const int after_warm = sequence_attempts;
    auto real = send(sched, raw(sched, "real", warm_prompt + " about the facts", 4096));
    real->wait_started();
    real->job->cancel();
    real->wait();
    check(ready->done && real->done && real->reused == sched.count_text_tokens(warm_prompt) &&
              real->reuse == "continued the live state" && sequence_attempts == after_warm,
          "a default-bound prewarm keeps the live state for a 4K reply with zero new allocations: " + real->reuse);
  }
  eo.max_new_tokens = 0;
  check_byte_queue(model, eo, mock);
  check_no_room(model, eo, mock);
  check_first_unbounded(model, eo, mock, kMillion);
  check_first_unbounded(model, eo, mock, 32768);
  check_idle_hold(model, eo, mock);
}

void check_interrupted_prewarm(const char* model, EngineOptions eo, const SchedulerOptions& so, const std::string& mode) {
  const bool reassign = mode == "reassigned-prewarm";
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(eo, &lib, &cpu, &device, &err)) return check(false, err);
  auto gated = *cpu;
  gated.prefill = gate_prefill;
  flyx_test_delegate(&gated);
  eo.backend = "test-host-kv";
  eo.speculative = false;
  Scheduler sched(model, eo, so);
  if (!sched.ok(&err)) return check(false, err);
  passes_until_pause = 4;  // exclude the model loader's probe
  Request prompt = raw(sched, "prewarm", words("long input", 24), 4);
  prompt.gen.prefill_only = true;
  auto warm = send(sched, prompt);
  const bool started = fourth_pass.get_future().wait_for(std::chrono::seconds(10)) == std::future_status::ready;
  std::unique_ptr<Reply> title, other;
  if (reassign) {
    title = send(sched, raw(sched, "title", "Name this document.", 1));
    other = send(sched, raw(sched, "other", "Write something else.", 240));
  }
  prompt.gen.prefill_only = mode == "repeated-prewarm";
  prompt.label = "replaced";
  // The anonymous prewarm hands its work to the prompt that extends it; the retry below replaces a raw
  // generation, which takes the conversation id they share.
  prompt.conversation_id = "prewarmed client";
  auto replaced = send(sched, prompt);
  prompt.label = "retry";
  auto reply = send(sched, prompt);  // a retry before the interrupted pass completes
  resume_pass.set_value();
  warm->wait();
  replaced->wait();
  reply->wait();
  check(started && warm->done && warm->superseded && replaced->superseded && reply->done,
        "the latest request replaces the prewarm and an earlier retry");
  if (!reassign) {
    if (prompt.gen.prefill_only) check(reply->text.empty(), "the repeated prewarm returns no text");
    check(reply->reused == 4 * eo.prefill_chunk,
          "the retry continues all four completed passes of a replaced prewarm with two slots (" +
              std::to_string(reply->reused) + " reused)");
    return;
  }
  title->wait();
  other->wait();
  TelemetrySnapshot t;
  flyx_device_stats d{};
  bool device_ok = false;
  sched.telemetry(&t, &d, &device_ok);
  auto session = [&](const char* label) {
    for (const auto& r : t.recent)
      if (r.label == label) return r.session;
    return 0;
  };
  check(other->done && title->done && session("prewarm") && session("prewarm") == session("other") &&
            session("title") && session("title") == session("retry") && session("retry") != session("other") &&
            finished(sched, 2) == std::vector<std::string>{"retry", "other"},
        "when another job takes the prewarm slot, the retry uses the freed title slot while the other job runs");
}

// A request that starts while others are in their rounds, theirs in flight at the limit as its prefill ends: each of
// its rounds goes out in the same pass of Scheduler::launch_rounds as both of theirs (every generation in its rounds
// has one to launch; the pass's batches launched one after another, the backend asked nothing between them), none
// launched by its generation alone (launch) or while theirs are held, which would read the weights for its rows alone
// and hold the others' next rounds.  The others' rounds are held unread (ready: not yet) from before it is sent, until
// no round has gone out for 50 ms (the scheduler waits for theirs), then until 100 ms past its first token (10 s at
// most).
constexpr int32_t kLeadTokens[2] = {66, 67}, kNewcomerToken = 77;
std::atomic<bool> watching{false}, holding{false};
std::atomic<double> held_at{0}, newcomer_read_at{0};
std::atomic<flyx_seq*> lead_seqs[2] = {nullptr, nullptr}, newcomer_seq{nullptr};
std::atomic<int> launches{0}, newcomer_alone{0}, newcomer_batched{0}, newcomer_held{0}, newcomer_apart{0};
std::atomic<int> pass_rounds{0};  // whose rounds the pass going out holds: bits 1 and 2 the others', 4 the newcomer's

bool leads_held() {  // the others' rounds unread, as above
  const double now = os::now_ms(), read = newcomer_read_at.load();
  return holding.load() && now - held_at.load() < 10000 && (read == 0 || now - read < 100);
}
// The backend asked whether a round has run or for its result: the pass before has gone out.
void pass_out() {
  const int rounds = pass_rounds.exchange(0);
  if ((rounds & 4) && (rounds & 3) != 3) ++newcomer_apart;
}
void launching(flyx_seq* const* s, int32_t n) {
  ++launches;
  for (int32_t i = 0; i < n; ++i) {
    const int whose = s[i] == lead_seqs[0].load()   ? 1
                      : s[i] == lead_seqs[1].load() ? 2
                      : s[i] == newcomer_seq.load() ? 4
                                                    : 0;
    pass_rounds |= whose;
    if (whose == 4 && leads_held()) ++newcomer_held;
  }
}

int newcomer_prefill(flyx_plan* p, flyx_seq* s, const int32_t* t, int32_t n, const flyx_gen_params* g) {
  for (int i = 0; i < 2; ++i)
    if (watching.load() && n > 0 && t[0] == kLeadTokens[i]) lead_seqs[i].store(s);
  if (watching.load() && n > 0 && t[0] == kNewcomerToken) newcomer_seq.store(s);
  return cpu->prefill(p, s, t, n, g);
}
int newcomer_ready(flyx_seq* s) {
  pass_out();
  if ((s == lead_seqs[0].load() || s == lead_seqs[1].load()) && leads_held()) return 0;
  return cpu->ready(s);
}
int newcomer_read(flyx_seq* s, flyx_round_result* out) {
  pass_out();
  if (s == newcomer_seq.load() && newcomer_read_at.load() == 0) newcomer_read_at.store(os::now_ms());
  return cpu->read(s, out);
}
int newcomer_launch(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  launching(&s, 1);
  if (s == newcomer_seq.load()) ++newcomer_alone;
  return cpu->launch(p, s, g);
}
int newcomer_launch_batch(flyx_plan* const* p, flyx_seq* const* s, const flyx_gen_params* const* g, int32_t n) {
  launching(s, n);
  for (int32_t i = 0; i < n; ++i)
    if (s[i] == newcomer_seq.load()) ++newcomer_batched;
  return cpu->launch_batch(p, s, g, n);
}

void check_newcomer(const char* model, EngineOptions eo, SchedulerOptions so) {
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(eo, &lib, &cpu, &device, &err)) return check(false, err);
  auto held = *cpu;
  held.prefill = newcomer_prefill;
  held.ready = newcomer_ready;
  held.read = newcomer_read;
  held.launch = newcomer_launch;
  held.launch_batch = newcomer_launch_batch;
  flyx_test_delegate(&held);
  eo.backend = "test-host-kv";
  so.max_sessions = 3;
  auto job = [](Scheduler& sched, int32_t token, int limit) {
    Request r;
    r.label = std::to_string(token);
    r.chat = false;
    r.tokens.assign(64, token);
    r.gen.max_new_tokens = limit;
    r.gen.ignore_eos = true;
    return send(sched, r);
  };
  const int kLead = 1200, kNewcomer = 8;
  std::string alone[3];
  {  // each alone first, on a scheduler of its own (the one below reuses none of these prompts)
    Scheduler sched(model, eo, so);
    if (!sched.ok(&err)) return check(false, err);
    for (int i = 0; i < 3; ++i) {
      auto r = job(sched, i < 2 ? kLeadTokens[i] : kNewcomerToken, i < 2 ? kLead : kNewcomer);
      r->wait();
      alone[i] = r->text;
    }
  }
  Scheduler sched(model, eo, so);
  if (!sched.ok(&err)) return check(false, err);
  watching.store(true);
  auto lead0 = job(sched, kLeadTokens[0], kLead), lead1 = job(sched, kLeadTokens[1], kLead);
  lead0->wait_started();
  lead1->wait_started();
  held_at.store(os::now_ms());
  holding.store(true);
  // Their rounds in flight at the limit: none goes out for 50 ms.
  int seen = launches.load(), quiet = 0;
  while (quiet < 50 && os::now_ms() - held_at.load() < 5000) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const int now = launches.load();
    quiet = now == seen ? quiet + 1 : 0;
    seen = now;
  }
  const bool waiting = quiet >= 50;
  auto newcomer = job(sched, kNewcomerToken, kNewcomer);
  newcomer->wait();
  const bool beside = !lead0->job->finished() && !lead1->job->finished();
  lead0->wait();
  lead1->wait();
  holding.store(false);
  check(waiting && lead_seqs[0].load() && lead_seqs[1].load() && newcomer_seq.load() && newcomer_read_at.load() > 0 &&
            beside,
        "a request starts and ends while two others are in their rounds, theirs in flight at the limit as it starts");
  check(newcomer_alone.load() == 0 && newcomer_held.load() == 0 && newcomer_apart.load() == 0 &&
            newcomer_batched.load() > 0,
        "it launches none of its rounds alone or while theirs are held: each goes out in a pass with both of theirs (" +
            std::to_string(newcomer_alone.load()) + " alone, " + std::to_string(newcomer_held.load()) +
            " while theirs are held, " + std::to_string(newcomer_apart.load()) + " passes without both of theirs, " +
            std::to_string(newcomer_batched.load()) + " batched)");
  check(lead0->done && lead1->done && newcomer->done && lead0->text == alone[0] && lead1->text == alone[1] &&
            newcomer->text == alone[2],
        "and each gives what it gives alone");
}

// A request whose prompt's last pass is on the device while two others are in their rounds (the backend says the
// pass has not run for 150 ms after it goes out): meanwhile no round of theirs goes out while one of theirs is in
// flight (one batch at a time, where before it they keep a round to spare in flight), and when its first token is read
// each of theirs has one round in flight at most: its first round goes out in the next batch, with both of theirs,
// behind the one batch on the device at most.  Only there: through its passes before the last (the prompt's passes
// are of 16 tokens), and through each pass of a prewarm (a prompt only prefilled: its last pass chooses no token) sent
// before it, theirs keep going out with a round to spare (the backend says each of those passes has not run until a
// batch of theirs has gone out with one of theirs in flight since it went out, kPassMs at most).  Each reply its own
// alone.  The backend says each of their rounds has run 1 ms after it went out while the last pass is on the device,
// but none in the last 50 ms before the pass has run (what they have in flight then is what they have as its first
// token is read), and elsewhere once the round after it has gone out (so that they keep a round to spare in flight
// however late the scheduler thread runs) or 50 ms after it went out (a reply's last round).  No lookup rounds (they
// hold one round in flight of their own).
constexpr int32_t kHoldLeadTokens[2] = {56, 57}, kHoldNewcomerToken = 58, kHoldPrewarmToken = 59;
constexpr double kHoldMs = 150, kHoldStillMs = 50, kHoldRoundMs = 1, kHoldLastMs = 50, kPassMs = 2000;
std::atomic<bool> hold_watching{false};
std::atomic<flyx_seq*> hold_leads[2] = {nullptr, nullptr}, hold_newcomer{nullptr}, hold_prewarm{nullptr};
std::atomic<double> hold_pass_at{0}, hold_first_at{0};  // the newcomer's last pass out, its first token read
std::deque<double> hold_out[2];  // each one's rounds out and not read: when each went out (scheduler thread only)
std::atomic<int> hold_spare{0};  // batches of theirs gone out with one of theirs in flight
std::atomic<int> hold_batches{0}, hold_doubled{0};  // in the window: batches of theirs, with one of theirs in flight
std::atomic<int> hold_first_batch{-1};  // the first batch after the newcomer's first token: 1 with it and both
std::atomic<int> hold_at_first{-1};     // the most rounds in flight either of theirs had as that token was read
// The pass watched on the device (the prewarm's, the newcomer's before its last; scheduler thread only): whose, the
// batches with a round to spare before it went out, and when; the passes watched and those that saw such a batch, [0]
// the prewarm's, [1] the newcomer's.
flyx_seq* hold_watched = nullptr;
int hold_watched_spare = 0;
double hold_watched_at = 0;
std::atomic<int> hold_passes[2] = {0, 0}, hold_passes_spared[2] = {0, 0};

bool hold_window() { return hold_pass_at.load() > 0 && hold_first_at.load() == 0; }
int hold_lead(flyx_seq* s) { return s == hold_leads[0].load() ? 0 : s == hold_leads[1].load() ? 1 : -1; }
// Lead i's oldest round in flight has run (none in flight: what the backend says).
bool hold_ran(int i) {
  if (hold_out[i].empty()) return true;
  const double now = os::now_ms();
  if (hold_window())
    return now < hold_pass_at.load() + kHoldMs - kHoldStillMs && now >= hold_out[i].front() + kHoldRoundMs;
  return now >= hold_out[i].front() + (hold_out[i].size() > 1 ? 0 : kHoldLastMs);
}
// A round of lead i goes out; whether one of its rounds was in flight.
bool hold_push(int i) {
  const bool spare = !hold_out[i].empty();
  hold_out[i].push_back(os::now_ms());
  return spare;
}

int hold_prefill(flyx_plan* p, flyx_seq* s, const int32_t* t, int32_t n, const flyx_gen_params* g) {
  if (hold_watching.load() && n > 0) {
    for (int i = 0; i < 2; ++i)
      if (t[0] == kHoldLeadTokens[i]) hold_leads[i].store(s);
    if (t[0] == kHoldNewcomerToken) hold_newcomer.store(s);
    if (t[0] == kHoldPrewarmToken) hold_prewarm.store(s);
  }
  const int rc = cpu->prefill(p, s, t, n, g);
  const bool newcomer = s == hold_newcomer.load();
  if (newcomer && g) {
    hold_pass_at.store(os::now_ms());  // the pass that chooses its first token
  } else if (newcomer || s == hold_prewarm.load()) {
    hold_watched = s;
    hold_watched_spare = hold_spare.load();
    hold_watched_at = os::now_ms();
    ++hold_passes[newcomer ? 1 : 0];
  }
  return rc;
}
int hold_ready(flyx_seq* s) {
  if (s == hold_watched) {  // the watched pass has run once a batch of theirs has gone out with a round to spare
    if (hold_spare.load() > hold_watched_spare) ++hold_passes_spared[s == hold_newcomer.load() ? 1 : 0];
    else if (os::now_ms() - hold_watched_at < kPassMs) return 0;
    hold_watched = nullptr;
  }
  if (s == hold_newcomer.load() && hold_window() && os::now_ms() - hold_pass_at.load() < kHoldMs) return 0;
  if (const int i = hold_lead(s); i >= 0 && !hold_ran(i)) return 0;
  return cpu->ready(s);
}
int hold_read_round(flyx_seq* s, flyx_round_result* out) {
  if (s == hold_newcomer.load() && hold_window()) {
    hold_at_first.store(int(std::max(hold_out[0].size(), hold_out[1].size())));
    hold_first_at.store(os::now_ms());
  }
  // a round's result (a lead's first token was read before any of its rounds went out)
  if (const int i = hold_lead(s); i >= 0 && !hold_out[i].empty()) hold_out[i].pop_front();
  return cpu->read(s, out);
}
int hold_launch(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  if (const int i = hold_lead(s); i >= 0 && hold_push(i) && hold_window()) ++hold_doubled;
  return cpu->launch(p, s, g);
}
int hold_launch_batch(flyx_plan* const* p, flyx_seq* const* s, const flyx_gen_params* const* g, int32_t n) {
  int leads = 0;
  bool newcomer = false, spare = false;
  for (int32_t k = 0; k < n; ++k) {
    if (const int i = hold_lead(s[k]); i >= 0) {
      ++leads;
      spare = hold_push(i) || spare;
    }
    newcomer = newcomer || s[k] == hold_newcomer.load();
  }
  if (spare) ++hold_spare;
  if (hold_window() && leads > 0) {
    ++hold_batches;
    if (spare) ++hold_doubled;
  }
  if (hold_first_at.load() > 0 && hold_first_batch.load() < 0) hold_first_batch.store(newcomer && leads == 2 ? 1 : 0);
  return cpu->launch_batch(p, s, g, n);
}

void check_newcomer_hold(const char* model, EngineOptions eo, SchedulerOptions so) {
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(eo, &lib, &cpu, &device, &err)) return check(false, err);
  auto held = *cpu;
  held.prefill = hold_prefill;
  held.ready = hold_ready;
  held.read = hold_read_round;
  held.launch = hold_launch;
  held.launch_batch = hold_launch_batch;
  flyx_test_delegate(&held);
  eo.backend = "test-host-kv";
  eo.lookup = false;
  eo.lookup_given = true;
  so.max_sessions = 4;
  auto job = [](Scheduler& sched, int32_t token, int limit, bool prewarm = false) {
    Request r;
    r.label = std::to_string(token);
    r.chat = false;
    r.tokens.assign(64, token);
    r.gen.max_new_tokens = limit;
    r.gen.ignore_eos = true;
    r.gen.prefill_only = prewarm;
    return send(sched, r);
  };
  const int kLead = 2000, kNewcomer = 8;
  std::string alone[3];
  {  // each alone first, on a scheduler of its own
    Scheduler sched(model, eo, so);
    if (!sched.ok(&err)) return check(false, err);
    for (int i = 0; i < 3; ++i) {
      auto r = job(sched, i < 2 ? kHoldLeadTokens[i] : kHoldNewcomerToken, i < 2 ? kLead : kNewcomer);
      r->wait();
      alone[i] = r->text;
    }
  }
  Scheduler sched(model, eo, so);
  if (!sched.ok(&err)) return check(false, err);
  hold_watching.store(true);
  auto lead0 = job(sched, kHoldLeadTokens[0], kLead), lead1 = job(sched, kHoldLeadTokens[1], kLead);
  lead0->wait_started();
  lead1->wait_started();
  // The prewarm and then the newcomer once theirs keep a round to spare in flight (sent at once, a pass could go out
  // before any did).
  const double started_at = os::now_ms();
  while (hold_spare.load() == 0 && os::now_ms() - started_at < 5000)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  const int spare_before = hold_spare.load();
  auto prewarm = job(sched, kHoldPrewarmToken, kNewcomer, true);
  prewarm->wait();
  auto newcomer = job(sched, kHoldNewcomerToken, kNewcomer);
  newcomer->wait();
  const bool beside = !lead0->job->finished() && !lead1->job->finished();
  lead0->wait();
  lead1->wait();
  check(hold_leads[0].load() && hold_leads[1].load() && hold_prewarm.load() && hold_newcomer.load() &&
            hold_first_at.load() > 0 && beside && hold_batches.load() > 0 && spare_before > 0,
        "a prewarm and then a request start and end while two others are in their rounds, a round to spare in "
        "flight before them");
  const int passes[2] = {hold_passes[0].load(), hold_passes[1].load()};
  const int spared[2] = {hold_passes_spared[0].load(), hold_passes_spared[1].load()};
  check(passes[0] > 0 && spared[0] == passes[0] && passes[1] > 0 && spared[1] == passes[1],
        "through the prewarm's passes and the request's before its last, theirs keep going out with a round to "
        "spare (" + std::to_string(spared[0]) + " of " + std::to_string(passes[0]) + " and " +
            std::to_string(spared[1]) + " of " + std::to_string(passes[1]) +
            " passes saw a batch of theirs go out with one of theirs in flight)");
  check(hold_doubled.load() == 0,
        "while its last pass is on the device, theirs go out a batch at a time (" +
            std::to_string(hold_batches.load()) + " batches, " + std::to_string(hold_doubled.load()) +
            " with one of theirs in flight)");
  check(hold_at_first.load() >= 0 && hold_at_first.load() <= 1 && hold_first_batch.load() == 1,
        "when its first token is read each of theirs has one round in flight at most (" +
            std::to_string(hold_at_first.load()) + "), and its first round goes out in the next batch, with theirs");
  check(lead0->done && lead1->done && prewarm->done && prewarm->text.empty() && newcomer->done &&
            lead0->text == alone[0] && lead1->text == alone[1] && newcomer->text == alone[2],
        "and each gives what it gives alone");
}

// Rounds of several sessions (Scheduler::launch_rounds, launch_batch) as each session's alone: none launched past a
// request's max_new_tokens (Generation::round_ready: the tokens it has and its rounds in flight, a token each at
// least), and a reply's opening round masked where its grammar allows one token there (prepare_round, through
// commit_round), the request's tokens its own alone, drafted and plain.  The backend holds a round's result (ready: not
// yet) for kHeldMs after it goes out while the sequence has no other in flight, so that the batches run two a session
// deep and the scheduler would launch a round a request does not need where round_ready let it.
namespace limits {
constexpr int32_t kTokens[3] = {81, 82, 83};  // the prompts of the requests that decode
constexpr double kHeldMs = 20;
struct Seq {
  int who = -1;            // the request: the token of its prompt, kTokens' or the grammar's
  int launched = 0;        // rounds
  int in_flight = 0;
  int deep = 0;            // launched in a batch of several sessions behind one of its own in flight
  int first_n = 0;         // the sessions of the launch_batch its first round went out in (0: launch, alone)
  bool first_masked = false;
  double launched_at = 0;  // its last round
};
std::mutex mu;
std::map<const flyx_seq*, Seq> seqs;
std::vector<int32_t> watched;  // the prompts' tokens whose sequences are counted

int prefill(flyx_plan* p, flyx_seq* s, const int32_t* t, int32_t n, const flyx_gen_params* g) {
  {
    std::lock_guard<std::mutex> lock(mu);
    if (n > 0 && std::find(watched.begin(), watched.end(), t[0]) != watched.end()) seqs.emplace(s, Seq{t[0]});
  }
  return cpu->prefill(p, s, t, n, g);
}
void went_out(flyx_seq* const* s, const flyx_gen_params* const* g, int32_t n, bool batch) {
  std::lock_guard<std::mutex> lock(mu);
  for (int32_t i = 0; i < n; ++i) {
    const auto it = seqs.find(s[i]);
    if (it == seqs.end()) continue;
    Seq& q = it->second;
    if (q.launched == 0) {
      q.first_n = batch ? n : 0;
      q.first_masked = g[i]->mask != nullptr;
    }
    if (n > 1 && q.in_flight > 0) ++q.deep;
    ++q.launched;
    ++q.in_flight;
    q.launched_at = os::now_ms();
  }
}
int launch(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  const int rc = cpu->launch(p, s, g);
  if (rc == 0) went_out(&s, &g, 1, false);
  return rc;
}
int launch_batch(flyx_plan* const* p, flyx_seq* const* s, const flyx_gen_params* const* g, int32_t n) {
  const int rc = cpu->launch_batch(p, s, g, n);
  if (rc == 0) went_out(s, g, n, true);
  return rc;
}
int ready(flyx_seq* s) {
  {
    std::lock_guard<std::mutex> lock(mu);
    const auto it = seqs.find(s);
    if (it != seqs.end() && it->second.in_flight == 1 && os::now_ms() - it->second.launched_at < kHeldMs) return 0;
  }
  return cpu->ready(s);
}
int read(flyx_seq* s, flyx_round_result* out) {
  const int rc = cpu->read(s, out);
  std::lock_guard<std::mutex> lock(mu);
  const auto it = seqs.find(s);
  if (it != seqs.end() && it->second.in_flight > 0) --it->second.in_flight;  // a round's (none: the first token's)
  return rc;
}
Seq of(int32_t token) {
  std::lock_guard<std::mutex> lock(mu);
  for (const auto& [s, q] : seqs)
    if (q.who == token) return q;
  return {};
}
void watch(std::vector<int32_t> tokens) {
  std::lock_guard<std::mutex> lock(mu);
  seqs.clear();
  watched = std::move(tokens);
}
}  // namespace limits

void check_batch_limits(const char* model, EngineOptions eo, SchedulerOptions so) {
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(eo, &lib, &cpu, &device, &err)) return check(false, err);
  auto held = *cpu;
  held.prefill = limits::prefill;
  held.launch = limits::launch;
  held.launch_batch = limits::launch_batch;
  held.ready = limits::ready;
  held.read = limits::read;
  flyx_test_delegate(&held);
  eo.backend = "test-host-kv";
  eo.lookup = false;  // lookup rounds hold one round in flight of their own
  eo.lookup_given = true;
  eo.adaptive = false;
  so.max_sessions = 3;
  auto job = [](Scheduler& sched, int32_t token, int limit, GrammarMatcher* grammar = nullptr) {
    Request r;
    r.label = std::to_string(token);
    r.chat = false;
    r.tokens.assign(64, token);
    r.gen.max_new_tokens = limit;
    r.gen.ignore_eos = true;
    r.gen.grammar = grammar;
    return send(sched, r);
  };

  // Plain decoding, a token a round, three requests at once: each launches its limit less one round (its prefill
  // chooses the first token), the two that end while another runs the last of theirs in batches two deep.
  limits::watch({});
  {
    EngineOptions plain = eo;
    plain.speculative = false;
    const int limit[3] = {12, 24, 64};
    std::string alone[3];
    {
      Scheduler sched(model, plain, so);
      if (!sched.ok(&err)) return check(false, err);
      for (int i = 0; i < 3; ++i) {
        auto r = job(sched, limits::kTokens[i], limit[i]);
        r->wait();
        alone[i] = r->text;
      }
    }
    Scheduler sched(model, plain, so);
    if (!sched.ok(&err)) return check(false, err);
    limits::watch(std::vector<int32_t>(limits::kTokens, limits::kTokens + 3));
    std::unique_ptr<Reply> r[3];
    for (int i = 0; i < 3; ++i) r[i] = job(sched, limits::kTokens[i], limit[i]);
    for (auto& x : r) x->wait();
    for (int i = 0; i < 3; ++i) {
      const limits::Seq q = limits::of(limits::kTokens[i]);
      check(r[i]->done && r[i]->new_tokens == limit[i] && r[i]->text == alone[i] && q.launched == limit[i] - 1 &&
                (i == 2 || q.deep > 0),
            "plain decoding, " + std::to_string(limit[i]) + " tokens beside two other requests: " +
                std::to_string(q.launched) + " rounds launched, " + std::to_string(q.deep) +
                " in batches behind one in flight; its text " + (r[i]->text == alone[i] ? "" : "not ") +
                "its own alone " + r[i]->error);
    }
    limits::watch({});
  }

  // A reply whose grammar allows one token after its first (the first token's text and then a constant), its opening
  // round launched beside two requests in their rounds: masked, in a batch of the three plain decoding (with MTP's
  // drafts, in the batch the planner gives it), no token chosen again, its tokens and theirs as alone, drafted and
  // plain.
  const int kLong = 1200;  // their rounds go on until it is done (the float64 backend's: some 300 ms)
  std::vector<int32_t> greedy;
  std::string tag;
  int32_t grammar_token = -1;
  {
    EngineOptions plain = eo;
    plain.speculative = false;
    Engine e;
    if (!e.load(model, plain, &err)) return check(false, "load for the grammar's prompt: " + err);
    const int vocab = e.model().desc().vocab;
    for (int32_t token = 90; token < 120 && tag.empty(); ++token) {
      Session s(&e);
      if (!s.init(&err)) return check(false, "session for the grammar's prompt: " + err);
      GenerateRequest rq;
      rq.prompt.assign(64, token);
      rq.max_new_tokens = 2;
      rq.ignore_eos = true;
      GenerateResult res;
      greedy.clear();
      generate(s, rq, [&](std::string_view, const int32_t* t, int nt) {
        greedy.insert(greedy.end(), t, t + nt);
        return true;
      }, &res, &err);
      if (greedy.size() < 2) continue;
      const std::string first = e.tokenizer().decode({greedy[0]});
      if (first.empty()) continue;
      const std::string cand =
          nlohmann::json{{"type", "structural_tag"},
                         {"format", {{"type", "const_string"}, {"value", first + "QWERTY_SENTINEL_42"}}}}
              .dump();
      std::string gerr;
      auto m = e.grammar().matcher(cand, &gerr);
      if (!m || !m->accept(greedy[0])) continue;
      std::vector<uint32_t> bits(size_t((vocab + 31) / 32), 0);
      m->allowed(bits.data());
      int allowed = 0, only = -1;
      for (int32_t id = 0; id < vocab; ++id)
        if (bits[size_t(id) / 32] >> (id % 32) & 1u) ++allowed, only = id;
      if (allowed == 1 && only != greedy[1]) {  // unmasked, its round would choose a token the grammar refuses
        tag = cand;
        grammar_token = token;
      }
    }
  }
  if (tag.empty()) return check(false, "no prompt whose first token a grammar of a single next token follows");
  std::string texts[2][3];  // plain and drafted: the grammar's request, then the two others
  for (int drafted = 0; drafted < 2; ++drafted) {
    EngineOptions o = eo;
    o.speculative = drafted != 0;
    if (drafted) {
      o.drafter = "mtp";
      o.width = 3;
    }
    std::string alone[3];
    int alone_fixes = -1;
    Scheduler sched(model, o, so);
    if (!sched.ok(&err)) return check(false, err);
    {
      auto m = sched.engine()->grammar().matcher(tag, &err);
      if (!m) return check(false, "the grammar: " + err);
      auto r = job(sched, grammar_token, 2, m.get());
      r->wait();
      alone[0] = r->text;
      alone_fixes = r->grammar_fixes;
      for (int i = 0; i < 2; ++i) {
        auto l = job(sched, limits::kTokens[i], kLong);
        l->wait();
        alone[i + 1] = l->text;
      }
    }
    Scheduler beside(model, o, so);
    if (!beside.ok(&err)) return check(false, err);
    limits::watch({limits::kTokens[0], limits::kTokens[1], grammar_token});
    auto lead0 = job(beside, limits::kTokens[0], kLong), lead1 = job(beside, limits::kTokens[1], kLong);
    lead0->wait_started();
    lead1->wait_started();
    auto m = beside.engine()->grammar().matcher(tag, &err);
    if (!m) return check(false, "the grammar: " + err);
    auto r = job(beside, grammar_token, 2, m.get());
    r->wait();
    const bool between = !lead0->job->finished() && !lead1->job->finished();
    lead0->wait();
    lead1->wait();
    const limits::Seq q = limits::of(grammar_token);
    const std::string mode = drafted ? "drafted" : "plain";
    check(between && q.first_masked && q.first_n >= (drafted ? 1 : 3) && r->done && r->grammar_fixes == 0 &&
              alone_fixes == 0 && r->text == alone[0] && lead0->text == alone[1] && lead1->text == alone[2],
          mode + ": the opening round under a grammar of one token launched beside two requests in their rounds " +
              (q.first_masked ? "masked" : "unmasked") + " in a batch of " + std::to_string(q.first_n) + ", " +
              std::to_string(r->grammar_fixes) + " tokens chosen again (alone " + std::to_string(alone_fixes) +
              "), the texts as alone " + r->error);
    texts[drafted][0] = r->text;
    texts[drafted][1] = lead0->text;
    texts[drafted][2] = lead1->text;
    limits::watch({});
  }
  check(texts[1][0] == texts[0][0] && texts[1][1] == texts[0][1] && texts[1][2] == texts[0][2],
        "drafted == plain: the grammar's request and the two beside it");
}

// A device whose context failed (FLYX_ERR_DEVICE): the backend answers it from every call from then on, memory()
// among them.  The request it ends and every later one answer with the backend's message, as unavailable (503), and
// the scheduler says so (device_failure, which /health reports); a request before it is untouched.
std::atomic<bool> context_failed{false};
constexpr const char* kContextFailed = "the GPU's CUDA context failed (test); restart flyx";
void check_device_failure(const char* model, EngineOptions eo, const SchedulerOptions& so) {
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(eo, &lib, &cpu, &device, &err)) return check(false, err);
  auto failing = *cpu;
  failing.prefill = [](flyx_plan* p, flyx_seq* s, const int32_t* t, int32_t n, const flyx_gen_params* g) {
    return context_failed ? FLYX_ERR_DEVICE : cpu->prefill(p, s, t, n, g);
  };
  failing.rewind = [](flyx_seq* s, int32_t pos, int32_t anchor) {
    return context_failed ? FLYX_ERR_DEVICE : cpu->rewind(s, pos, anchor);
  };
  failing.memory = [](flyx_bmodel* m, flyx_memory_info* out) {
    return context_failed ? FLYX_ERR_DEVICE : cpu->memory(m, out);
  };
  failing.last_error = [] { return context_failed ? kContextFailed : cpu->last_error(); };
  flyx_test_delegate(&failing);
  eo.backend = "test-host-kv";
  eo.speculative = false;
  Scheduler sched(model, eo, so);
  if (!sched.ok(&err)) return check(false, err);
  auto before = send(sched, raw(sched, "before", "Write a short line.", 8));
  before->wait();
  check(before->done && sched.device_failure().empty(), "a request before the failure runs " + before->error);
  context_failed = true;
  auto ended = send(sched, raw(sched, "ended", "Write another line.", 8));
  ended->wait();
  check(!ended->done && ended->unavailable && ended->error == kContextFailed,
        "the request the failed context ends answers unavailable with the backend's message (" + ended->error + ")");
  check(sched.device_failure() == kContextFailed, "the scheduler reports the failed context (" +
                                                      sched.device_failure() + ")");
  Request later = raw(sched, "later", "And one more.", 8);
  int status = 0;
  const auto job = sched.submit(later, &err, &status);
  check(!job && status == 503 && err == kContextFailed,
        "a later request is refused at once, 503, with the same message (" + std::to_string(status) + ": " + err + ")");
  context_failed = false;
}

// A backend that refuses sessions' memory for a while: Windows' driver refused the 6.52 GB of page-locked host memory a
// 1M context's session takes at the load of v0.3.0's re-release (another program's build held the machine's memory),
// and the first request's after it.  A session the load could not reserve (Scheduler::reserve_session: one try, the
// backend's own retry inside it) is said plainly (ModelInfo::unreserved), and the first request makes its own: run where
// the memory is back by then; refused again, that request fails saying why, and the next one runs once it is back.
std::atomic<int> seq_in_calls{0};
std::atomic<int> refuse_from{0}, refuse_count{0};  // seq_new_in's calls [from, from + count) refused (1-indexed)
std::atomic<int> refuse_rc{-1};  // what a refused call returns (FLYX_ERR_OOM, FLYX_ERR_HOST_OOM: refused for memory)
std::atomic<bool> refused_last{false};
std::atomic<bool> refused_prefixed{false};  // the reason begun "seq_new: ", as CUDA's is
constexpr const char* kSessionRefused = "the session's page-locked host memory was refused (test)";
constexpr const char* kSessionRefusedPrefixed = "seq_new: the session's page-locked host memory was refused (test)";
void check_refused_sessions(const char* model, EngineOptions eo, const SchedulerOptions& so) {
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(eo, &lib, &cpu, &device, &err)) return check(false, err);
  auto refusing = *cpu;
  refusing.seq_new_in = [](flyx_bmodel* m, const flyx_seq_layout* l, flyx_seq** out) {
    const int call = ++seq_in_calls;
    refused_last = call >= refuse_from && call < refuse_from + refuse_count;
    if (refused_last) {
      *out = nullptr;
      return refuse_rc.load();
    }
    return cpu->seq_new_in(m, l, out);
  };
  refusing.last_error = [] {
    return refused_last ? (refused_prefixed ? kSessionRefusedPrefixed : kSessionRefused) : cpu->last_error();
  };
  flyx_test_delegate(&refusing);
  eo.backend = "test-host-kv";
  eo.speculative = false;
  auto unreserved = [](const Scheduler& sched) {
    TelemetrySnapshot t;
    flyx_device_stats d{};
    bool device_ok = false;
    sched.telemetry(&t, &d, &device_ok);
    return t.model.unreserved;
  };
  auto ask = [](Scheduler& sched, const char* label) {
    auto r = send(sched, raw(sched, label, "Write a short line.", 4));
    r->wait();
    return r;
  };
  auto load = [&](int from, int count) {
    seq_in_calls = 0;
    refuse_from = from;
    refuse_count = count;
    return std::make_unique<Scheduler>(model, eo, so);
  };
  // The load's sequences made in its layouts, the last the session it reserves.
  int load_calls = 0;
  {
    auto sched = load(0, 0);
    if (!sched->ok(&err)) return check(false, err);
    load_calls = seq_in_calls;
    auto first = ask(*sched, "baseline");
    check(load_calls >= 1 && first->done && seq_in_calls == load_calls && unreserved(*sched).empty() &&
              finished_as(*sched, "baseline").record.session == 1,
          "the load reserves a session and the first request runs in it " + first->error);
  }
  {
    auto sched = load(load_calls, 1);  // the load's session only
    if (!sched->ok(&err)) return check(false, err);
    const std::string why = unreserved(*sched);
    check(seq_in_calls == load_calls && why.find(kSessionRefused) != std::string::npos,
          "the session refused at the load: tried once, the load says why (" + why + ")");
    auto first = ask(*sched, "once");
    check(first->done && seq_in_calls == load_calls + 1 && finished_as(*sched, "once").after == 0,
          "the memory back by the first request: it makes its own session and runs " + first->error);
  }
  {
    auto sched = load(load_calls, 2);  // the load's session and the first request's
    if (!sched->ok(&err)) return check(false, err);
    const std::string why = unreserved(*sched);
    check(seq_in_calls == load_calls && why.find(kSessionRefused) != std::string::npos,
          "the session refused at the load: the load says why (" + why + ")");
    auto refused = ask(*sched, "refused");
    check(!refused->done && !refused->unavailable && refused->error.find("no session") != std::string::npos &&
              refused->error.find(kSessionRefused) != std::string::npos,
          "a request whose session is refused fails saying why, the server's error (500) (" + refused->error + ")");
    auto next = ask(*sched, "next");
    check(next->done && finished_as(*sched, "next").after == 0,
          "the memory back: the next request makes its session and runs " + next->error);
  }
  // Refused for memory though the admission had room, the device's (FLYX_ERR_OOM) or the session's page-locked host
  // memory (FLYX_ERR_HOST_OOM, its reason begun "seq_new: " as CUDA's is): Windows refused the v0.3.0 re-release's
  // server a stream for every request for minutes after another program freed the memory it held, and only a restart
  // helped.  The request is one to send again (503), with the backend's reason once and the restart, not "Close other
  // apps".
  for (const int rc : {FLYX_ERR_OOM, FLYX_ERR_HOST_OOM}) {
    refuse_rc = rc;
    refused_prefixed = rc == FLYX_ERR_HOST_OOM;
    const std::string which = rc == FLYX_ERR_OOM ? "device" : "host";
    auto sched = load(load_calls, 2);  // the load's session and the first request's
    if (!sched->ok(&err)) return check(false, err);
    const std::string label = "refused_" + which, next_label = "next_" + which;
    auto refused = ask(*sched, label.c_str());
    size_t said = 0;
    for (size_t at = 0; (at = refused->error.find("seq_new:", at)) != std::string::npos; ++at) ++said;
    check(!refused->done && refused->unavailable && refused->error.find("no session") != std::string::npos &&
              refused->error.find(kSessionRefused) != std::string::npos && said == 1 &&
              refused->error.find("restart flyx") != std::string::npos &&
              refused->error.find("Close other apps") == std::string::npos,
          "a session refused for memory (" + which + "): 503, the backend's reason once and when to restart flyx (" +
              refused->error + ")");
    check(sched->device_failure().empty(),
          "a refusal for memory (" + which + ") latches nothing (" + sched->device_failure() + ")");
    auto next = ask(*sched, next_label.c_str());
    check(next->done && finished_as(*sched, next_label).after == 0,
          "the memory back (" + which + "): the next request makes its session and runs " + next->error);
  }
  refuse_rc = -1;
  refused_prefixed = false;
  refuse_from = refuse_count = 0;
}

// A member of a batch of two sessions whose submission fails after the other member's round went out (the reference
// backend's launch_batch refuses it: the engine's prefill plan in its round plan's place, "not a round plan"), in the
// engine's batches with each request two rounds deep (a round's result held for kHeldMs while its sequence has no
// other unread, as limits:: does), a round of its own unread at the failure.  Its read reports the failure where the
// failed round would be read: the reads between the failure and the report give the rounds it had unread then, none
// launched after it, and its request ends there, failing with the backend's message (what it streamed before is what
// it gives alone), no round of it going out after; the other request gives what it gives alone.
namespace member_failure {
constexpr int32_t kTokens[2] = {81, 82};
constexpr double kHeldMs = 20;
constexpr int kAfter = 6;  // the batches of the two sessions before the one the failure goes into
std::mutex mu;
flyx_plan* prefill_plan = nullptr;  // the engine's, from a request's prompt pass
struct Seq {
  int32_t who = -1;
  int unread = 0;          // its rounds that went out and are unread
  double launched_at = 0;  // its last round's
};
std::map<const flyx_seq*, Seq> seqs;
int batches = 0;
const flyx_seq* failed = nullptr;  // the member whose submission failed
int unread_at_failure = -1;
int rounds_between = 0;  // its reads that gave a round between the failure and its report
bool reported = false;
std::string error;
int out_after = 0;  // its rounds that went out after the report

void reset() {
  std::lock_guard<std::mutex> lock(mu);
  seqs.clear();
  prefill_plan = nullptr;
  failed = nullptr;
  batches = rounds_between = out_after = 0;
  unread_at_failure = -1;
  reported = false;
  error.clear();
}
int prefill(flyx_plan* p, flyx_seq* s, const int32_t* t, int32_t n, const flyx_gen_params* g) {
  {
    std::lock_guard<std::mutex> lock(mu);
    if (n > 0 && (t[0] == kTokens[0] || t[0] == kTokens[1])) {
      seqs[s] = Seq{t[0]};
      prefill_plan = p;
    }
  }
  return cpu->prefill(p, s, t, n, g);
}
void went_out(const flyx_seq* s) {
  const auto it = seqs.find(s);
  if (it == seqs.end()) return;
  ++it->second.unread;
  it->second.launched_at = os::now_ms();
  if (s == failed && reported) ++out_after;
}
int launch(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  const int rc = cpu->launch(p, s, g);
  std::lock_guard<std::mutex> lock(mu);
  if (rc == 0) went_out(s);
  return rc;
}
int launch_batch(flyx_plan* const* p, flyx_seq* const* s, const flyx_gen_params* const* g, int32_t n) {
  std::vector<flyx_plan*> plans(p, p + n);
  int refused = -1;
  {
    std::lock_guard<std::mutex> lock(mu);
    if (n > 1) ++batches;
    if (n > 1 && !failed && batches > kAfter && prefill_plan) {
      const auto it = seqs.find(s[1]);
      if (it != seqs.end() && it->second.unread > 0) {
        refused = 1;
        plans[1] = prefill_plan;
      }
    }
  }
  const int rc = cpu->launch_batch(plans.data(), s, g, n);
  std::lock_guard<std::mutex> lock(mu);
  if (rc != 0) return rc;
  for (int32_t i = 0; i < n; ++i) {
    if (i != refused) {
      went_out(s[i]);
    } else {  // its round did not go out: its error is kept for its read
      failed = s[i];
      unread_at_failure = seqs[s[i]].unread;
    }
  }
  return rc;
}
int ready(flyx_seq* s) {
  {
    std::lock_guard<std::mutex> lock(mu);
    const auto it = seqs.find(s);
    if (it != seqs.end() && it->second.unread == 1 && os::now_ms() - it->second.launched_at < kHeldMs) return 0;
  }
  return cpu->ready(s);
}
int read(flyx_seq* s, flyx_round_result* out) {
  const int rc = cpu->read(s, out);
  const std::string why = rc != 0 ? cpu->last_error() : "";
  std::lock_guard<std::mutex> lock(mu);
  const auto it = seqs.find(s);
  if (it == seqs.end()) return rc;
  if (rc == 0 && it->second.unread > 0) --it->second.unread;  // a round's (none: the prompt's first token)
  if (s == failed && !reported) {
    if (rc == 0) {
      ++rounds_between;
    } else {
      reported = true;
      error = why;
    }
  }
  return rc;
}
}  // namespace member_failure

void check_member_failure(const char* model, EngineOptions eo, SchedulerOptions so) {
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(eo, &lib, &cpu, &device, &err)) return check(false, err);
  auto held = *cpu;
  held.prefill = member_failure::prefill;
  held.launch = member_failure::launch;
  held.launch_batch = member_failure::launch_batch;
  held.ready = member_failure::ready;
  held.read = member_failure::read;
  flyx_test_delegate(&held);
  eo.backend = "test-host-kv";
  eo.lookup = false;  // lookup rounds hold one round in flight of their own
  eo.lookup_given = true;
  eo.adaptive = false;
  eo.speculative = false;
  so.max_sessions = 2;
  constexpr int kLimit = 96;
  auto request = [](int i) {
    Request r;
    r.label = std::to_string(member_failure::kTokens[i]);
    r.chat = false;
    r.tokens.assign(64, member_failure::kTokens[i]);
    r.gen.max_new_tokens = kLimit;
    r.gen.ignore_eos = true;
    return r;
  };
  std::string alone[2];
  {  // each alone first, on a scheduler of its own
    Scheduler sched(model, eo, so);
    if (!sched.ok(&err)) return check(false, err);
    for (int i = 0; i < 2; ++i) {
      auto r = send(sched, request(i));
      r->wait();
      alone[i] = r->text;
    }
  }
  member_failure::reset();  // the plans that scheduler lowered are gone
  Scheduler sched(model, eo, so);
  if (!sched.ok(&err)) return check(false, err);
  std::unique_ptr<Reply> r[2];
  for (int i = 0; i < 2; ++i) r[i] = send(sched, request(i));
  for (auto& x : r) x->wait();
  std::lock_guard<std::mutex> lock(member_failure::mu);
  namespace mf = member_failure;
  const int who = mf::failed ? mf::seqs[mf::failed].who : -1;
  const int f = who == mf::kTokens[0] ? 0 : who == mf::kTokens[1] ? 1 : -1;
  check(f >= 0 && mf::unread_at_failure > 0,
        "a batch member's submission fails with a round of its own unread (" + std::to_string(mf::batches) +
            " batches of the two; " + std::to_string(mf::unread_at_failure) + " unread)");
  if (f < 0) return;
  check(r[1 - f]->done && r[1 - f]->text == alone[1 - f], "the other request gives what it gives alone " +
                                                               r[1 - f]->error);
  check(mf::reported && mf::rounds_between == mf::unread_at_failure,
        "its read reports the failure after the rounds it had unread then, not after rounds launched since (" +
            std::to_string(mf::rounds_between) + " reads gave a round between the failure and its report, " +
            std::to_string(mf::unread_at_failure) + " unread at the failure; reported: " + mf::error + ")");
  check(!r[f]->done && r[f]->error.find("not a round plan") != std::string::npos && mf::out_after == 0 &&
            r[f]->text.size() < alone[f].size() && alone[f].compare(0, r[f]->text.size(), r[f]->text) == 0,
        "its request ends there with the backend's message, what it streamed before being what it gives alone (" +
            std::to_string(r[f]->text.size()) + " of " + std::to_string(alone[f].size()) + " characters; " +
            std::to_string(mf::out_after) + " rounds out after the report): " + r[f]->error);
}

// A DV file's rounds in requests that run at once: every round DV's warm-up (EngineOptions::cycle),
// so that the sessions' rounds of several sessions are all warm-ups (launch_batch: plain decoding's rows together,
// the canvas pass a sequence at a time); a cycle of its warm-up, its trees and plain decoding (the trees alone, the
// others together where they meet); and the rounds chosen (DV does not draft while the rounds are batched).  Greedy,
// sampled for one seed and with penalties, each request gives plain decoding's text, alone and beside the others.
int dv_main(const char* model, const char* backend) {
  EngineOptions eo;
  eo.backend = backend;
  eo.max_ctx = 1024;
  eo.prefill_chunk = 16;
  eo.kv = FLYX_KV_16;
  eo.drafter = "dv";
  size_t plain = 0, warm = 0, narrow = 0, wide = 0;
  {
    Engine e;
    std::string err;
    if (!e.load(model, eo, &err)) {
      std::printf("load failed: %s\n", err.c_str());
      return 1;
    }
    int lo = 1 << 30, hi = 0;
    for (size_t i = 0; i < e.widths().size(); ++i) {
      const int w = e.widths()[i];
      if (e.round_drafters()[i] < 0) plain = i;
      else if (w == 0) warm = i;
      else if (w < lo) lo = w, narrow = i;
      if (e.round_drafters()[i] >= 0 && w > hi) hi = w, wide = i;
    }
    check(e.widths().size() == 4 && e.round_drafters()[warm] == 0 && lo < hi,
          "DV's rounds: plain decoding, its warm-up, trees of " + std::to_string(lo) + " and " + std::to_string(hi));
  }
  SchedulerOptions so;
  so.max_sessions = 3;
  so.verbose = std::getenv("FLYX_TEST_VERBOSE") ? 1 : 0;
  EngineOptions warmed = eo, cycled = eo, plain_eo = eo;
  warmed.cycle = {warm};
  cycled.cycle = {warm, plain, warm, narrow, warm, wide, plain, plain, warm, narrow, narrow, wide};
  plain_eo.speculative = false;
  plain_eo.drafter = "none";
  for (EngineOptions* o : {&eo, &warmed, &cycled, &plain_eo}) o->verbose = so.verbose;  // the backend's batch count
  Scheduler sched_plain(model, plain_eo, so), sched_warmed(model, warmed, so), sched_cycled(model, cycled, so),
      sched_chosen(model, eo, so);
  std::string err;
  for (Scheduler* sched : {&sched_plain, &sched_warmed, &sched_cycled, &sched_chosen})
    if (!sched->ok(&err)) {
      std::printf("load failed: %s\n", err.c_str());
      return 1;
    }
  const int N = 40;
  const std::vector<std::string> prompts = {"alpha beta gamma delta " + words("one two three", 4),
                                            "The quick brown fox " + words("jumps over", 6),
                                            "An unrelated request " + words("of its own", 6)};
  const std::vector<SamplingParams> samplings = {SamplingParams{}, SamplingParams{0.9f, 0.9f, 40, 4242},
                                                 SamplingParams{0.8f, 1.f, 0, 7, 1.5f, 0.25f}};
  const char* kinds[] = {"greedy", "sampled for one seed", "sampled, with penalties"};
  for (size_t s = 0; s < samplings.size(); ++s) {
    auto request = [&](Scheduler& sched, size_t k) {
      Request rq = raw(sched, "p" + std::to_string(k), prompts[k], N);
      rq.gen.sampling = samplings[s];
      return rq;
    };
    std::vector<std::string> want;
    for (size_t k = 0; k < prompts.size(); ++k) {
      auto r = send(sched_plain, request(sched_plain, k));
      r->wait();
      want.push_back(r->text);
    }
    for (Scheduler* sched : {&sched_warmed, &sched_cycled, &sched_chosen}) {
      const std::string which = sched == &sched_warmed   ? "every round DV's warm-up"
                                : sched == &sched_cycled ? "rounds cycled (warm-ups, trees, plain)"
                                                   : "rounds chosen";
      bool alone = true, together = true, ended = true;
      for (size_t k = 0; k < prompts.size(); ++k) {
        auto r = send(*sched, request(*sched, k));
        r->wait();
        alone = alone && r->text == want[k];
      }
      std::vector<std::unique_ptr<Reply>> at_once;
      for (size_t k = 0; k < prompts.size(); ++k) at_once.push_back(send(*sched, request(*sched, k)));
      for (size_t k = 0; k < prompts.size(); ++k) {
        at_once[k]->wait();
        ended = ended && at_once[k]->done;
        together = together && at_once[k]->text == want[k];
      }
      check(!want[0].empty() && alone && ended && together,
            std::string("DV, ") + kinds[s] + ", " + which + ": plain decoding's text alone and three at once");
    }
  }
  return flyx::test::finish("scheduler_test (DV)");
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc < 3) {
    std::fprintf(stderr, "usage: scheduler_test MODEL.flyx BACKEND [dv]\n");
    return 2;
  }
  if (argc > 3 && std::string(argv[3]) == "dv") return dv_main(argv[1], argv[2]);
  EngineOptions eo;
  eo.backend = argv[2];
  eo.max_ctx = 2048;
  eo.prefill_chunk = 16;  // several passes per prompt
  // The generation marker varies with the last message, so the one-message probe cannot locate its start.
  eo.chat_template = "{% for m in messages %}{{ m.role }}:{{ m.content }}|{% endfor %}"
                     "{% if add_generation_prompt %}{{ messages[-1].content }}?{% endif %}";
  // A request that must still be running when the next one arrives: the tiny
  // model writes hundreds of tokens in the time a thread may be held up.  The
  // float64 backend is slower a round, but its lookup rounds take 8 to 11 of
  // these repeating prompts' tokens each (some 4000 tokens a second): 300 of
  // them were over in 44 to 74 ms, which a loaded machine outlasted (2 failed
  // runs in at most 21 beside other tests at -j 6): 1200, some 300 ms.
  const int kLong = eo.backend == "cpu_ref" ? 1200 : 1500;
  SchedulerOptions so;
  so.max_sessions = 2;
  so.host_cache_bytes = SnapshotStore::kPieceBytes;  // enough for one tiny checkpoint
  const bool queue_test = argc > 3 && std::string(argv[3]) == "queue";
  if (queue_test) {
    so.max_sessions = 1;
    so.queue_timeout_ms = 100;
  }
  so.verbose = std::getenv("FLYX_TEST_VERBOSE") ? 1 : 0;  // the scheduler's request log
  const std::string mode = argc > 3 ? argv[3] : "";
  if (mode == "mixed-capacity") {
    check_mixed_capacity(argv[1], eo);
    return flyx::test::finish("mixed capacity");
  }
  if (mode == "session-budget") {
    check_session_budget(argv[1], eo);
    return flyx::test::finish("scheduler session budget");
  }
  if (mode == "session-keys") {
    check_session_keys(argv[1], eo, so);
    return flyx::test::finish("scheduler session keys");
  }
  if (mode == "newcomer") {
    check_newcomer(argv[1], eo, so);
    return flyx::test::finish("scheduler newcomer");
  }
  if (mode == "batch-limits") {
    check_batch_limits(argv[1], eo, so);
    return flyx::test::finish("scheduler batch limits");
  }
  if (mode == "device-failure") {
    check_device_failure(argv[1], eo, so);
    return flyx::test::finish("scheduler device failure");
  }
  if (mode == "seq-refused") {
    check_refused_sessions(argv[1], eo, so);
    return flyx::test::finish("scheduler refused sessions");
  }
  if (mode == "member-failure") {
    check_member_failure(argv[1], eo, so);
    return flyx::test::finish("scheduler member failure");
  }
  if (mode == "newcomer-hold") {
    check_newcomer_hold(argv[1], eo, so);
    return flyx::test::finish("scheduler newcomer hold");
  }
  if (mode == "raw-clients") so.max_sessions = 1;
  if (mode == "interrupted-prewarm" || mode == "reassigned-prewarm" || mode == "repeated-prewarm") {
    check_interrupted_prewarm(argv[1], eo, so, mode);
    return flyx::test::finish("scheduler_test");
  }
  Scheduler sched(argv[1], eo, so);
  std::string err;
  if (!sched.ok(&err)) {
    std::printf("load failed: %s\n", err.c_str());
    return 1;
  }
  if (queue_test) {
    check_queue(sched);
    return flyx::test::finish("scheduler_test");
  }
  if (argc > 3 && std::string(argv[3]) == "history") {
    check_prewarmed_history(sched);
    return flyx::test::finish("scheduler_test");
  }
  if (mode == "raw-clients") {
    check_raw_clients(sched, kLong);
    return flyx::test::finish("scheduler_test");
  }
  if (argc > 3 && std::string(argv[3]) == "marked-system") {
    Request main;
    main.gen.max_new_tokens = 1000;
    main.gen.ignore_eos = true;
    main.messages = {{"system", words("shared instructions", 28), {}, {}, ""}, {"user", "Explain the story.", {}, {}, ""}};
    main.cache_points = {{1, main.messages[0].content.size()}};
    auto foreground = send(sched, main);
    foreground->wait_started();
    Request title = main;
    title.messages.back().content = "Name the story.";
    title.gen.max_new_tokens = 4;
    auto side = send(sched, title);
    flyx_usage usage{};
    const bool concurrent = side->job && side->job->wait_prompt_usage(&usage, 60000) && !foreground->job->finished();
    side->wait();
    foreground->wait();
    check(concurrent && foreground->done && side->done && usage.reused_tokens >= 256,
          "the title reuses marked instructions while the first conversation is still generating (" +
          std::to_string(usage.reused_tokens) + " tokens)");
    return flyx::test::finish("scheduler_test");
  }
  {  // A shared system prompt can be longer than both conversations' actual turns.
    Request main;
    main.gen.max_new_tokens = 5;
    main.gen.ignore_eos = true;
    main.messages = {{"system", words("fixed instructions", 25), std::nullopt, {}, ""},
                     {"user", "Alpha analyzes a delivery.", std::nullopt, {}, ""}};
    auto first = send(sched, main);
    first->wait();
    Request aux = main;
    aux.messages.back().content = "Beta writes a title.";
    auto title = send(sched, aux);
    title->wait();
    main.messages.push_back({"assistant", first->text, std::nullopt, {}, ""});
    main.messages.push_back({"user", "Continue.", std::nullopt, {}, ""});
    auto follow = send(sched, main);
    follow->wait();
    TelemetrySnapshot state;
    flyx_device_stats device{};
    bool device_ok = false;
    sched.telemetry(&state, &device, &device_ok);
    check(first->done && title->done && follow->done && state.recent.size() >= 3 &&
              state.recent[0].session == state.recent[2].session && state.recent[1].session != state.recent[2].session,
          "a title with the same system instructions uses the free slot and leaves the main conversation resident");
    check(title->reused >= 256 && follow->reused >= title->reused,
          "the title reuses the system checkpoint and the follow-up keeps the main slot's history");
    aux.label = "idle title";
    aux.messages.back().content = "Draft a brief title.";
    auto idle_title = send(sched, aux);
    idle_title->wait();
    sched.telemetry(&state, &device, &device_ok);
    check(idle_title->done && state.recent.size() >= 3 && state.recent[0].session == state.recent[2].session &&
              state.recent[0].session != state.recent[1].session,
          "with both equally close siblings idle, a new title reuses the older title slot");
    main.messages.push_back({"assistant", follow->text, std::nullopt, {}, ""});
    main.messages.push_back({"user", "Explain in detail.", std::nullopt, {}, ""});
    main.label = "working";
    main.gen.max_new_tokens = kLong;
    auto working = send(sched, main);
    flyx_usage usage{};
    const bool main_started = working->job && working->job->wait_prompt_usage(&usage, 60000);
    aux.label = "new title";
    aux.messages.back().content = "Choose a different title.";
    auto another = send(sched, aux);
    // Admission is the property under test. The title's prefill can take longer than the remaining decode.
    const bool concurrent = main_started && another->job && another->job->wait_prompt_usage(&usage, 60000) &&
                            !working->job->finished();
    another->wait();
    working->wait();
    check(working->done && working->reused > 0 && working->reuse.find("snapshot from") == std::string::npos,
          "the next main turn resumes its resident state (" + working->reuse + ")");
    check(concurrent && another->done && working->done,
          "a title matching both resident conversations equally uses the idle slot while the main one runs");
  }
  // Long enough that two requests sent one after the other run at once (they overlap in time, below): 40 tokens were
  // 10 ms on cpu_ref, less than the test's thread may wait between the two sends on a loaded machine.  200 were 16 to
  // 19 ms on CUDA (RTX 5070 Ti, the two batched), which a loaded machine outlasted too (scheduler_cuda in the gpu
  // preset at -j 8; with every core busy a reader thread read one request's whole text after the other had ended):
  // 1500 there, 62 to 65 ms alone.
  const int N = eo.backend == "cpu_ref" ? 200 : 1500;
  // A reply a conversation's history is made of: short enough that kLong more tokens still fit the context.
  const int kReply = 200;
  const std::string a = "alpha beta gamma delta " + words("one two three", 4);
  const std::string b = "The quick brown fox " + words("jumps over", 6);
  std::printf("prompts of %d and %d tokens, context %d\n", sched.count_text_tokens(a), sched.count_text_tokens(b),
              sched.max_ctx());

  // Each alone: what it must give beside another, too.
  std::string alone_a, alone_b;
  {
    auto ra = send(sched, raw(sched, "a", a, N));
    ra->wait();
    auto rb = send(sched, raw(sched, "b", b, N));
    rb->wait();
    alone_a = ra->text;
    alone_b = rb->text;
    check(ra->done && rb->done, "two requests, one after the other " + ra->error + rb->error);
  }
  // At once: both run, on a session each, and neither changes the other's reply.
  {
    auto ra = send(sched, raw(sched, "a", a, N)), rb = send(sched, raw(sched, "b", b, N));
    ra->wait();
    rb->wait();
    check(ra->done && rb->done, "two requests at once: both end " + ra->error + rb->error);
    check(ra->text == alone_a && rb->text == alone_b, "two requests at once: each gives what it gives alone");
    check(ra->first_ms < rb->last_ms && rb->first_ms < ra->last_ms, "two requests at once: they overlap in time");
  }
  // Sampled, with a seed: the same again beside another request.
  {
    Request sampled = raw(sched, "sampled", b, N);
    sampled.gen.sampling = SamplingParams{0.9f, 0.9f, 40, 4242};
    auto first = send(sched, sampled);
    first->wait();
    auto ra = send(sched, raw(sched, "a", a, N)), again = send(sched, sampled);
    ra->wait();
    again->wait();
    check(first->done && again->done && !first->text.empty() && again->text == first->text && ra->text == alone_a,
          "a sampled request beside another: the same reply for its seed");
  }
  // A request whose session is running another request waits for it, and does
  // not hold up the one behind it.  `more` and `other` continue the same
  // history (a and its reply) in different ways; `third` is new and takes the
  // free session.  They end in the order third, more, other.
  {
    auto warm = send(sched, raw(sched, "a", a, kReply));  // a session whose history is a and its reply
    warm->wait();
    const std::string history = a + warm->text;
    auto more = send(sched, raw(sched, "more", history + words(" and then some more of the same", 4), kLong));
    auto other = send(sched, raw(sched, "other", history + words(" but something else entirely", 4), 8));
    auto third = send(sched, raw(sched, "third", "An unrelated request " + words("of its own", 6), 8));
    more->wait();
    other->wait();
    third->wait();
    check(more->done && other->done && third->done,
          "three requests, two of them for one session: all end " + more->error + other->error + third->error);
    const auto order = finished(sched, 3);
    check(order == std::vector<std::string>{"third", "more", "other"},
          "the one whose session was busy ran after it; the one behind it waited for neither (" + order[0] + ", " +
              order[1] + ", " + order[2] + ")");
  }
  // The same conversation again (a raw prompt says so with its conversation id): the request that was running is
  // cancelled.
  {
    const std::string story = "Once upon a time " + words("there was", 8);
    Request told = raw(sched, "story", story, kLong);
    told.conversation_id = "storyteller";
    auto first = send(sched, told);
    first->wait_started();
    Request retold = raw(sched, "story again", story, 8);
    retold.conversation_id = told.conversation_id;
    auto again = send(sched, retold);
    first->wait();
    again->wait();
    check(first->done && first->finish == FLYX_FINISH_CANCEL && first->superseded && !again->superseded,
          "the same conversation again cancels the running request " + first->error);
    check(again->done && again->finish == FLYX_FINISH_LENGTH && !again->text.empty(),
          "and runs to its own end " + again->error);
  }
  {
    Request rq = raw(sched, "foreground", "The story of a fox " + words("on the hill", 8), kLong);
    auto foreground = send(sched, rq);
    foreground->wait_started();
    rq.gen.prefill_only = true;
    auto prewarm = send(sched, rq);
    foreground->wait();
    prewarm->wait();
    check(foreground->done && foreground->finish == FLYX_FINISH_LENGTH && !foreground->text.empty() &&
              prewarm->done && prewarm->finish == FLYX_FINISH_LENGTH && prewarm->text.empty(),
          "prewarming an active prompt lets the foreground reply finish");
  }
  // A dynamic template: a different short question leaves the first running. A retry and a later turn
  // with the same history still supersede it, even when its generation marker changes in the follow-up.
  {
    Request old;
    old.messages = {{"user", "Alpha", std::nullopt, {}, ""}};
    old.gen.max_new_tokens = kLong;
    old.gen.ignore_eos = true;
    auto check_next = [&](std::vector<ChatMessage> messages, int expected, const char* label) {
      Request next = old;
      next.messages = std::move(messages);
      next.gen.max_new_tokens = 8;
      auto first = send(sched, old);
      first->wait_started();
      auto second = send(sched, next);
      first->wait();
      second->wait();
      check(first->done && first->finish == expected && second->done && second->finish == FLYX_FINISH_LENGTH, label);
    };
    check_next({{"user", "Beta", std::nullopt, {}, ""}}, FLYX_FINISH_LENGTH, "a different short chat leaves the first running");
    check_next(old.messages, FLYX_FINISH_CANCEL, "an identical short chat cancels the first");
    check_next({old.messages.front(), {"assistant", "A", std::nullopt, {}, ""}, {"user", "Go on", std::nullopt, {}, ""}},
               FLYX_FINISH_CANCEL, "a short chat follow-up cancels the first across a change of generation marker");
  }
  // A queued job that is cancelled says so and never runs.
  {
    auto warm = send(sched, raw(sched, "b", b, kReply));
    warm->wait();
    const std::string history = b + warm->text;
    auto busy = send(sched, raw(sched, "busy", history + words(" on and on it goes", 5), kLong));
    busy->wait_started();
    auto queued = send(sched, raw(sched, "queued", history + words(" or it stops right here", 5), 8));
    queued->job->cancel();
    busy->wait();
    queued->wait();
    check(busy->done && queued->error == "cancelled" && queued->text.empty(),
          "a queued job cancelled: an error, no text (" + queued->error + ")");
  }
  // Both sessions hold other conversations now.  Two new ones that share only
  // a few opening words (as every chat prompt shares its template's first
  // bytes) are tied to no session: the second takes the idle one and runs
  // beside the first.
  {
    auto cats = send(sched, raw(sched, "cats", "Tell me a story about " + words("a cat", 8), kLong));
    auto dogs = send(sched, raw(sched, "dogs", "Tell me a story about " + words("the dog", 8), 8));
    cats->wait();
    dogs->wait();
    // Where each ran is the scheduler's doing and what it recorded; which ended first is the machine's as well (the
    // long one outlasts the short one by tens of milliseconds on cpu_ref, less than a busy machine's hiccup).
    const Finished c = finished_as(sched, "cats"), g = finished_as(sched, "dogs");
    check(cats->done && dogs->done && c.record.session > 0 && g.record.session > 0 &&
              c.record.session != g.record.session,
          "two unrelated requests with the same opening words run at once, a session each (" +
              std::to_string(c.record.session) + ", " + std::to_string(g.record.session) + "; " +
              (g.after > c.after ? "dogs" : "cats") + " ended first)");
  }
  // A sibling: the same long preamble, another question.  With every slot
  // taken it takes its sibling's place, and waits while the sibling runs
  // rather than push out the unrelated conversation in the other session,
  // which a follow-up then still finds there.
  {
    const std::string preamble = words("You are a careful assistant that answers briefly.", 8);  // > 256 bytes
    const std::string story = "Tell me a story about " + words("the dog", 8);
    auto dogs = send(sched, raw(sched, "dogs", story, 8));  // the other session's conversation, as it is now
    dogs->wait();
    // Longer than twice the preamble, so the sibling shares less than half of it.
    const std::string asked = preamble + "First question: " + words("why", 110);
    auto first = send(sched, raw(sched, "first", asked, 8));
    first->wait();  // takes the place of the least recently used: the cats
    auto long_one = send(sched, raw(sched, "long", asked + first->text + words(" go on", 6), kLong));
    long_one->wait_started();
    auto sibling = send(sched, raw(sched, "sibling", preamble + "Second question: " + words("how", 6), 8));
    auto follow = send(sched, raw(sched, "follow", story + dogs->text + words(" and then", 4), 8));
    long_one->wait();
    sibling->wait();
    follow->wait();
    // The sibling ran where the long one ran and ended after it; the follow-up ran in the other session and found
    // its conversation still there (it reuses the story and the reply to it).  Whether the follow-up or the long one
    // ended first is not the scheduler's doing, and under load it was the long one.
    const auto order = finished(sched, 3);
    const Finished l = finished_as(sched, "long"), sib = finished_as(sched, "sibling");
    const Finished f = finished_as(sched, "follow");
    const int kept = sched.count_text_tokens(story + dogs->text);
    check(long_one->done && sibling->done && follow->done && l.record.session > 0 &&
              sib.record.session == l.record.session && sib.after >= 0 && sib.after < l.after &&
              f.record.session > 0 && f.record.session != l.record.session && f.record.reused_tokens >= kept,
          "a sibling waits for its busy sibling's session, the other session's conversation stays (" + order[0] + ", " +
              order[1] + ", " + order[2] + "; the follow-up reused " + std::to_string(f.record.reused_tokens) + " of " +
              std::to_string(kept) + ")");
    TelemetrySnapshot now;
    flyx_device_stats dd{};
    bool ok = false;
    sched.telemetry(&now, &dd, &ok);
    int reused = -1;
    for (const auto& r : now.recent)
      if (r.label == "follow") reused = r.reused_tokens;
    check(reused > 0, "and the unrelated conversation was left where it was (" + std::to_string(reused) +
                          " prompt tokens of its follow-up reused)");
  }
  // More conversations than sessions: three take turns on two. The first comes back with its next
  // turn after the other two took both sessions. Saving the displaced conversation must preserve the one
  // checkpoint the returning request needs. Its prompt up to that checkpoint comes from host memory. (That
  // the state loaded gives what a fresh prefill gives: golden_test.)
  {
    const std::string one = "First conversation: " + words("apples and pears", 100);
    const std::string two = "Second conversation: " + words("rivers and lakes", 100);
    const std::string three = "Third conversation: " + words("stars and planets", 100);
    auto r1 = send(sched, raw(sched, "one", one, 8));
    r1->wait();
    auto r2 = send(sched, raw(sched, "two", two, 8));
    r2->wait();
    auto r3 = send(sched, raw(sched, "three", three, 8));  // takes the session of `one`
    r3->wait();
    const std::string next_turn = one + r1->text + words(" and then", 4);
    auto back = send(sched, raw(sched, "one again", next_turn, 8));
    back->wait();
    check(r1->done && r2->done && r3->done && back->done && !back->text.empty(),
          "three conversations on two sessions: the first comes back " + back->error);
    check(back->reuse.find("snapshot from host memory") != std::string::npos && back->reused >= 256,
          "  with its checkpoint from host memory (" + back->reuse + ", " + std::to_string(back->reused) + " of " +
              std::to_string(sched.count_text_tokens(next_turn)) + " tokens)");
    flyx_usage prompt{};
    check(back->job->wait_prompt_usage(&prompt, 0) && prompt.reused_tokens == back->reused &&
              prompt.prompt_tokens > prompt.reused_tokens && prompt.new_tokens == 0,
          "the prompt usage before decoding includes the restored prefix");
  }
  // A prompt longer than the context: refused when it starts, before anything runs, with its tokens and the most the
  // context takes (a server answers it with an error status); the next request starts and runs as ever.
  {
    const int limit = prompt_limit(sched.max_ctx());
    check(flyx_room(limit, sched.max_ctx()) && !flyx_room(limit + 1, sched.max_ctx()),
          "the longest prompt the context takes is the one flyx_room leaves a round's room after (" +
              std::to_string(limit) + " in " + std::to_string(sched.max_ctx()) + ")");
    Request big = raw(sched, "too long", words("long", sched.max_ctx() + 64), 8);
    std::string e;
    int status = 0;
    auto job = sched.submit(big, &e, &status);
    JobEvent ev;
    const bool started = job && job->wait_start(&ev, 60000);
    check(job && !started && ev.kind == JobEvent::kError && ev.prompt_tokens > limit && ev.prompt_limit == limit,
          "a prompt longer than the context: refused at the start (" + ev.text + ")");
    flyx_usage prompt{};
    check(job && job->wait_prompt_usage(&prompt, 0) && prompt.prompt_tokens == 0,
          "a rejected request also wakes a reader waiting for prompt usage");
    auto after = send(sched, raw(sched, "after", a, 8));
    JobEvent none;
    check(after->job && after->job->wait_start(&none, 60000), "a prompt that fits starts");
    after->wait();
    check(after->done && !after->text.empty(), "and runs " + after->error);
  }
  TelemetrySnapshot t;
  flyx_device_stats d{};
  bool device_ok = false;
  sched.telemetry(&t, &d, &device_ok);
  check(t.running == 0 && t.queued == 0 && t.totals.requests == 43 && t.totals.errors == 1 && t.totals.cancelled == 4,
        "afterwards: nothing running or queued; " + std::to_string(t.totals.requests) + " requests, " +
            std::to_string(t.totals.errors) + " errors, " + std::to_string(t.totals.cancelled) + " cancelled");

  // Four concurrent sessions sharing rounds (greedy + seeded sampled + repeated text + relaxed acceptance):
  // every exact request produces the exact same output as alone, and a relaxed-acceptance request runs alongside
  // without breaking batching for the others.
  {
    SchedulerOptions so4 = so;
    so4.max_sessions = 4;
    Scheduler sched4(argv[1], eo, so4);
    std::string err4;
    if (!sched4.ok(&err4)) {
      check(false, "4-session scheduler load failed: " + err4);
    } else {
      const int M = 32;
      const std::string p[4] = {
          "alpha beta gamma " + words("one two three", 4),
          "The quick brown fox " + words("jumps over", 5),
          "repeat block: " + words("echo delta", 6) + "repeat block: " + words("echo delta", 3),
          "final sequence " + words("north south east west", 3),
      };
      Request rq[4] = {
          raw(sched4, "s0", p[0], M),
          raw(sched4, "s1", p[1], M),
          raw(sched4, "s2", p[2], M),
          raw(sched4, "s3", p[3], M),
      };
      rq[1].gen.sampling = SamplingParams{0.8f, 0.9f, 40, 1337};
      std::string solo[4];
      bool solo_ok = true;
      for (int i = 0; i < 4; ++i) {
        auto r = send(sched4, rq[i]);
        r->wait();
        solo_ok = solo_ok && r->done && !r->text.empty();
        solo[i] = r->text;
      }
      std::unique_ptr<Reply> conc[4];
      std::atomic<bool> polling{true};
      std::atomic<int> polls{0};
      std::thread poller([&] {
        while (polling.load()) {
          TelemetrySnapshot ts;
          flyx_device_stats ds{};
          bool ok = false;
          sched4.telemetry(&ts, &ds, &ok);
          (void)sched4.is_loaded();
          (void)sched4.max_sessions();
          polls.fetch_add(1);
          std::this_thread::yield();
        }
      });
      for (int i = 0; i < 4; ++i) conc[i] = send(sched4, rq[i]);
      bool conc_ok = true, same = true;
      for (int i = 0; i < 4; ++i) {
        conc[i]->wait();
        conc_ok = conc_ok && conc[i]->done;
        same = same && conc[i]->text == solo[i];
      }
      polling.store(false);
      poller.join();
      check(solo_ok && conc_ok && same && polls.load() > 0,
            "four requests at once (greedy, seeded sampled, repeated text) with concurrent telemetry polling: bit-identical");

      // One relaxed-acceptance request alongside two exact requests: exact replies stay identical.
      // (cpu_ref does not implement relaxed acceptance for width > 0; verifying its rejection still leaves
      // the two batched exact peers unaffected.)
      Request relaxed_rq = raw(sched4, "relaxed", p[3], M);
      relaxed_rq.gen.sampling.accept_min_p = 0.2f;
      auto r0 = send(sched4, rq[0]), r1 = send(sched4, rq[1]), rr = send(sched4, relaxed_rq);
      r0->wait();
      r1->wait();
      rr->wait();
      const bool relaxed_ok =
          eo.backend == "cpu_ref" ? (rr->done || rr->error.find("relaxed acceptance") != std::string::npos)
                                  : (rr->done && !rr->text.empty());
      check(r0->done && r1->done && relaxed_ok && r0->text == solo[0] && r1->text == solo[1],
            "a relaxed-acceptance request alongside exact requests isolates cleanly without altering exact replies");
    }
  }

  // Default max_sessions (0) resolves to the configured ceiling kDefaultSessions (8).
  {
    SchedulerOptions so_def;
    Scheduler sched_def(argv[1], eo, so_def);
    std::string err_def;
    if (!sched_def.ok(&err_def)) {
      check(false, "default-sessions scheduler load failed: " + err_def);
    } else {
      const int expected = SchedulerOptions::kDefaultSessions;
      check(sched_def.max_sessions() == expected, "default max_sessions exposes the configured ceiling");
      TelemetrySnapshot ts;
      flyx_device_stats ds{};
      bool dev_ok = false;
      sched_def.telemetry(&ts, &ds, &dev_ok);
      check(ts.loaded && !ts.model.device.empty() && !ts.model.backend.empty() && ts.model.chat_ok &&
                ts.model.max_sessions == expected,
            "ModelInfo in TelemetrySnapshot carries device, backend, chat_ok, and max_sessions");
    }
  }

  // Queued jobs cancelled by Scheduler::close() report unavailable=true (HTTP 503), while client cancels do not.
  {
    SchedulerOptions so_close;
    so_close.max_sessions = 1;
    so_close.queue_timeout_ms = 60000;
    Scheduler sched_close(argv[1], eo, so_close);
    std::string err_close;
    if (!sched_close.ok(&err_close)) {
      check(false, "close scheduler load failed: " + err_close);
    } else {
      auto busy = send(sched_close, raw(sched_close, "busy", "Keep generating.", 1500));
      busy->wait_started();
      auto client_cancel = send(sched_close, raw(sched_close, "client_cancel", "Cancel this.", 1));
      auto queued_close = send(sched_close, raw(sched_close, "queued_close", "Queued for close.", 1));
      client_cancel->job->cancel();
      client_cancel->wait();
      sched_close.close();
      queued_close->wait();
      busy->wait();
      std::string sub_err;
      int sub_status = 0;
      auto rejected = sched_close.submit(raw(sched_close, "after_close", "Too late.", 1), &sub_err, &sub_status);
      check(!client_cancel->unavailable && client_cancel->error == "cancelled",
            "client cancel of a queued job is not marked unavailable");
      check(queued_close->unavailable && !queued_close->done && !queued_close->error.empty(),
            "Scheduler::close() marks queued jobs unavailable (503)");
      check(!rejected && sub_status == 503, "submit after Scheduler::close() returns 503");
    }
  }

  // An idle reload followed by a request rejected in start() refreshes last_active_ and stays loaded.
  if (eo.backend == "cpu_ref") {
    EngineOptions eo_idle = eo;
    eo_idle.max_ctx = 128;
    SchedulerOptions so_idle;
    so_idle.max_sessions = 1;
    so_idle.keep_alive_ms = 2200;
    Scheduler sched_idle(argv[1], eo_idle, so_idle);
    std::string err_idle;
    if (!sched_idle.ok(&err_idle)) {
      check(false, "idle-reload scheduler load failed: " + err_idle);
    } else {
      // /v1/telemetry's plans (Scheduler::plan_state) polled all along, as the dashboard does: copied under the
      // engine's lock, never from an engine the unload or the reload has freed.
      std::atomic<bool> polling{true};
      std::thread poller([&] {
        Scheduler::PlanState p;
        while (polling.load()) sched_idle.plan_state(&p);
      });
      const double deadline = os::now_ms() + 6000;
      while (sched_idle.is_loaded() && os::now_ms() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      const bool unloaded = !sched_idle.is_loaded();
      Scheduler::PlanState plans;
      const bool no_plans = !sched_idle.plan_state(&plans);
      Request too_long;
      too_long.chat = false;
      too_long.label = "too_long";
      too_long.text = words("overflow", 200);
      too_long.gen.max_new_tokens = 1;
      auto r = send(sched_idle, too_long);
      r->wait();
      const bool reloaded = sched_idle.is_loaded();
      // Wait past one 1s scheduler idle wakeup tick (still well below keep_alive_ms = 2200 ms).
      std::this_thread::sleep_for(std::chrono::milliseconds(1300));
      const bool stayed_loaded = sched_idle.is_loaded();
      const bool reloaded_plans = sched_idle.plan_state(&plans);
      // The unload freed the session reserved at load; the reload reserved one again (the refused request, turned away
      // before it took a session, left it unused).
      TelemetrySnapshot reload_state;
      flyx_device_stats reload_device{};
      bool reload_ok = false;
      sched_idle.telemetry(&reload_state, &reload_device, &reload_ok);
      check(reload_state.sessions.size() == 1 && reload_state.sessions[0].tokens == 0,
            "a keep-alive reload reserves its session again (" + std::to_string(reload_state.sessions.size()) +
                " sessions)");
      polling = false;
      poller.join();
      check(unloaded && !r->done && !r->error.empty() && reloaded && stayed_loaded,
            "idle reload refreshes last_active_ even when the triggering request fails in start()");
      check(no_plans && reloaded_plans, "the telemetry's plans: none while unloaded, the reloaded engine's after");
    }
  }

  // A server's telemetry outlives the models it serves one after another: a scheduler that follows another on it
  // counts on from that one's requests (the dashboard's totals and recent requests across a model switch).
  if (eo.backend == "cpu_ref") {
    auto server_telemetry = std::make_shared<Telemetry>();
    EngineOptions eo_small = eo;
    eo_small.max_ctx = 128;
    SchedulerOptions so_small;
    so_small.max_sessions = 1;
    std::string err_first, err_second;
    {
      Scheduler first(argv[1], eo_small, so_small, server_telemetry);
      if (first.ok(&err_first)) send(first, raw(first, "before the switch", "one two three", 3))->wait();
    }
    Scheduler second(argv[1], eo_small, so_small, server_telemetry);
    TelemetrySnapshot t;
    flyx_device_stats device{};
    bool device_ok = false;
    second.telemetry(&t, &device, &device_ok);
    check(t.loaded && t.sessions.size() == 1 && t.sessions[0].tokens == 0,
          "the scheduler before took its sessions with it: the new one has only the empty session it reserved");
    if (second.ok(&err_second)) send(second, raw(second, "after the switch", "four five six", 3))->wait();
    second.telemetry(&t, &device, &device_ok);
    check(err_first.empty() && err_second.empty() && t.totals.requests == 2 && t.recent.size() == 2 &&
              t.recent[0].label == "after the switch" && t.recent[1].label == "before the switch",
          "a scheduler on the server's telemetry counts on from the one before it (" + err_first + err_second + ")");
  }

  // A reply that ends at a stop token, decoded plainly: a token a round, the stop token's round among them (the
  // request log's and the dashboard's tokens/round; 0.95 for 20 tokens in 20 rounds when it was left out).
  if (eo.backend == "cpu_ref") {
    EngineOptions eo_plain = eo;
    eo_plain.max_ctx = 256;
    eo_plain.speculative = false;
    eo_plain.lookup = false;
    eo_plain.lookup_given = true;
    Scheduler plain(argv[1], eo_plain, SchedulerOptions{});
    std::string err_plain;
    if (!plain.ok(&err_plain)) {
      check(false, "plain scheduler: " + err_plain);
    } else {
      auto probe = send(plain, raw(plain, "probe", "seven eight nine", 6));
      probe->wait();
      const std::vector<int32_t> ids = plain.engine()->tokenizer().encode(probe->text);
      Request stopped = raw(plain, "stopped", "seven eight nine", 6);
      stopped.gen.ignore_eos = false;
      if (ids.size() >= 3) stopped.gen.stop_tokens = {ids[2]};
      send(plain, stopped)->wait();
      TelemetrySnapshot t;
      flyx_device_stats device{};
      bool device_ok = false;
      plain.telemetry(&t, &device, &device_ok);
      const RequestRecord* r = t.recent.empty() ? nullptr : &t.recent[0];
      check(ids.size() >= 3 && r && r->label == "stopped" && r->status == "stop" && r->output_tokens >= 2 &&
                std::fabs(r->tokens_per_round - 1.0) < 1e-9,
            "plain decoding to a stop token: 1.00 tokens a round (" +
                (r ? std::to_string(r->output_tokens) + " tokens, " + std::to_string(r->tokens_per_round) : "none") + ")");
    }
  }

  return flyx::test::finish("scheduler_test");
}
