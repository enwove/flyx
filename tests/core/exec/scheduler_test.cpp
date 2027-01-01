// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The Scheduler (core/exec/scheduler.h) on the tiny model: requests that run at
// once take turns on the GPU thread and each gives what it gives alone; a
// request whose session is busy waits without holding up the ones behind it;
// the same conversation again cancels the running one, while raw prompts of
// different clients that are the same or extend one another all run (raw-clients);
// a queued job can be cancelled; a prompt longer than the context is refused
// when it starts.
//
// On a CUDA-shaped device (parking): the conversations at rest priced for each request, the prompt's rows and passes
// as they run, and which conversation it comes for told the planner.
//
//   scheduler_test MODEL.flyx BACKEND [queue | history | raw-clients | session-keys | ...]
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/exec/fused_batch_launch.h"
#include "core/exec/scheduler.h"
#include "core/os/env.h"
#include "core/os/os.h"
#include "tests/common/check.h"
#include "tests/common/stderr_capture.h"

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
  double first_ms = 0;  // the first piece of text
  std::atomic<bool> started{false};  // text has arrived: the request is running
  std::thread reader;

  void read() {
    JobEvent ev;
    while (job->next(&ev, 120000)) {
      if (ev.kind == JobEvent::kContent) {
        if (first_ms == 0) first_ms = os::now_ms();
        text += ev.text;
        started.store(true);
      } else if (ev.kind == JobEvent::kDone) {
        done = true;
        superseded = ev.superseded;
        finish = ev.result.usage.finish_reason;
        new_tokens = ev.result.usage.new_tokens;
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

// Stop the scheduler at up to two passes or rounds so the test thread can submit work between them.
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

// Hold the original in its first round. By the time a reader sees its first text the reply may have ended.
auto send_overlapping(Scheduler& sched, Request first, const Request& next) {
  PassGate gate;
  first.gen.on_round_detail = [&gate, hold = true](const auto&) mutable {
    if (std::exchange(hold, false)) gate.pass();
  };
  auto a = send(sched, first);
  const bool decoding = gate.wait(1);
  auto b = send(sched, next);
  check(decoding && !a->job->finished(), "the original request is decoding when the next arrives");
  gate.allow(1);
  a->wait();
  b->wait();
  return std::pair{std::move(a), std::move(b)};
}

void check_queue(const char* model, const EngineOptions& eo, SchedulerOptions so) {
  // A slow start must not time out the request meant to hold the only slot.
  static std::atomic<double> now{1000.0};
  const os::ScopedNowMsForTest clock([] { return now.load(); });
  so.max_sessions = 1;
  so.queue_timeout_ms = 100;
  PassGate gate;
  Scheduler sched(model, eo, so);
  std::string err;
  if (!sched.ok(&err)) return check(false, err);

  Request hold = raw(sched, "busy", "Keep generating.", 64);
  hold.gen.on_round_detail = [&, first = true](const auto&) mutable {
    // A second round can finish before the scheduler has examined the queue again.
    if (std::exchange(first, false) || sched.queued() == 1) gate.pass();
  };
  auto busy = send(sched, hold);
  check(gate.wait(1), "the running request holds the only slot");
  Request again = raw(sched, "replaced", "Wait here.", 1);
  again.conversation_id = "queued client";  // a raw prompt is replaced only by its own conversation
  auto replaced = send(sched, again);
  again.label = "front";
  auto head = send(sched, again);
  auto cancelled = send(sched, raw(sched, "cancelled", "Cancel this.", 1));
  cancelled->job->cancel();
  gate.allow(1);
  check(gate.wait(2), "only the queue head remains after cancellation");
  cancelled->wait();
  replaced->wait();
  check(replaced->superseded && replaced->error == "cancelled", "a newer request replaced the queued original");
  check(!cancelled->superseded && cancelled->error == "cancelled" && !busy->job->finished() && !head->job->finished(),
        "a cancellation behind the queue head returns while the only slot remains busy");
  now.store(now.load() + so.queue_timeout_ms + 1);
  gate.allow(2);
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
    if (r.label == "front") saw_timeout = r.status == "error" && r.error == head->error && r.queue_ms > so.queue_timeout_ms;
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
    auto [first, second] = send_overlapping(sched, cat, catalog);
    check(own_end(*first, cat) && own_end(*second, catalog),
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
    auto [first, second] = send_overlapping(sched, mine, theirs);
    check(own_end(*first, mine) && own_end(*second, theirs),
          "the same raw prompt under two conversation ids: both reach their own limits");
  }
  // The documented replacement: the same conversation id, the same prompt or one that extends it.
  for (const char* next : {"Tell the story.", "Tell the story. Then another."}) {
    Request told = raw(sched, "told", "Tell the story.", long_reply);
    told.conversation_id = "client 1";
    Request retold = raw(sched, "retold", next, 6);
    retold.conversation_id = told.conversation_id;
    auto [first, second] = send_overlapping(sched, told, retold);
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

// The next conversation's session, made beside the reply before it: each new conversation takes the one made ahead,
// a slot at a time until none is free, and says what it says on a server that has a single one.
void check_made_ahead(const char* model, EngineOptions eo, SchedulerOptions so) {
  eo.max_new_tokens = 64;  // request-sized slots
  so.host_cache_bytes = 16 * SnapshotStore::kPieceBytes;
  constexpr int kTalks = 5, kSlots = 3;
  const char* const openings[kTalks] = {"One", "And", "The", "Odd", "Even"};  // no prefix to share a slot by
  auto talk = [&](Scheduler& sched, int i) {
    return raw(sched, "talk " + std::to_string(i), words(openings[i], 30 + i), 48);
  };
  auto slots = [](const Scheduler& sched) {
    TelemetrySnapshot t;
    flyx_device_stats d{};
    bool device_ok = false;
    sched.telemetry(&t, &d, &device_ok);
    return t.sessions;
  };
  std::vector<std::string> alone;
  std::string err;
  {
    so.max_sessions = 1;
    Scheduler sched(model, eo, so);
    if (!sched.ok(&err)) return check(false, err);
    for (int i = 0; i < kTalks; ++i) {
      auto r = send(sched, talk(sched, i));
      r->wait();
      check(r->done && slots(sched).size() == 1, "one slot: every conversation takes it, none is made beside it");
      alone.push_back(r->text);
    }
  }
  so.max_sessions = kSlots;
  Scheduler sched(model, eo, so);
  if (!sched.ok(&err)) return check(false, err);
  for (int i = 0; i < kTalks; ++i) {
    // The step after the last round, or the idle ones: seen from here once the slot is there.
    const size_t want = size_t(std::min(i + 1, kSlots));
    for (int t = 0; t < 400 && slots(sched).size() < want; ++t) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    int ahead = 0;  // the empty slot's session
    const auto held = slots(sched);
    for (const auto& s : held)
      if (s.tokens == 0) ahead = s.id;
    check(held.size() == want && (ahead != 0) == (i < kSlots),
          "before conversation " + std::to_string(i + 1) + ": " + std::to_string(held.size()) + " slots, session " +
              std::to_string(ahead) + " made ahead");
    auto r = send(sched, talk(sched, i));
    r->wait();
    const int took = finished_as(sched, "talk " + std::to_string(i)).record.session;
    check(r->done && (i >= kSlots || took == ahead) && r->text == alone[size_t(i)],
          "conversation " + std::to_string(i + 1) + " takes session " + std::to_string(took) +
              " and says what it says alone (" + r->reuse + ")");
  }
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
  // An explicit pair cannot fit in 20 MiB. Reject it before the manifest walk instead
  // of silently spilling the exact prefix to host or dropping a session.
  {
    SchedulerOptions options;
    options.max_sessions = 2;
    eo.vram_reserve = 4 * mib;
    Scheduler pair(model, eo, options);
    const bool loaded = pair.ok(&err);
    check(!loaded && err.find("session VRAM") != std::string::npos,
          "unified admission refuses the fixed session shortfall: " + err);
  }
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
int gate_prefill_ex(flyx_plan* plan, flyx_seq* seq, const flyx_prefill_input* in, const flyx_gen_params* params) {
  if (passes_until_pause > 0 && --passes_until_pause == 0) {
    fourth_pass.set_value();
    resume_pass.get_future().wait();
  }
  return cpu->prefill_ex(plan, seq, in, params);
}

// A synthetic 5090-shaped placement. The CPU backend executes the visited rows, while the real
// planner, leases, admission queue, checkpoint store and sequence lifetime see the full quoted bill.
constexpr int kMillion = 1 << 20, kSwitch = 130944;
constexpr uint64_t kRoom = 12620000000ull, kWeights = 17050000000ull, kWorkspace = 1250000000ull;
// kRoom is spendable after the reserve. Give the mock an explicit reserve above the WDDM floor
// so even a CPU test running under WSL has the same room for one long or eight short sessions.
constexpr uint64_t kReserve = 1ull << 30;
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

PassGate eight_gate, short_gate, long_gate, foreground_gate;

void check_byte_queue(const char* model, EngineOptions eo, flyx_backend_api mock) {
  mock.prefill = [](flyx_plan* p, flyx_seq* s, const int32_t* t, int32_t n, const flyx_gen_params* g) {
    if (n && t[0] == 66) eight_gate.pass();
    if (n && t[0] == 68) short_gate.pass();
    if (n && t[0] == 69) long_gate.pass();
    if (n && t[0] == 84) foreground_gate.pass();
    return cpu->prefill(p, s, t, n, g);
  };
  mock.prefill_ex = [](flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* g) {
    const int32_t* t = in->tokens;
    if (in->n && t[0] == 66) eight_gate.pass();
    if (in->n && t[0] == 68) short_gate.pass();
    if (in->n && t[0] == 69) long_gate.pass();
    if (in->n && t[0] == 84) foreground_gate.pass();
    return cpu->prefill_ex(p, s, in, g);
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
// idle unload looked at the slots only: it was never freed).  A keep-alive reload holds it again, and the load's
// choice of what a reply's time is worth with it (--workload, --first-output-weight).
void check_idle_hold(const char* model, EngineOptions eo, flyx_backend_api mock) {
  // This backend always has device figures while loaded. A snapshot must not straddle an unload or reload.
  mock.device_stats = [](flyx_device_stats*) { return 0; };
  flyx_test_delegate(&mock);
  eo.max_ctx = 4096;
  eo.kv_gpu = 1024;
  eo.max_new_tokens = 0;
  eo.workload = {plan::WorkloadKind::batch, 3.0};
  SchedulerOptions so;
  so.idle_unload_ms = 1000;
  so.keep_alive_ms = 3500;
  Scheduler sched(model, eo, so);
  std::string err;
  if (!sched.ok(&err)) return check(false, err);
  bool consistent = true;
  auto state = [&] {
    TelemetrySnapshot t;
    flyx_device_stats device{};
    bool device_ok = false;
    sched.telemetry(&t, &device, &device_ok);
    if (device_ok != t.loaded) consistent = false;
    return t;
  };
  constexpr uint64_t kModel = kWeights + kWorkspace;
  const auto initial = state();
  const uint64_t loaded = initial.ledger_used;
  auto chosen = [](const TelemetrySnapshot& t) {
    return t.loaded && t.model.workload == "batch" && t.model.first_output_weight == 3.0;
  };
  // The idle unload's tick is the scheduler's second; the keep-alive unload comes 2.5 s after it.
  const double t0 = os::now_ms();
  auto idle = initial;
  while (os::now_ms() - t0 < 3000 && idle.ledger_used > kModel) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    idle = state();
  }
  check(initial.sessions.empty() && loaded > kModel && idle.ledger_used == kModel && sched.is_loaded(),
        "--idle-unload frees the GPU memory held at load, no session made (" + std::to_string(loaded - kModel) +
            " bytes held, " + std::to_string(idle.ledger_used - kModel) + " left)");
  while (sched.is_loaded() && os::now_ms() - t0 < 8000) {
    state();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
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
  const double deadline = os::now_ms() + so.keep_alive_ms;
  while (r->job && !r->job->finished() && os::now_ms() < deadline && !state().loaded) std::this_thread::yield();
  r->wait();
  const auto reloaded = state();
  check(unloaded && !r->done && sched.is_loaded() && reloaded.loaded && reloaded.ledger_used == loaded &&
            reloaded.sessions.empty(),
        "a keep-alive reload holds that memory again: " + r->error);
  check(consistent, "the model and device agree in every snapshot through a keep-alive unload and reload");
  check(chosen(initial) && unloaded && chosen(reloaded),
        "a keep-alive reload: the load's workload and first output weight in force again");
  // A session made with host K/V (no max_tokens: the context's, 3,072 of its positions in host memory): what a switch
  // gives back grows by its host lease.  Before, the figure was the load's, taken before any session was made.
  auto whole = send(sched, raw(sched, "host K/V", "Tell me about two birds", 4000));
  whole->wait_started();
  whole->job->cancel();
  whole->wait();
  TelemetrySnapshot held = state();
  for (const double t1 = os::now_ms(); held.sessions.empty() && os::now_ms() - t1 < 2000; held = state())
    std::this_thread::sleep_for(std::chrono::milliseconds(20));  // published as the request ends
  // The idle snapshot excludes the load's initial reservation, so only the new session adds to it.
  const uint64_t now = idle.host_held + (held.sessions.size() == 1 ? held.sessions.front().host_bytes : 0);
  check(whole->done && held.sessions.size() == 1 && held.host_held == now && now > reloaded.host_held &&
            switch_release(held) && switch_release(held)->host_held == now,
        "a session's host lease made after the load: a switch gives it back too (" + std::to_string(held.host_held) +
            " of " + std::to_string(now) + " bytes counted)");
}

void check_mixed_capacity(const char* model, EngineOptions eo) {
  // The host beside the synthetic 5090, as the device is: 128 GiB, 96 GiB of it free, which holds the 48 GB of host
  // K/V (kv_ram) this test and the checks after it give the sessions.  A load's plan is checked against the sessions'
  // host bytes taken off the RAM free (compute_prefill_budgets): read from the machine running the test, a 16 or 32 GB
  // host refused the load ("private host RAM budget 1 byte") and the RAM others held there moved the placement.
  const os::ScopedHostMemoryForTest host_memory([] {
    os::HostMemory m;
    m.total = m.host_total = 128ull << 30;
    m.available = m.host_available = 96ull << 30;
    return m;
  });
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(eo, &lib, &cpu, &device, &err)) return check(false, err);
  auto mock = *cpu;
  mock.memory = [](flyx_bmodel*, flyx_memory_info* out) {
    *out = {kWeights, kWorkspace, kRoom + kReserve, kRoom + kReserve + kWeights + kWorkspace, 0};
    // The manifest walk reuses the backing already paid for by the weight lease.
    out->paged_device = kWeights;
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
  eo.vram_reserve = kReserve;
  eo.kv_ram = 48000000000ll;
  // Explicit split leaves room for the manifest and a single 1M-token session.
  eo.kv_gpu = 480000;
  Engine engine;
  if (!engine.load(model, eo, &err, 0)) return check(false, err);
  check(engine.ledger().available() == kRoom, "the mock leaves exactly the quoted session room after reserve");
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
  gated.prefill_ex = gate_prefill_ex;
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

// A device whose context failed (FLYX_ERR_DEVICE): the backend answers it from every call from then on, memory()
// among them.  The request it ends and every later one answer with the backend's message, as unavailable (503), and
// the scheduler says so (device_failure, which /health reports); a request before it is untouched.
std::atomic<bool> context_failed{false};
std::mutex dev_fail_gate_mu;
std::condition_variable dev_fail_gate_cv;
bool dev_fail_gate_armed = false;
bool dev_fail_gate_release = false;
void wait_dev_fail_gate() {
  std::unique_lock<std::mutex> lock(dev_fail_gate_mu);
  if (!dev_fail_gate_armed) return;
  dev_fail_gate_cv.wait_for(lock, std::chrono::seconds(10), [] { return dev_fail_gate_release; });
}
constexpr const char* kContextFailed = "the GPU's CUDA context failed (test); restart flyx";
void check_device_failure(const char* model, EngineOptions eo, const SchedulerOptions& so) {
  context_failed = false;
  {
    std::lock_guard<std::mutex> lock(dev_fail_gate_mu);
    dev_fail_gate_armed = false;
    dev_fail_gate_release = false;
  }
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(eo, &lib, &cpu, &device, &err)) return check(false, err);
  auto failing = *cpu;
  failing.prefill = [](flyx_plan* p, flyx_seq* s, const int32_t* t, int32_t n, const flyx_gen_params* g) {
    if (context_failed) {
      wait_dev_fail_gate();
      return FLYX_ERR_DEVICE;
    }
    return cpu->prefill(p, s, t, n, g);
  };
  failing.prefill_ex = [](flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* g) {
    if (context_failed) {
      wait_dev_fail_gate();
      return FLYX_ERR_DEVICE;
    }
    return cpu->prefill_ex(p, s, in, g);
  };
  failing.rewind = [](flyx_seq* s, int32_t pos, int32_t anchor) {
    if (context_failed) {
      wait_dev_fail_gate();
      return FLYX_ERR_DEVICE;
    }
    return cpu->rewind(s, pos, anchor);
  };
  failing.memory = [](flyx_bmodel* m, flyx_memory_info* out) {
    return context_failed ? FLYX_ERR_DEVICE : cpu->memory(m, out);
  };
  failing.last_error = [] { return context_failed ? kContextFailed : cpu->last_error(); };
  flyx_test_delegate(&failing);
  eo.backend = "test-host-kv";
  eo.speculative = false;
  SchedulerOptions opt = so;
  std::mutex cb_mu;
  std::condition_variable cb_cv;
  int cb_calls = 0;
  std::string cb_reason;
  bool cb_job_finished = false;
  bool cb_device_failure_matched = false;
  Scheduler* sched_ptr = nullptr;
  std::shared_ptr<Job> triggering_job;
  opt.on_device_failure = [&](const std::string& reason) {
    {
      std::lock_guard<std::mutex> lock(cb_mu);
      ++cb_calls;
      cb_reason = reason;
      // Must fire after the triggering job's terminal error event has been pushed and outside Scheduler::mu_.
      cb_job_finished = triggering_job && triggering_job->finished();
      cb_device_failure_matched = sched_ptr && sched_ptr->device_failure() == reason;
    }
    cb_cv.notify_all();
  };
  Scheduler sched(model, eo, opt);
  sched_ptr = &sched;
  if (!sched.ok(&err)) return check(false, err);
  auto before = send(sched, raw(sched, "before", "Write a short line.", 8));
  before->wait();
  {
    std::lock_guard<std::mutex> lock(cb_mu);
    check(before->done && sched.device_failure().empty() && cb_calls == 0,
          "a request before the failure runs without firing on_device_failure " + before->error);
  }
  {
    std::lock_guard<std::mutex> lock(dev_fail_gate_mu);
    dev_fail_gate_armed = true;
    dev_fail_gate_release = false;
  }
  context_failed = true;
  auto ended = send(sched, raw(sched, "ended", "Write another line.", 8));
  {
    std::lock_guard<std::mutex> lock(cb_mu);
    triggering_job = ended->job;
  }
  {
    std::lock_guard<std::mutex> lock(dev_fail_gate_mu);
    dev_fail_gate_release = true;
    dev_fail_gate_armed = false;
  }
  dev_fail_gate_cv.notify_all();
  ended->wait();
  check(!ended->done && ended->unavailable && ended->error == kContextFailed,
        "the request the failed context ends answers unavailable with the backend's message (" + ended->error + ")");
  check(sched.device_failure() == kContextFailed, "the scheduler reports the failed context (" +
                                                      sched.device_failure() + ")");
  {
    std::unique_lock<std::mutex> lock(cb_mu);
    const bool got_cb = cb_cv.wait_for(lock, std::chrono::seconds(5), [&] { return cb_calls >= 1; });
    check(got_cb && cb_calls == 1 && cb_reason == kContextFailed && cb_job_finished && cb_device_failure_matched,
          "on_device_failure fires once with the latched message after pushing the triggering job error");
  }
  Request later = raw(sched, "later", "And one more.", 8);
  int status = 0;
  const auto job = sched.submit(later, &err, &status);
  check(!job && status == 503 && err == kContextFailed,
        "a later request is refused at once, 503, with the same message (" + std::to_string(status) + ": " + err + ")");
  // Closing a scheduler after device_failure_ latched keeps device_failure_ (not "changing models") and never re-fires.
  sched.close();
  status = 0;
  err.clear();
  const auto after_close = sched.submit(later, &err, &status);
  {
    std::lock_guard<std::mutex> lock(cb_mu);
    check(!after_close && status == 503 && err == kContextFailed && cb_calls == 1,
          "submit after device_failure + close preserves latched message and does not re-fire callback (" + err + ")");
  }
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

// Runtime OOM recovery and fail-closed circuit breaker (pure CPU mock backend):
// 1. Transient rewind FLYX_ERR_OOM: request gets unavailable=true (503), failed + idle sessions are freed via
//    seq_free, SnapshotStore RAM/spare buffers are released via host_free, device_failure() stays empty, and the
//    next request succeeds and resets consecutive_oom_ (verified by a second transient OOM recovering again).
// 2. Persistent OOM after reclaim: consecutive_oom_ >= 2 latches device_failure_ with the underlying error; queued
//    and subsequent incoming requests fail immediately with unavailable=true (503).
// 3. Rewind OOM followed by fresh seq_new_in OOM after reclaim also latches device_failure_.
void check_oom_recovery(const char* model, EngineOptions eo, SchedulerOptions so) {
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(eo, &lib, &cpu, &device, &err)) return check(false, err);

  static std::atomic<int> oom_live_seqs{0}, oom_freed_seqs{0};
  static std::atomic<uint64_t> oom_live_host_bytes{0};
  static std::atomic<int> oom_host_frees{0};
  static std::atomic<int> oom_rewind_fail_count{0};
  static std::atomic<bool> oom_rewind_persist{false};
  static std::atomic<bool> oom_prefill_persist{false};
  static std::atomic<bool> oom_seq_new_persist{false};
  static std::atomic<bool> oom_snap_load_persist{false};
  static std::atomic<bool> oom_checkpoint_persist{false};
  static std::atomic<bool> oom_slow_read{false};
  static std::atomic<bool> oom_last_was_oom{false};
  static std::mutex oom_gate_mu;
  static std::condition_variable oom_gate_cv;
  static bool oom_gate_armed = false, oom_gate_entered = false, oom_gate_release = false;
  static bool oom_gate_once = false;
  static std::mutex oom_alloc_mu;
  static std::unordered_map<void*, uint64_t> oom_alloc_sizes;
  constexpr const char* kRewindOomMsg = "cudaEventRecord(s->idle_ev, s->st): out of memory";

  auto reset_mock = [&] {
    oom_live_seqs = 0;
    oom_freed_seqs = 0;
    oom_live_host_bytes = 0;
    oom_host_frees = 0;
    oom_rewind_fail_count = 0;
    oom_rewind_persist = false;
    oom_prefill_persist = false;
    oom_seq_new_persist = false;
    oom_snap_load_persist = false;
    oom_checkpoint_persist = false;
    oom_slow_read = false;
    oom_last_was_oom = false;
    {
      std::lock_guard<std::mutex> lock(oom_gate_mu);
      oom_gate_armed = oom_gate_entered = oom_gate_release = oom_gate_once = false;
    }
    std::lock_guard<std::mutex> lock(oom_alloc_mu);
    oom_alloc_sizes.clear();
  };

  auto mock = *cpu;
  mock.seq_new_in = [](flyx_bmodel* m, const flyx_seq_layout* l, flyx_seq** out) {
    if (oom_seq_new_persist.load()) {
      oom_last_was_oom = true;
      *out = nullptr;
      return FLYX_ERR_OOM;
    }
    oom_last_was_oom = false;
    const int rc = cpu->seq_new_in(m, l, out);
    if (rc == 0) ++oom_live_seqs;
    return rc;
  };
  mock.seq_new = [](flyx_bmodel* m, int n, flyx_seq** out) {
    oom_last_was_oom = false;
    const int rc = cpu->seq_new(m, n, out);
    if (rc == 0) ++oom_live_seqs;
    return rc;
  };
  mock.seq_free = [](flyx_seq* s) {
    --oom_live_seqs;
    ++oom_freed_seqs;
    cpu->seq_free(s);
  };
  mock.host_alloc = [](uint64_t bytes) -> void* {
    void* p = new uint8_t[bytes];
    {
      std::lock_guard<std::mutex> lock(oom_alloc_mu);
      oom_alloc_sizes[p] = bytes;
    }
    oom_live_host_bytes.fetch_add(bytes);
    return p;
  };
  mock.host_free = [](void* p) {
    uint64_t bytes = 0;
    {
      std::lock_guard<std::mutex> lock(oom_alloc_mu);
      if (auto it = oom_alloc_sizes.find(p); it != oom_alloc_sizes.end()) {
        bytes = it->second;
        oom_alloc_sizes.erase(it);
      }
    }
    oom_live_host_bytes.fetch_sub(bytes);
    ++oom_host_frees;
    delete[] static_cast<uint8_t*>(p);
  };
  mock.rewind = [](flyx_seq* s, int32_t pos, int32_t anchor) {
    if (oom_rewind_persist.load()) {
      oom_last_was_oom = true;
      return FLYX_ERR_OOM;
    }
    int left = oom_rewind_fail_count.load();
    while (left > 0 && !oom_rewind_fail_count.compare_exchange_weak(left, left - 1)) {}
    if (left > 0) {
      oom_last_was_oom = true;
      return FLYX_ERR_OOM;
    }
    oom_last_was_oom = false;
    return cpu->rewind(s, pos, anchor);
  };
  mock.snapshot_load = [](flyx_seq* s, const flyx_host_pieces* src, uint64_t bytes, int32_t anchor) {
    if (oom_snap_load_persist.load()) {
      oom_last_was_oom = true;
      return FLYX_ERR_OOM;
    }
    oom_last_was_oom = false;
    return cpu->snapshot_load(s, src, bytes, anchor);
  };
  mock.checkpoint = [](flyx_seq* s, int32_t slot) {
    if (oom_checkpoint_persist.load()) {
      oom_last_was_oom = true;
      return FLYX_ERR_OOM;
    }
    oom_last_was_oom = false;
    return cpu->checkpoint(s, slot);
  };
  mock.read = [](flyx_seq* s, flyx_round_result* r) {
    if (oom_slow_read.load()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    return cpu->read(s, r);
  };
  mock.prefill_ex = [](flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* g) {
    {
      std::unique_lock<std::mutex> lock(oom_gate_mu);
      if (oom_gate_armed) {
        if (oom_gate_once) oom_gate_armed = false;
        oom_gate_entered = true;
        oom_gate_cv.notify_all();
        oom_gate_cv.wait_for(lock, std::chrono::seconds(10), [] { return oom_gate_release; });
      }
    }
    if (oom_prefill_persist.load()) {
      oom_last_was_oom = true;
      return FLYX_ERR_OOM;
    }
    oom_last_was_oom = false;
    return cpu->prefill_ex(p, s, in, g);
  };
  mock.last_error = [] { return oom_last_was_oom.load() ? kRewindOomMsg : cpu->last_error(); };

  flyx_test_delegate(&mock);
  eo.backend = "test-host-kv";
  eo.speculative = false;
  so.max_sessions = 2;
  so.host_cache_bytes = 4 * SnapshotStore::kPieceBytes;

  auto slots = [](const Scheduler& sched) {
    TelemetrySnapshot t;
    flyx_device_stats d{};
    bool ok = false;
    sched.telemetry(&t, &d, &ok);
    return t.sessions;
  };

  // 1. Transient rewind OOM: active reclaim + 503 + full recovery + consecutive_oom_ reset.
  {
    reset_mock();
    std::atomic<int> oom_cb_calls{0};
    SchedulerOptions opt = so;
    opt.on_device_failure = [&](const std::string&) { oom_cb_calls.fetch_add(1); };
    Scheduler sched(model, eo, opt);
    if (!sched.ok(&err)) return check(false, "oom-recovery transient load: " + err);
    const std::string c1 = "First long conversation: " + words("apples and pears", 100);
    const std::string c2 = "Second long conversation: " + words("rivers and lakes", 100);
    const std::string c3 = "Third long conversation: " + words("stars and planets", 100);
    auto r1 = send(sched, raw(sched, "c1", c1, 8));
    r1->wait();
    auto r2 = send(sched, raw(sched, "c2", c2, 8));
    r2->wait();
    auto r3 = send(sched, raw(sched, "c3", c3, 8));  // displaces c1 into SnapshotStore RAM
    r3->wait();
    const int freed_before = oom_freed_seqs.load();
    const uint64_t store_bytes_before = oom_live_host_bytes.load();
    check(r1->done && r2->done && r3->done && slots(sched).size() == 2 && oom_live_seqs.load() == 2 &&
              store_bytes_before > 0,
          "transient OOM setup: 2 resident sessions and non-empty SnapshotStore host RAM (" +
              std::to_string(store_bytes_before) + " bytes)");

    // Share >50% of c3's text so PrefixCache routes to c3's slot and Session::prepare() invokes api->rewind() ->
    // FLYX_ERR_OOM. Fail twice: once in prepare(), once in reset_after_error()'s rewind(0, 0).
    oom_rewind_fail_count = 2;
    auto failed_req = send(
        sched, raw(sched, "oom1", "Third long conversation: " + words("stars and planets", 70) + words("comets", 20), 6));
    failed_req->wait();
    check(!failed_req->done && failed_req->unavailable &&
              failed_req->error.find("rewind:") != std::string::npos &&
              failed_req->error.find("out of memory") != std::string::npos,
          "transient rewind OOM reports unavailable=true (503) with rewind OOM error (" + failed_req->error + ")");
    check(oom_freed_seqs.load() >= freed_before + 2 && oom_live_seqs.load() == 0 && slots(sched).empty(),
          "transient rewind OOM discards failed and idle sessions via seq_free (live=" +
              std::to_string(oom_live_seqs.load()) + ", freed=" + std::to_string(oom_freed_seqs.load() - freed_before) +
              ")");
    check(oom_live_host_bytes.load() == 0 && oom_host_frees.load() > 0,
          "transient rewind OOM releases SnapshotStore RAM/spare via host_free (remaining=" +
              std::to_string(oom_live_host_bytes.load()) + ")");
    check(sched.device_failure().empty(), "single transient OOM does not latch device_failure");

    // Next request starts fresh and succeeds cleanly, resetting consecutive_oom_ to 0.
    oom_rewind_fail_count = 0;
    auto recovered = send(sched, raw(sched, "recovered", c2, 8));
    recovered->wait();
    check(recovered->done && !recovered->text.empty() && sched.device_failure().empty(),
          "request after transient OOM reclaim succeeds cleanly (" + recovered->error + ")");

    // A second isolated transient OOM after a clean success also recovers without latching (proves reset to 0).
    // Share >50% of c2's text so PrefixCache routes to the same resident session and triggers Session::prepare() rewind.
    oom_rewind_fail_count = 2;
    const std::string c2_diverge = "Second long conversation: " + words("rivers and lakes", 70) + words("glaciers", 20);
    auto failed_again = send(sched, raw(sched, "oom2_isolated", c2_diverge, 6));
    failed_again->wait();
    oom_rewind_fail_count = 0;
    auto recovered2 = send(sched, raw(sched, "recovered2", c3, 6));
    recovered2->wait();
    check(!failed_again->done && failed_again->unavailable &&
              failed_again->error.find("rewind:") != std::string::npos && sched.device_failure().empty() &&
              recovered2->done && oom_cb_calls.load() == 0,
          "clean success resets consecutive_oom_ so a later isolated transient OOM also recovers cleanly without "
          "firing on_device_failure (" + failed_again->error + "; " + recovered2->error + ")");
  }

  // 2. Persistent OOM across consecutive requests: latches device_failure_ and rejects queued + new jobs with 503.
  {
    reset_mock();
    so.max_sessions = 1;  // single slot so Request 3 sits in queue_ while Request 2 runs
    std::mutex cb_mu;
    std::condition_variable cb_cv;
    int oom_cb_calls = 0;
    std::string oom_cb_reason;
    bool oom_cb_job_finished = false;
    std::shared_ptr<Job> second_job;
    SchedulerOptions opt = so;
    opt.on_device_failure = [&](const std::string& reason) {
      {
        std::lock_guard<std::mutex> lock(cb_mu);
        ++oom_cb_calls;
        oom_cb_reason = reason;
        oom_cb_job_finished = second_job && second_job->finished();
      }
      cb_cv.notify_all();
    };
    Scheduler sched(model, eo, opt);
    if (!sched.ok(&err)) return check(false, "oom-recovery persistent load: " + err);
    const std::string warm_prompt = "Warmup conversation: " + words("oak and pine", 40);
    auto warm = send(sched, raw(sched, "warm", warm_prompt, 8));
    warm->wait();
    check(warm->done && sched.device_failure().empty(), "persistent OOM setup: warmup succeeded");

    // Enable persistent OOM on rewind and prefill_ex (post-reclaim requests continue hitting OOM).
    oom_rewind_persist = true;
    oom_prefill_persist = true;
    auto first_oom = send(sched, raw(sched, "persist1", "Warmup conversation: " + words("birch", 12), 6));
    first_oom->wait();
    {
      std::lock_guard<std::mutex> lock(cb_mu);
      check(!first_oom->done && first_oom->unavailable && sched.device_failure().empty() && oom_live_seqs.load() == 0 &&
                oom_cb_calls == 0,
            "first OOM reclaims session, stays unlatched, and does not fire on_device_failure (" + first_oom->error +
                ")");
    }

    // Gate Request 2 inside prefill_ex so Request 3 is queued before Request 2 returns FLYX_ERR_OOM.
    {
      std::lock_guard<std::mutex> lock(oom_gate_mu);
      oom_gate_armed = true;
      oom_gate_entered = false;
      oom_gate_release = false;
    }
    auto second_oom = send(sched, raw(sched, "persist2", "Fresh prompt after reclaim " + words("cedar", 10), 6));
    {
      std::lock_guard<std::mutex> lock(cb_mu);
      second_job = second_oom->job;
    }
    {
      std::unique_lock<std::mutex> lock(oom_gate_mu);
      check(oom_gate_cv.wait_for(lock, std::chrono::seconds(10), [] { return oom_gate_entered; }),
            "second OOM request reached backend prefill_ex");
    }
    auto queued_req = send(sched, raw(sched, "queued3", "Waiting in queue behind second OOM", 6));
    {
      std::lock_guard<std::mutex> lock(oom_gate_mu);
      oom_gate_release = true;
      oom_gate_armed = false;
    }
    oom_gate_cv.notify_all();
    second_oom->wait();
    queued_req->wait();
    const std::string latched = sched.device_failure();
    check(!second_oom->done && second_oom->unavailable && !latched.empty() &&
              latched.find("out of memory") != std::string::npos,
          "second consecutive OOM latches device_failure with underlying error (" + latched + ")");
    {
      std::unique_lock<std::mutex> lock(cb_mu);
      const bool got_cb = cb_cv.wait_for(lock, std::chrono::seconds(5), [&] { return oom_cb_calls >= 1; });
      check(got_cb && oom_cb_calls == 1 && oom_cb_reason == latched && oom_cb_job_finished,
            "persistent OOM fires on_device_failure once with latched reason after pushing triggering job error");
    }
    check(!queued_req->done && queued_req->unavailable && queued_req->error == latched,
          "queued request immediately fails with unavailable=true (503) and latched message (" + queued_req->error + ")");
    int status = 0;
    std::string sub_err;
    auto after_latch = sched.submit(raw(sched, "after_latch", "Incoming after latch", 6), &sub_err, &status);
    {
      std::lock_guard<std::mutex> lock(cb_mu);
      check(!after_latch && status == 503 && sub_err == latched && oom_cb_calls == 1,
            "incoming submit after OOM latch immediately returns 503 with latched message without re-firing callback (" +
                std::to_string(status) + ": " + sub_err + ")");
    }
  }

  // 3. Rewind OOM followed by fresh seq_new_in OOM after reclaim also latches device_failure_.
  {
    reset_mock();
    so.max_sessions = 2;
    std::mutex sn_mu;
    std::condition_variable sn_cv;
    int sn_cb_calls = 0;
    std::string sn_cb_reason;
    SchedulerOptions opt = so;
    opt.on_device_failure = [&](const std::string& reason) {
      {
        std::lock_guard<std::mutex> lock(sn_mu);
        sn_cb_reason = reason;
        ++sn_cb_calls;
      }
      sn_cv.notify_all();
    };
    Scheduler sched(model, eo, opt);
    if (!sched.ok(&err)) return check(false, "oom-recovery seq_new latch load: " + err);
    auto warm = send(sched, raw(sched, "warm_sn", "Warmup seq_new: " + words("maple", 40), 8));
    warm->wait();
    oom_rewind_persist = true;
    oom_seq_new_persist = true;
    // Share >50% of warm_sn's text so PrefixCache routes to the same slot and hits rewind OOM first.
    auto r1 = send(sched, raw(sched, "sn1", "Warmup seq_new: " + words("maple", 30) + words("willow", 12), 6));
    r1->wait();
    {
      std::lock_guard<std::mutex> lock(sn_mu);
      check(!r1->done && r1->unavailable && r1->error.find("rewind:") != std::string::npos &&
                sched.device_failure().empty() && sn_cb_calls == 0,
            "rewind OOM reclaims and leaves consecutive_oom_ at 1 (" + r1->error + ")");
    }
    auto r2 = send(sched, raw(sched, "sn2", "Fresh session refused after reclaim", 6));
    r2->wait();
    {
      std::unique_lock<std::mutex> lock(sn_mu);
      const bool got_sn_cb = sn_cv.wait_for(lock, std::chrono::seconds(5), [&] { return sn_cb_calls >= 1; });
      check(!r2->done && r2->unavailable && r2->error.find("no session:") != std::string::npos &&
                !sched.device_failure().empty() && got_sn_cb && sn_cb_calls == 1 &&
                sn_cb_reason == sched.device_failure(),
            "post-reclaim seq_new_in OOM trips circuit breaker, latches device_failure, and fires on_device_failure once (" +
                sched.device_failure() + ")");
    }
  }

  // 4. SnapshotStore::load() -> Session::load_snapshot() propagates FLYX_ERR_OOM cleanly (not swallowed by rewind(0)).
  {
    reset_mock();
    so.max_sessions = 2;
    Scheduler sched(model, eo, so);
    if (!sched.ok(&err)) return check(false, "oom-recovery snapshot_load load: " + err);
    const std::string c1 = "Snap conversation one: " + words("alpha beta", 100);
    const std::string c2 = "Snap conversation two: " + words("gamma delta", 100);
    const std::string c3 = "Snap conversation three: " + words("epsilon zeta", 100);
    auto r1 = send(sched, raw(sched, "snap_c1", c1, 8));
    r1->wait();
    auto r2 = send(sched, raw(sched, "snap_c2", c2, 8));
    r2->wait();
    auto r3 = send(sched, raw(sched, "snap_c3", c3, 8));  // parks c1 into SnapshotStore RAM
    r3->wait();
    check(r1->done && r2->done && r3->done && oom_live_host_bytes.load() > 0,
          "snapshot_load OOM setup: c1 parked in SnapshotStore RAM");
    oom_snap_load_persist = true;
    auto r_snap_oom = send(sched, raw(sched, "snap_oom", c1 + " followup question", 6));
    r_snap_oom->wait();
    check(!r_snap_oom->done && r_snap_oom->unavailable &&
              r_snap_oom->error.find("snapshot_load:") != std::string::npos &&
              r_snap_oom->error.find("out of memory") != std::string::npos && sched.device_failure().empty() &&
              oom_live_seqs.load() == 0 && oom_live_host_bytes.load() == 0,
          "snapshot_load FLYX_ERR_OOM propagates through Session::load_snapshot as 503 with active reclaim (" +
              r_snap_oom->error + ")");
    oom_snap_load_persist = false;
    auto r_after = send(sched, raw(sched, "snap_recovered", c2, 6));
    r_after->wait();
    check(r_after->done && sched.device_failure().empty(),
          "request after snapshot_load OOM reclaim succeeds cleanly (" + r_after->error + ")");
  }

  // 5. Concurrent OOMs alongside a healthy active peer session do NOT permanently latch device_failure_.
  {
    reset_mock();
    so.max_sessions = 2;
    std::atomic<int> peer_cb_calls{0};
    SchedulerOptions opt = so;
    opt.on_device_failure = [&](const std::string&) { peer_cb_calls.fetch_add(1); };
    Scheduler sched(model, eo, opt);
    if (!sched.ok(&err)) return check(false, "oom-recovery active-peer load: " + err);
    // Keep healthy_peer actively decoding in running_ while two concurrent requests fail in prefill_ex -> finish() ->
    // handle_oom() (and one via seq_new_in -> start() -> handle_oom()).
    oom_slow_read = true;
    auto healthy = send(sched, raw(sched, "healthy_peer", "Active peer conversation: " + words("granite", 20), 600));
    healthy->wait_started();
    check(!healthy->job->finished(), "active-peer setup: healthy peer is actively decoding");
    oom_prefill_persist = true;
    auto p_oom1 = send(sched, raw(sched, "peer_oom1", "Concurrent request one: " + words("quartz", 20), 6));
    p_oom1->wait();
    auto p_oom2 = send(sched, raw(sched, "peer_oom2", "Concurrent request two: " + words("marble", 20), 6));
    p_oom2->wait();
    oom_prefill_persist = false;
    const bool peer_still_running = !healthy->job->finished();
    oom_slow_read = false;
    check(peer_still_running && !p_oom1->done && p_oom1->unavailable && !p_oom2->done && p_oom2->unavailable &&
              sched.device_failure().empty(),
          "two concurrent prefill_ex OOMs while a healthy peer is active do NOT latch device_failure (" +
              sched.device_failure() + ")");
    healthy->wait();
    check(healthy->done && sched.device_failure().empty(),
          "healthy active peer finishes cleanly after concurrent OOMs (" + healthy->error + ")");
    auto after_peer = send(sched, raw(sched, "after_peer", "Follow-up after peer finished", 6));
    after_peer->wait();
    check(after_peer->done && sched.device_failure().empty() && peer_cb_calls.load() == 0,
          "server stays healthy after concurrent peer OOMs without firing on_device_failure (" + after_peer->error +
              ")");
  }

  // 6. prefill_only checkpoint_prompt_end() OOM propagates as unavailable=true (503) with active reclaim.
  {
    reset_mock();
    so.max_sessions = 1;
    Scheduler sched(model, eo, so);
    if (!sched.ok(&err)) return check(false, "oom-recovery prefill_only checkpoint load: " + err);
    oom_checkpoint_persist = true;
    Request pre_req = raw(sched, "prefill_ckpt_oom", "Prefill only prompt: " + words("basalt", 20), 1);
    pre_req.gen.prefill_only = true;
    auto pre = send(sched, pre_req);
    pre->wait();
    oom_checkpoint_persist = false;
    check(!pre->done && pre->unavailable && oom_live_seqs.load() == 0 && sched.device_failure().empty(),
          "prefill_only checkpoint FLYX_ERR_OOM reports unavailable=true (503) and reclaims session (" + pre->error +
              ")");
  }

  reset_mock();
  flyx_test_delegate(nullptr);
}

// Observe every publication and launch in scheduler order.
struct FusedLaunchLog {
  std::vector<size_t> published;          // the items whose home was published, in call order
  std::vector<std::string> calls;         // "all", "one<i>", "ok<i>", "fail<i>", in call order
};
exec::FusedBatchLaunch run_fused(size_t n, FusedLaunchLog* log, int refuse = -1,
                                 bool all_ok = true, const std::vector<bool>& one_ok = {}) {
  return exec::launch_fused_batch(
      n,
      [&](size_t i, std::string* err) {
        log->published.push_back(i);
        const bool publish_ok = int(i) != refuse;
        if (!publish_ok) *err = "refused home " + std::to_string(i);
        return publish_ok;
      },
      [&] {
        log->calls.push_back("all");
        return all_ok;
      },
      [&](size_t i) {
        log->calls.push_back("one" + std::to_string(i));
        return i < one_ok.size() && one_ok[i];
      },
      [&](size_t i) { log->calls.push_back("ok" + std::to_string(i)); },
      [&](size_t i) { log->calls.push_back("fail" + std::to_string(i)); });
}

// What a request's time is worth is resolved in one place, Engine::reply_objective, from the load's choice
// (EngineOptions::workload, as the scheduler loads it) and the two facts the request carries
// (GenerateRequest::workload, streams): the request's weight, else its workload's, else the load's weight, else the
// load's workload's, where the workload is auto a streamed reply read as chat and a whole one as agent; the queue's
// wait counted unless the workload in force is batch.  A weight of 0 that is given holds as any other does.  The
// telemetry's model reports each load's objective as `flyx bench --json` records it.
void check_reply_objective(const char* model, EngineOptions eo, const SchedulerOptions& so) {
  using Kind = plan::WorkloadKind;
  using Choice = plan::WorkloadChoice;
  struct Asked {
    Choice request;
    bool streams;
    plan::ReplyObjective worth;
    const char* what;
  };
  // A load's requests, and the load's objective as the telemetry's model reports it: the workload in force for a
  // request with no choice of its own, and what that request's first output weighs when it is streamed.
  const auto resolves = [&](const Choice& load, const std::string& load_name, const std::string& reported_workload,
                            double reported_weight, const std::vector<Asked>& asked) {
    eo.workload = load;
    Scheduler sched(model, eo, so);
    std::string err;
    if (!sched.ok(&err)) return check(false, "the objective, " + load_name + ": " + err);
    TelemetrySnapshot t;
    flyx_device_stats d{};
    bool device_ok = false;
    sched.telemetry(&t, &d, &device_ok);
    check(t.loaded && t.model.workload == reported_workload && t.model.first_output_weight == reported_weight,
          "the objective, " + load_name + ": the telemetry's model reports workload " + t.model.workload +
              ", first output weight " + std::to_string(t.model.first_output_weight));
    for (const Asked& a : asked) {
      GenerateRequest request;
      request.workload = a.request;
      request.streams = a.streams;
      const plan::ReplyObjective got = sched.engine()->reply_objective(request);
      check(got == a.worth,
            "the objective, " + load_name + ": " + a.what + (a.streams ? ", streamed" : ", whole") + " (weight " +
                std::to_string(got.first_output_weight) +
                (got.queue_counts ? ", the queue's wait counted)" : ", the queue's wait not counted)"));
      // One that shows no output has none to weigh, whatever was asked; its wait in the queue is its kind's.
      GenerateRequest prepared = request, scored = request;
      prepared.prefill_only = true;
      scored.score = std::make_shared<ScoreSpec>();
      const plan::ReplyObjective silent{0.0, a.worth.queue_counts};
      check(sched.engine()->reply_objective(prepared) == silent && sched.engine()->reply_objective(scored) == silent,
            "the objective, " + load_name + ": " + a.what + ", of a prompt only prepared or scored: weight 0");
    }
  };
  const Choice none;
  const GenerateRequest silent;
  check(silent.streams && !silent.workload.kind && !silent.workload.first_output_weight,
        "the objective: a request that says nothing has no choice of its own and is read as a stream");
  resolves(none, "a load with no choice", "auto", 10,
           {{none, true, {10.0, true}, "no choice, a stream read as chat"},
            {none, false, {0.0, true}, "no choice, a whole reply read as agent"},
            {{Kind::automatic}, true, {10.0, true}, "a request's auto"},
            {{Kind::automatic}, false, {0.0, true}, "a request's auto"},
            {{Kind::chat}, false, {10.0, true}, "a request's chat"},
            {{Kind::agent}, true, {0.0, true}, "a request's agent"},
            {{Kind::batch}, true, {0.0, false}, "a request's batch"},
            {{std::nullopt, 2.5}, false, {2.5, true}, "a request's weight"},
            {{Kind::batch, 4.0}, true, {4.0, false}, "a request's weight over its batch's, whose queue rule holds"},
            {{Kind::chat, 0.0}, true, {0.0, true}, "a request's weight of 0 over its chat's 10"},
            {{std::nullopt, 0.0}, true, {0.0, true}, "a request's weight of 0 over a stream's 10"}});
  resolves({Kind::batch, 3.0}, "a load of batch and weight 3", "batch", 3,
           {{none, true, {3.0, false}, "the load's weight over its batch's, whose queue rule holds"},
            {none, false, {3.0, false}, "the load's weight over its batch's, whose queue rule holds"},
            {{Kind::agent}, true, {0.0, true}, "a request's agent over all the load says"},
            {{Kind::chat}, false, {10.0, true}, "a request's chat over all the load says"},
            {{Kind::batch}, true, {0.0, false}, "a request's batch: its own 0, not the load's 3"},
            {{Kind::automatic}, true, {10.0, true}, "a request's auto, read by its stream"},
            {{Kind::automatic}, false, {0.0, true}, "a request's auto, read by its stream"},
            {{std::nullopt, 2.0}, false, {2.0, false}, "a request's weight, the load's batch still in force"},
            {{std::nullopt, 0.0}, true, {0.0, false}, "a request's weight of 0 over the load's 3"}});
  resolves({Kind::chat}, "a chat load", "chat", 10,
           {{none, true, {10.0, true}, "the load's chat"},
            {none, false, {10.0, true}, "the load's chat"},
            {{Kind::agent}, true, {0.0, true}, "a request's agent"},
            {{std::nullopt, 0.0}, false, {0.0, true}, "a request's weight of 0 over the load's chat"}});
  resolves({std::nullopt, 0.0}, "a load of weight 0 and no workload", "auto", 0,
           {{none, true, {0.0, true}, "the load's weight of 0, not auto's 10"},
            {none, false, {0.0, true}, "the load's weight of 0"},
            {{Kind::chat}, true, {10.0, true}, "a request's chat over the load's weight"}});
  resolves({Kind::chat, 0.0}, "a load of chat and weight 0", "chat", 0,
           {{none, true, {0.0, true}, "the load's weight of 0 over its chat's 10"}});
}

// What the scheduler tells the planner of its requests (UnifiedPlanner::reply_estimates): the weight of those queued,
// one admitted no longer among them where its decode layouts are weighed, and the mean first output weight of the
// replies begun.
std::atomic<const Engine*> replaying{nullptr};  // until its next prompt reused whole
std::atomic<double> queued_at_replay{-1.0};

void check_requests_told(const char* model, EngineOptions eo, SchedulerOptions so) {
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(eo, &lib, &cpu, &device, &err)) return check(false, err);
  auto mock = *cpu;
  // A prompt reused whole: its decode home comes first, in the step that admitted it, then this.  A session asks once,
  // without a generation, whether the head replays at all.
  mock.replay_head = [](flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
    if (const Engine* e = g ? replaying.exchange(nullptr) : nullptr)
      queued_at_replay = e->unified_planner().reply_estimates().queued;
    return cpu->replay_head(p, s, g);
  };
  flyx_test_delegate(&mock);
  eo.backend = "test-host-kv";
  so.max_sessions = 1;
  {
    Scheduler sched(model, eo, so);
    if (!sched.ok(&err)) return check(false, "requests told: " + err);
    const auto queued = [&] { return sched.engine()->unified_planner().reply_estimates().queued; };
    Request same = raw(sched, "again", "Keep generating.", 2), batch = raw(sched, "batch", "Sort these.", 2),
            agent = raw(sched, "agent", "Call a tool.", 2);
    batch.gen.workload.kind = plan::WorkloadKind::batch;
    agent.gen.workload.kind = plan::WorkloadKind::agent;
    Request scored = raw(sched, "score", "Rate this.", 1);  // shows no output: 1, though chat is what is asked
    scored.gen.workload.kind = plan::WorkloadKind::chat;
    scored.score.emplace();
    scored.score_text_continuations = {" one", " two"};
    auto busy = send(sched, raw(sched, "busy", "Keep generating.", 1500));
    busy->wait_started();
    replaying = sched.engine();
    auto again = send(sched, same), second = send(sched, batch), third = send(sched, agent),
         rated = send(sched, scored);
    double waiting = 0.0;  // chat's 11, batch's none, agent's 1, the score's 1
    while (!busy->job->finished() && (waiting = queued()) != 13.0) std::this_thread::yield();
    check(waiting == 13.0, "requests told: those queued behind a running one, each at its weight (" +
                               std::to_string(waiting) + ")");
    for (const auto* r : {&busy, &again, &second, &third, &rated}) (*r)->wait();
    check(busy->done && again->done && second->done && third->done && rated->done && again->reused > 0 &&
              queued_at_replay == 2.0,
          "requests told: a request admitted is queued no more as its layouts are weighed, those behind it are (" +
              std::to_string(queued_at_replay.load()) + ")");
    check(sched.engine()->unified_planner().reply_estimates().first_output_weight == 5.0,
          "requests told: the mean weight of the four replies, two streams read as chat, the score none");
    replaying = nullptr;
  }
  flyx_test_delegate(nullptr);
}

// A weighing of what the planner was told since the last.
plan::DecodeWeighing weighed(const Engine& engine) {
  return const_cast<plan::UnifiedPlanner&>(engine.unified_planner())
      .weigh_decode_layouts({.budget = 0, .request = [] { return plan::PlanRequest{}; },
                             .rounds = [] { return plan::LayoutRounds{}; }, .prices_at = 0, .cache_layers = {}})
      .weighing;
}

// The reference as a device of its own: a pass or a round has run a while after its launch, or after the last one's end
// where that is later, and a read waits for it.  The host's clock (os::now_ms) is this one: it moves only as the
// scheduler thread works, looks at the device, waits for it or is held up, each by its stated time, so what the planner
// is told is the same however late the machine wakes a thread.  What the scheduler thread alone drives.
struct TimedDevice {
  static constexpr double kRoundMs = 4.0, kPassMs = 40.0, kCaptureMs = 200.0;
  static constexpr double kLookMs = 0.2;   // the host's time over a look that finds the device at work
  static constexpr double kStepMs = 0.05;  // and its work from one reading of the clock to the next
  static inline std::atomic<double> now_ms{0.0};
  static inline thread_local bool schedules = false;  // this thread is the scheduler's, known by its first prompt pass
  const flyx_backend_api* cpu = nullptr;
  double launch_ms = 0.0;    // the host's part of a launch of rounds, beside the device
  bool synchronous = false;  // a batch runs to completion in the launch
  int capture_every = 0;     // of these launches one captures a graph (0: none), kCaptureMs before the round begins
  int launches = 0;
  uint64_t captured = 0;
  double free_at = 0.0;
  std::unordered_map<flyx_seq*, std::deque<double>> over;  // when each entry not yet read is there
  std::unordered_map<flyx_seq*, double> idle_at;           // when all the sequence launched is over
  std::shared_future<void> pass_waits;  // the next prompt pass, for the test to have sent its requests
  static void passes(double ms) { now_ms = now_ms + ms; }
  static double device_time() { return now_ms; }
  static double read_clock() {
    if (schedules) passes(kStepMs);
    return now_ms;
  }
  void launched(flyx_seq* s, double began, double ms, bool entry) {
    idle_at[s] = free_at = std::max(free_at, began) + ms;
    if (entry) over[s].push_back(free_at);
  }
  double launch_began() {
    if (capture_every > 0 && ++launches % capture_every == 0) ++captured, passes(kCaptureMs);
    return now_ms;
  }
} timed_device;

flyx_backend_api on_timed_device(const flyx_backend_api* reference) {
  timed_device = {};
  timed_device.cpu = reference;
  TimedDevice::now_ms = 1000.0;
  auto mock = *reference;
  mock.prefill_ex = [](flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* g) {
    TimedDevice::schedules = true;
    if (timed_device.pass_waits.valid()) std::exchange(timed_device.pass_waits, {}).wait();
    const int rc = timed_device.cpu->prefill_ex(p, s, in, g);
    if (rc == 0) timed_device.launched(s, TimedDevice::now_ms, TimedDevice::kPassMs, g != nullptr);
    return rc;
  };
  mock.launch = [](flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
    const double began = timed_device.launch_began();
    const int rc = timed_device.cpu->launch(p, s, g);
    if (rc == 0) timed_device.launched(s, began, TimedDevice::kRoundMs, true);
    TimedDevice::passes(timed_device.launch_ms);
    return rc;
  };
  mock.launch_batch = [](flyx_plan* const* p, flyx_seq* const* s, const flyx_gen_params* const* g, int32_t n) {
    const double began = timed_device.launch_began();
    const int rc = timed_device.cpu->launch_batch(p, s, g, n);
    for (int32_t i = 0; rc == 0 && i < n; ++i) timed_device.launched(s[i], began, i ? 0.0 : TimedDevice::kRoundMs, true);
    if (timed_device.synchronous && rc == 0)
      TimedDevice::now_ms = timed_device.free_at;
    else
      TimedDevice::passes(timed_device.launch_ms);
    return rc;
  };
  mock.graph_capture_attempts = [](const flyx_seq*) { return timed_device.captured; };
  mock.read = [](flyx_seq* s, flyx_round_result* r) {
    double completed = 0;
    if (std::deque<double>& over = timed_device.over[s]; !over.empty()) {
      completed = over.front();
      TimedDevice::now_ms = std::max(TimedDevice::now_ms.load(), completed);
      over.pop_front();
    }
    const int rc = timed_device.cpu->read(s, r);
    if (rc == 0) r->completed_ns = uint64_t(std::llround(completed * 1e6));
    return rc;
  };
  mock.ready = [](flyx_seq* s) {
    const std::deque<double>& over = timed_device.over[s];
    if (TimedDevice::now_ms >= (over.empty() ? timed_device.idle_at[s] : over.front())) return 1;
    TimedDevice::passes(TimedDevice::kLookMs);
    return 0;
  };
  return mock;
}

// The host spends part of each round launching it. With a 3 ms launch it reads the first of two
// 4 ms rounds at 6 ms and the second at 8 ms. Neither 6 nor 2 is the cost of a round.
void check_round_costs_beside_launches(const char* model, EngineOptions eo) {
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(eo, &lib, &cpu, &device, &err)) return check(false, err);
  eo.backend = "test-host-kv";
  eo.lookup = false;
  struct Case {
    double launch;
    int rounds;
    int samples;
    bool mixed = false;
    double pause = 0.25;
    bool capture = false;
  };
  for (const auto [launch, rounds, samples, mixed, pause, capture] :
       {Case{1.0, 2, 2}, Case{3.0, 2, 1}, Case{3.0, 3, 2}, Case{3.0, 5, 4}, Case{3.0, 2, 1, true},
        Case{4.0, 4, 4}, Case{3.75, 4, 1, false, 1.5}, Case{3.0, 3, 1, false, 0.25, true}}) {
    const auto mock = on_timed_device(cpu);
    timed_device.launch_ms = launch;
    flyx_test_delegate(&mock);
    Engine engine;
    EngineOptions options = eo;
    options.speculative = mixed;
    if (mixed) {
      options.drafter = "mtp";
      options.cycle = {0, 0, 1};
    }
    if (!engine.load(model, options, &err)) return check(false, err);
    const os::ScopedNowMsForTest clock(TimedDevice::device_time);
    Session session(&engine);
    if (!session.init(&err)) return check(false, err);
    GenerateRequest rq;
    rq.prompt = engine.tokenizer().encode("one two three");
    rq.max_new_tokens = 2 + rounds;
    rq.ignore_eos = true;
    std::vector<GenerateRequest::RoundDetail> reads;
    rq.on_round_detail = [&](const auto& r) {
      reads.push_back(r);
      if (capture && reads.size() == 1) timed_device.capture_every = rounds;  // capture the last launch
      TimedDevice::passes(reads.size() == 2 ? pause : 0.25);  // a long turn lets the device go idle
    };
    GenerateResult result;
    if (generate(session, rq, {}, &result, &err)) return check(false, err);
    check(result.rounds_behind == rounds - 1 && int(reads.size()) == rounds + 1,
          "a first round alone, then successive launches behind it");
    if (mixed)
      check(!reads.empty() && reads.front().round != reads.back().round, "the last launch runs a different plan");
    if (launch == 3.0 && rounds == 2) {
      check(reads.size() == 3 && std::abs(reads[1].interval_ms - (6.25 + TimedDevice::kLookMs)) < 1e-6 &&
                std::abs(reads[2].interval_ms - (2.0 - TimedDevice::kLookMs)) < 1e-6,
            "the trace still reports when each read returned");
      check(reads.size() == 3 && reads[1].took_ms == 0 && reads[2].took_ms == TimedDevice::kRoundMs,
            "only the queued round has two known endpoints");
    }
    if (pause > 0.25)
      check(reads.size() == 5 && reads[2].took_ms == TimedDevice::kRoundMs &&
                !reads[3].took_ms && !reads[4].took_ms,
            "a gap before launch and a late read leave only the continuous pair priced");
    if (capture)
      check(timed_device.captured == 1 && reads.size() == 4 && reads[2].took_ms == TimedDevice::kRoundMs &&
                reads[3].took_ms == 0,
            "a capture delays the host but does not erase the previous publication");
    int timed = 0;
    for (const auto& r : reads) {
      if (r.took_ms > 0) ++timed;
      check(r.took_ms == 0 || std::abs(r.took_ms - TimedDevice::kRoundMs) < 1e-6,
            "a launch must not shift cost between rounds: " + std::to_string(r.took_ms));
    }
    check(timed == samples, "each queued round has its own cost even across late reads and changes of plan");
  }
  flyx_test_delegate(nullptr);
}

// The rounds the planner was told of, and those of them it was told a time of.
struct RoundsTold {
  double read = 0.0, timed = 0.0;
  double on_device = 0.0, ms = 0.0;  // the timed as the device ran them, a pair's launched together, and their time
  int together = 0;

  double round_ms() const { return ms / std::max(on_device, 1.0); }
  void add(const RoundsTold& o) {
    read += o.read, timed += o.timed, on_device += o.on_device, ms += o.ms;
  }
  std::string text() const {
    return std::to_string(int(timed)) + " of " + std::to_string(int(read)) + " rounds timed, " +
           std::to_string(round_ms()) + " ms each on a device that takes " + std::to_string(TimedDevice::kRoundMs);
  }
};

// Since the last weighing, which this is too.
RoundsTold rounds_told(const Engine& engine) {
  const plan::DecodeWeighing told = weighed(engine);
  RoundsTold out{.read = plan::round_count(whole_mix(told.mix)), .together = told.together};
  for (const auto& [kind, mix] : told.timed) {
    out.timed += plan::round_count(mix);
    out.on_device += plan::round_count(mix) / kind.sessions;
    out.ms += mix.ms;
  }
  return out;
}

// Over many rounds what each one's end was found late by evens out.
bool as_the_device_ran(const RoundsTold& told) { return std::abs(told.round_ms() - TimedDevice::kRoundMs) < 0.05; }

// Rounds of two sessions go out together behind the ones in flight, by the turn the scheduler timed between their
// launches (weigh_in_step): both replies begin beside each other, so no lone reply has timed one for the planner.
std::unordered_map<flyx_seq*, int> unread;  // the rounds launched and not read (the scheduler thread's)
int batches_behind = 0, batches_of_two = 0;

void check_rounds_in_step(const char* model, EngineOptions eo, SchedulerOptions so) {
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(eo, &lib, &cpu, &device, &err)) return check(false, err);
  static flyx_backend_api device_api;
  device_api = on_timed_device(cpu);
  auto mock = device_api;
  mock.launch = [](flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
    ++unread[s];
    return device_api.launch(p, s, g);
  };
  mock.launch_batch = [](flyx_plan* const* p, flyx_seq* const* s, const flyx_gen_params* const* g, int32_t n) {
    bool behind = n > 1;
    for (int32_t i = 0; i < n; ++i) behind = unread[s[i]]++ > 0 && behind;
    batches_of_two += n > 1;
    batches_behind += behind;
    return device_api.launch_batch(p, s, g, n);
  };
  mock.read = [](flyx_seq* s, flyx_round_result* r) {
    if (int& n = unread[s]; n > 0) --n;  // a prompt pass's token is no round's
    return device_api.read(s, r);
  };
  flyx_test_delegate(&mock);
  const os::ScopedNowMsForTest clock(TimedDevice::read_clock);
  eo.backend = "test-host-kv";
  eo.speculative = false;
  eo.lookup = false;
  so.max_sessions = 2;
  {
    Scheduler sched(model, eo, so);
    if (!sched.ok(&err)) return check(false, "in step: " + err);
    std::promise<void> sent;
    timed_device.pass_waits = sent.get_future().share();
    auto first = send(sched, raw(sched, "first", words("one two three", 20), 200));
    auto second = send(sched, raw(sched, "second", words("four five six", 20), 200));
    sent.set_value();
    first->wait();
    second->wait();
    check(first->done && second->done && batches_behind > 0,
          "in step: rounds of two sessions behind others in flight, by the turn the scheduler timed: " +
              std::to_string(batches_behind) + " of " + std::to_string(batches_of_two));
    // What the decode layouts are weighed by: every round of both, and the time of all but the first ones.
    const RoundsTold told = rounds_told(*sched.engine());
    check(told.together == 2 && told.read == 398.0 && told.timed >= told.read - plan::kColdRounds - 2 &&
              told.timed <= told.read - plan::kColdRounds && as_the_device_ran(told),
          "in step: the planner is told the rounds of both replies, 200 tokens each, and the time they took: " +
              told.text() + ", " + std::to_string(told.together) + " together");
  }
  flyx_test_delegate(nullptr);
}

// A launch keeps pace with the device: rounds are timed however much of a round it takes, and not where it captured a
// graph, whether one session launches alone or two together.
void check_rounds_timed_beside_launches(const char* model, EngineOptions eo, SchedulerOptions so) {
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(eo, &lib, &cpu, &device, &err)) return check(false, err);
  eo.backend = "test-host-kv";
  eo.speculative = false;
  eo.lookup = false;
  so.max_sessions = 2;
  struct Launches { int sessions; double ms; int capture_every; bool synchronous = false; };
  for (const Launches& l : {Launches{1, 2.0, 0}, Launches{2, 2.0, 0}, Launches{1, 0.0, 32}, Launches{2, 0.0, 32},
                            Launches{1, 2.0, 32}, Launches{2, 2.0, 32}, Launches{2, 0.0, 0, true}}) {
    const auto mock = on_timed_device(cpu);
    timed_device.launch_ms = l.ms;
    timed_device.synchronous = l.synchronous;
    timed_device.capture_every = l.capture_every;
    flyx_test_delegate(&mock);
    // With synchronous batches no round hides the host's work between calls. Set that work to zero.
    const os::ScopedNowMsForTest clock(l.synchronous ? TimedDevice::device_time : TimedDevice::read_clock);
    {
      Scheduler sched(model, eo, so);
      if (!sched.ok(&err)) return check(false, "beside launches: " + err);
      std::promise<void> sent;
      timed_device.pass_waits = sent.get_future().share();
      std::vector<std::unique_ptr<Reply>> replies;
      for (int i = 0; i < l.sessions; ++i)
        replies.push_back(send(sched, raw(sched, "reply " + std::to_string(i), words("one two three", 20 + i), 300)));
      sent.set_value();
      for (const auto& r : replies) r->wait();
      const RoundsTold told = rounds_told(*sched.engine());
      // A capture can hide the end of the preceding round and its own start. If the next launch takes time too,
      // the host may find the captured batch done late, leaving the next batch's start uncertain as well.
      const int untimed = l.ms > 0 && l.sessions > 1 ? 3 : 2;
      const double decoded = 299.0 * l.sessions, warm = decoded - plan::kColdRounds;
      const double captures = double(timed_device.captured);
      check(captures == (l.capture_every ? 9.0 : 0.0) && told.read >= decoded - 2 && told.read <= decoded &&
                told.timed >= warm - 2 - untimed * captures * l.sessions &&
                told.timed <= warm - std::max(0.0, captures - 1) * l.sessions && as_the_device_ran(told),
            (l.synchronous ? "synchronous launches, " : "beside launches of " + std::to_string(l.ms) + " ms, ") +
                std::to_string(timed_device.captured) +
                " capturing, " + std::to_string(l.sessions) + " decoding: " + told.text());
    }
    flyx_test_delegate(nullptr);
  }
}

// Whatever holds the scheduler thread beside a reply in its rounds, or runs on the device before one of them, is not
// their time: the planner is told a round's own, and no time of one the thread found done late.
struct HeldUp {
  static constexpr double kHeldMs = 250.0;
  static constexpr int kFromRound = 100;  // the first reply's, whose read waits for the second request
  std::promise<void> there, sent;
  const Engine* engine = nullptr;  // until the second request's last pass
  int rounds_read = 0;
  bool admission = false;  // for kHeldMs as the second request's session is made, ...
  int passes = 0;          // ... and in every other of its prompt passes, from the first on
  int held = 0;
  double pass_end = 0.0;  // the mock device knows when this pass ends, the scheduler sees only its readiness
  int read_before_end = 0;
  RoundsTold beside_admission, beside_held, beside_passes;  // the first reply's rounds until then, and by the pass
  void hold() { ++held, TimedDevice::passes(kHeldMs); }
  // At every look at the device: the reply's way back to its decode home after a pass is a weighing too, and what was
  // told until then no longer in the next.
  void take_told() {
    if (engine)
      (passes == 0 ? beside_admission : passes % 2 != 0 ? beside_held : beside_passes).add(rounds_told(*engine));
  }
} held_up;

void check_held_up_rounds_are_not_timed(const char* model, EngineOptions eo, SchedulerOptions so) {
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(eo, &lib, &cpu, &device, &err)) return check(false, err);
  static flyx_backend_api device_api;
  device_api = on_timed_device(cpu);
  auto mock = device_api;
  mock.seq_new_in = [](flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq** out) {
    if (std::exchange(held_up.admission, false)) held_up.hold();
    return cpu->seq_new_in(m, layout, out);
  };
  mock.prefill_ex = [](flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* g) {
    held_up.take_told();
    if (held_up.engine && ++held_up.passes % 2) held_up.hold();
    if (g) held_up.engine = nullptr;
    const int rc = device_api.prefill_ex(p, s, in, g);
    held_up.pass_end = timed_device.idle_at[s];
    return rc;
  };
  mock.read = [](flyx_seq* s, flyx_round_result* r) {
    if (++held_up.rounds_read == HeldUp::kFromRound) {
      held_up.there.set_value();
      held_up.sent.get_future().wait();
      held_up.admission = true;
    }
    held_up.take_told();
    const int rc = device_api.read(s, r);
    if (held_up.engine && held_up.passes % 2 == 0 && TimedDevice::now_ms < held_up.pass_end)
      ++held_up.read_before_end;
    return rc;
  };
  mock.ready = [](flyx_seq* s) {
    held_up.take_told();
    return device_api.ready(s);
  };
  flyx_test_delegate(&mock);
  const os::ScopedNowMsForTest clock(TimedDevice::read_clock);
  eo.backend = "test-host-kv";
  eo.speculative = false;
  eo.lookup = false;
  eo.prefill_chunk = 64;
  so.max_sessions = 2;
  {
    Scheduler sched(model, eo, so);
    if (!sched.ok(&err)) return check(false, "held up: " + err);
    // Longer than the session made ahead: its own is made as the request is admitted.
    auto first = send(sched, raw(sched, "first", words("one two three", 20), 900));
    std::future<void> there = held_up.there.get_future();
    while (there.wait_for(std::chrono::milliseconds(1)) != std::future_status::ready && !first->job->finished()) {}
    held_up.engine = sched.engine();
    auto second = send(sched, raw(sched, "second", words("four five six", 100), 20));
    held_up.sent.set_value();
    second->wait();
    first->wait();
    const RoundsTold after = rounds_told(*sched.engine());
    const RoundsTold &admission = held_up.beside_admission, &held = held_up.beside_held,
                     &passes = held_up.beside_passes;
    check(first->done && second->done && held_up.held == 1 + (held_up.passes + 1) / 2,
          "held up: " + std::to_string(held_up.held) + " times, as the second request was admitted and in its " +
              std::to_string(held_up.passes) + " passes");
    check(admission.timed >= 60.0 && admission.timed < admission.read - plan::kColdRounds &&
              as_the_device_ran(admission),
          "held up as a request is admitted: " + admission.text());
    check(held.read >= 5.0 && held.timed == 0.0, "held up in a prompt's passes: " + held.text());
    // The mock runs these rounds ahead of the next pass, but the scheduler reads every one with that pass already
    // launched and still pending. Another device could have run them concurrently. Neither can establish a price.
    check(passes.read >= 5.0 && passes.read == held_up.read_before_end && passes.timed == 0.0,
          "read before a prompt pass ends: " + std::to_string(held_up.read_before_end) + ", " + passes.text());
    check(after.read > 700.0 && after.timed >= after.read - 2 && as_the_device_ran(after),
          "held up no more: " + after.text());
  }
  flyx_test_delegate(nullptr);
}

// A CUDA-shaped device on cpu_ref whose sessions hold `state` bytes of its pools each, beside weights that fill the
// room it has: a conversation at rest takes layers off it.
struct ParkingDevice {
  static constexpr uint64_t kMiB = 1ull << 20;
  uint64_t room = 0, state = 0, held = 0;
  std::mutex mu;
  std::unordered_map<flyx_seq*, uint64_t> sessions;  // by the id each was made with
} parking;

flyx_backend_api parking_device() {
  auto mock = *cpu;
  mock.name = "cuda";
  mock.open = [](const flyx_model_desc* desc, const flyx_open_options* opts, flyx_bmodel** out) {
    auto copy = *opts;
    copy.options = nullptr;
    return cpu->open(desc, &copy, out);
  };
  mock.memory = [](flyx_bmodel*, flyx_memory_info* out) {
    *out = {};
    out->total = 4096 * ParkingDevice::kMiB;
    out->paged_device = parking.held;
    out->free = parking.room - std::min(parking.room, parking.held);
    out->granularity = 4096;
    return 0;
  };
  static const auto paged = [](flyx_seq_size* size) {
    size->paged = 1;
    size->device = size->unpaged_device = size->host = size->pinned = size->host_mapped = size->demand_device = 0;
  };
  mock.seq_size = [](flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out) {
    const int rc = cpu->seq_size(m, layout, out);
    if (rc == 0) paged(out);
    return rc;
  };
  mock.seq_kv_geometry = [](flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* size, int32_t* homes,
                            int32_t n) {
    const int rc = cpu->seq_kv_geometry(m, layout, size, homes, n);
    if (rc != 0) return rc;
    size->kv_cap += 2 * FLYX_MAX_ROWS;
    paged(size);
    for (int32_t i = 0; i < std::min(n, size->n_kv_home); ++i) homes[i] = FLYX_KV_HOME_PAGED;
    return 0;
  };
  mock.seq_new_in = [](flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq** out) {
    const int rc = cpu->seq_new_in(m, layout, out);
    std::lock_guard<std::mutex> lock(parking.mu);
    if (rc == 0 && layout->session_id) parking.sessions[*out] = layout->session_id;
    return rc;
  };
  mock.seq_free = [](flyx_seq* s) {
    {
      std::lock_guard<std::mutex> lock(parking.mu);
      parking.sessions.erase(s);
    }
    cpu->seq_free(s);
  };
  mock.kv_pool_usage = [](flyx_bmodel*, uint64_t session_id, int64_t, flyx_kv_pool_usage* out) {
    *out = {};
    std::lock_guard<std::mutex> lock(parking.mu);
    for (const auto& [seq, id] : parking.sessions) out->other_device += id == session_id ? 0 : parking.state;
    return 0;
  };
  mock.enter_decode = [](flyx_bmodel* m, const flyx_res_pass_plan* plan) {
    const int rc = cpu->enter_decode(m, plan);
    if (rc == 0 && plan) parking.held = plan->held_peak_bytes;
    return rc;
  };
  mock.startup_measure_pcie = [](int32_t, int32_t, uint64_t, int32_t, flyx_startup_point_result* out) {
    *out = {};
    out->ok = 1;
    out->min_ms = 2.0;
    return 0;
  };
  return mock;
}

void check_parking(const char* model, EngineOptions eo) {
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(eo, &lib, &cpu, &device, &err)) return check(false, err);
  const flyx_backend_api mock = parking_device();
  flyx_test_delegate(&mock);
#ifdef _WIN32  // no other load's rates, and none kept
  _putenv_s(env::kStrataProfileDir, "off");
#else
  setenv(env::kStrataProfileDir, "off", 1);
#endif
  eo.backend = "test-host-kv";
  eo.speculative = eo.lookup = false;
  eo.max_ctx = 1024;
  eo.prefill_chunk = 0;
  eo.vram_reserve = 256 * ParkingDevice::kMiB;
  const uint64_t kept =
      256 * ParkingDevice::kMiB + plan::steady_headroom_pad(256 * ParkingDevice::kMiB, os::gpu_memory_paged(), true);
  parking.room = 2048 * ParkingDevice::kMiB;
  {
    Engine engine;
    if (!engine.load(model, eo, &err)) return check(false, "parking: a load with room for everything: " + err);
  }
  // The weights fill the room; a tenth of theirs for each session's state.
  const uint64_t all = parking.held;
  parking.room = kept + all;
  parking.state = all / 10;
  parking.held = 0;
  {
    Engine engine;
    if (!engine.load(model, eo, &err)) return check(false, "parking: load: " + err);
    Session peer(&engine);
    check(peer.init(&err), "parking: a session at rest: " + err);
    const plan::SessionPlan plan = engine.full_session();
    const auto forecast = [&](std::vector<uint64_t> leaving, int chunk) {
      Engine::KvForecast f;
      check(engine.fits_shared_kv(400, nullptr, {}, &f, &plan, {std::move(leaving), true}, chunk),
            "parking: a request beside it fits");
      return f;
    };
    const Engine::KvForecast beside = forecast({}, 0), alone = forecast({peer.plan_session_id()}, 0);
    check(!beside.holds_layers && alone.holds_layers && beside.round_ms > alone.round_ms,
          "parking: a session at rest takes a layer off the device");
    check(beside.prompt.priced() && alone.prompt.priced() && beside.prompt.pass_ms > alone.prompt.pass_ms &&
              alone.prompt.pass_rows == engine.options().max_ctx,
          "parking: the prompt's passes are priced beside it and with it gone, where no layer is off, " +
              std::to_string(beside.prompt.pass_ms) + " and " + std::to_string(alone.prompt.pass_ms) + " ms");
    check(forecast({}, 100).prompt.pass_rows == 100 && forecast({peer.plan_session_id()}, 100).prompt.pass_rows == 100,
          "parking: no pass is priced wider than the request asks for");
    EngineOptions narrow = eo;
    narrow.prefill_chunk = 32;
    parking.held = 0;
    Engine by32;
    if (!by32.load(model, narrow, &err)) return check(false, "parking: passes of 32 rows: " + err);
    Engine::KvForecast load, asked;
    check(by32.fits_shared_kv(400, nullptr, {}, &load, &plan, {{peer.plan_session_id()}, true}) &&
              by32.fits_shared_kv(400, nullptr, {}, &asked, &plan, {{peer.plan_session_id()}, true}, 64) &&
              load.prompt.pass_rows == 32 && asked.prompt.pass_rows == 64,
          "parking: nor wider than the load's passes, which the request's own replace");
  }
  parking.held = 0;
  eo.verbose = true;
  // What an admission's line says: how many leave of how many, and the prompt's rows computed and taken over.
  struct Line {
    int leave = 0, of = 0, rows = -1, held = -1;
    double chance = 0.0;   // that the conversation come for before this one returns
    double keeping = 0.0;  // what it would cost the later requests on the device, a round each 1 ms slower for it
    int reused = 0, prompt = 0;
  };
  const auto admitted = [&](Scheduler& sched, const Request& rq) {
    StderrCapture stderr_log(std::filesystem::temp_directory_path() /
                             ("flyx-parking-" + std::to_string(os::process_id()) + ".log"));
    auto r = send(sched, rq);
    r->wait();
    const std::string log = stderr_log.finish();
    check(r->done, "parking: " + rq.label + " ends " + r->error);
    Line l;
    l.reused = r->reused;
    l.prompt = finished_as(sched, rq.label).record.prompt_tokens;
    if (const size_t at = log.find(" conversations at rest leave"); at != std::string::npos) {
      std::sscanf(log.c_str() + log.rfind("flyx: ", at), "flyx: %d of %d", &l.leave, &l.of);
      if (const size_t over = log.find("saved over ", at); over != std::string::npos)
        std::sscanf(log.c_str() + over, "saved over %d prompt rows (%d more", &l.rows, &l.held);
    }
    const plan::IdleChoice c = sched.engine()->unified_planner().idle_states_to_park(
        {.holds_layers = false, .sessions = sched.max_sessions(), .reply_tokens = 64, .round_ms = 2.0},
        [] { return std::optional(std::vector<plan::StateRoundTrip>{{.save_ms = 100.0, .rank = 2}}); },
        [](size_t) { return std::optional(plan::IdleStateQuote{.round_ms = 1.0}); });
    l.chance = c.return_chance;
    l.keeping = c.parking.later_ms;
    return l;
  };
  const auto said = [](const Line& l) {
    return std::to_string(l.leave) + " of " + std::to_string(l.of) + " leave, " + std::to_string(l.rows) +
           " rows and " + std::to_string(l.held) + " held of " + std::to_string(l.prompt) + ", " +
           std::to_string(l.reused) + " reused, returns " + std::to_string(l.chance);
  };
  eo.verbose = 1;
  SchedulerOptions so;
  so.max_sessions = 4;
  {
    so.host_cache_bytes = 16 * SnapshotStore::kPieceBytes;
    parking.held = 0;
    Scheduler sched(model, eo, so);
    if (!sched.ok(&err)) return check(false, "parking: a server: " + err);
    const auto talk = [&](const std::string& label, std::vector<int32_t> tokens, bool prewarm = false) {
      Request rq;
      rq.label = label;
      rq.chat = false;
      rq.tokens = std::move(tokens);
      rq.gen.max_new_tokens = 4;
      rq.gen.ignore_eos = true;
      rq.gen.prefill_only = prewarm;
      return admitted(sched, rq);
    };
    const auto tokens = [](int n, int seed) {
      std::vector<int32_t> t;
      for (int i = 0; i < n; ++i) t.push_back(5 + (i * 11 + seed * 13) % 90);
      return t;
    };
    std::vector<int32_t> again = tokens(300, 1);
    again.insert(again.end(), 40, 9);
    talk("a first conversation", tokens(300, 1));
    const Line second = talk("a second", tokens(280, 2)), third = talk("a third", tokens(290, 3));
    check(second.leave == 1 && second.of == 1 && second.rows == 280 && second.held == 0 && third.leave == 1 &&
              third.rows == 290 && third.chance < second.chance,
          "parking: a new conversation's whole prompt is run, and each lowers the chance of a return: " + said(second) +
              "; " + said(third));
    const Line back = talk("the first again", again);
    check(back.leave == 1 && back.rows == 40 && back.reused == 300 && back.chance > third.chance,
          "parking: of one that returns from the store, the rows past its snapshot, and the chance rises: " +
              said(back));
    const Line warm = talk("a prewarm", tokens(260, 4), /*prewarm=*/true), real = talk("its request", tokens(260, 4));
    check(warm.chance < back.chance && real.chance == warm.chance && warm.keeping > 0.0 &&
              std::abs(real.keeping - warm.keeping) < 1e-6 * warm.keeping,
          "parking: a prewarm and the request that goes on with it are one arrival: " + said(warm) + "; " + said(real) +
              "; keeping costs " + std::to_string(warm.keeping) + " and " + std::to_string(real.keeping) + " ms");
  }
  {
    // Without a store: the instructions two conversations share are in the session taken over alone, up to the pass
    // that ends short of the client's mark.
    so.host_cache_bytes = 0;
    eo.prefill_chunk = 16;
    parking.held = 0;
    // A reply's text goes on where its prompt ended: a follow-up continues the whole history.
    eo.chat_template = "{% for m in messages %}{{ m.role }}:{{ m.content }}|{% endfor %}"
                       "{% if add_generation_prompt %}assistant:{% endif %}";
    Scheduler sched(model, eo, so);
    if (!sched.ok(&err)) return check(false, "parking: a server without a store: " + err);
    const auto chat = [](const std::string& label, const std::string& key, const std::string& user, int n) {
      Request rq;
      rq.label = label;
      rq.session_key = key;
      rq.messages = {{"system", words("shared agent instructions", 12), std::nullopt, {}, ""},
                     {"user", user, std::nullopt, {}, ""}};
      rq.cache_points = {{1, rq.messages[0].content.size()}};
      rq.gen.max_new_tokens = n;
      rq.gen.ignore_eos = true;
      return rq;
    };
    const std::string one = words("Sort these numbers.", 4), two = words("Where is the river?", 4);
    admitted(sched, chat("one", "1", one, 4));
    const Line taken = admitted(sched, chat("two", "2", two, 4));
    check(taken.leave == 1 && taken.held > 0 && taken.rows == taken.prompt - taken.held && taken.reused == taken.held,
          "parking: the rows the session taken over holds are not run: " + said(taken));
    // Two at once, so that both stay: the one that goes on runs what its own session does not hold.
    auto busy = send(sched, chat("both, one", "1", one, 200));
    busy->wait_started();
    auto beside = send(sched, chat("both, two", "2", two, 200));
    busy->wait(), beside->wait();
    Request more = chat("one again", "1", one, 4);
    more.messages.push_back({"assistant", busy->text, std::nullopt, {}, ""});
    more.messages.push_back({"user", "Then add them.", std::nullopt, {}, ""});
    const Line own = admitted(sched, more);
    check(own.of == 1 && own.held == 0 && own.reused > taken.held && own.rows == own.prompt - own.reused,
          "parking: of one that goes on in its own session, the rows past its state: " + said(own));
  }
  flyx_test_delegate(nullptr);
}

void check_fused_batch_publisher() {
  using Calls = std::vector<std::string>;
  FusedLaunchLog normal, refused, empty, split, single;
  auto ok = run_fused(3, &normal);
  check(ok.published && ok.fused && normal.published == std::vector<size_t>{0, 1, 2} &&
            normal.calls == Calls{"all", "ok0", "ok1", "ok2"}, "all session plans before one launch");
  auto failed = run_fused(3, &refused, 1);
  check(!failed.published && failed.publish_error == "refused home 1" && refused.calls.empty() &&
            refused.published == std::vector<size_t>{0, 1}, "mid-batch refusal submits no work");
  check(!run_fused(0, &empty).published && empty.calls.empty(), "no empty batch launch");
  auto fallback = run_fused(3, &split, -1, false, {true, false, true});
  check(fallback.published && !fallback.fused && split.published == std::vector<size_t>{0, 1, 2} &&
            split.calls == Calls{"all", "one0", "ok0", "one1", "fail1", "one2", "ok2"},
        "individual launches retain all published bindings");
  run_fused(1, &single, -1, false, {true});
  check(single.calls == Calls{"all", "fail0"}, "a single refused launch is not repeated");
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  check_fused_batch_publisher();  // no model: every mode checks it
  if (argc < 3) {
    std::fprintf(stderr, "usage: scheduler_test MODEL.flyx BACKEND [mode]\n");
    return 2;
  }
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
  so.verbose = std::getenv("FLYX_TEST_VERBOSE") ? 1 : 0;  // the scheduler's request log
  const std::string mode = argc > 3 ? argv[3] : "";
  if (mode == "queue") {
    check_queue(argv[1], eo, so);
    return flyx::test::finish("scheduler_test");
  }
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
  if (mode == "device-failure") {
    check_device_failure(argv[1], eo, so);
    return flyx::test::finish("scheduler device failure");
  }
  if (mode == "seq-refused") {
    check_refused_sessions(argv[1], eo, so);
    return flyx::test::finish("scheduler refused sessions");
  }
  if (mode == "parking") {
    check_parking(argv[1], eo);
    return flyx::test::finish("scheduler parking");
  }
  if (mode == "oom-recovery") {
    check_oom_recovery(argv[1], eo, so);
    return flyx::test::finish("scheduler oom recovery");
  }
  if (mode == "made-ahead") {
    check_made_ahead(argv[1], eo, so);
    return flyx::test::finish("scheduler sessions made ahead");
  }
  if (mode == "raw-clients") so.max_sessions = 1;
  if (mode == "interrupted-prewarm" || mode == "reassigned-prewarm" || mode == "repeated-prewarm") {
    check_interrupted_prewarm(argv[1], eo, so, mode);
    return flyx::test::finish("scheduler_test");
  }
  if (mode.empty()) check_reply_objective(argv[1], eo, so);
  if (mode.empty() && eo.backend == "cpu_ref") check_requests_told(argv[1], eo, so);
  if (mode.empty() && eo.backend == "cpu_ref") check_rounds_in_step(argv[1], eo, so);
  if (mode.empty() && eo.backend == "cpu_ref") check_round_costs_beside_launches(argv[1], eo);
  if (mode.empty() && eo.backend == "cpu_ref") check_rounds_timed_beside_launches(argv[1], eo, so);
  if (mode.empty() && eo.backend == "cpu_ref") check_held_up_rounds_are_not_timed(argv[1], eo, so);
  Scheduler sched(argv[1], eo, so);
  std::string err;
  if (!sched.ok(&err)) {
    std::printf("load failed: %s\n", err.c_str());
    return 1;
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
    // Both callbacks run on the scheduler thread. A reader may not get CPU time until both replies have ended.
    struct Rounds {
      PassGate gate;
      std::string order;
    };
    auto rounds = std::make_shared<Rounds>();
    Request left = raw(sched, "a", a, N), right = raw(sched, "b", b, N);
    left.gen.on_round_detail = [rounds](const auto&) {
      rounds->order += 'a';
      if (rounds->order.size() == 1) rounds->gate.pass();
    };
    right.gen.on_round_detail = [rounds](const auto&) { rounds->order += 'b'; };
    auto ra = send(sched, left);
    check(rounds->gate.wait(1), "first request reached its first round");
    auto rb = send(sched, right);
    rounds->gate.allow(1);
    ra->wait();
    rb->wait();
    check(ra->done && rb->done, "two requests at once: both end " + ra->error + rb->error);
    check(ra->text == alone_a && rb->text == alone_b, "two requests at once: each gives what it gives alone");
    check(ra->done && rb->done && rounds->order.find('b') < rounds->order.rfind('a'),
          "two requests at once: b decodes between rounds of a");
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
    Request retold = raw(sched, "story again", story, 8);
    retold.conversation_id = told.conversation_id;
    auto [first, again] = send_overlapping(sched, told, retold);
    check(first->done && first->finish == FLYX_FINISH_CANCEL && first->superseded && !again->superseded,
          "the same conversation again cancels the running request " + first->error);
    check(again->done && again->finish == FLYX_FINISH_LENGTH && !again->text.empty(),
          "and runs to its own end " + again->error);
  }
  {
    Request rq = raw(sched, "foreground", "The story of a fox " + words("on the hill", 8), kLong);
    Request warm = rq;
    warm.gen.prefill_only = true;
    auto [foreground, prewarm] = send_overlapping(sched, rq, warm);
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
      auto [first, second] = send_overlapping(sched, old, next);
      check(first->done && first->finish == expected && first->superseded == (expected == FLYX_FINISH_CANCEL) &&
                second->done && second->finish == FLYX_FINISH_LENGTH && !second->superseded,
            label);
    };
    check_next({{"user", "Beta", std::nullopt, {}, ""}}, FLYX_FINISH_LENGTH, "a different short chat leaves the first running");
    check_next({{.role = "user", .content = "Alpha", .name = "Bob"}}, FLYX_FINISH_LENGTH,
               "the same words under another speaker's name leave the first running");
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
  check(t.running == 0 && t.queued == 0 && t.totals.requests == 45 && t.totals.errors == 1 && t.totals.cancelled == 4,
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
      // Poll the same snapshot the dashboard reads during unload and reload.
      auto loaded_snapshot = [&] {
        TelemetrySnapshot snap;
        flyx_device_stats device{};
        bool ok = false;
        sched_idle.telemetry(&snap, &device, &ok);
        return snap.loaded;
      };
      std::atomic<bool> polling{true};
      std::thread poller([&] {
        while (polling.load()) loaded_snapshot();
      });
      const double deadline = os::now_ms() + 6000;
      while ((sched_idle.is_loaded() || loaded_snapshot()) && os::now_ms() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      const bool unloaded = !sched_idle.is_loaded();
      const bool snapshot_unloaded = !loaded_snapshot();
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
      check(snapshot_unloaded && reload_state.loaded, "telemetry tracks unload and reload");
    }

    // Keep-alive unload with multi-session background prep clears next_due_ / next_fits_ and rounds_at_ cleanly,
    // so idling after unload never dereferences a freed engine and the next request reloads and runs cleanly.
    {
      EngineOptions eo_unload = eo;
      eo_unload.max_ctx = 256;
      SchedulerOptions so_unload;
      so_unload.max_sessions = 2;
      so_unload.keep_alive_ms = 1200;
      Scheduler sched_unload(argv[1], eo_unload, so_unload);
      std::string err_unload;
      if (!sched_unload.ok(&err_unload)) {
        check(false, "multi-session unload scheduler load failed: " + err_unload);
      } else {
        auto first = send(sched_unload, raw(sched_unload, "before_unload", "hello world", 4));
        first->wait();
        const double deadline = os::now_ms() + 6000;
        while (sched_unload.is_loaded() && os::now_ms() < deadline)
          std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const bool unloaded = !sched_unload.is_loaded();
        // Let the scheduler loop iterate while unloaded with queue empty.
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        auto after = send(sched_unload, raw(sched_unload, "after_unload", "hello again", 4));
        after->wait();
        check(first->done && unloaded && after->done && sched_unload.is_loaded() && !after->text.empty(),
              "multi-session keep-alive unload clears background prep state and reloads cleanly (" + after->error + ")");
      }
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
