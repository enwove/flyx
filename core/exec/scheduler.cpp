// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/scheduler.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <span>
#include <thread>

#include "core/exec/fused_batch_launch.h"
#include "core/os/log.h"
#include "core/os/os.h"

namespace flyx {
namespace {

bool same_rendered_images_prefix(const RenderedChat& a, const RenderedChat& b, size_t end) {
  if (a.images.empty() && b.images.empty()) return true;
  if (a.images.size() > b.images.size()) return false;
  for (size_t i = 0; i < a.images.size(); ++i) {
    const auto &ia = a.images[i], &ib = b.images[i];
    if (ia.byte_offset != std::string::npos && ia.byte_offset >= end) break;
    if (!ia.image || !ib.image || ia.byte_offset != ib.byte_offset || ia.byte_end != ib.byte_end ||
        ia.image->sha256 != ib.image->sha256 || ia.image->detail != ib.image->detail)
      return false;
  }
  // Ensure b does not inject an extra image before `end`.
  if (a.images.size() < b.images.size() && b.images[a.images.size()].byte_offset != std::string::npos &&
      b.images[a.images.size()].byte_offset < end)
    return false;
  return true;
}

const char* finish_name(int f) {
  switch (f) {
    case FLYX_FINISH_STOP: return "stop";
    case FLYX_FINISH_LENGTH: return "length";
    case FLYX_FINISH_CANCEL: return "cancel";
    default: return "error";
  }
}

static_assert(int(RequestRecord::Keyed::kOwn) == int(PrefixCache::Choice::Keyed::kOwn) &&
                  int(RequestRecord::Keyed::kAdopted) == int(PrefixCache::Choice::Keyed::kAdopted) &&
                  int(RequestRecord::Keyed::kOther) == int(PrefixCache::Choice::Keyed::kOther),
              "a record names the slot a keyed request ran in as the prefix cache does");

// What logs and telemetry show of a session key: its first 8 hex digits (the key is already a digest).
std::string key_tag(const std::string& key) { return key.substr(0, 8); }

std::vector<TelemetrySnapshot::Slot> session_slots(const PrefixCache& cache) {
  std::vector<TelemetrySnapshot::Slot> out;
  for (const auto& s : cache.slots())
    out.push_back({s.id, s.tokens, s.capacity, s.device_bytes, s.host_bytes, key_tag(s.key)});
  return out;
}

}  // namespace

// ---- Job -------------------------------------------------------------------------------------

bool Job::next(JobEvent* ev, int timeout_ms) {
  std::unique_lock<std::mutex> lock(mu_);
  if (!cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] { return !events_.empty(); })) return false;
  *ev = std::move(events_.front());
  events_.pop_front();
  return true;
}

bool Job::wait_start(JobEvent* ev, int timeout_ms) {
  std::unique_lock<std::mutex> lock(mu_);
  cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] { return started_ || !events_.empty(); });
  if (started_ || events_.empty()) return true;
  *ev = std::move(events_.front());  // a job that never started has one event, its error
  events_.pop_front();
  return false;
}

void Job::started() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    started_ = true;
  }
  cv_.notify_all();
}

bool Job::has_started() const {
  std::lock_guard<std::mutex> lock(mu_);
  return started_;
}

bool Job::wait_prompt_usage(flyx_usage* usage, int timeout_ms) {
  std::unique_lock<std::mutex> lock(mu_);
  if (!cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] { return prompt_tokens_ > 0 || finished(); }))
    return false;
  *usage = {};
  usage->prompt_tokens = prompt_tokens_;
  usage->reused_tokens = reused_tokens_;
  return true;
}

void Job::prompt_ready(int tokens, int reused) {
  {
    std::lock_guard<std::mutex> lock(mu_);
    prompt_tokens_ = tokens;
    reused_tokens_ = reused;
  }
  cv_.notify_all();
}

void Job::push(JobEvent ev) {
  if (ev.kind == JobEvent::kDone || ev.kind == JobEvent::kError) finished_.store(true);
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (ttft_ms_ < 0 && (ev.kind == JobEvent::kToolCallStart || ev.kind == JobEvent::kToolCall || !ev.token_ids.empty() ||
        (!ev.text.empty() && (ev.kind == JobEvent::kReasoning || ev.kind == JobEvent::kContent))))
      ttft_ms_ = os::now_ms() - arrived_at_;
    events_.push_back(std::move(ev));
  }
  cv_.notify_all();
}

void Job::cancel() {
  cancelled_.store(true);
  if (auto g = gate_.lock()) {
    std::lock_guard<std::mutex> lock(g->mu);
    if (g->sched) g->sched->cancel(this);
  }
}

// ---- Scheduler --------------------------------------------------------------------------------

struct Scheduler::Running {
  std::shared_ptr<Job> job;
  Session* session = nullptr;
  uint64_t assignment = 0;
  uint64_t started_oom_epoch = 0;
  std::string why;         // which session it got and why, for the log
  int telemetry_id = 0;    // 0: it never started running
  RequestRecord rec;
  PreparedRequest prepared;
  Engine::KvForecast growth;
  std::vector<TokenLogprobEntry> pending_lps;  // non-parser path: logprobs queued for the next kContent event
  ContentLogprobAligner lp_aligner;            // parser path: aligns content slices to raw token logprobs
  std::unique_ptr<Generation> gen;
};

Scheduler::Scheduler(const std::string& model, const EngineOptions& eo, const SchedulerOptions& o,
                     std::shared_ptr<Telemetry> telemetry)
    : model_(model), eo_(eo), opt_(o), telemetry_(std::move(telemetry)) {
  if (!opt_.disk_cache_dir.empty() && opt_.disk_cache_bytes > 0) {
    if (!store_.set_disk(opt_.disk_cache_dir, opt_.disk_cache_bytes, &load_error_)) return;
    if (store_.stale_freed() > 0)
      log::info("flyx: removed %s of snapshots in %s that ended flyx processes left behind",
                gb(store_.stale_freed()).c_str(), opt_.disk_cache_dir.c_str());
  }
  if (!file_.open(model, &load_error_, eo_.allow_path, eo_.shards) || !tok_.load(file_, &load_error_)) return;
  std::string chat_err;  // as Engine::load: only a template given at start-up must work
  EngineOptions env = eo_;
  apply_environment(&env);
  if (!chat_.load(file_, eo_.chat_template, &chat_err, env.chat_native) && !eo_.chat_template.empty()) {
    load_error_ = chat_err;
    return;
  }
  if (!load(&load_error_)) return;
  last_active_ = os::now_ms();
  thread_ = std::thread([this] { loop(); });
}

bool Scheduler::ok(std::string* err) const {
  if (thread_.joinable()) return true;  // Successful startup survives an idle unload.
  *err = load_error_;
  return false;
}

bool Scheduler::load(std::string* err) {
  const double t0 = os::now_ms();
  telemetry_->loading();
  auto e = std::make_unique<Engine>();
  const int wanted = opt_.max_sessions > 0 ? opt_.max_sessions : SchedulerOptions::kDefaultSessions;
  EngineOptions load_options = eo_;
  load_options.prepare_reply_vocab = true;
  if (store_.disk_enabled()) {
    // Disk-only caching still uses a pinned header and a bounded set of bounce buffers.
    const uint64_t staging = (SnapshotStore::kBounce + 1) * SnapshotStore::kPieceBytes;
    load_options.host_reserved += std::min(staging, UINT64_MAX - load_options.host_reserved);
  }
  if (!e->load(model_, load_options, err, opt_.max_sessions)) {
    telemetry_->unloaded();
    return false;
  }
  if (wanted > 1 && e->api()->kv_pool_usage) {
    e->set_running_kv_check([this] {
      // A full context beside today's pages need not cover two requests still growing. Repeat the
      // last admission with its actual session and the surviving peers, without adding another session.
      if (running_.size() < 2) return true;
      const auto& last = *running_.back();
      auto peers = running_forecasts();
      peers.pop_back();
      Engine::KvForecast next;
      return engine_->fits_shared_kv(request_kv_end(*engine_, last.prepared.gen), last.session, peers, &next,
                                     &last.session->plan());
    });
  }
  int full_context = std::min(wanted, e->sessions_that_fit());
  if (e->api()->kv_pool_usage && full_context > 1) {
    // A capacity estimate for telemetry, not a reservation. No pages are mapped by these walks.
    std::vector<Engine::KvForecast> full;
    Engine::KvForecast next;
    while (int(full.size()) < full_context &&
           e->fits_shared_kv(e->options().max_ctx, nullptr, full, &next))
      full.push_back(next);
    full_context = int(full.size());
  }
  const uint64_t credit = eo_.kv_ram < 0 ? store_.reserved() : 0;
  store_.set_budget(opt_.host_cache_bytes);
  {
    std::unique_lock<std::shared_mutex> lock(engine_mu_);
    max_sessions_ = wanted;
    full_context_sessions_ = full_context;
    const bool has_v = e->has_vision();
    has_vision_.store(has_v);
    vision_adapter_ = has_v ? e->model().vision_shared() : nullptr;
    engine_ = std::move(e);
    build_batch_cost();
    prefix_cache_ = std::make_unique<PrefixCache>(engine_.get(), max_sessions_, &store_, credit);
    ctx_ = engine_->options().max_ctx;
    load_s_ = (os::now_ms() - t0) / 1000;
    last_active_ = os::now_ms();
    unreserved_.clear();
    publish_model();  // the load's plan (its full-context sessions), before the reserved session's lease
  }
  log::info("flyx: up to %d resident sessions, %d at full context", wanted, full_context_sessions_);
  reserve_session();
  next_due_ = true;
  next_fits_.reset();
  consecutive_oom_ = 0;
  if (opt_.verbose || thread_.joinable())
    log::info("flyx: model loaded in %.2f s", (os::now_ms() - t0) / 1000);
  return true;
}

namespace {

// The loaded sessions' method with every K/V position and copy on the GPU, at the fewest positions whose device bytes
// reach `like`'s, or where those exceed `room`, the most that stay within it (seq_size grows with the positions:
// bisected): `like`'s GPU memory without its host part.
bool gpu_part_of(const Engine& engine, const plan::SessionPlan& like, uint64_t room, plan::SessionPlan* out,
                 std::string* err) {
  flyx_seq_layout layout = like.layout;
  layout.device_positions = INT32_MAX;
  layout.copy_host = 0;
  plan::SessionPlan reaching, within;
  for (int lo = 1, hi = like.layout.max_ctx; lo <= hi;) {
    layout.max_ctx = lo + (hi - lo) / 2;
    plan::SessionPlan p;
    if (!engine.session_plan(layout, &p, err)) return false;
    if (p.size.device >= like.size.device) {
      reaching = p;
      hi = layout.max_ctx - 1;
    } else {
      within = p;
      lo = layout.max_ctx + 1;
    }
  }
  *out = reaching.layout.max_ctx && reaching.size.device <= room ? reaching : within;
  if (!out->layout.max_ctx || out->size.device > room) *err = "not one position on the GPU in the room left";
  return out->layout.max_ctx && out->size.device <= room;
}

}  // namespace

void Scheduler::build_batch_cost() {
  batch_cost_.build(engine_->widths(), engine_->round_drafters(), engine_->round_ms(), engine_->lookup_widths(),
                    engine_->lookup_ms());
  batch_cost_epoch_ = engine_->round_prices_epoch();
}

// The GPU memory the load counted for the first request's session, taken with the load: a program that takes the GPU's
// memory after the load would otherwise leave that request no session.  Sized for a request with no max_tokens (the
// engine's default output limit: --max-tokens, the model's own, else to the context's end), which a chat request
// takes unless it names a shorter reply; a long context's host K/V is not pinned for it:
// - where that session keeps every K/V position and copy on the GPU, it is made now (PrefixCache::reserve), and the
//   first request runs in it, as does any request it is long enough for; one that needs more grows it;
// - where part of it would be host memory (K/V past the GPU's part, copies kept there), only its GPU memory is held,
//   in a session with every position on the GPU that no request runs in (PrefixCache::hold), given back as the first
//   request asks for its session, which is then made in that memory.
// The backend can refuse what the plan counted on: Windows' driver gives page-locked memory by the machine's free
// memory, which another program's build held in run 1 of v0.3.0's re-release (the 6.52 GB of host memory a 1M
// context's held session takes, refused while 7.17 GB were counted free).  The backend tries pages of its own at a fresh
// address itself where the device reads them (flyx_seq::host_arena_alloc); one still refused leaves the load with no
// session reserved, said plainly (a log line, ModelInfo::unreserved: the server's load lines and /v1/load notes), and
// the first request makes its own, which tries again then.
void Scheduler::reserve_session() {
  const plan::SessionPlan wanted = unbounded_session();
  const bool on_gpu = wanted.size.device_positions >= wanted.layout.max_ctx &&
                      std::min(wanted.layout.copy_host, wanted.size.copies) == 0;
  const double t0 = os::now_ms();
  std::string err;
  plan::SessionPlan part;
  const uint64_t room = engine_->ledger().budget() ? engine_->ledger().available() : UINT64_MAX;
  const Session* s = on_gpu                                             ? prefix_cache_->reserve(wanted, &err)
                     : gpu_part_of(*engine_, wanted, room, &part, &err) ? prefix_cache_->hold(part, &err)
                                                                        : nullptr;
  if (!s) {
    unreserved_ = err;
    log::warn("flyx: no session reserved at load (%s): the first request makes its own session, and is refused if "
              "this memory is refused again then",
              err.c_str());
    publish_model();
    return;
  }
  if (on_gpu) {
    log::info("flyx: a session reserved at load for the first request: %d tokens (a request with no max_tokens fits), "
              "%s of GPU memory and %s of host memory (%.0f ms); a request needing more grows it",
              s->capacity(), gb(s->bytes().device).c_str(), gb(s->bytes().host).c_str(), os::now_ms() - t0);
  } else {
    log::info("flyx: GPU memory held at load for the first request's session: %s (and %s of host memory, %.0f ms), "
              "the GPU part of the %d-token session a request with no max_tokens takes (%s on the GPU, %s in host "
              "memory), made in it when the first request comes",
              gb(s->bytes().device).c_str(), gb(s->bytes().host).c_str(), os::now_ms() - t0, wanted.layout.max_ctx,
              gb(wanted.size.device).c_str(), gb(wanted.size.host).c_str());
  }
  publish_memory(session_slots(*prefix_cache_));
}

plan::SessionPlan Scheduler::unbounded_session() const {
  if (max_sessions_ == 1) return engine_->full_session();
  GenerateRequest unbounded;
  unbounded.prompt = {0};
  return engine_->plan_for_capacity(request_capacity(*engine_, unbounded));
}

std::vector<Engine::KvForecast> Scheduler::running_forecasts() const {
  std::vector<Engine::KvForecast> out;
  for (const auto& task : running_) {
    out.push_back(task->growth);
    out.back().session_id = task->session->plan_session_id();
  }
  return out;
}

// What a new conversation takes besides its prompt's rows: page-locked memory for the snapshots of the one whose
// slot it gets (SnapshotStore::make_ready), or, where a slot is free, a session of its own with the device pages and
// checkpoints' memory of a short prompt and its decode rounds recorded (PrefixCache::reserve, Session::commit).  The
// session only where it takes nothing from anyone: memory no session and no parked conversation gives up for it, its
// K/V in pages that come with its tokens, and every layer's weights on the device beside it (elsewhere make_way
// weighs its room against theirs, for the request that wants it).
bool Scheduler::prepare_next() {
  constexpr int kPromptPositions = 256;  // a question behind a chat template's opening
  if (!next_due_ || !engine_ || !prefix_cache_) return false;
  // The first session with host K/V is measured where its request ends (HostKeepMonitor): nothing is made beside it
  // till then, or the measure would take it for the request's.  One that ended short of it is measured now.
  if (engine_->host_keep().pending()) {
    if (!running_.empty()) return false;
    engine_->host_keep().first_request_done(store_.reserved());
  }
  Session* const reserved = prefix_cache_->reserved();
  if (!next_fits_) {
    const bool made = reserved != nullptr;
    const plan::SessionPlan plan = unbounded_session();
    Engine::KvForecast next;
    next_fits_ = engine_->api()->kv_pool_usage && (made || prefix_cache_->has_room(plan)) &&
                 engine_->fits_shared_kv(kPromptPositions, reserved, running_forecasts(), &next, &plan, {{}, !made}) &&
                 next.holds_layers && next.pages.ram_bytes == 0;
    std::string err;
    if (*next_fits_ && !made) {
      next_fits_ = prefix_cache_->reserve(plan, &err) != nullptr;
      publish_memory(session_slots(*prefix_cache_));
    }
    return true;
  }
  prefix_cache_->refresh_cache_budget();
  if (store_.make_ready(engine_->api(), *next_fits_ ? SnapshotStore::kReady : SnapshotStore::kReadyToPark)) return true;
  next_due_ = *next_fits_ && reserved && reserved->commit(kPromptPositions, Session::kFirstCheckpoints);
  return next_due_;
}

void Scheduler::publish_model() {
  ModelInfo m;
  m.device = engine_->device().name;
  m.backend = engine_->backend_name();
  m.drafter = engine_->drafter();
  m.draft_weights = engine_->draft_weights();
  m.workload_text = engine_->workload_text();
  const plan::ReportedObjective objective = plan::reported_objective(engine_->options().workload);
  m.workload = plan::workload_kind_name(objective.kind);
  m.first_output_weight = objective.first_output_weight;
  m.chat_format = chat_.format();
  m.chat_ok = chat_.ok();
  m.chat_native = chat_.native();
  m.vision = engine_->has_vision();
  if (m.vision) {
    m.vision_device = engine_->options().vision_device;
    m.vision_quant = engine_->options().vision_quant;
    m.vision_max_tokens = engine_->options().vision_max_tokens;
  }
  m.memory = engine_->memory_report();
  m.width = engine_->width();
  m.max_ctx = max_ctx();
  m.max_sessions = max_sessions_;
  m.full_context_sessions = full_context_sessions_;
  m.ledger_budget = engine_->ledger().budget();
  m.device_reserve = engine_->budget().device_reserve;
  m.host_keep_profile = engine_->host_keep_profile();
  m.load_s = load_s_;
  m.unreserved = unreserved_;
  m.ctx_limit = engine_->budget().ctx_limit;
  m.wanted_ctx = engine_->wanted_ctx();
  m.kv_gpu_tokens = std::max(0, std::min(engine_->budget().layout.device_positions, m.max_ctx));
  m.ctx_short = engine_->ctx_short();
  m.sessions_room = engine_->budget().sessions_room;
  m.host_budget = engine_->host_budget();
  m.held = engine_->budget().held;
  telemetry_->loaded(m, engine_->ledger().used(), host_held());
}

uint64_t Scheduler::host_held() const { return engine_->host_weight_bytes() + engine_->host_in_use(); }

void Scheduler::publish_memory(std::vector<TelemetrySnapshot::Slot> sessions) {
  telemetry_->memory(engine_->ledger().used(), engine_->host_mapped_in_use(), host_held(), std::move(sessions));
}

void Scheduler::unload() {
  {
    std::unique_lock<std::shared_mutex> lock(engine_mu_);
    if (prefix_cache_) prefix_cache_->clear();  // the conversations' checkpoints stay in host memory for the next load
    prefix_cache_.reset();
    store_.own_memory();  // in memory of its own: the backend's goes with the engine
    engine_.reset();
    telemetry_->unloaded();
  }
  next_due_ = false;
  next_fits_.reset();
}

void Scheduler::telemetry(TelemetrySnapshot* out, flyx_device_stats* device, bool* device_ok) const {
  const int waiting = queued();  // unload takes engine_mu_ with mu_ held
  std::shared_lock<std::shared_mutex> lock(engine_mu_);
  telemetry_->snapshot(out);
  out->queued = waiting;
  *device_ok = engine_ && engine_->device_stats(device);
}

void Scheduler::cancel_all_locked(bool closing) {
  for (auto& j : queue_) {
    if (!j->cancelled_.exchange(true) && closing) j->closed_.store(true);
  }
  for (auto& r : running_) {
    if (!r->job->cancelled_.exchange(true) && closing) r->job->closed_.store(true);
    r->session->cancel();
  }
}

Scheduler::~Scheduler() {
  {
    std::lock_guard<std::mutex> glock(gate_->mu);
    gate_->sched = nullptr;
  }
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
    cancel_all_locked();
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
  if (opt_.verbose && shared_rounds_ > 0)
    log::info("flyx: %ld batches of several sessions' rounds given the backend in one call (launch_batch), %ld of "
              "them refused (their sessions' rounds then went out one at a time); %ld launches of such batches, %ld of "
              "them with no round in flight behind them (the host's turn: %.2f ms)",
              shared_rounds_, refused_rounds_, launches_, alone_launches_, turn_.ms());
  telemetry_->unloaded();  // its model's sessions and memory go with it; the server's telemetry counts on
}

void Scheduler::close() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    closed_ = true;
    cancel_all_locked(/*closing=*/true);
    admit_due_ = true;
  }
  cv_.notify_all();
}

int Scheduler::queued() const {
  std::lock_guard<std::mutex> lock(mu_);
  return static_cast<int>(queue_.size());
}

void Scheduler::cancel(Job* job) {
  job->cancelled_.store(true);
  {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& r : running_)
      if (r->job.get() == job) r->session->cancel();
    admit_due_ = true;  // a queued job: its error goes out at the next look
  }
  cv_.notify_all();
}

int Scheduler::count_tokens(const Request& in, std::string* err) {
  RenderedChat rc;
  if (!render_request(chat_, tok_, in, &rc, err, false)) return -1;
  const std::vector<int32_t> base = tok_.encode(rc.text, &rc.literal);
  int total = static_cast<int>(base.size());
  if (!rc.images.empty()) {
    std::shared_ptr<const interfaces::VisionAdapter> va;
    int budget_ctx = max_ctx();
    int vmax = eo_.vision_max_tokens;
    {
      std::shared_lock<std::shared_mutex> lock(engine_mu_);
      va = vision_adapter_;
      if (engine_) {
        budget_ctx = engine_->options().max_ctx;
        vmax = engine_->options().vision_max_tokens;
      }
    }
    if (!va) {
      *err = "this model has no vision encoder loaded (pass --mmproj <mmproj.gguf>)";
      return -1;
    }
    bool exact_offsets = true;
    for (const auto& ri : rc.images)
      if (ri.byte_offset == std::string::npos || ri.byte_end == std::string::npos || ri.byte_end < ri.byte_offset ||
          ri.byte_end > rc.text.size())
        exact_offsets = false;
    if (!exact_offsets) {
      const int32_t ph = va->placeholder_token();
      size_t found = 0;
      for (int32_t id : base)
        if (id == ph) ++found;
      if (found != rc.images.size()) {
        *err = "chat template emitted " + std::to_string(found) + " image placeholders for " +
               std::to_string(rc.images.size()) + " images";
        return -1;
      }
    }
    for (const auto& ri : rc.images) {
      if (!ri.image) return *err = "missing image data in multimodal message", -1;
      interfaces::RgbImage rgb;
      if (!vision::decode_image_bytes(ri.image->bytes.data(), ri.image->bytes.size(), &rgb, err)) return -1;
      const int budget = Engine::image_token_budget_for(budget_ctx, vmax, va->max_tokens(), ri.image->detail);
      interfaces::PreparedMedia pm;
      if (!va->preprocess(rgb, budget, &pm, err)) return -1;
      total += static_cast<int>(pm.tokens.size()) - 1;  // replaces the single placeholder token
    }
  }
  return total;
}

std::shared_ptr<Job> Scheduler::submit(Request in, std::string* err, int* status, double arrived_at) {
  if (arrived_at < 0) arrived_at = os::now_ms();
  auto job = std::make_shared<Job>();
  job->arrived_at_ = arrived_at;
  job->gate_ = gate_;
  if (!render_request(chat_, tok_, in, &job->prompt_, err)) {
    *status = 400;
    return nullptr;
  }
  // PrefixCache routes slots by decoded prompt text (matching Session::history_text_); keep render_request()
  // unchanged for callers passing token IDs directly, and populate the routing text for Scheduler here.
  if (!in.chat && !in.tokens.empty() && job->prompt_.text.empty()) {
    job->prompt_.text = tok_.decode(in.tokens);
    job->prompt_.conversation_end = job->prompt_.text.size();
  }
  job->in_ = std::move(in);
  job->objective_ = plan::reply_objective(eo_.workload, job->in_.gen.workload, job->in_.gen.streams,
                                          job->in_.shows_output());
  const bool is_capture = job->in_.capture.has_value();
  const bool is_score = job->in_.score.has_value();
  const bool prewarm = job->in_.gen.prefill_only && !is_capture && !is_score;
  // The reply's grammar, compiled on the caller, outside the thread serving other requests' rounds.  Whether a reply
  // has one is its format's to say (tools, a JSON answer, thinking switched off where only a grammar keeps it out):
  // warm_request asks it, and compiles nothing for a reply that has none.
  auto warm = [&] {
    std::shared_lock<std::shared_mutex> lock(engine_mu_);
    return engine_ ? warm_request(*engine_, job->in_, job->prompt_) : GrammarWarmup{};
  };
  if (!prewarm && !is_capture && !is_score) job->grammar_warmup_ = warm();
  job->queued_at_ = os::now_ms();
  {
    std::unique_lock<std::mutex> lock(mu_);
    // A request the server cannot take now (503): the log says why, as the client's error does, written outside mu_.
    const auto unavailable = [&](std::string why) {
      lock.unlock();
      log::warn("flyx: %s refused: %s", job->in_.label.c_str(), why.c_str());
      *err = std::move(why);
      *status = 503;
      return nullptr;
    };
    if (!device_failure_.empty()) return unavailable(device_failure_);
    if (closed_) return unavailable("the server is changing models");
    if (static_cast<int>(queue_.size()) >= opt_.queue_limit)
      return unavailable("server busy: " + std::to_string(queue_.size()) + " requests waiting");
    // The same conversation again (a retry, or a follow-up sent without
    // waiting for the reply): the older request's output is no longer wanted.
    // Where the template gives the end of the conversation, compare up to it. A template with a variable
    // generation prompt may not give that boundary: compare the actual turns in the same template context.
    auto same = [&](const std::shared_ptr<Job>& other) {
      const Request& a = other->in_;
      const Request& b = job->in_;
      // Activation capture and scoring jobs never cancel or get cancelled by other jobs.
      if (a.capture.has_value() || b.capture.has_value() || a.score.has_value() || b.score.has_value()) return false;
      const bool identified = !a.conversation_id.empty() && !b.conversation_id.empty();
      if (identified && a.conversation_id != b.conversation_id) return false;
      if (b.gen.prefill_only && !a.gen.prefill_only) return false;
      // A raw prompt is the caller's own text: its bytes say nothing of who sent it, so two clients whose prompts
      // are the same, or one of which extends the other's, sent two requests.  Without a shared conversation id a
      // raw prompt replaces only a raw prewarm (no reply anyone waits for; it takes over the prewarm's work), and
      // neither replaces nor is replaced by a chat request.
      if ((!a.chat || !b.chat) && !identified && (a.chat != b.chat || !a.gen.prefill_only)) return false;
      if (const size_t end = other->prompt_.conversation_end)
        return job->prompt_.text.compare(0, end, other->prompt_.text, 0, end) == 0 &&
               same_rendered_images_prefix(other->prompt_, job->prompt_, end);
      return a.chat && b.chat && a.messages.size() <= b.messages.size() && a.tools == b.tools &&
             a.chat_options.enable_thinking == b.chat_options.enable_thinking &&
             a.chat_options.add_generation_prompt == b.chat_options.add_generation_prompt &&
             a.chat_options.kwargs == b.chat_options.kwargs &&
             same_chat_messages(a.messages, std::span(b.messages).first(a.messages.size()));
    };
    auto replace = [&](const std::shared_ptr<Job>& other) {
      if (other->cancelled_.load() || !same(other)) return false;
      if (other->cancelled_.exchange(true)) return false;  // a disconnect can cancel outside mu_ during the comparison
      other->superseded_.store(true);
      return true;
    };
    for (auto& r : running_)
      if (replace(r->job)) {
        r->session->cancel();
        if (r->job->in_.gen.prefill_only) job->resume_assignment_ = r->assignment;
        if (opt_.verbose)
          log::info("flyx: a new request for the same conversation cancels the running one");
      }
    for (auto& q : queue_)
      if (replace(q) && !job->resume_assignment_) job->resume_assignment_ = q->resume_assignment_;
    queue_.push_back(job);
    admit_due_ = true;
  }
  cv_.notify_all();
  // A prompt prewarm needs no reply grammar itself. Compile for its next turn while its prompt is running.
  if (prewarm) warm();
  return job;
}

double Scheduler::queued_weight(const Job* but) const {
  double weight = 0.0;
  for (const auto& job : queue_)
    if (job.get() != but) weight += plan::queued_weight(job->objective_);
  return weight;
}

void Scheduler::loop() {
  std::unique_lock<std::mutex> lock(mu_);
  while (true) {
    if (running_.empty()) rounds_at_ = 0;
    if (running_.empty() && next_due_ && queue_.empty() && !stop_) {
      lock.unlock();
      prepare_next();
      lock.lock();
      continue;
    }
    if (running_.empty()) {
      // Nothing runs: wait for the queue or the sessions to change (admit_due_: a job added or cancelled, a session
      // freed), else a second for the queue's time limits.  Woken by a queue that only held a job waiting, the thread
      // spun: admit() retried it at once, a core at 100% with the GPU idle.
      cv_.wait_for(lock, std::chrono::seconds(1), [&] { return stop_ || (admit_due_ && !queue_.empty()); });
      if (stop_) break;
      if (queue_.empty()) {
        admit_due_ = false;  // a session freed with nothing queued: nothing to admit
        const double idle = os::now_ms() - last_active_;
        // The sessions, and the GPU memory the load held for the first request's session (in no slot).
        if (opt_.idle_unload_ms > 0 && prefix_cache_ && (prefix_cache_->size() > 0 || prefix_cache_->holds()) &&
            idle > opt_.idle_unload_ms) {
          const uint64_t before = engine_->ledger().used();
          prefix_cache_->clear();
          publish_memory({});
          log::info("flyx: idle for %d s: sessions freed (%s)", opt_.idle_unload_ms / 1000,
                    gb(before - engine_->ledger().used()).c_str());
        }
        if (opt_.keep_alive_ms > 0 && engine_ && idle > opt_.keep_alive_ms) {
          const uint64_t before = engine_->ledger().used();
          unload();
          log::info("flyx: idle for %d s: model unloaded (%s of GPU memory freed)",
                    opt_.keep_alive_ms / 1000, gb(before).c_str());
        }
        continue;
      }
    }
    // Queued requests start when the queue or the sessions in use changed, and
    // now and then for the ones that have waited too long.  Shutting down:
    // nothing new starts; the running requests were cancelled and end at
    // their next step.
    if (!stop_ && (admit_due_ || os::now_ms() - admitted_at_ > 1000)) admit(lock);
    if (running_.empty()) continue;
    // Those a running request's layout move would hold up: none that admit() just started.
    engine_->unified_planner().requests_queued(queued_weight());

    lock.unlock();
    advance_all();
    // The sessions decoding together until the next step ends: a request admitted meanwhile is in its prompt.
    int decoding = 0;
    for (const auto& r : running_) decoding += r->gen->in_rounds();
    engine_->unified_planner().sessions_decoding(os::now_ms(), decoding);
    lock.lock();
    std::vector<std::unique_ptr<Running>> over;
    for (size_t i = 0; i < running_.size();) {
      if (running_[i]->gen->done()) {
        over.push_back(std::move(running_[i]));
        running_.erase(running_.begin() + static_cast<std::ptrdiff_t>(i));
      } else {
        ++i;
      }
    }
    if (over.empty()) continue;
    // Finish clean completions before failures in the same tick so their sessions clear in_use() and reset
    // consecutive_oom_ before any sibling OOM item runs reclaim.
    std::stable_partition(over.begin(), over.end(), [](const auto& r) { return !r->gen->failed(); });
    lock.unlock();
    for (auto& r : over) finish(*r);
    over.clear();  // their sessions are free again
    lock.lock();
    admit_due_ = true;
    last_active_ = os::now_ms();
  }
  for (auto& j : queue_) {
    JobEvent ev{JobEvent::kError, "server shutting down", {}, {}, 0};
    ev.unavailable = true;
    j->push(std::move(ev));
  }
  queue_.clear();
}

void Scheduler::admit(std::unique_lock<std::mutex>& lock) {
  admit_due_ = false;
  admitted_at_ = os::now_ms();
  // In queue order.  A job whose session is running another request stays
  // where it is and does not hold up the ones behind it.  Only this thread
  // takes jobs out of the queue, so an index stays good while mu_ is released.
  bool waiting_for_bytes = false;
  // A job out of the queue before it starts: its error (or cancellation) goes out, recorded as such.
  auto refuse = [&](size_t at, const std::shared_ptr<Job>& job, const std::string& reason, bool cancelled,
                    double waited_ms) {
    queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(at));
    if (!cancelled) {
      lock.unlock();  // the log written outside mu_, which submit and the rounds wait on
      log::warn("flyx: %s refused after %.0f ms in the queue: %s", job->in_.label.c_str(), waited_ms, reason.c_str());
      lock.lock();
    }
    RequestRecord rec;
    rec.label = job->in_.label;
    rec.response_id = job->in_.response_id;
    rec.finished_at = os::unix_seconds();
    rec.queue_ms = waited_ms;
    rec.status = cancelled ? "cancelled" : "error";
    rec.superseded = cancelled && job->superseded_.load();
    if (!cancelled) rec.error = reason;
    JobEvent refused{JobEvent::kError, reason, {}, {}, 0};
    refused.superseded = rec.superseded;
    refused.unavailable = !cancelled || job->closed_.load();
    telemetry_->finish(0, std::move(rec));
    job->push(std::move(refused));
  };
  for (size_t i = 0; i < queue_.size();) {
    std::shared_ptr<Job> job = queue_[i];
    const bool cancelled = job->cancelled_.load();
    const double waited_ms = os::now_ms() - job->queued_at_;
    const bool device_failed = !device_failure_.empty();
    if (cancelled || device_failed || waited_ms > opt_.queue_timeout_ms) {
      // A time limit says what the job waited for (it waited without a thread turning: loop()).
      const bool closed_after_failure = device_failed && job->closed_.load();
      const std::string reason = closed_after_failure  ? device_failure_
                                 : job->closed_.load() ? "the server is changing models"
                                 : cancelled           ? "cancelled"
                                 : device_failed       ? device_failure_
                                 : job->waits_for_.empty()
                                     ? "timed out waiting in the queue"
                                     : "timed out waiting in the queue for " + job->waits_for_;
      refuse(i, job, reason, cancelled && !closed_after_failure, waited_ms);
      continue;
    }
    if (waiting_for_bytes || static_cast<int>(running_.size()) >= max_sessions_) {
      ++i;  // no slot to start this job, but later cancellations do not need one
      continue;
    }
    const double queued = queued_weight(job.get());
    lock.unlock();
    std::unique_ptr<Running> r;
    const Start how = start(job, queued, &r);
    lock.lock();
    if (how == Start::kPressure && running_.empty()) {
      // No request runs, so none will free memory: the sessions at rest were counted as its room
      // (PrefixCache::acquire) and still the device or host memory is short.  Refused now, not left to its time
      // limit (it waited 600 s for room nothing would give).
      refuse(i, job,
             "not enough memory for this request's session, and no running request would free any (" + job->waits_for_ +
                 ")",
             false, os::now_ms() - job->queued_at_);
      continue;
    }
    if (how == Start::kWaits || how == Start::kPressure) {
      // A busy history blocks only its continuations. Once a request needs memory,
      // younger jobs cannot claim the bytes it is waiting for. Still service cancellation and expiry.
      waiting_for_bytes =
          how == Start::kPressure && (!job->in_.gen.prefill_only || job->in_.capture.has_value() || job->in_.score.has_value());
      if (stop_) return;
      ++i;
      continue;
    }
    queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(i));
    if (how == Start::kRunning) {
      if (r->job->cancelled_.load()) r->session->cancel();
      running_.push_back(std::move(r));
    }
    if (stop_) return;
  }
}

std::string Scheduler::latch_device_failure(const std::string& reason) {
  std::string latched;
  bool newly_latched = false;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (device_failure_.empty()) {
      device_failure_ = reason;
      admit_due_ = true;
      newly_latched = true;
    }
    latched = device_failure_;
  }
  if (newly_latched) log::error("flyx: %s", latched.c_str());
  return latched;
}

void Scheduler::notify_device_failure() {
  if (device_failure_notified_) return;
  std::string latched;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (device_failure_.empty()) return;
    latched = device_failure_;
  }
  device_failure_notified_ = true;
  if (opt_.on_device_failure) opt_.on_device_failure(latched);
}

void Scheduler::failed(Running& r, JobEvent ev) {
  // A lost device fails this request and every later one the same way: say so, once, and refuse the
  // rest (submit, admit) rather than let each fail on its own.
  std::string why;
  if (engine_ && engine_->device_failed(&why)) {
    ev.text = latch_device_failure(why);
    ev.unavailable = true;
  }
  r.rec.finished_at = os::unix_seconds();
  r.rec.ttft_ms = r.job->ttft_ms_;
  r.rec.status = "error";
  r.rec.error = ev.text;
  telemetry_->finish(r.telemetry_id, r.rec);
  r.job->push(std::move(ev));
  notify_device_failure();
}

void Scheduler::forward(Job& job, std::vector<OutputEvent> events, ContentLogprobAligner* aligner) {
  for (size_t idx = 0; idx < events.size(); ++idx) {
    auto& e = events[idx];
    JobEvent je{};
    switch (e.kind) {
      case OutputEvent::kReasoning: je.kind = JobEvent::kReasoning; break;
      case OutputEvent::kContent: je.kind = JobEvent::kContent; break;
      case OutputEvent::kToolCallStart: je.kind = JobEvent::kToolCallStart; break;
      case OutputEvent::kToolCallDelta: je.kind = JobEvent::kToolCallDelta; break;
      case OutputEvent::kToolCall: je.kind = JobEvent::kToolCall; break;
    }
    if (aligner) {
      if (e.kind == OutputEvent::kContent) {
        je.logprobs = aligner->match_slice(e.text, /*collect=*/true);
      } else if (e.kind == OutputEvent::kReasoning) {
        (void)aligner->match_slice(e.text, /*collect=*/false);
      } else if (e.kind == OutputEvent::kToolCallDelta) {
        if (!e.text.empty()) (void)aligner->match_slice(e.text, /*collect=*/false);
      } else if (e.kind == OutputEvent::kToolCallStart) {
        if (!e.call.name.empty()) (void)aligner->match_slice(e.call.name, /*collect=*/false);
      } else if (e.kind == OutputEvent::kToolCall) {
        std::string_view next_slice;
        for (size_t j = idx + 1; j < events.size(); ++j) {
          if ((events[j].kind == OutputEvent::kContent || events[j].kind == OutputEvent::kReasoning) &&
              !events[j].text.empty()) {
            next_slice = events[j].text;
            break;
          }
        }
        if (next_slice.empty()) aligner->skip_to_end();
        else aligner->skip_before_tail(next_slice);
      }
    }
    je.text = std::move(e.text);
    je.call = std::move(e.call);
    job.push(std::move(je));
  }
}

void Scheduler::make_way(const GenerateRequest& gen, const plan::ReplyObjective& objective, double queued, int end,
                         const Session* history, const std::vector<Engine::KvForecast>& active,
                         const plan::SessionPlan& plan, Engine::KvForecast* growth, PrefixCache::Choice* choice) {
  std::vector<uint64_t> ids;
  const Session* runs_in = nullptr;
  const SnapshotStore::Entry* restore = nullptr;
  int stored = 0;  // the prompt's rows in the store
  std::vector<Engine::KvForecast> without;
  std::vector<plan::IdleStateQuote> quotes;  // with the first so many parked
  const plan::IdleChoice c = engine_->unified_planner().idle_states_to_park(
      {.holds_layers = growth->holds_layers,
       .sessions = max_sessions_,
       .reply_tokens = end - int(gen.prompt.size()),
       .round_ms = growth->round_ms,
       .prompt = growth->prompt,
       .objective = objective,
       .queued = queued},
      [&]() -> std::optional<std::vector<plan::StateRoundTrip>> {
        std::vector<plan::StateRoundTrip> trips;
        for (const Session* s : prefix_cache_->at_rest(history)) {
          auto trip = s->round_trip(store_, growth->prompt.row_ms);
          if (!trip) {
            if (trips.empty()) return std::nullopt;
            break;
          }
          trip->rank = prefix_cache_->rank_beside(s, *choice);
          ids.push_back(s->plan_session_id());
          trips.push_back(*trip);
        }
        runs_in = history ? history : prefix_cache_->reserved();
        restore = prefix_cache_->stored(gen.prompt, gen.media_spans);
        stored = restore ? int(restore->prefix.size()) : 0;
        without.resize(ids.size() + 1);
        quotes.resize(ids.size() + 1);
        quotes[0].prompt_rows = int(gen.prompt.size()) -
                                std::max(stored, history ? history->resumes_at(gen.prompt, gen.media_spans) : 0);
        return trips;
      },
      [&](size_t gone) -> std::optional<plan::IdleStateQuote> {
        const SessionChange change{{ids.begin(), ids.begin() + gone}, prefix_cache_->makes_one(history, gone)};
        if (!engine_->fits_shared_kv(end, runs_in, active, &without[gone], &plan, change, gen.prefill_chunk_override))
          return std::nullopt;
        const Session* const place = prefix_cache_->taken_over(gone, history, plan.layout.max_ctx, *choice);
        const int shared = place ? std::max(0, place->resumes_at(gen.prompt, gen.media_spans) - stored) : 0;
        return quotes[gone] = {.round_ms = without[gone].round_ms,
                               .prompt = without[gone].prompt,
                               .prompt_rows = quotes[0].prompt_rows - shared,
                               .shared_rows = shared};
      });
  const size_t n = c.parking.park;
  if (c.at_rest > 0 && engine_->options().verbose)
    log::info("flyx: %zu of %zu conversations at rest leave the device: %.1f ms saved over %d prompt rows (%d more "
              "in the session it takes over) and %.1f rounds and %.1f ms over later requests, against %.1f for their "
              "way out (x%.4g) and back (x%.4g, by the chance that they return, %.2f for the first)",
              n, c.at_rest, c.parking.saved_ms, quotes[n].prompt_rows, quotes[n].shared_rows, c.rounds.all,
              c.parking.later_ms, c.parking.cost_ms, c.weights.now, c.weights.later, c.return_chance);
  if (!n) return;
  *growth = without[n];
  prefix_cache_->make_way(n, history, plan.layout.max_ctx, choice, restore);
}

Scheduler::Start Scheduler::start(const std::shared_ptr<Job>& job, double queued, std::unique_ptr<Running>* out) {
  const Request& in = job->in_;
  auto r = std::make_unique<Running>();
  r->job = job;
  r->rec.label = in.label;
  r->rec.response_id = in.response_id;
  r->rec.queue_ms = os::now_ms() - job->queued_at_;
  std::string err;
  if (!engine_) {  // unloaded while idle: load again
    if (!load(&err)) return failed(*r, "loading the model: " + err), Start::kOver;
  }
  PrefixCache::Choice choice;
  Session* history = prefix_cache_->history(job->prompt_, &choice, job->resume_assignment_, in.session_key);
  if (choice.busy) return job->waits_for_ = "its conversation's session, busy with another request", Start::kWaits;
  plan::SessionPlan plan;
  if (job->pending_) {
    r->prepared = std::move(job->pending_->request);
    plan = job->pending_->placement;
    job->pending_.reset();
  } else {
    Session empty(engine_.get());
    empty.set_store(&store_);
    if (!prepare_request(*engine_, history ? *history : empty, in, job->prompt_, &r->prepared, &err)) {
      JobEvent ev{JobEvent::kError, err, {}, {}, 0};
      ev.invalid_request = r->prepared.invalid;
      return failed(*r, std::move(ev)), Start::kOver;
    }
    // Count both lookups once, even when this prepared request waits for a slot.
    r->prepared.grammar_ms += job->grammar_warmup_.ms;
    r->prepared.grammar_cached &= job->grammar_warmup_.cached;
  }
  GenerateRequest& gen = r->prepared.gen;
  choice.prepares = !gen.shows_output();
  // A prompt the context cannot take is the request's error, told before anything runs (the generation would find the
  // same), with the numbers a client needs to shorten it.
  const int max_ctx = engine_->options().max_ctx;
  if (gen.prompt.size() > size_t(std::max(0, prompt_limit(max_ctx)))) {
    JobEvent ev{JobEvent::kError, prompt_too_long(gen.prompt.size(), max_ctx), {}, {}, 0};
    ev.prompt_tokens = int(std::min<size_t>(gen.prompt.size(), INT32_MAX));
    ev.prompt_limit = prompt_limit(max_ctx);
    log::warn("flyx: %s refused: %s", in.label.c_str(), ev.text.c_str());
    return failed(*r, std::move(ev)), Start::kOver;
  }
  if (!plan.layout.max_ctx) {
    int needed = request_capacity(*engine_, gen);
    if (history && needed > history->capacity()) {
      const int growth = int(std::min<int64_t>(max_ctx, int64_t(history->capacity()) * 2));
      needed = std::max(needed, growth);
    }
    plan = max_sessions_ == 1 ? engine_->full_session() : engine_->plan_for_capacity(needed);
  }
  if (max_sessions_ > 1 && engine_->api()->kv_pool_usage) {
    const std::vector<Engine::KvForecast> active = running_forecasts();
    // The sequence capacity includes promotion tiers and guard rows. Only the
    // logical end drives page demand. The planner adds its verification guard once.
    const int end = request_kv_end(*engine_, gen);
    // A new conversation takes the session made ahead, whose pages are its own then.
    while (!engine_->fits_shared_kv(end, history ? history : prefix_cache_->reserved(), active, &r->growth, &plan,
                                    {{}, prefix_cache_->makes_one(history)}, gen.prefill_chunk_override)) {
      if (prefix_cache_->release_idle_prefix(history, prefix_cache_->stored(gen.prompt, gen.media_spans))) continue;
      // Admission holds no pages. Existing requests can finish and wake the queue; admit()
      // refuses immediately when nobody can free space.
      job->pending_ = std::make_unique<Job::Pending>(Job::Pending{std::move(r->prepared), plan});
      job->waits_for_ = "shared KV pages for the requested context";
      return Start::kPressure;
    }
    make_way(gen, job->objective_, queued, end, history, active, plan, &r->growth, &choice);
  }
  Session* s = prefix_cache_->acquire(plan, gen.prompt, gen.media_spans, &choice, &err);
  if (!s) {
    publish_memory(session_slots(*prefix_cache_));
    if (choice.busy || choice.pressure) {
      job->pending_ = std::make_unique<Job::Pending>(Job::Pending{std::move(r->prepared), plan});
      if (choice.pressure) {
        char text[200];
        std::snprintf(text, sizeof text,
                      "room for its session: it needs %.2f GB of GPU memory and %.2f GB of host memory, %.2f GB and "
                      "%.2f GB to be had with every session at rest released",
                      choice.need_device / 1e9, choice.need_host / 1e9, choice.room_device / 1e9, choice.room_host / 1e9);
        job->waits_for_ = text;
      } else {
        job->waits_for_ = "its conversation's session, busy with another request";
      }
      return choice.pressure ? Start::kPressure : Start::kWaits;
    }
    JobEvent ev{JobEvent::kError, "no session: " + err, {}, {}, 0};
    // Memory the backend refused though the admission had room for it: the machine's state now (another program's
    // memory, or the driver's hold on this process after a shortage), a request to send again (503), as the queue's
    // other cannot-serve-now answers.
    ev.unavailable = choice.refused_memory;
    if (choice.refused_memory) ev.text = handle_oom(nullptr, oom_reclaim_epoch_, ev.text);
    log::warn("flyx: %s refused: %s", in.label.c_str(), ev.text.c_str());
    return failed(*r, std::move(ev)), Start::kOver;
  }
  engine_->unified_planner().request_admitted(choice.came_for, choice.ranked, queued, choice.goes_on);
  next_due_ |= !history;
  next_fits_.reset();  // the running requests changed
  r->session = s;
  r->assignment = choice.assignment;
  r->started_oom_epoch = oom_reclaim_epoch_;
  r->rec.session = choice.id;
  r->why = std::move(choice.reason);
  if (!in.session_key.empty()) {
    r->rec.session_key = key_tag(in.session_key);
    r->rec.keyed = static_cast<RequestRecord::Keyed>(choice.keyed);
    static const char* const kKeyed[] = {"", "its own slot", "another key's whole history", "another slot"};
    r->why += "; session key " + r->rec.session_key + ": " + kKeyed[int(choice.keyed)];
  }
  if (!r->prepared.unconstrained.empty())
    log::warn("flyx: %s: %s; tool calls are not constrained", in.label.c_str(),
              r->prepared.unconstrained.c_str());
  gen.park_previous = choice.park;
  if (max_sessions_ > 1) {
    const auto after = std::upper_bound(gen.cache_prefixes.begin(), gen.cache_prefixes.end(), gen.system_end);
    if (after != gen.cache_prefixes.begin()) gen.share_system_prefix = *(after - 1);
  }
  gen.cancel = &job->cancelled_;
  r->rec.prompt_tokens = static_cast<int>(gen.prompt.size());
  const int id = r->telemetry_id = telemetry_->start(in.label, r->rec.session, r->rec.prompt_tokens, gen.max_new_tokens,
                                                    in.response_id);
  // The session taken holds its device memory from now: monitors count it as flyx's, not another program's.
  publish_memory(session_slots(*prefix_cache_));
  gen.on_prefill = [this, id, job, first = true](int done, int total) mutable {
    if (first) {
      job->prompt_ready(total, done);  // the first progress update counts the tokens the session reused
      first = false;
    }
    telemetry_->prefill(id, done, total);
  };
  gen.on_round = [this, id](int drafted, int accepted) { telemetry_->round(id, drafted, accepted); };
  Running* self = r.get();
  if (gen.logprobs) {
    gen.on_logprobs = [this, self](std::string_view text, const int32_t* toks, const flyx_token_logprob* lps, int n) {
      if (self->prepared.parser) {
        self->lp_aligner.feed(tok_, text, toks, lps, n);
      } else if (toks && lps && n > 0) {
        self->pending_lps.reserve(self->pending_lps.size() + size_t(n));
        for (int i = 0; i < n; ++i) self->pending_lps.push_back({toks[i], lps[i]});
      }
    };
  }
  TextSink sink = [this, self](std::string_view text, const int32_t* tokens, int n) {
    if (n > 0) telemetry_->tokens(self->telemetry_id, n);
    if (self->prepared.parser) {
      forward(*self->job, self->prepared.parser->feed(text),
              self->prepared.gen.logprobs ? &self->lp_aligner : nullptr);
    } else if (!text.empty() || !self->pending_lps.empty() || (self->prepared.gen.stream_token_ids && n > 0)) {
      JobEvent je{JobEvent::kContent, std::string(text), {}, {}, 0};
      if (self->prepared.gen.stream_token_ids && n > 0) je.token_ids.assign(tokens, tokens + n);
      je.logprobs = std::move(self->pending_lps);
      self->pending_lps.clear();
      self->job->push(std::move(je));
    }
    return !self->job->cancelled_.load();
  };
  gen.shown = [self] { return self->job->ttft_ms_ >= 0; };
  r->gen = std::make_unique<Generation>(s, gen, job->objective_, std::move(sink));
  job->started();
  *out = std::move(r);
  return Start::kRunning;
}

// Beside the rounds in flight: steps of prepare_next as the planner paces them (UnifiedPlanner::
// host_steps_beside_rounds, host_step_ended), on this thread's clock.
void Scheduler::prepare_beside_rounds() {
  const plan::UnifiedPlanner& planner = engine_->unified_planner();
  const double begun = os::now_ms();
  const double last = std::exchange(rounds_at_, begun);
  plan::HostSteps steps = planner.host_steps_beside_rounds(
      {.begun_ms = begun,
       .last_turn_ms = last,
       .every_reply_begun = std::all_of(running_.begin(), running_.end(), [](const auto& r) {
         return r->gen->in_rounds() && r->gen->in_flight() > 0 && r->job->ttft_ms_ >= 0;
       })});
  while (steps.another && prepare_next()) {
    for (const auto& r : running_) r->gen->untime_round();
    const bool ready =
        std::any_of(running_.begin(), running_.end(), [](const auto& r) { return r->gen->device_ready(); });
    planner.host_step_ended(&steps, ready, os::now_ms());
  }
}

void Scheduler::advance_all() {
  if (running_.size() == 1) {  // alone: wait for the device, as a request always did
    Generation& gen = *running_.front()->gen;
    turn_.forget_read();
    gen.set_batched(false);
    gen.set_alone(true);
    if (next_due_ && gen.in_rounds()) {
      gen.advance(false);  // the round due now goes out first
      prepare_beside_rounds();
    }
    gen.advance(true);
    return;
  }
  // Several: the rounds they would launch now go out together, the weights read once for all of them;
  // then each does what the device is ready for, none waited for.
  for (auto& r : running_) r->gen->set_alone(false);  // the time between its reads is others' rounds' too
  bool worked = opt_.batch_rounds && launch_rounds();
  for (auto& r : running_) {
    if (r->gen->done()) continue;
    const int in_flight = r->gen->in_flight();
    if (r->gen->advance(false) != Generation::Progress::kBusy) worked = true;
    if (r->gen->in_flight() < in_flight) turn_.read(os::now_ms());
  }
  if (next_due_) prepare_beside_rounds();
  // The device is working for every one of them: look again shortly.
  if (!worked) {
    const double now = os::now_ms();
    os::sleep_us(100);  // on Windows a high-resolution timer, not the OS scheduler's 1 to 16 ms tick
    turn_.slept(os::now_ms() - now);
  }
}

static_assert(plan::ScheduledRound{}.room == RoundChooser::kAnyRoom, "a round alone keeps the chooser's any room");

// Every running generation's next round, jointly scheduled across sessions into batches of at most FLYX_MAX_ROWS
// rows (UnifiedPlanner::plan_batches). In step: they go out when every generation in its round
// phase has one to launch (one whose rounds in flight are at its limit reads one soon), so they share rounds rather
// than each launching at its own times. A generation that holds its next round back until the one in flight is read
// holds every other's back too: it weighs their time with its own (weigh_in_step).
bool Scheduler::launch_rounds() {
  in_step_.clear();
  for (const auto& r : running_)
    if (r->gen->in_rounds()) in_step_.push_back(r->gen.get());
  weigh_in_step(in_step_, turn_);
  for (auto& r : running_) {
    r->gen->set_batched(true);
    if (r->gen->in_rounds() && !r->gen->round_ready()) return false;
  }
  batch_ready_.clear();
  size_t idx = 0;
  for (auto& r : running_) {
    if (r->gen->done()) continue;
    if (idx == batch_cands_.size()) batch_cands_.emplace_back();
    batch_cands_[idx].clear();
    if (r->gen->round_candidates(&batch_cands_[idx])) {
      batch_ready_.push_back(r->gen.get());
      ++idx;
    }
  }
  if (idx == 0) return false;
  batch_cands_.resize(idx);
  batch_options_.resize(idx);
  for (size_t s = 0; s < idx; ++s) {
    batch_options_[s].clear();
    for (const RoundCandidate& c : batch_cands_[s]) batch_options_[s].push_back(batch_option(c));
  }
  if (batch_cost_epoch_ != engine_->round_prices_epoch()) build_batch_cost();
  const auto batches = engine_->unified_planner().plan_batches(batch_cost_, turn_.ms(), batch_options_);
  // alone: these go out with none in flight behind them (every session's rounds read), so the device has had no round
  // of these sessions to run since the last ones ended.  A wait longer than a round of one row is no turn.
  bool alone = true;
  for (auto& r : running_)
    if (!r->gen->done() && r->gen->in_flight() > 0) alone = false;
  turn_.launched(os::now_ms(), alone, batch_cost_.target_ms(1));
  const auto* api = engine_->api();
  bool shared = false;
  for (const auto& b : batches) {
    const size_t n = b.items.size();
    batch_nr_.resize(n);
    batch_plans_.resize(n);
    batch_seqs_.resize(n);
    batch_gens_.resize(n);
    for (size_t i = 0; i < n; ++i) {
      const plan::ScheduledRound& item = b.items[i];
      Generation* g = batch_ready_[item.session];
      g->commit_round(batch_cands_[item.session][item.option].choice, &batch_nr_[i], item.room);
      batch_plans_[i] = batch_nr_[i].plan;
      batch_seqs_[i] = g->session()->seq();
      batch_gens_[i] = &batch_nr_[i].g;
    }
    // Hold engine_->resource_plan_mu() across decode-phase publication and launch_batch so another
    // session's prefill cannot switch the active resource plan to phase 0 mid-submission.
    std::string dec_err;
    bool dec_ok = true;
    bool dec_oom = false;
    RoundLaunch last_launch;
    // Map all members before submitting any work. Earlier bindings stay live across publications.
    {
      std::lock_guard<std::recursive_mutex> rlock(engine_->resource_plan_mu());
      const auto gen_at = [&](size_t i) { return batch_ready_[b.items[i].session]; };
      const uint64_t epoch_before = engine_->plan_allocator().epoch();
      const auto launch = [&](size_t first, size_t count) {
        last_launch = launch_round_of(*engine_, batch_seqs_.data() + first, count, [&] {
          return api->launch_batch(batch_plans_.data() + first, batch_seqs_.data() + first, batch_gens_.data() + first,
                                   static_cast<int32_t>(count));
        });
        return last_launch.rc == 0;
      };
      const exec::FusedBatchLaunch fl = exec::launch_fused_batch(
          n,
          [&](size_t i, std::string* err) {
            if (!gen_at(i)->ensure_batch_decode_home(err, &dec_oom)) return false;
            // Multi-session safety: if a later member of a batch switched phase or published a new shared decode
            // layout (clearing earlier sessions from active_decode_keys_), re-ensure every evicted earlier member
            // before launch_batch submits any work.
            if (i + 1 == n && n > 1 && engine_->plan_allocator().epoch() != epoch_before) {
              for (size_t j = 0; j + 1 < n; ++j) {
                Generation* earlier = gen_at(j);
                if (earlier && earlier->unified_active() && earlier->session() &&
                    !engine_->plan_allocator().has_active_decode_session(earlier->session()->plan_session_id())) {
                  if (!earlier->ensure_decode_home(err, &dec_oom)) return false;
                }
              }
            }
            return true;
          },
          [&] { return launch(0, n); }, [&](size_t i) { return launch(i, 1); },
          [&](size_t i) { gen_at(i)->launched(batch_nr_[i], last_launch); },
          [&](size_t i) {
            gen_at(i)->launch_failed(api->last_error(), flyx_is_oom(last_launch.rc));
          });
      dec_ok = fl.published;
      dec_err = fl.publish_error;
      if (fl.published && n > 1) {
        shared = true;
        ++shared_rounds_;
        refused_rounds_ += !fl.fused;
      }
    }
    if (!dec_ok) {
      const std::string detail = dec_err.empty() ? "decode resource plan is not active before batch launch" : dec_err;
      for (size_t i = 0; i < n; ++i) {
        if (Generation* g = batch_ready_[b.items[i].session]) g->launch_failed(detail, dec_oom);
      }
    }
  }
  if (shared) {
    ++launches_;
    alone_launches_ += alone;
  }
  return true;
}

std::string Scheduler::handle_oom(Session* failed_session, uint64_t started_oom_epoch, const std::string& err) {
  bool dropped_failed = false;
  size_t dropped_idle = 0;
  if (prefix_cache_) {
    if (failed_session) dropped_failed = prefix_cache_->discard(failed_session);
    dropped_idle = prefix_cache_->discard_idle();
  }
  const uint64_t freed_ram = store_.release_ram();
  if (prefix_cache_) prefix_cache_->refresh_cache_budget();
  next_due_ = false;
  next_fits_.reset();
  if (prefix_cache_) publish_memory(session_slots(*prefix_cache_));
  const bool peer_active = !running_.empty() || (prefix_cache_ && prefix_cache_->any_in_use());
  log::warn("flyx: OOM reclaim after error (%s): discarded failed=%d, idle=%zu, released host cache=%s%s",
            err.c_str(), int(dropped_failed), dropped_idle, gb(freed_ram).c_str(),
            peer_active ? " (peer active)" : "");
  // Only advance the fail-closed circuit breaker when no other session remains active: a concurrent OOM while a
  // healthy peer holds memory must not permanently latch device_failure_ for the server.
  if (peer_active) return err;
  if (started_oom_epoch == oom_reclaim_epoch_) {
    ++consecutive_oom_;
    ++oom_reclaim_epoch_;
  }
  if (consecutive_oom_ >= 2) {
    const std::string latch =
        "persistent out-of-memory after reclaiming sessions and host cache (" + err +
        "): free memory or restart flyx";
    return latch_device_failure(latch);
  }
  return err;
}

void Scheduler::finish(Running& r) {
  const Request& in = r.job->in_;
  if (r.gen->failed()) {
    const std::string err = r.gen->error();
    const bool oom = r.gen->oom();
    const uint64_t oom_epoch = r.started_oom_epoch;
    Session* const session = r.session;
    // Destroy Generation before discarding its Session so ~Generation() sees a live session and clears in_use_.
    r.gen.reset();
    r.session = nullptr;
    log::error("flyx: %s failed: %s", in.label.c_str(), err.c_str());
    JobEvent ev{JobEvent::kError, err, {}, {}, 0};
    if (oom) {
      ev.text = handle_oom(session, oom_epoch, err);
      ev.unavailable = true;
    } else if (session && session->needs_reset() && prefix_cache_) {
      // A non-OOM failure whose reset_after_error() rewind(0) also failed leaves a broken flyx_seq; discard it so
      // it cannot poison subsequent requests.
      prefix_cache_->discard(session);
    }
    failed(r, std::move(ev));
    if (prefix_cache_) publish_memory(session_slots(*prefix_cache_));
    return;
  }
  const GenerateResult& res = r.gen->result();
  if (res.usage.finish_reason != FLYX_FINISH_CANCEL || res.output_tokens() > 0) consecutive_oom_ = 0;
  if (!res.parked.empty()) r.why += "; its conversation: " + res.parked;
  OutputParser* parser = r.prepared.parser.get();
  if (parser) forward(*r.job, parser->finish(), r.prepared.gen.logprobs ? &r.lp_aligner : nullptr);
  const int tool_calls = parser ? parser->tool_calls() : 0;
  const auto& u = res.usage;
  const std::string looked_up = res.lookup_rounds ? " (" + std::to_string(res.lookup_rounds) + " lookup rounds, " +
                                                        std::to_string(res.lookup_accepted) + " drafts accepted)"
                                                  : "";
  if (opt_.verbose || u.finish_reason == FLYX_FINISH_CANCEL)
    log::info("flyx: %s | %s | prompt %d, reused %d (%s%s%s) | prefill %.0f ms | %d tokens, %.1f tok/s, %.2f "
              "tokens/round, %d behind another%s | %s%s%s%s",
              in.label.c_str(), r.why.c_str(), u.prompt_tokens, u.reused_tokens, res.reuse.c_str(),
              r.prepared.tokenized.empty() ? "" : "; ", r.prepared.tokenized.c_str(), u.prefill_ms, res.output_tokens(),
              u.decode_ms > 0 && res.output_tokens() > 1 ? (res.output_tokens() - 1) * 1000.0 / u.decode_ms : 0.0,
              u.rounds ? double(res.output_tokens() - 1) / u.rounds : 0.0, res.rounds_behind, looked_up.c_str(),
              finish_name(u.finish_reason),
              tool_calls ? (", " + std::to_string(tool_calls) + " tool calls").c_str() : "",
              r.prepared.grammar ? (" | grammar " + std::to_string(int(r.prepared.grammar_ms + 0.5)) + " ms" +
                                    (r.prepared.grammar_cached ? " (cached)" : " (cold)") + ", " +
                                    std::to_string(res.grammar_fixes) + " tokens corrected").c_str()
                                 : "",
              r.prepared.gen.thinking_budget > 0
                  ? (" | thinking budget " + std::to_string(r.prepared.gen.thinking_budget) + ", " +
                     std::to_string(res.thinking_fixes) + " tokens chosen again").c_str()
                  : "");
  RequestRecord& rec = r.rec;
  rec.finished_at = os::unix_seconds();
  rec.status = u.finish_reason == FLYX_FINISH_CANCEL   ? "cancelled"
               : u.finish_reason == FLYX_FINISH_LENGTH ? "length"
               : tool_calls > 0                           ? "tool_calls"
                                                          : "stop";
  rec.prompt_tokens = u.prompt_tokens;
  rec.reused_tokens = u.reused_tokens;
  rec.output_tokens = res.output_tokens();
  rec.ttft_ms = r.job->ttft_ms_;
  rec.prefill_ms = u.prefill_ms;
  rec.decode_ms = u.decode_ms;
  rec.tokens_per_round = u.rounds ? double(rec.output_tokens - 1) / u.rounds : 0.0;  // the stop token a round chose too
  rec.drafted = u.drafted;
  rec.accepted_drafts = u.accepted_drafts;
  rec.tool_calls = tool_calls;
  rec.grammar_fixes = res.grammar_fixes;
  rec.grammar_ms = r.prepared.grammar_ms;
  rec.grammar_cached = r.prepared.grammar_cached;
  rec.images = r.prepared.images;
  rec.superseded = u.finish_reason == FLYX_FINISH_CANCEL && r.job->superseded_.load();
  rec.plan_device_positions = std::min(res.plan.layout.device_positions, res.plan.layout.max_ctx);
  rec.plan_prefill_rows = res.plan.rows;
  rec.plan_copies_host = std::min(res.plan.layout.copy_host, res.plan.copies);
  telemetry_->finish(r.telemetry_id, rec);
  if (opt_.on_finished) opt_.on_finished(rec);
  publish_memory(session_slots(*prefix_cache_));
  JobEvent done{};
  done.kind = JobEvent::kDone;
  done.result = res;
  done.result.images = rec.images;
  done.tool_calls = tool_calls;
  done.queue_ms = rec.queue_ms;
  done.grammar_ms = rec.grammar_ms;
  done.grammar_cached = rec.grammar_cached;
  done.tokens_per_round = rec.tokens_per_round;
  done.superseded = rec.superseded;
  // Release Generation before notifying or finishing subsequent same-tick items so in_use() is cleared immediately.
  r.gen.reset();
  r.session = nullptr;
  r.job->push(std::move(done));
}

}  // namespace flyx
