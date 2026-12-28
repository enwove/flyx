// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// flyx bench: the speed of a model on a few prompts or a prompt set, and of a server on a set of token ids.
//
// bench --prompts FILE.jsonl runs every prompt of the set in a fresh session, one after another, until the model's end
// token (or -n): a line a prompt on stderr, then the totals.  The JSON record (--json) has every prompt's tokens and
// the generated ones, and every round's [tokens, accepted drafts, its last token a draft, the round it was, the drafts
// it verified] (the ring's, as `run --rounds` writes them; the round an index into the record's "rounds", "widths" and
// "round_drafters" (-1: plain decoding's), -1 a lookup round) and when the host had it ("trace_ms", milliseconds after
// the prefill's token), for scoring the answers and counting rounds the way other implementations count theirs and for
// a round's time by what it was (bench/ab/rounds_by_kind.py).  When a prompt fails to run, the record still has the
// prompts before it, and the error.
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <optional>
#include <utility>
#include <vector>

#include "apps/common/numbers.h"
#include "apps/common/version.h"
#include "apps/flyx-cli/bench_url.h"
#include "apps/flyx-cli/commands.h"
#include "core/exec/telemetry.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "core/render/chat_json.h"
#include "nlohmann/json.hpp"

namespace flyx::cli {
namespace {

// The most tokens a prompt set's answers get.
constexpr int kPromptSetMaxNew = 512;

// The device's clocks, power and temperature, and what limits its clocks (for benchmark records); null when the
// backend has none.
nlohmann::json print_device(const Engine& e, const char* when) {
  flyx_device_stats d{};
  if (!e.device_stats(&d)) return nullptr;
  const std::string limits = clock_limit_names(d.clock_limits);
  std::fprintf(stderr, "device %s: sm %d MHz, mem %d MHz, %.0f of %.0f W, %d C%s%s\n", when, d.sm_clock_mhz,
               d.mem_clock_mhz, d.power_w, d.power_limit_w, d.temp_c, limits.empty() ? "" : ", clocks limited by: ",
               limits.c_str());
  return {{"sm_mhz", d.sm_clock_mhz}, {"mem_mhz", d.mem_clock_mhz}, {"power_w", d.power_w},
          {"power_limit_w", d.power_limit_w}, {"temp_c", d.temp_c}, {"clocks_limited_by", limits}};
}

// --json FILE, opened (emptied) before anything runs: a path that cannot be written fails at once, not after the
// whole run.
bool open_record(const Args& a, std::ofstream* f) {
  if (!a.json || a.json_file.empty()) return true;
  f->open(os::to_path(a.json_file), std::ios::binary);
  if (!*f) std::fprintf(stderr, "error: cannot write %s\n", a.json_file.c_str());
  return bool(*f);
}

// A bench's JSON record, on stdout or in the file open_record opened.
bool write_record(const std::string& text, const Args& a, std::ofstream& f) {
  if (a.json_file.empty()) {
    print(text);
    return true;
  }
  f << text;
  f.flush();
  if (!f) std::fprintf(stderr, "error: cannot write %s\n", a.json_file.c_str());
  return bool(f);
}

// What both kinds of bench record say of one reply.
nlohmann::json reply_record(const GenerateResult& res) {
  const flyx_usage& u = res.usage;
  return {{"prompt_tokens", u.prompt_tokens},
          {"plan_ms", res.plan_ms},
          {"prefill_ms", std::max(0.0, u.prefill_ms - res.plan_ms)},
          {"new_tokens", u.new_tokens},
          {"decode_ms", u.decode_ms},
          {"rounds", u.rounds},
          {"drafted", u.drafted},
          {"accepted_drafts", u.accepted_drafts},
          {"drafter_rounds", res.drafter_rounds},
          {"round_choices", res.round_choices},
          {"round_accepted", res.round_accepted},
          {"lookup_rounds", res.lookup_rounds}};
}

// What both kinds of bench record start with.
nlohmann::json base_bench_record(const Engine& e, const Args& a, int max_new) {
  std::vector<std::string> round_names;
  for (size_t i = 0; i < e.widths().size(); ++i) round_names.push_back(e.round_name(i));
  const plan::ReportedObjective objective = plan::reported_objective(e.options().workload);
  nlohmann::json record = {{"model", a.model},
                           {"backend", e.backend_name()},
                           {"device", std::string(e.device().name)},
                           {"max_new_tokens", max_new},
                           {"ctx", e.options().max_ctx},
                           {"ctx_wanted", e.wanted_ctx()},  // --ctx max: the model's own, of which memory gave "ctx"
                           {"workload", plan::workload_kind_name(objective.kind)},
                           {"first_output_weight", objective.first_output_weight},
                           {"drafter", e.drafter()},
                           {"widths", e.widths()},
                           {"rounds", round_names},
                           {"round_ms", e.round_ms()},
                           {"device_before", print_device(e, "before")}};
  return record;
}

// What the decode rounds' expert cache did since the model opened (all zero: the backend has none).  Waits for the
// rounds still running.
flyx_expert_cache_stats expert_cache_now(const Engine& e) {
  flyx_expert_cache_stats c{};
  if (const flyx_backend_api* api = e.api(); !api->expert_cache_stats || api->expert_cache_stats(e.bmodel(), &c) != 0)
    c = {};
  return c;
}

struct ExpertCacheUse {
  uint64_t plans = 0, on_gpu = 0, copied = 0, in_place = 0;  // a layer's round, then its distinct experts
  uint64_t experts() const { return on_gpu + copied + in_place; }
  std::string text() const {
    char b[160];
    std::snprintf(b, sizeof(b),
                  "%.2f%% of the routed experts on the GPU, %.2f copied and %.2f read in place a layer's round",
                  experts() ? 100.0 * double(on_gpu) / double(experts()) : 0.0,
                  plans ? double(copied) / double(plans) : 0.0, plans ? double(in_place) / double(plans) : 0.0);
    return b;
  }
};
ExpertCacheUse expert_cache_since(const flyx_expert_cache_stats& a, const flyx_expert_cache_stats& b) {
  return {b.rounds - a.rounds, b.hits - a.hits, b.fills - a.fills, b.mapped - a.mapped};
}

// The replies of a bench together, and the process beside them.
class Totals {
 public:
  void add(const flyx_usage& u) {
    tokens_ += std::max(0, u.new_tokens - 1);  // the first token is the prefill's
    rounds_ += u.rounds;
    decode_ms_ += u.decode_ms;
  }
  long tokens() const { return tokens_; }
  long rounds() const { return rounds_; }
  double tok_s() const { return decode_ms_ > 0 ? double(tokens_) * 1000.0 / decode_ms_ : 0; }
  double tokens_a_round() const { return rounds_ ? double(tokens_) / double(rounds_) : 0; }

  // The process's CPU time (all threads) against wall time, over the requests together, prefill and setup included:
  // os::process_usage, since std::clock is wall time with MSVC (every wait 100% a core), and on Windows it counts whole
  // clock ticks of 15.6 ms, so one reading for the run rather than one a request.
  struct Machine {
    double cpu_us_a_round, core_percent, wall_s;
  };
  Machine machine() const {
    const double cpu_ms = (os::process_usage().cpu_seconds - cpu0_) * 1000.0, wall_ms = os::now_ms() - wall0_;
    return {rounds_ ? cpu_ms * 1000.0 / double(rounds_) : 0, wall_ms > 0 ? 100.0 * cpu_ms / wall_ms : 0,
            wall_ms / 1000.0};
  }
  void record(const Machine& m, nlohmann::json* out) const {
    (*out)["decode_tok_s"] = tok_s();
    (*out)["tokens_per_round"] = tokens_a_round();
    (*out)["cpu_us_per_round"] = m.cpu_us_a_round;
    (*out)["cpu_core_percent"] = m.core_percent;
  }

 private:
  long tokens_ = 0, rounds_ = 0;
  double decode_ms_ = 0;
  double cpu0_ = os::process_usage().cpu_seconds, wall0_ = os::now_ms();
};

// A few built-in prompts, each to the same length.
int bench_builtin(const Args& a) {
  static const char* const kPrompts[] = {
      "Write a Python function that parses an ISO 8601 date string without using datetime, with tests.",
      "Explain how a CPU cache works to a new engineer, with a concrete example of a cache miss.",
      "Copy this list exactly, one item per line: alpha, bravo, charlie, delta, echo, foxtrot, golf, hotel, india, "
      "juliet, kilo, lima, mike, november, oscar, papa, quebec, romeo, sierra, tango, uniform, victor, whiskey.",
  };
  std::ofstream out;
  if (!open_record(a, &out)) return 1;
  auto e = load(a);
  nlohmann::json record = base_bench_record(*e, a, a.n);
  record["prompts"] = nlohmann::json::array();
  Totals totals;
  for (const char* p : kPrompts) {
    Session s(e.get());
    std::string err;
    if (!s.init(&err)) return fail(err);
    Request rq;
    rq.messages = {msg("user", p)};
    rq.chat_options.enable_thinking = false;
    rq.split_output = false;
    rq.gen.max_new_tokens = a.n;
    rq.gen.ignore_eos = true;
    rq.gen.sampling = a.sampling;
    PreparedRequest pr = prepare(*e, s, rq, false);
    GenerateResult res;
    if (generate(s, pr.gen, TextSink(), &res, &err) != 0) return fail(err);
    const flyx_usage& u = res.usage;
    std::fprintf(stderr,
                 "prompt %3d tok | prefill %7.1f ms | decode %4d tok %8.1f ms = %6.1f tok/s | %.2f tok/round, "
                 "%.1f drafts/round\n",
                 u.prompt_tokens, u.prefill_ms, u.new_tokens, u.decode_ms, apps::decode_rate(u.new_tokens, u.decode_ms),
                 u.rounds && u.new_tokens > 1 ? double(u.new_tokens - 1) / u.rounds : 0,
                 u.rounds ? double(u.drafted) / u.rounds : 0.0);
    totals.add(u);
    record["prompts"].push_back(reply_record(res));
    record["device_after"] = print_device(*e, "after ");
  }
  const Totals::Machine machine = totals.machine();
  if (a.json) {
    totals.record(machine, &record);
    if (!write_record(record.dump(1) + "\n", a, out)) return 1;
    if (a.json_file.empty()) return 0;  // the record is all of stdout
  }
  std::printf("decode: %.1f tok/s, %.2f tokens/round (%s, widths %s)\n", totals.tok_s(), totals.tokens_a_round(),
              e->backend_name().c_str(), widths_str(*e).c_str());
  std::printf("cpu: %.0f us per round, %.1f%% of one core\n", machine.cpu_us_a_round, machine.core_percent);
  return 0;
}

// The text --suffix S stands for: \n a newline, \\ a backslash, any other backslash itself (S is often a LaTeX
// instruction such as GSM8K's "\boxed{}").
std::string unescape_suffix(const std::string& s) {
  std::string out;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '\\' && i + 1 < s.size() && (s[i + 1] == 'n' || s[i + 1] == '\\')) {
      out += s[i + 1] == 'n' ? '\n' : '\\';
      ++i;
    } else {
      out += s[i];
    }
  }
  return out;
}

const char* kv_name(int kv) {
  return kv == FLYX_KV_FP8 ? "fp8" : kv == FLYX_KV_NVFP4 ? "nvfp4" : kv == FLYX_KV_16 ? "16" : "default";
}

// An optional field of a prompt's line; false with *err where it is there and not what it should be.
bool bool_field(const ojson& j, const char* key, bool* out, std::string* err) {
  if (!j.contains(key)) return true;
  if (!j[key].is_boolean()) return *err = std::string("\"") + key + "\" is not a boolean", false;
  *out = j[key].get<bool>();
  return true;
}

bool width_field(const ojson& j, const char* key, int* out, std::string* err) {
  if (!j.contains(key)) return true;
  if (!j[key].is_number_integer()) return *err = std::string("\"") + key + "\" is not a positive integer", false;
  const int64_t v = j[key].get<int64_t>();
  if (v < 1 || v > INT_MAX) return *err = std::string("\"") + key + "\" is not in 1..INT_MAX", false;
  *out = int(v);
  return true;
}

bool token_ids(const ojson& ids, std::vector<int32_t>* out, std::string* err) {
  if (!ids.is_array() || ids.empty()) return *err = "\"ids\" is not a list of token ids", false;
  for (const ojson& t : ids) {
    if (!t.is_number_integer() || t.get<int64_t>() < 0 || t.get<int64_t>() > INT32_MAX)
      return *err = "\"ids\" holds " + t.dump() + ", not a token id", false;
    out->push_back(t.get<int32_t>());
  }
  return true;
}

// One line of a prompt set as the request it asks for (see usage: --prompts).  Chats without thinking, as the
// built-in prompts; the rest (limits, sampling) is the command line's.
bool prompt_set_request(const ojson& j, const std::string& suffix, Request* rq, std::string* err) {
  rq->chat_options.enable_thinking = false;
  rq->split_output = false;
  if (!j.is_object()) return *err = "not a JSON object", false;
  if (j.contains("ids")) {
    if (!token_ids(j["ids"], &rq->tokens, err)) return false;
    rq->chat = false;
  } else if (j.contains("messages")) {
    if (!messages_from_openai(j["messages"], &rq->messages, err)) return false;
  } else if (j.contains("question") && j["question"].is_string()) {
    rq->messages = {msg("user", j["question"].get<std::string>() + suffix)};
  } else {
    return *err = "a line needs \"ids\", \"messages\" or \"question\" (a string)", false;
  }
  return width_field(j, "prefill_chunk", &rq->prefill_chunk_override, err) &&
         bool_field(j, "uniform_decode_experts", &rq->uniform_decode_experts, err) &&
         bool_field(j, "prefix_reuse", &rq->prefix_reuse, err);
}

// The prompts of a file and the line each stands on, which the errors name; the record numbers the prompts from 0.
struct PromptSet {
  std::vector<Request> requests;
  std::vector<int> lines;
};

// Every line read before the model loads: a mistake in line 900 is found before the first 899 have run.
bool read_prompt_set(const Args& a, const std::string& suffix, PromptSet* set, std::string* err) {
  std::ifstream in(os::to_path(a.prompts), std::ios::binary);
  if (!in) return *err = "cannot read " + a.prompts, false;
  std::string line;
  for (int at = 1; (a.limit == 0 || int(set->requests.size()) < a.limit) && std::getline(in, line); ++at) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.find_first_not_of(" \t") == std::string::npos) continue;
    Request rq;
    std::string why;
    try {
      const auto j = ojson::parse(line);
      if (prompt_set_request(j, suffix, &rq, &why) && !a.remote.url.empty() &&
          (rq.tokens.empty() || j.contains("prefill_chunk") || j.contains("uniform_decode_experts") ||
           j.value("prefix_reuse", false)))
        why = "bench --url requires pre-tokenized ids without engine overrides or prefix reuse";
    } catch (const std::exception& ex) {
      why = ex.what();
    }
    if (!why.empty()) return *err = a.prompts + " line " + std::to_string(at) + ": " + why, false;
    set->requests.push_back(std::move(rq));
    set->lines.push_back(at);
  }
  if (set->requests.empty()) return *err = a.prompts + " has no prompts", false;
  return true;
}

int bench_server(const Args& a, const PromptSet& set, int max_new, std::ofstream& out) {
  try {
    auto report = bench::measure(a.remote, set.requests, max_new);
    if (!a.json) return 0;
    report["client_version"] = apps::kVersion;
    report["command"] = a.command;
    return write_record(report.dump() + "\n", a, out) ? 0 : 1;
  } catch (const std::exception& ex) {
    return fail(std::string("bench --url: ") + ex.what());
  }
}

// Whether a round's last token was one of its drafts.  A draft that is the target's choice and a stop token ends the
// round with itself, and the ring counts it among the round's tokens but not its accepted drafts
// (ops::accepted_drafts, ops::accept_tree), as it counts the target's own token after the drafts it accepted; other
// counts take it for an accepted draft.  The last token was a draft when a child of the
// last accepted draft (of the anchor when none was) carries it: siblings are distinct tokens, and a child that
// carries the target's choice is taken unless it stops the reply.
bool last_token_drafted(const flyx_round_result& r) {
  if (r.n_tokens != r.n_accepted + 1) return false;
  const int drafts = std::min<int>(r.n_drafts, FLYX_MAX_WIDE_ROWS);
  int at = -1;  // the row last taken: -1 the anchor, else a draft
  for (int k = 0; k <= r.n_accepted; ++k) {
    int child = -2;
    for (int c = at + 1; c < drafts && child == -2; ++c)
      if (r.parents[c] == at && r.drafts[c] == r.tokens[k]) child = c;
    if (child == -2) return false;  // token k is the target's own (only the last can be)
    at = child;
  }
  return true;
}

// One prompt run, every round of it kept.
struct TracedReply {
  GenerateResult res;
  // The reply's tokens as they are shown (no stop strings here: all of them), then the end token that ended it.
  std::vector<int32_t> ids;
  // The ring's entries: the prefill's, which gave the first token, then one a round, in order, the rounds still in
  // flight when the reply ended included, as usage.rounds counts them; the round each was and when the host had it.
  std::vector<flyx_round_result> trace;
  std::vector<int> which;
  std::vector<double> when;
  // Every round read: rows verified, drafts accepted, tokens, the round plan, its cost and the time since the last.
  nlohmann::json detail = nlohmann::json::array();
  double started_s = 0, finished_s = 0;

  bool run(Session& s, GenerateRequest gen, std::string* err) {
    const TextSink sink = [this](std::string_view, const int32_t* t, int n) {
      return ids.insert(ids.end(), t, t + n), true;
    };
    gen.on_round_detail = [this](const GenerateRequest::RoundDetail& r) {
      detail.push_back({r.rows, r.accepted, r.tokens, r.round, r.took_ms, r.interval_ms});
    };
    s.trace = &trace;
    s.trace_rounds = &which;
    s.trace_ms = &when;
    started_s = os::unix_seconds();
    const bool ok = (s.seq() || s.init(err)) && generate(s, gen, sink, &res, err) == 0;
    finished_s = os::unix_seconds();
    s.trace = nullptr;
    s.trace_rounds = nullptr;
    s.trace_ms = nullptr;
    if (ok && res.stop_token >= 0) ids.push_back(res.stop_token);
    return ok;
  }

  const char* finish() const {
    const int reason = res.usage.finish_reason;
    return reason == FLYX_FINISH_STOP ? "stop" : reason == FLYX_FINISH_LENGTH ? "length" : "other";
  }

  void record(nlohmann::json* out) const {
    nlohmann::json steps = nlohmann::json::array(), steps_ms = nlohmann::json::array();
    for (size_t k = 1; k < trace.size(); ++k) {
      const flyx_round_result& r = trace[k];
      steps.push_back({r.n_tokens, r.n_accepted, last_token_drafted(r) ? 1 : 0, which[k], r.n_drafts});
      steps_ms.push_back(std::round((when[k] - when[0]) * 1000.0) / 1000.0);
    }
    out->update({{"request_started_unix_s", started_s},
                 {"request_finished_unix_s", finished_s},
                 {"round_detail_rows_accepted_tokens_round_tookms_intervalms", detail},
                 {"finish", finish()},
                 {"ids", ids},
                 {"trace", std::move(steps)},
                 {"trace_ms", std::move(steps_ms)}});
  }
};

// What the rounds cost by now at position `at`, learned from the rounds read (null: the load's costs throughout,
// FLYX_LEARN_COSTS=0, or nothing to choose among: one plan, no lookup).
nlohmann::json learned_costs(const Engine& e, int at) {
  const RoundCosts* costs = e.round_costs();
  if (!costs->learns()) return nullptr;
  nlohmann::json learned = nlohmann::json::array();
  for (size_t k = 0; k < e.widths().size(); ++k) learned.push_back(costs->cost(k, at));
  return learned;
}

// A prompt set on one engine.
class SetBench {
 public:
  SetBench(const Args& a, Engine& e, int max_new, const std::string& suffix, std::ofstream& out)
      : a_(a), e_(e), out_(out), record_(base_bench_record(e, a, max_new)) {
    record_["command"] = a.command;
    record_["prompt_set"] = a.prompts;
    record_["suffix"] = suffix;
    record_["ignore_eos"] = a.ignore_eos;
    record_["eos_ids"] = e.eos();
    record_["sampling"] = {{"temperature", a.sampling.temperature},
                           {"top_p", a.sampling.top_p},
                           {"top_k", a.sampling.top_k},
                           {"seed", a.sampling.seed},
                           {"presence_penalty", a.sampling.presence_penalty},
                           {"frequency_penalty", a.sampling.frequency_penalty},
                           {"accept_min_p", a.sampling.accept_min_p},
                           {"accept_typical", a.sampling.accept_typical}};
    record_["backend_options"] = e.options().backend_options;
    record_["kv"] = kv_name(e.options().kv);
    record_["lookup"] = e.options().lookup;
    record_["round_drafters"] = e.round_drafters();
    flyx_memory_info mem{};
    if (const flyx_backend_api* api = e.api(); api->memory && api->memory(e.bmodel(), &mem) == 0)
      record_["memory"] = {{"weights", mem.weights}, {"workspace", mem.workspace}, {"free", mem.free},
                           {"total", mem.total}, {"process", mem.process}};
  }

  // Each prompt's PreparedRequest owns the reply grammar its GenerateRequest points to: a chat without thinking has
  // one where only a grammar keeps the thinking out (Inkling-2's format).
  int run(std::vector<PreparedRequest> prompts, const std::vector<int>& lines) {
    std::optional<Session> shared;
    if (a_.reuse_session) shared.emplace(&e_);
    for (size_t i = 0; i < prompts.size(); ++i) {
      const PreparedRequest ran = std::move(prompts[i]);  // its grammar's state goes with it once the prompt has run
      std::optional<Session> fresh;
      if (!shared) fresh.emplace(&e_);
      TracedReply reply;
      std::string err;
      if (!reply.run(shared ? *shared : *fresh, ran.gen, &err)) {
        err = a_.prompts + " line " + std::to_string(lines[i]) + ": " + err;
        fail(err);
        return finish(err);
      }
      add(i, prompts.size(), ran.gen, reply);
    }
    return finish("");
  }

 private:
  void add(size_t i, size_t n, const GenerateRequest& gen, const TracedReply& reply) {
    const flyx_usage& u = reply.res.usage;
    const double plan_ms = reply.res.plan_ms;
    std::fprintf(stderr,
                 "%4zu/%zu | prompt %3d tok | plan %6.1f ms | prefill %6.1f ms | %3d tok %7.1f ms = %6.1f tok/s | "
                 "%.2f tok/round | %s\n",
                 i + 1, n, u.prompt_tokens, plan_ms, std::max(0.0, u.prefill_ms - plan_ms), u.new_tokens, u.decode_ms,
                 u.decode_ms > 0 ? (u.new_tokens - 1) * 1000.0 / u.decode_ms : 0,
                 u.rounds ? double(u.new_tokens - 1) / u.rounds : 0, reply.finish());
    const flyx_expert_cache_stats cache = expert_cache_now(e_);
    const ExpertCacheUse use = expert_cache_since(cache_seen_, cache);
    cache_seen_ = cache;
    if (use.plans && a_.verbose) std::fprintf(stderr, "          expert cache: %s\n", use.text().c_str());
    totals_.add(u);
    ended_ += reply.res.stop_token >= 0;
    nlohmann::json line = reply_record(reply.res);
    reply.record(&line);
    line.update({{"i", i},
                 {"prefill_chunk", gen.prefill_chunk_override > 0 ? gen.prefill_chunk_override : e_.prefill_chunk()},
                 {"prefix_reuse", gen.prefix_reuse},
                 {"uniform_decode_experts", gen.uniform_decode_experts},
                 {"round_ms_learned", learned_costs(e_, u.prompt_tokens + u.new_tokens)},
                 {"prompt_ids", gen.prompt},
                 {"expert_cache",
                  {{"plans", use.plans}, {"on_gpu", use.on_gpu}, {"copied", use.copied}, {"in_place", use.in_place}}}});
    lines_.push_back(line.dump());
  }

  // The totals, then the record (with `error` when a prompt failed: the prompts before it).
  int finish(const std::string& error) {
    record_["device_after"] = print_device(e_, "after ");
    const Totals::Machine machine = totals_.machine();
    totals_.record(machine, &record_);
    record_["wall_s"] = machine.wall_s;
    if (!error.empty()) record_["error"] = error;
    std::FILE* const said = a_.json && a_.json_file.empty() ? stderr : stdout;  // stdout unless the record is all of it
    std::fprintf(said,
                 "%zu prompts, %ld ended: %ld tokens after the first in %ld rounds = %.3f tokens/round, %.1f tok/s "
                 "(decode), %.0f s in all (%s, widths %s)\n",
                 lines_.size(), ended_, totals_.tokens(), totals_.rounds(), totals_.tokens_a_round(), totals_.tok_s(),
                 machine.wall_s, e_.backend_name().c_str(), widths_str(e_).c_str());
    const flyx_expert_cache_stats cache = expert_cache_now(e_);
    if (const ExpertCacheUse use = expert_cache_since(cache_start_, cache); use.plans) {
      std::fprintf(said, "expert cache: %d experts of %d layers, %.0f MiB: %s\n", cache.slots, cache.layers,
                   double(cache.slot_bytes) / double(1 << 20), use.text().c_str());
      record_["expert_cache"] = {{"slots", cache.slots}, {"layers", cache.layers}, {"bytes", cache.slot_bytes}};
    }
    std::fflush(stdout);
    const bool written = !a_.json || write_record(record_text(), a_, out_);
    return written && error.empty() ? 0 : 1;
  }

  // The record with a prompt a line, so that it reads (and diffs) by prompt.
  std::string record_text() const {
    std::string text = record_.dump(1, ' ', false, nlohmann::json::error_handler_t::replace);
    text.resize(text.size() - 2);  // the closing "\n}"
    text += ",\n \"prompts\": [\n";
    for (size_t i = 0; i < lines_.size(); ++i) text += "  " + lines_[i] + (i + 1 < lines_.size() ? ",\n" : "\n");
    return text + " ]\n}\n";
  }

  const Args& a_;
  Engine& e_;
  std::ofstream& out_;
  nlohmann::json record_;
  std::vector<std::string> lines_;  // a prompt's record each
  long ended_ = 0;
  const flyx_expert_cache_stats cache_start_ = expert_cache_now(e_);
  flyx_expert_cache_stats cache_seen_ = cache_start_;
  Totals totals_;
};

// The prompts as tokens (a fresh session's: no history to continue), each one the engine can run: all of them checked
// before the first runs.
bool prepare_set(const Args& a, Engine& e, int max_new, PromptSet* set, std::vector<PreparedRequest>* prepared,
                 std::string* err) {
  Session fresh(&e);
  prepared->resize(set->requests.size());
  for (size_t i = 0; i < prepared->size(); ++i) {
    Request& rq = set->requests[i];
    rq.gen.max_new_tokens = max_new;
    rq.gen.ignore_eos = a.ignore_eos;
    rq.gen.sampling = a.sampling;
    PreparedRequest& p = (*prepared)[i];
    RenderedChat rc;
    std::string why;
    if (!render_request(e.chat(), e.tokenizer(), rq, &rc, &why, false) ||
        !prepare_request(e, fresh, rq, rc, &p, &why) || !prompt_runs(e, p.gen.prompt, &why))
      return *err = a.prompts + " line " + std::to_string(set->lines[i]) + ": " + why, false;
  }
  return true;
}

int bench_prompt_set(const Args& a) {
  const std::string suffix = unescape_suffix(a.suffix);
  const int max_new = a.n_given ? a.n : kPromptSetMaxNew;
  PromptSet set;
  std::string err;
  std::ofstream out;
  if (!read_prompt_set(a, suffix, &set, &err)) return fail(err);
  if (!open_record(a, &out)) return 1;
  if (!a.remote.url.empty()) return bench_server(a, set, max_new, out);
  auto e = load(a);
  std::vector<PreparedRequest> prepared;
  if (!prepare_set(a, *e, max_new, &set, &prepared, &err)) return fail(err);
  return SetBench(a, *e, max_new, suffix, out).run(std::move(prepared), set.lines);
}

}  // namespace

int cmd_bench(const Args& a) { return a.prompts.empty() ? bench_builtin(a) : bench_prompt_set(a); }

}  // namespace flyx::cli
