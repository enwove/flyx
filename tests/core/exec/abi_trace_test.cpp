// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The backend ABI calls the core makes on the tiny models (tests/common/abi_recorder.h), scenario by scenario: plain
// decoding, MTP, the block drafters (DFlash2 and DSpark), MTP with every draft accepted (set_oracle), two sessions
// decoding in turns on one engine, a conversation that goes back into its checkpoints and its reply, and edited
// prompts.  Each trace holds the lifecycle the scenario must go through (open, the resource plan, prefill, rounds,
// the session's end, close) and is the same in two runs.
//
// The traces are the evidence for refactors of the core that must not change what a backend is asked: dump them on
// the base (--dump DIR), then compare on the change (--compare DIR); the first differing call is printed with its
// neighbours.
//
//   abi_trace_test ASSETS [--dump DIR] [--compare DIR] [--only NAME] [--print]
//
// Determinism: every scenario runs on the CPU reference backend with fixed widths (no adaptive stopping, no width
// chosen from measured costs), no prompt lookup and exact K/V, from one thread; the two sessions take turns
// (Generation::advance) rather than run under the scheduler's thread, whose interleaving follows the clock.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/modelfile/modelfile.h"
#include "core/os/os.h"
#include "core/session/session.h"
#include "nlohmann/json.hpp"
#include "tests/common/abi_recorder.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::AbiEvent;
using flyx::test::AbiRecorder;
using flyx::test::AbiTrace;
using flyx::test::check;

extern "C" void flyx_test_delegate(const flyx_backend_api*);

namespace {

struct Args {
  std::string assets, dump, compare, only;
  bool print = false;
};

EngineOptions options(bool spec, const std::string& drafter, int width) {
  EngineOptions o;
  o.backend = "test-host-kv";  // libflyx-test-host-kv: the recording table (flyx_test_delegate)
  o.max_ctx = 256;
  o.kv = FLYX_KV_16;
  o.kv_method = "exact";
  o.lookup = false;
  o.prefill_chunk = 16;  // several passes a prompt
  o.adaptive = false;    // the stop rule learns from measured round costs
  o.adaptive_given = true;
  o.speculative = spec;
  if (spec) o.drafter = drafter;
  o.width = spec ? width : 0;
  return o;
}

std::unique_ptr<Engine> load(const std::string& model, const EngineOptions& o, std::string* err) {
  auto e = std::make_unique<Engine>();
  if (!e->load(model, o, err)) return nullptr;
  return e;
}

std::vector<int32_t> prompt(int n, int salt) {
  std::vector<int32_t> p;
  for (int i = 0; i < n; ++i) p.push_back(int32_t((7 * i + 13 * salt + 3) % 251 + 1));
  return p;
}

GenerateRequest request(const std::vector<int32_t>& p, int n, const std::vector<int32_t>& checkpoints = {},
                        int32_t keep = -1) {
  GenerateRequest rq;
  rq.prompt = p;
  rq.max_new_tokens = n;
  rq.ignore_eos = true;
  rq.checkpoints = checkpoints;
  rq.keep_checkpoint = keep;
  return rq;
}

TextSink collect(std::vector<int32_t>* out) {
  return [out](std::string_view, const int32_t* t, int n) {
    out->insert(out->end(), t, t + n);
    return true;
  };
}

// One request on `s`: its reply's tokens.
bool gen(Session& s, const GenerateRequest& rq, std::vector<int32_t>* out, std::string* err) {
  out->clear();
  GenerateResult res;
  if (generate(s, rq, collect(out), &res, err) != 0) return false;
  if (int(out->size()) != rq.max_new_tokens) {
    *err = "the reply has " + std::to_string(out->size()) + " tokens, not " + std::to_string(rq.max_new_tokens);
    return false;
  }
  return true;
}

// A scenario: what it runs (its engine made and dropped inside, so that the session's end and close are recorded),
// and the calls its trace must hold ("a|b": either).
struct Scenario {
  std::string name;
  std::function<bool(std::string* err)> run;
  std::vector<std::string> milestones;
};

std::vector<Scenario> scenarios(const std::string& assets, std::map<std::string, std::vector<int32_t>>* replies) {
  const std::string tiny = assets + "/tiny.flyx";
  const std::string dspark = assets + "/tiny_dspark.flyx";
  const std::string block = drafter_source_kind(tiny);  // tiny.flyx's block drafter (dflash2)
  int block_width = 15;                                 // the golden rounds' (golden.json "width")
  {
    std::ifstream f(std::filesystem::path(assets + "/golden.json"), std::ios::binary);
    const nlohmann::json g = f ? nlohmann::json::parse(f, nullptr, false) : nlohmann::json();
    if (g.is_object()) block_width = g.value("width", 15);
  }
  // The lifecycle every scenario goes through: the load (open, its plans, the resource plan reserved and the weights
  // placed), a session, its prompt's passes and rounds under the plan of each phase, the session's end, the close.
  const std::vector<std::string> life = {"probe",       "open",          "lower",         "reserve_resources",
                                         "place_weights", "seq_new_in|seq_new", "enter_prefill", "prefill|prefill_ex",
                                         "enter_decode", "launch|launch_batch", "read", "checkpoint",
                                         "seq_free",    "plan_free",     "close"};
  auto with = [&](std::vector<std::string> more) {
    std::vector<std::string> all = life;
    all.insert(all.end(), more.begin(), more.end());
    return all;
  };
  // One request of n tokens on a fresh engine and session.
  auto single = [replies](std::string name, std::string model, EngineOptions o, int n) {
    return [=](std::string* err) {
      auto e = load(model, o, err);
      if (!e) return false;
      Session s(e.get());
      if (!s.init(err)) return false;
      std::vector<int32_t> out;
      if (!gen(s, request(prompt(40, 0), n), &out, err)) return false;
      (*replies)[name] = out;
      return true;
    };
  };

  std::vector<Scenario> list;
  list.push_back({"plain", single("plain", tiny, options(false, "", 0), 12), life});
  list.push_back({"mtp", single("mtp", tiny, options(true, "mtp", 3), 12), life});
  list.push_back({block, single(block, tiny, options(true, block, block_width), 12), life});
  list.push_back({"dspark", single("dspark", dspark, options(true, "dspark", 7), 12), life});

  // The tiny model's drafters are random: their drafts are refused.  Here a session's drafts are the reply itself
  // (set_oracle, as golden_test's long accepted runs): the rounds accept them all, and what follows an accepted run
  // (the drafter's state rolled forward past it) runs too.
  list.push_back({"mtp_oracle",
                  [=](std::string* err) {
                    auto e = load(tiny, options(true, "mtp", 3), err);
                    if (!e) return false;
                    const std::vector<int32_t> p = prompt(40, 0);
                    std::vector<int32_t> reply, again;
                    {
                      Session s(e.get());
                      if (!s.init(err) || !gen(s, request(p, 16), &reply, err)) return false;
                    }
                    Session s(e.get());
                    if (!s.init(err)) return false;
                    std::vector<int32_t> drafts = p;
                    drafts.insert(drafts.end(), reply.begin(), reply.end());
                    if (e->api()->set_oracle(s.seq(), drafts.data(), int32_t(drafts.size())) != 0)
                      return *err = "set_oracle refused", false;
                    if (!gen(s, request(p, 16), &again, err)) return false;
                    if (again != reply) return *err = "the reply with every draft accepted differs", false;
                    return true;
                  },
                  with({"set_oracle"})});

  // Two sessions on one engine, their requests advanced in turns: both prefill, then their rounds interleave.
  list.push_back({"dual_session",
                  [=](std::string* err) {
                    auto e = load(tiny, options(true, "mtp", 3), err);
                    if (!e) return false;
                    Session a(e.get()), b(e.get());
                    if (!a.init(err) || !b.init(err)) return false;
                    const GenerateRequest ra = request(prompt(40, 0), 12), rb = request(prompt(33, 5), 12);
                    std::vector<int32_t> ta, tb;
                    {
                      Generation ga(&a, ra, collect(&ta)), gb(&b, rb, collect(&tb));
                      for (int guard = 0; (!ga.done() || !gb.done()) && guard < 100000; ++guard) {
                        if (!ga.done()) ga.advance(true);
                        if (!gb.done()) gb.advance(true);
                      }
                      if (!ga.done() || !gb.done()) return *err = "the two requests never finished", false;
                      if (ga.failed()) return *err = "session a: " + ga.error(), false;
                      if (gb.failed()) return *err = "session b: " + gb.error(), false;
                    }
                    (*replies)["dual_session.a"] = ta;
                    (*replies)["dual_session.b"] = tb;
                    return true;
                  },
                  life});

  // A conversation on one session: its prompt with checkpoints at message boundaries (16, 32) and one kept (32);
  // then the reply cut short and continued (back into the reply: a rewind inside the window); then an edit at 36,
  // past the kept checkpoint (restored from it); then one at 20, before it.
  list.push_back({"rollback_checkpoint",
                  [=](std::string* err) {
                    auto e = load(tiny, options(true, "mtp", 3), err);
                    if (!e) return false;
                    Session s(e.get());
                    if (!s.init(err)) return false;
                    const std::vector<int32_t> p = prompt(48, 1);
                    std::vector<int32_t> r1, r2, r3, r4;
                    if (!gen(s, request(p, 10, {16, 32}, 32), &r1, err)) return false;
                    std::vector<int32_t> p2 = p;
                    p2.insert(p2.end(), r1.begin(), r1.begin() + 4);
                    if (!gen(s, request(p2, 6, {16, 32, 48}, 48), &r2, err)) return false;
                    std::vector<int32_t> p3(p.begin(), p.begin() + 36);
                    for (int i = 0; i < 9; ++i) p3.push_back(int32_t(200 + i));
                    if (!gen(s, request(p3, 6, {16, 32}, 32), &r3, err)) return false;
                    std::vector<int32_t> p4(p.begin(), p.begin() + 20);
                    for (int i = 0; i < 12; ++i) p4.push_back(int32_t(150 + i));
                    if (!gen(s, request(p4, 6, {16}, 16), &r4, err)) return false;
                    (*replies)["rollback_checkpoint"] = r4;
                    return true;
                  },
                  with({"restore", "rewind"})});

  // Turns of one chat on a plain engine: the reply and a new message appended (the prefix reused), then the first
  // message edited in its middle (reused up to the edit), then a prompt that shares nothing.
  list.push_back({"edited_prompt",
                  [=](std::string* err) {
                    auto e = load(tiny, options(false, "", 0), err);
                    if (!e) return false;
                    Session s(e.get());
                    if (!s.init(err)) return false;
                    const std::vector<int32_t> p = prompt(40, 2);
                    std::vector<int32_t> r1, r2, r3, r4;
                    if (!gen(s, request(p, 8, {24}), &r1, err)) return false;
                    std::vector<int32_t> p2 = p;
                    p2.insert(p2.end(), r1.begin(), r1.end());
                    for (int i = 0; i < 10; ++i) p2.push_back(int32_t(100 + i));
                    if (!gen(s, request(p2, 8, {24, 40}), &r2, err)) return false;
                    std::vector<int32_t> p3 = p;
                    p3[28] = int32_t((p3[28] + 17) % 251 + 1);
                    if (!gen(s, request(p3, 8, {24}), &r3, err)) return false;
                    if (!gen(s, request(prompt(30, 9), 8), &r4, err)) return false;
                    (*replies)["edited_prompt"] = r3;
                    return true;
                  },
                  with({"rewind"})});
  return list;
}

bool has(const AbiTrace& t, const std::string& alternatives) {
  size_t from = 0;
  while (from <= alternatives.size()) {
    const size_t bar = alternatives.find('|', from);
    const std::string name = alternatives.substr(from, bar == std::string::npos ? std::string::npos : bar - from);
    if (AbiRecorder::count(t, name) > 0) return true;
    if (bar == std::string::npos) break;
    from = bar + 1;
  }
  return false;
}

// Drafts the rounds read accepted ("acc=N" of each read).
int accepted(const AbiTrace& t) {
  int n = 0;
  for (const auto& e : t) {
    const size_t at = e.name == "read" ? e.args.find(" acc=") : std::string::npos;
    if (at != std::string::npos) n += std::atoi(e.args.c_str() + at + 5);
  }
  return n;
}

std::string counts(const AbiTrace& t) {
  std::map<std::string, int> n;
  for (const auto& e : t) ++n[e.name];
  std::string out;
  for (const auto& [name, c] : n) out += (out.empty() ? "" : ", ") + name + " " + std::to_string(c);
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string s = argv[i];
    auto value = [&](std::string* to) {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "%s needs a value\n", s.c_str());
        std::exit(2);
      }
      *to = argv[++i];
    };
    if (s == "--dump") {
      value(&a.dump);
    } else if (s == "--compare") {
      value(&a.compare);
    } else if (s == "--only") {
      value(&a.only);
    } else if (s == "--print") {
      a.print = true;
    } else if (a.assets.empty() && !s.empty() && s[0] != '-') {
      a.assets = s;
    } else {
      std::fprintf(stderr, "usage: abi_trace_test ASSETS [--dump DIR] [--compare DIR] [--only NAME] [--print]\n");
      return 2;
    }
  }
  if (a.assets.empty()) {
    std::fprintf(stderr, "usage: abi_trace_test ASSETS [--dump DIR] [--compare DIR] [--only NAME] [--print]\n");
    return 2;
  }
  flyx::test::print_passes = true;
  // Even at a fixed width, the time spent on the host decides whether another launch precedes
  // the next read. Give every turn the same zero duration in both traces.
  const os::ScopedNowMsForTest clock([] { return 1.0; });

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
  AbiRecorder rec(cpu);
  check(rec.api()->abi_version == cpu->abi_version && rec.api()->struct_size == cpu->struct_size &&
            std::strcmp(rec.api()->name, cpu->name) == 0,
        "the recording table keeps the backend's ABI version, size and name");
  flyx_test_delegate(rec.api());
  if (!a.dump.empty()) std::filesystem::create_directories(std::filesystem::path(a.dump));

  std::map<std::string, std::vector<int32_t>> replies;
  int ran = 0;
  for (const Scenario& sc : scenarios(a.assets, &replies)) {
    if (!a.only.empty() && sc.name != a.only) continue;
    ++ran;
    AbiTrace runs[2];
    bool ok = true;
    for (AbiTrace& t : runs) {
      rec.reset();
      std::string why;
      const bool ran_ok = sc.run(&why);
      check(ran_ok, sc.name + ": runs (" + (ran_ok ? std::string("ok") : why) + ")");
      ok = ok && ran_ok;
      t = rec.events();
    }
    const AbiTrace& t = runs[0];
    std::string polls;
    for (const auto& [name, c] : rec.volatile_counts()) polls += " " + name + " " + std::to_string(c);
    std::printf("%s: %zu calls (%s); polls, not recorded:%s\n", sc.name.c_str(), t.size(), counts(t).c_str(),
                polls.empty() ? " none" : polls.c_str());
    if (a.print) std::printf("%s", AbiRecorder::format(t).c_str());
    if (!ok) continue;
    for (const std::string& m : sc.milestones) check(has(t, m), sc.name + ": the trace has " + m);
    // 16 tokens, rounds of 3 drafts: the first token is the prompt's, then every round takes its 3 drafts and its own.
    if (sc.name == "mtp_oracle")
      check(accepted(t) == 12, sc.name + ": the rounds accept every given draft (" + std::to_string(accepted(t)) +
                                   " accepted, 12 expected)");
    const std::string d = AbiRecorder::diff(runs[0], runs[1]);
    check(d.empty(), sc.name + ": two runs make the same calls" + (d.empty() ? "" : "\n" + d));
    const std::string file = sc.name + ".trace";
    if (!a.dump.empty()) {
      const std::string path = (std::filesystem::path(a.dump) / file).string();
      check(AbiRecorder::save(path, t, sc.name, &err), sc.name + ": saved to " + path + (err.empty() ? "" : ": " + err));
    }
    if (!a.compare.empty()) {
      AbiTrace base;
      const std::string path = (std::filesystem::path(a.compare) / file).string();
      if (!AbiRecorder::load(path, &base, &err)) {
        check(false, sc.name + ": " + err);
      } else {
        const std::string c = AbiRecorder::diff(base, t);
        check(c.empty(), sc.name + ": the calls " + path + " holds" + (c.empty() ? "" : "\n" + c));
      }
    }
  }
  check(ran > 0, "a scenario ran" + (a.only.empty() ? std::string() : " (--only " + a.only + ")"));
  // Two sessions taking turns give each what it gives alone (gate 4's: the rounds of another sequence change nothing).
  if (replies.count("mtp") && replies.count("dual_session.a"))
    check(replies["mtp"] == replies["dual_session.a"], "dual_session: a session beside another replies as alone");
  flyx_test_delegate(nullptr);
  return flyx::test::finish("abi_trace_test");
}
