// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Bench per-request width and prefix reuse. The width override shares the --prefill-chunk lowering
// path and must be restored before the next request. Disabling reuse starts a repeated prompt at row zero.
// JSONL parsing itself is covered by the CLI test (bench_per_request_width_test.py); here the Request and
// GenerateRequest defaults and prepare_request plumbing are checked (omitted -> defaults).
//
//   bench_per_request_width_test MODEL.flyx   (the tiny model, cpu_ref backend)
#include <climits>
#include <cstdio>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/exec/request.h"
#include "core/session/session.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

int run_request(Engine& e, Session& s, GenerateRequest gen, GenerateResult* out, std::string* err) {
  TextSink sink = [](std::string_view, const int32_t*, int) { return true; };
  return generate(s, gen, sink, out, err);
}

void check_defaults_and_plumbing(Engine& e) {
  std::string err;
  Session s(&e);
  check(s.init(&err), "a session for plumbing checks " + err);
  // Request defaults (omitted in JSONL): no forced width, prefix reuse on.
  Request rq;
  check(rq.prefill_chunk_override == 0, "Request default: no forced width");
  check(rq.prefix_reuse, "Request default: prefix reuse on");
  check(rq.gen.prefill_chunk_override == 0, "Request.gen default: no forced width");
  check(rq.gen.prefix_reuse, "Request.gen default: prefix reuse on");
  // prepare_request copies per-request controls into the generation's request.
  ChatMessage user;
  user.role = "user";
  user.content = "Hello";
  rq.messages = {user};
  rq.gen.max_new_tokens = 2;
  rq.prefill_chunk_override = 512;
  rq.prefix_reuse = false;
  RenderedChat rc;
  PreparedRequest p;
  check(render_request(e.chat(), e.tokenizer(), rq, &rc, &err), "per-request controls render " + err);
  check(prepare_request(e, s, rq, rc, &p, &err), "per-request controls prepare " + err);
  check(p.gen.prefill_chunk_override == 512, "prepare_request plumbs prefill_chunk_override");
  check(!p.gen.prefix_reuse, "prepare_request plumbs prefix_reuse=false");
  // Omitted stays default through prepare.
  Request plain;
  ChatMessage plain_user;
  plain_user.role = "user";
  plain_user.content = "Hello";
  plain.messages = {plain_user};
  plain.gen.max_new_tokens = 2;
  check(render_request(e.chat(), e.tokenizer(), plain, &rc, &err), "plain request renders " + err);
  check(prepare_request(e, s, plain, rc, &p, &err), "plain request prepares " + err);
  check(p.gen.prefill_chunk_override == 0, "omitted prefill_chunk stays 0 through prepare");
  check(p.gen.prefix_reuse, "omitted prefix_reuse stays true through prepare");
}

void check_single_forced_width_path(Engine& e) {
  std::string err;
  const int load_chunk = e.prefill_chunk();
  check(load_chunk > 0, "the load has a prefill width");
  check(e.per_request_forced_rows() == 0, "no per-request force before any override");
  // Apply an override through the same lowering --prefill-chunk uses at load (set_pass_rows -> lower_prefill).
  const int forced = load_chunk >= 64 ? 32 : 64;  // a width different from the load's, small for the tiny model
  {
    std::string why;
    check(e.apply_per_request_prefill_chunk(forced, &why), "apply per-request forced width " + why);
    check(e.per_request_forced_rows() == forced, "forced flag holds the override");
    check(e.prefill_chunk() == forced, "engine width is the forced width (same lowering as --prefill-chunk)");
  }
  // Restore through the same lowering; nothing leaks to the next request.
  {
    std::string why;
    check(e.restore_prefill_chunk(load_chunk, &why), "restore the load width " + why);
    check(e.per_request_forced_rows() == 0, "forced flag cleared after restore");
    check(e.prefill_chunk() == load_chunk, "engine width back at the load's");
  }
  // Widening may join whole base chunks but must preserve a short tail, including one made by a checkpoint.
  {
    check(e.apply_per_request_prefill_chunk(192, &err), "widen the 64-row base " + err);
    check(e.prefill_end(0, 129, 129, 0) == 128 && e.prefill_end(0, 144, 144, 0) == 128 &&
              e.prefill_end(0, 145, 145, 0) == 145,
          "preserve tails up to a round and join the first longer tail");
    check(e.prefill_end(0, 192, 72, 0) == 64 && e.prefill_end(0, 192, 120, 0) == 128,
          "a checkpoint can make a short tail in the next chunk");
    check(e.prefill_end(0, 192, 192, 180) == 128, "a pass limit cannot split a base chunk");
    check(e.restore_prefill_chunk(load_chunk, &err), "restore after widening " + err);
  }
  // Generation with an override runs and restores: same tokens as the load width, engine back after.
  {
    Session s(&e);
    check(s.init(&err), "a session for a forced generation " + err);
    GenerateRequest gen;
    gen.prompt = {1, 5, 6, 7};
    gen.max_new_tokens = 4;
    gen.ignore_eos = true;
    gen.prefill_chunk_override = forced;
    GenerateResult res;
    check(run_request(e, s, gen, &res, &err) == 0, "a forced-width generation runs " + err);
    check(e.per_request_forced_rows() == 0, "forced flag cleared after the generation");
    check(e.prefill_chunk() == load_chunk, "engine width restored after the generation (no leak to next)");
  }
  // A second generation without an override runs at the load width (no stale override).
  {
    Session s(&e);
    check(s.init(&err), "a session for the next generation " + err);
    GenerateRequest gen;
    gen.prompt = {1, 5, 6, 7};
    gen.max_new_tokens = 4;
    gen.ignore_eos = true;
    GenerateResult res;
    check(run_request(e, s, gen, &res, &err) == 0, "the next generation runs at the load width " + err);
    check(e.prefill_chunk() == load_chunk, "still at the load width after an unforced generation");
  }
}

void check_prefix_reuse(Engine& e) {
  std::string err;
  Session s(&e);
  check(s.init(&err), "a session for prefix-reuse checks " + err);
  const std::vector<int32_t> prompt = {1, 5, 6, 7, 8, 9, 10, 11};
  // First run warms the session.
  GenerateRequest first;
  first.prompt = prompt;
  first.max_new_tokens = 2;
  first.ignore_eos = true;
  GenerateResult r1;
  check(run_request(e, s, first, &r1, &err) == 0, "first prompt runs " + err);
  // Same prompt again with reuse on: cached prefix tokens are reused.
  GenerateRequest again;
  again.prompt = prompt;
  again.max_new_tokens = 2;
  again.ignore_eos = true;
  again.prefix_reuse = true;
  GenerateResult r2;
  check(run_request(e, s, again, &r2, &err) == 0, "repeated prompt with prefix_reuse=true runs " + err);
  check(r2.usage.reused_tokens > 0, "prefix_reuse=true reuses cached prefix tokens");
  // Same prompt with reuse off: prefilled from token 0.
  GenerateRequest fresh;
  fresh.prompt = prompt;
  fresh.max_new_tokens = 2;
  fresh.ignore_eos = true;
  fresh.prefix_reuse = false;
  GenerateResult r3;
  check(run_request(e, s, fresh, &r3, &err) == 0, "repeated prompt with prefix_reuse=false runs " + err);
  check(r3.usage.reused_tokens == 0, "prefix_reuse=false prefills from token 0 (no cached reuse)");
  check(r3.usage.prompt_tokens == r2.usage.prompt_tokens, "both repeated prompts cover the same tokens");
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc < 2) {
    std::printf("usage: bench_per_request_width_test MODEL.flyx\n");
    return 2;
  }
  EngineOptions o;
  o.backend = "cpu_ref";
  o.speculative = false;
  for (int ctx : {128, 512}) {
    o.max_ctx = ctx;
    Engine automatic;
    std::string why;
    check(automatic.load(argv[1], o, &why), "load with automatic prefill width " + why);
    check(automatic.prefill_base() == (ctx == 128 ? 128 : 256), "automatic base respects the context and 256-row cap");
  }
  o.max_ctx = 512;
  o.prefill_chunk = 64;
  Engine e;
  std::string err;
  if (!e.load(argv[1], o, &err)) {
    std::printf("load failed: %s\n", err.c_str());
    return 1;
  }
  check(e.prefill_chunk() == 64, "the load's forced width (--prefill-chunk path)");
  check_defaults_and_plumbing(e);
  check_single_forced_width_path(e);
  check_prefix_reuse(e);
  // An invalid override is refused, never applied.
  {
    std::string why;
    check(!e.apply_per_request_prefill_chunk(0, &why), "prefill_chunk 0 refused");
    check(e.per_request_forced_rows() == 0, "refused override leaves no forced flag");
  }
  return flyx::test::finish("bench_per_request_width_test");
}
