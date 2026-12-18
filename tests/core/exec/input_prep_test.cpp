// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Input preparation (core/exec/input_prep.h): what the core asks a backend to read ahead of a request's inputs
// (flyx_backend_api::prefetch_inputs, ABI 131), and when.
//   1. lookahead_rows: the rows a prefill pass reads ahead, at the explicit chunk (aligned), the unified schedule's
//      next pass, the cut a pass stops at, or across passes to the prompt's end, at most kEarlyPrefetchCap;
//   2. prefetch_vision / prefetch_prompt_tables: the requests they make, and nothing without the hook, a model, a
//      session or rows;
//   3. interfaces::PrefetchOffer: its defaults and same_read;
//   4. on the tiny Qwen 4 VLM (cpu_ref, its calls recorded): Engine::encode_image asks FLYX_PREFETCH_VISION before the
//      CPU decodes the image (an image whose bytes do not decode is asked for and then refused) and not for an image
//      the cache holds; Generation::prefill asks FLYX_PREFETCH_PLE | FLYX_PREFETCH_EMBED for each pass before its
//      publish and its prefill_ex, with the pass's own tokens and history, for a text prompt and a prompt with an
//      image alike; the tokens generated are those of the backend without the hook.
//   5. on CUDA (input_prep_cuda, BACKEND cuda): the same, its own read-ahead run under the recording (the PLE table on
//      disk with no row cache, the encoder on disk), the tokens those of CUDA without prefetch_inputs (gate 4).
// usage: input_prep_test QWEN4EXP_DIR [BACKEND] (tests/e2e/make_qwen4exp.py's models; BACKEND cpu_ref by default)
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/exec/input_prep.h"
#include "core/os/os.h"
#include "core/interfaces/prefetch_offer.h"
#include "core/interfaces/vision.h"
#include "core/session/session.h"
#include "core/vision/image.h"
#include "flyx/backend_abi.h"
#include "tests/common/check.h"

namespace {

using namespace flyx;
using flyx::test::check;

// ---- 1. lookahead_rows ------------------------------------------------------------------------------------------

void test_lookahead_rows() {
  using input_prep::PassWindow;
  using input_prep::lookahead_rows;
  using input_prep::kEarlyPrefetchCap;
  const std::vector<int> no_cuts;
  const std::vector<int> cuts = {24, 56};

  PassWindow w;
  w.n = 100;
  w.unified = true;
  check(lookahead_rows(w) == 100, "unified automatic passes: to the prompt's end");
  w.cuts = cuts;
  check(lookahead_rows(w) == 100, "unified automatic passes look across cuts");
  w.pos = 40;
  check(lookahead_rows(w) == 60, "unified automatic passes: from pos to the end");
  w.n = 200000;
  w.pos = 0;
  check(lookahead_rows(w) == kEarlyPrefetchCap, "at most kEarlyPrefetchCap rows");
  w.pos = w.n;
  check(lookahead_rows(w) == 0, "nothing at the prompt's end");
  w.pos = w.n + 5;
  check(lookahead_rows(w) == 0, "nothing past the prompt's end");

  // An explicit chunk: the next pass, cut at the cut it stops at.
  PassWindow e;
  e.n = 100;
  e.unified = true;
  e.explicit_chunk = 32;
  e.cuts = no_cuts;
  check(lookahead_rows(e) == 32, "explicit chunk: one pass");
  e.pos = 96;
  check(lookahead_rows(e) == 4, "explicit chunk: the last pass's rows");
  e.pos = 0;
  e.align = 16;
  e.explicit_chunk = 40;
  check(lookahead_rows(e) == 32, "explicit chunk aligned down (40 at 16: 32)");
  e.explicit_chunk = 8;
  check(lookahead_rows(e) == 16, "explicit chunk below the alignment: one aligned block");
  e.align = 1;
  e.explicit_chunk = 64;
  e.cuts = cuts;
  e.cut = 0;
  check(lookahead_rows(e) == 24, "align 1: a pass crosses no cut");
  e.align = 8;
  check(lookahead_rows(e) == 56, "align > 1: a pass may cross the next cut, never a second");
  e.pos = 24;
  e.cut = 1;
  check(lookahead_rows(e) == 64, "align > 1 past the last cut but one: the chunk");
  e.planned_next_rows = 40;
  check(lookahead_rows(e) == 40, "the unified schedule's next pass where it has one");
  e.unified = false;
  check(lookahead_rows(e) == 64, "outside the unified loop the schedule is not read");
  e.active_chunk = 16;
  check(lookahead_rows(e) == 16, "outside the unified loop: at most the engine's chunk");
}

// ---- 2. the requests ----------------------------------------------------------------------------------------------

struct Recorded {
  uint32_t flags = 0;
  const flyx_bmodel* m = nullptr;
  flyx_seq* seq = nullptr;
  int32_t pos = -1;
  std::vector<int32_t> tokens, prev;
  bool tokens_null = true, prev_null = true;
};
std::vector<Recorded> g_fake;
void fake_prefetch(const flyx_bmodel* m, const flyx_prefetch_req* req) {
  Recorded r;
  r.m = m;
  r.flags = req->flags;
  r.seq = req->seq;
  r.pos = req->pos;
  r.tokens_null = req->tokens == nullptr;
  r.prev_null = req->prev_tokens == nullptr;
  if (req->tokens) r.tokens.assign(req->tokens, req->tokens + req->n);
  if (req->prev_tokens) r.prev.assign(req->prev_tokens, req->prev_tokens + req->n_prev);
  g_fake.push_back(std::move(r));
}

void test_requests() {
  flyx_backend_api api{};
  auto* m = reinterpret_cast<const flyx_bmodel*>(uintptr_t(0x1000));
  auto* seq = reinterpret_cast<flyx_seq*>(uintptr_t(0x2000));
  std::vector<int32_t> prompt(40);
  for (int i = 0; i < 40; ++i) prompt[size_t(i)] = 100 + i;

  g_fake.clear();
  input_prep::prefetch_vision(&api, m);
  input_prep::prefetch_prompt_tables(&api, m, seq, prompt, 0, 8);
  input_prep::prefetch_vision(nullptr, m);
  check(g_fake.empty(), "no prefetch_inputs: nothing asked");

  api.prefetch_inputs = fake_prefetch;
  input_prep::prefetch_vision(&api, nullptr);
  input_prep::prefetch_prompt_tables(&api, nullptr, seq, prompt, 0, 8);
  input_prep::prefetch_prompt_tables(&api, m, nullptr, prompt, 0, 8);
  input_prep::prefetch_prompt_tables(&api, m, seq, prompt, 0, 0);
  input_prep::prefetch_prompt_tables(&api, m, seq, prompt, 40, 8);
  input_prep::prefetch_prompt_tables(&api, m, seq, prompt, -1, 8);
  check(g_fake.empty(), "no model, no session, no rows: nothing asked");

  input_prep::prefetch_vision(&api, m);
  check(g_fake.size() == 1 && g_fake[0].flags == FLYX_PREFETCH_VISION && g_fake[0].m == m && !g_fake[0].seq &&
            g_fake[0].tokens_null && g_fake[0].prev_null,
        "prefetch_vision: FLYX_PREFETCH_VISION alone, no session or tokens");

  g_fake.clear();
  input_prep::prefetch_prompt_tables(&api, m, seq, prompt, 0, 16);
  input_prep::prefetch_prompt_tables(&api, m, seq, prompt, 5, 10);
  input_prep::prefetch_prompt_tables(&api, m, seq, prompt, 30, 64);
  check(g_fake.size() == 3, "three prompt-table requests");
  const uint32_t tables = FLYX_PREFETCH_PLE | FLYX_PREFETCH_EMBED;
  if (g_fake.size() == 3) {
    const auto& a = g_fake[0];
    check(a.flags == tables && a.seq == seq && a.pos == 0 &&
              a.tokens == std::vector<int32_t>(prompt.begin(), prompt.begin() + 16) && a.prev_null,
          "at 0: the pass's tokens, no history");
    const auto& b = g_fake[1];
    check(b.pos == 5 && b.tokens == std::vector<int32_t>(prompt.begin() + 5, prompt.begin() + 15) &&
              b.prev == std::vector<int32_t>(prompt.begin(), prompt.begin() + 5),
          "at 5: the five tokens before it");
    const auto& c = g_fake[2];
    check(c.pos == 30 && c.tokens == std::vector<int32_t>(prompt.begin() + 30, prompt.end()) &&
              c.prev == std::vector<int32_t>(prompt.begin() + 22, prompt.begin() + 30),
          "at 30: rows clipped at the prompt's end, the 8 tokens before it");
  }
}

// ---- 3. the offer ---------------------------------------------------------------------------------------------------

void test_offer() {
  using interfaces::PrefetchOffer;
  const PrefetchOffer none;
  check(none.cover == interfaces::PrefetchCover::kMiss && none.io == interfaces::PrefetchIoStatus::kNone &&
            none.block == -1 && none.generation == 0 && none.content_hash == 0 && none.covered == 0 &&
            none.rows == 0 && none.host_lease_bytes == 0,
        "an offer of nothing: a miss with no read");
  PrefetchOffer a;
  a.kind = interfaces::PrefetchKind::kPleTable;
  a.block = 3;
  a.generation = 7;
  a.content_hash = 0xabc;
  a.cover = interfaces::PrefetchCover::kFull;
  a.covered = 32;
  PrefetchOffer b = a;
  b.cover = interfaces::PrefetchCover::kPrefix;
  b.covered = 16;
  b.host_lease_bytes = 4096;
  check(interfaces::same_read(a, b), "same read, whatever it covers");
  b.generation = 8;
  check(!interfaces::same_read(a, b), "a later read of the same rows is another");
  b = a;
  b.kind = interfaces::PrefetchKind::kTokenEmbedding;
  check(!interfaces::same_read(a, b), "another table kind is another read");
  static_assert(uint8_t(interfaces::PrefetchKind::kVisionWeights) == 2);
  static_assert(uint8_t(interfaces::PrefetchCover::kFull) == 2 && uint8_t(interfaces::PrefetchIoStatus::kFailed) == 3);
}

// ---- 4. on the tiny VLM ---------------------------------------------------------------------------------------------

struct Event {
  enum Kind { kPrefetch, kEncodeVision, kEnterPrefill, kPrefill, kPrefillEx } kind = kPrefetch;
  uint32_t flags = 0;
  bool has_seq = false;
  int32_t pos = -1;
  std::vector<int32_t> tokens, prev;
};
std::mutex g_mu;
std::vector<Event> g_events;
const flyx_backend_api* g_real = nullptr;  // the backend under the recording table
flyx_backend_api g_api{};                 // it, recorded
flyx_backend_api g_plain{};               // it, without prefetch_inputs

void push(Event ev) {
  std::lock_guard<std::mutex> lock(g_mu);
  g_events.push_back(std::move(ev));
}
std::vector<Event> take() {
  std::lock_guard<std::mutex> lock(g_mu);
  std::vector<Event> out = std::move(g_events);
  g_events.clear();
  return out;
}

void rec_prefetch(const flyx_bmodel* m, const flyx_prefetch_req* req) {
  Event ev;
  ev.flags = req->flags;
  ev.has_seq = req->seq != nullptr;
  ev.pos = req->pos;
  if (req->tokens) ev.tokens.assign(req->tokens, req->tokens + req->n);
  if (req->prev_tokens) ev.prev.assign(req->prev_tokens, req->prev_tokens + req->n_prev);
  push(std::move(ev));
  if (g_real->prefetch_inputs) g_real->prefetch_inputs(m, req);  // the backend's own read-ahead, where it has one
}
int rec_encode(flyx_plan* p, const flyx_vision_input* in, float* out, int32_t cap, int32_t* rows) {
  Event ev;
  ev.kind = Event::kEncodeVision;
  push(std::move(ev));
  return g_real->encode_vision(p, in, out, cap, rows);
}
int rec_enter_prefill(flyx_bmodel* m, const flyx_res_pass_plan* plan) {
  Event ev;
  ev.kind = Event::kEnterPrefill;
  push(std::move(ev));
  return g_real->enter_prefill(m, plan);
}
int rec_prefill(flyx_plan* p, flyx_seq* s, const int32_t* t, int32_t n, const flyx_gen_params* g) {
  Event ev;
  ev.kind = Event::kPrefill;
  ev.tokens.assign(t, t + n);
  push(std::move(ev));
  return g_real->prefill(p, s, t, n, g);
}
int rec_prefill_ex(flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* g) {
  Event ev;
  ev.kind = Event::kPrefillEx;
  if (in->tokens) ev.tokens.assign(in->tokens, in->tokens + in->n);
  if (in->prev_tokens) ev.prev.assign(in->prev_tokens, in->prev_tokens + in->n_prev_tokens);
  push(std::move(ev));
  return g_real->prefill_ex(p, s, in, g);
}
const flyx_backend_api* rec_entry() { return &g_api; }
const flyx_backend_api* plain_entry() { return &g_plain; }

std::shared_ptr<interfaces::ImageInput> make_ppm(int w, int h, uint8_t bias) {
  const std::string hdr = "P6\n" + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
  std::vector<uint8_t> bytes(hdr.begin(), hdr.end());
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      bytes.push_back(uint8_t((x * 7 + y * 3 + bias) & 255));
      bytes.push_back(uint8_t((x * 5 + y * 11 + bias) & 255));
      bytes.push_back(uint8_t((x * 13 + y * 2 + bias) & 255));
    }
  auto img = std::make_shared<interfaces::ImageInput>();
  std::string err;
  check(vision::make_image_from_bytes(std::move(bytes), "image/x-portable-pixmap", "", img.get(), &err), err);
  return img;
}

// The prompt of tests/e2e/qwen4exp_test.cpp's multimodal requests: text, the image's placeholder span, text.
GenerateRequest multimodal_request(const Engine& engine, const interfaces::ImageInput& img,
                                   const vision::CachedVision& cv) {
  const auto* vis = engine.model().vision();
  const int32_t img_pad = vis->placeholder_token();
  GenerateRequest req;
  for (int i = 0; i < 20; ++i) req.prompt.push_back(10 + i);
  req.prompt.push_back(img_pad - 1);
  const int32_t span_start = int32_t(req.prompt.size());
  for (int i = 0; i < cv.n_embeds; ++i) req.prompt.push_back(img_pad);
  req.prompt.push_back(img_pad + 1);
  for (int i = 0; i < 30; ++i) req.prompt.push_back(40 + (i * 7) % 50);
  interfaces::MediaSpan span{};
  span.token_pos = span_start;
  span.n_tokens = cv.n_embeds;
  span.sha256 = img.sha256;
  for (int g = 0; g < 3; ++g) span.grid_thw[g] = cv.grid_thw[size_t(g)];
  span.n_embeds = cv.n_embeds;
  req.media_spans.push_back(span);
  req.prompt_embeds = cv.embeds;
  for (int i = 0; i < cv.n_embeds; ++i) req.prompt_embed_rows.push_back(span_start + i);
  auto pos = vis->build_positions(req.prompt, req.media_spans);
  req.has_mrope = pos.is_3d;
  req.pos_3d = std::move(pos.pos_3d);
  req.pos_rope_deltas = std::move(pos.pos_rope_deltas);
  req.rope_delta = pos.rope_delta;
  req.max_new_tokens = 6;
  req.ignore_eos = true;
  return req;
}

std::vector<int32_t> run(Engine& engine, const GenerateRequest& req, const std::string& what) {
  Session s(&engine);
  std::string err;
  check(s.init(&err), what + ": session init: " + err);
  std::vector<int32_t> out;
  GenerateResult res;
  const int rc = generate(s, req,
                          [&](std::string_view, const int32_t* t, int n) {
                            out.insert(out.end(), t, t + n);
                            return true;
                          },
                          &res, &err);
  check(rc == 0, what + ": generate: " + err);
  return out;
}

// Each prefill pass (prefill or prefill_ex) follows one FLYX_PREFETCH_PLE | FLYX_PREFETCH_EMBED request made before
// its publish (enter_prefill, where the pass has one), whose range starts at the pass's first token and holds its
// tokens, with the pass's history.
void check_passes(const std::vector<Event>& events, const std::vector<int32_t>& prompt, const std::string& what) {
  const uint32_t tables = FLYX_PREFETCH_PLE | FLYX_PREFETCH_EMBED;
  int passes = 0;
  bool ok = true;
  const Event* asked = nullptr;
  int32_t at = 0;  // the next pass's first position, its passes in order
  for (const Event& ev : events) {
    if (ev.kind == Event::kPrefetch) {
      if (asked || ev.flags != tables || !ev.has_seq) ok = false;
      asked = &ev;
    } else if (ev.kind == Event::kEnterPrefill) {
      if (!asked) ok = false;  // published before its read-ahead was asked
    } else if (ev.kind == Event::kPrefill || ev.kind == Event::kPrefillEx) {
      ++passes;
      // The range read ahead starts where the pass does; a pass that ends past it (one kept from ending inside an
      // image's span) reads the rest itself.
      const size_t common = asked ? std::min(asked->tokens.size(), ev.tokens.size()) : 0;
      if (!asked || asked->pos != at || common == 0 ||
          !std::equal(ev.tokens.begin(), ev.tokens.begin() + common, asked->tokens.begin()) ||
          !std::equal(ev.tokens.begin(), ev.tokens.end(), prompt.begin() + at))
        ok = false;
      const int32_t n_prev = std::min(at, input_prep::kMaxPrevTokens);
      if (asked && asked->prev != std::vector<int32_t>(prompt.begin() + (at - n_prev), prompt.begin() + at)) ok = false;
      at += int32_t(ev.tokens.size());
      asked = nullptr;
    }
  }
  check(ok && passes > 1 && at >= int32_t(prompt.size()) - 1,
        what + ": every prefill pass (" + std::to_string(passes) +
            ") asked PLE | EMBED for its own rows and history before its publish and its pass");
}

// The tokens of a text prompt and of one with an image (encoded by the engine itself).
struct Outputs {
  std::vector<int32_t> text, image;
};
GenerateRequest text_request() {
  GenerateRequest text;
  for (int i = 0; i < 70; ++i) text.prompt.push_back(3 + (i * 11) % 60);
  text.max_new_tokens = 6;
  text.ignore_eos = true;
  return text;
}

// Engines of the tiny Qwen 4 VLM on `table`: its PLE table read from the file (no row cache), its encoder kept where
// the options keep it (on CUDA: on disk), the backend's own read-ahead where the table has one.
bool load(Engine& engine, const std::string& dir, const std::string& table, std::string* err) {
  EngineOptions opt;
  opt.backend = table;
  opt.prefill_chunk = 16;
  opt.max_ctx = 128;
  opt.drafter = "none";
  opt.speculative = false;
  opt.mmproj_file = dir + "/qwen4exp_mmproj.gguf";
  opt.vision_device = "disk";
  opt.ple_placement = FLYX_PLE_DISK;
  opt.ple_hot_bytes = 0;
  return engine.load(dir + "/qwen4exp_parent.gguf", opt, err);
}

void test_engine(const std::string& dir, const std::string& backend) {
  EngineOptions bo;
  bo.backend = backend;
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(bo, &lib, &g_real, &device, &err)) {
    check(false, backend + ": open: " + err);
    return;
  }
  if (backend == "cpu_ref") check(g_real->prefetch_inputs == nullptr, "cpu_ref offers no prefetch_inputs");
  if (backend == "cuda") check(g_real->prefetch_inputs != nullptr, "CUDA offers prefetch_inputs");
  // Both keep the backend's name (the engine's load reads it: CUDA's unified load); registered under their own.
  g_api = *g_real;
  g_api.prefetch_inputs = rec_prefetch;
  g_api.encode_vision = rec_encode;
  if (g_real->enter_prefill) g_api.enter_prefill = rec_enter_prefill;
  g_api.prefill = rec_prefill;
  g_api.prefill_ex = rec_prefill_ex;
  g_plain = *g_real;
  g_plain.prefetch_inputs = nullptr;
  register_builtin_backend("test-input-prep", rec_entry);
  register_builtin_backend("test-input-prep-plain", plain_entry);
  using Cached = std::shared_ptr<const vision::CachedVision>;
  const auto img = make_ppm(64, 64, 9);
  const std::string on = " (" + backend + ")";

  // Without prefetch_inputs first (a backend may hold one model at a time).
  Outputs plain;
  {
    Engine engine;
    if (!load(engine, dir, "test-input-prep-plain", &err)) {
      check(false, "load without prefetch_inputs" + on + ": " + err);
      return;
    }
    check(engine.has_vision(), "the tiny Qwen 4 VLM has its encoder" + on);
    Cached cv;
    check(engine.encode_image(*img, 4, &cv, &err), "encode_image without prefetch_inputs" + on + ": " + err);
    plain.text = run(engine, text_request(), "text prompt without prefetch_inputs" + on);
    if (cv) plain.image = run(engine, multimodal_request(engine, *img, *cv), "image without prefetch_inputs" + on);
  }

  Engine engine;
  if (!load(engine, dir, "test-input-prep", &err)) {
    check(false, "recording load" + on + ": " + err);
    return;
  }
  take();

  // Beat 0: before the CPU's decode, on a miss only.
  Cached cv;
  check(engine.encode_image(*img, 4, &cv, &err), "encode_image" + on + ": " + err);
  auto ev = take();
  check(ev.size() == 2 && ev[0].kind == Event::kPrefetch && ev[0].flags == FLYX_PREFETCH_VISION && !ev[0].has_seq &&
            ev[0].tokens.empty() && ev[1].kind == Event::kEncodeVision,
        "an image the cache misses: FLYX_PREFETCH_VISION, then its encode" + on);
  Cached again;
  check(engine.encode_image(*img, 4, &again, &err) && again && cv && again->embeds == cv->embeds,
        "the same image again: the cache's" + on);
  check(take().empty(), "an image the cache holds asks nothing" + on);
  interfaces::ImageInput bad;
  std::vector<uint8_t> junk = {'n', 'o', 't', ' ', 'a', 'n', ' ', 'i', 'm', 'a', 'g', 'e'};
  check(vision::make_image_from_bytes(std::move(junk), "image/png", "", &bad, &err), err);
  bool client = false;
  Cached refused;
  check(!engine.encode_image(bad, 4, &refused, &err, &client) && client,
        "bytes that do not decode are refused" + on);
  ev = take();
  check(ev.size() == 1 && ev[0].kind == Event::kPrefetch && ev[0].flags == FLYX_PREFETCH_VISION,
        "the encoder's weights are asked for before the image's decode (which then refused it)" + on);

  // Beat 2: every prefill pass, a text prompt and one with an image alike; the tokens without the hook.
  const GenerateRequest text = text_request();
  const auto text_tokens = run(engine, text, "text prompt" + on);
  check_passes(take(), text.prompt, "text prompt" + on);
  check(!text_tokens.empty() && text_tokens == plain.text,
        "text prompt: the tokens of the backend without prefetch_inputs" + on);
  if (!cv) return;
  const GenerateRequest mm = multimodal_request(engine, *img, *cv);
  const auto mm_tokens = run(engine, mm, "prompt with an image" + on);
  check_passes(take(), mm.prompt, "prompt with an image" + on);
  check(!mm_tokens.empty() && mm_tokens == plain.image,
        "prompt with an image: the tokens of the backend without prefetch_inputs" + on);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) {
    std::fprintf(stderr, "usage: input_prep_test QWEN4EXP_DIR [BACKEND]\n");
    return 2;
  }
  const std::string backend = argc == 3 ? argv[2] : "cpu_ref";
  if (backend == "cpu_ref") {
    test_lookahead_rows();
    test_requests();
    test_offer();
  }
  test_engine(argv[1], backend);
  return flyx::test::finish("input_prep_test");
}
