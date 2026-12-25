// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit tests for per-token logprobs, ops::logprobs_ref, ReplyText logprob tracking,
// ContentLogprobAligner, validate_score_spec, and tokenize_continuation.
//
//   score_unit_test [TINY.flyx] [TINY_LLAMA.flyx]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "core/exec/reply_text.h"
#include "core/exec/score.h"
#include "core/modelfile/modelfile.h"
#include "core/tokenizer/tokenizer.h"
#include "flyx/backend_abi.h"
#include "ops/sampling/ref.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

void test_logprobs_ref_basic() {
  // Exact values on a known vector: sum(exp(lp)) == 1, exact log_softmax.
  {
    const double z[5] = {1.0, 2.5, -0.5, 2.5, 0.0};
    double m = 2.5;
    double sum_exp = 0.0;
    for (double v : z) sum_exp += std::exp(v - m);
    const double lse = m + std::log(sum_exp);

    flyx_token_logprob lp{};
    ops::logprobs_ref(z, 5, 2, 5, &lp);
    check(std::fabs(double(lp.logprob) - (z[2] - lse)) < 1e-6, "logprobs_ref double exact target logprob");
    check(lp.n_top == 5, "logprobs_ref n_top == 5");
    // Equal-logit tie between id 1 and id 3 (both 2.5): lower token ID (1) wins.
    check(lp.top_ids[0] == 1 && lp.top_ids[1] == 3 && lp.top_ids[2] == 0 && lp.top_ids[3] == 4 && lp.top_ids[4] == 2,
          "logprobs_ref sorts descending and breaks ties by lower token id");
    double prob_sum = 0.0;
    for (int i = 0; i < 5; ++i) {
      check(std::fabs(double(lp.top_logprobs[i]) - (z[lp.top_ids[i]] - lse)) < 1e-6,
            "logprobs_ref top_logprobs exact");
      prob_sum += std::exp(double(lp.top_logprobs[i]));
    }
    check(std::fabs(prob_sum - 1.0) < 1e-5, "logprobs_ref exp(top_logprobs) sums to 1");
  }

  // Float overload matches double overload.
  {
    const float zf[4] = {-1.25f, 3.5f, 3.5f, 0.25f};
    const double zd[4] = {-1.25, 3.5, 3.5, 0.25};
    flyx_token_logprob lf{}, ld{};
    ops::logprobs_ref(zf, 4, 0, 4, &lf);
    ops::logprobs_ref(zd, 4, 0, 4, &ld);
    check(lf.logprob == ld.logprob && lf.n_top == ld.n_top, "logprobs_ref float overload matches double");
    bool top_eq = true;
    for (int i = 0; i < lf.n_top; ++i)
      top_eq = top_eq && lf.top_ids[i] == ld.top_ids[i] && lf.top_logprobs[i] == ld.top_logprobs[i];
    check(top_eq, "logprobs_ref float overload top_ids/top_logprobs identical to double");
  }

  // Large positive & negative shifts are shift-invariant.
  {
    const float base[4] = {0.1f, 1.3f, -2.0f, 0.7f};
    float pos[4], neg[4];
    for (int i = 0; i < 4; ++i) {
      pos[i] = base[i] + 1000000.f;
      neg[i] = base[i] - 1000000.f;
    }
    flyx_token_logprob lb{}, lp{}, ln{};
    ops::logprobs_ref(base, 4, 2, 4, &lb);
    ops::logprobs_ref(pos, 4, 2, 4, &lp);
    ops::logprobs_ref(neg, 4, 2, 4, &ln);
    check(std::isfinite(lp.logprob) && std::isfinite(ln.logprob), "logprobs_ref handles +/-1e6 shifts");
    check(std::fabs(lp.logprob - lb.logprob) < 1e-2f && std::fabs(ln.logprob - lb.logprob) < 1e-2f,
          "logprobs_ref is shift-invariant at +/-1e6");
  }

  // -inf entries, all-(-inf) row, NaN entries.
  {
    const float inf = std::numeric_limits<float>::infinity();
    const float z_mix[4] = {-inf, 2.0f, 2.0f, -inf};
    flyx_token_logprob lp{};
    ops::logprobs_ref(z_mix, 4, 1, 4, &lp);
    const float want = -std::log(2.0f);
    check(std::fabs(lp.logprob - want) < 1e-6f && lp.top_ids[0] == 1 && lp.top_ids[1] == 2 &&
              lp.top_logprobs[2] == -inf && lp.top_logprobs[3] == -inf,
          "logprobs_ref handles -inf entries");

    const float z_all_ninf[3] = {-inf, -inf, -inf};
    ops::logprobs_ref(z_all_ninf, 3, 0, 3, &lp);
    check(lp.logprob == -inf && lp.n_top == 3 && lp.top_ids[0] == 0 && lp.top_ids[1] == 1 && lp.top_ids[2] == 2,
          "logprobs_ref handles all -inf row");

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float z_nan[4] = {qnan, 1.0f, 3.0f, qnan};
    ops::logprobs_ref(z_nan, 4, 2, 4, &lp);
    check(std::isfinite(lp.logprob) && lp.top_ids[0] == 2 && lp.top_ids[1] == 1 &&
              lp.top_ids[2] == 0 && lp.top_ids[3] == 3 && std::isnan(lp.top_logprobs[2]),
          "logprobs_ref orders NaN below finite logits with lower-ID tie-breaking");
  }

  // top_k = 0, top_k = 20, top_k > vocab, target_id = -1, target_id out of range.
  {
    std::vector<float> v(32);
    for (int i = 0; i < 32; ++i) v[size_t(i)] = float(i) * 0.25f;
    flyx_token_logprob lp{};
    ops::logprobs_ref(v.data(), 32, 31, 0, &lp);
    check(lp.n_top == 0 && std::isfinite(lp.logprob) && lp.logprob < 0.f, "logprobs_ref top_k=0");

    ops::logprobs_ref(v.data(), 32, 31, FLYX_MAX_TOP_LOGPROBS, &lp);
    check(lp.n_top == FLYX_MAX_TOP_LOGPROBS && lp.top_ids[0] == 31 && lp.top_ids[19] == 12 &&
              lp.top_logprobs[0] == lp.logprob,
          "logprobs_ref top_k=20");

    ops::logprobs_ref(v.data(), 5, -1, 20, &lp);
    check(lp.n_top == 5 && lp.logprob == 0.f && lp.top_ids[0] == 4,
          "logprobs_ref clamps top_k to vocab and leaves logprob=0 for target_id=-1");

    ops::logprobs_ref(v.data(), 5, 999, 3, &lp);
    check(lp.n_top == 3 && lp.logprob == 0.f, "logprobs_ref ignores out-of-range target_id");
  }
}

void test_validate_score_spec() {
  std::string err;
  ScoreSpec s;
  s.continuations = {{1, 2, 3}};
  s.top_logprobs = 5;
  check(validate_score_spec(s, 100, 10, 64, &err), "validate_score_spec accepts valid spec: " + err);

  // Empty continuations
  ScoreSpec empty_outer;
  check(!validate_score_spec(empty_outer, 100, 10, 64, &err), "validate_score_spec rejects empty continuations");

  // Empty inner continuation
  ScoreSpec empty_inner;
  empty_inner.continuations = {{1, 2}, {}};
  check(!validate_score_spec(empty_inner, 100, 10, 64, &err), "validate_score_spec rejects empty inner continuation");

  // Out-of-vocab / negative token
  ScoreSpec neg_tok;
  neg_tok.continuations = {{-1}};
  check(!validate_score_spec(neg_tok, 100, 10, 64, &err), "validate_score_spec rejects negative token id");
  ScoreSpec oov_tok;
  oov_tok.continuations = {{100}};
  check(!validate_score_spec(oov_tok, 100, 10, 64, &err), "validate_score_spec rejects token id >= vocab");

  // top_logprobs bounds
  ScoreSpec neg_top = s;
  neg_top.top_logprobs = -1;
  check(!validate_score_spec(neg_top, 100, 10, 64, &err), "validate_score_spec rejects top_logprobs < 0");
  ScoreSpec hi_top = s;
  hi_top.top_logprobs = FLYX_MAX_TOP_LOGPROBS + 1;
  check(!validate_score_spec(hi_top, 100, 10, 64, &err), "validate_score_spec rejects top_logprobs > 20");
  hi_top.top_logprobs = FLYX_MAX_TOP_LOGPROBS;
  check(validate_score_spec(hi_top, 100, 10, 64, &err), "validate_score_spec accepts top_logprobs == 20");

  // Context overflow: prompt_len + C - 1 > max_ctx - FLYX_MAX_ROWS
  const int limit = 64 - FLYX_MAX_ROWS;
  ScoreSpec fit_exact;
  fit_exact.continuations = {std::vector<int32_t>(size_t(limit - 10 + 1), 1)};
  check(validate_score_spec(fit_exact, 100, 10, 64, &err), "validate_score_spec accepts exact context fit");
  ScoreSpec overflow;
  overflow.continuations = {std::vector<int32_t>(size_t(limit - 10 + 2), 1)};
  check(!validate_score_spec(overflow, 100, 10, 64, &err), "validate_score_spec rejects context overflow");

  // Cap checks: max continuations & max total tokens
  ScoreSpec too_many;
  too_many.continuations.assign(kMaxScoreContinuations + 1, {1});
  check(!validate_score_spec(too_many, 100, 10, 64, &err), "validate_score_spec rejects > kMaxScoreContinuations");

  ScoreSpec too_many_toks;
  too_many_toks.continuations.assign(512, std::vector<int32_t>(257, 1));  // 512 * 257 = 131584 > 131072
  check(!validate_score_spec(too_many_toks, 100, 10, 100000, &err),
        "validate_score_spec rejects > kMaxScoreTotalTokens");
}

flyx_token_logprob make_lp(int idx) {
  flyx_token_logprob lp{};
  lp.logprob = -0.1f * float(idx + 1);
  lp.n_top = 2;
  lp.top_ids[0] = idx;
  lp.top_logprobs[0] = lp.logprob;
  lp.top_ids[1] = idx + 100;
  lp.top_logprobs[1] = lp.logprob - 1.0f;
  return lp;
}

int32_t find_byte_token(const Tokenizer& tok, const std::string& bytes) {
  for (int32_t id = 0; id < tok.n_tokens(); ++id)
    if (!tok.special(id) && tok.token_bytes(id) == bytes) return id;
  return -1;
}

void test_reply_text_and_aligner(const Tokenizer& tok) {
  // 1. ReplyText logprobs without stop string.
  {
    const auto ids = tok.encode("alpha beta gamma delta");
    std::vector<flyx_token_logprob> src(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) src[i] = make_lp(int(i));

    std::vector<int32_t> sink_toks;
    std::vector<float> sink_lps;
    std::string text_out;
    ReplyText rt(tok, {}, [&](std::string_view t, const int32_t* ts, int n) {
      text_out += t;
      sink_toks.insert(sink_toks.end(), ts, ts + n);
      return true;
    });
    rt.set_logprob_sink([&](std::string_view, const int32_t*, const flyx_token_logprob* lps, int n) {
      for (int i = 0; i < n; ++i) sink_lps.push_back(lps[i].logprob);
    });
    rt.push(ids.data(), int(ids.size()), src.data());
    rt.end();
    check(sink_toks == ids && sink_lps.size() == ids.size() && rt.logprobs().size() == ids.size(),
          "ReplyText delivers all logprobs without stop string");
    bool match = true;
    for (size_t i = 0; i < ids.size(); ++i)
      match = match && sink_lps[i] == src[i].logprob && rt.logprobs()[i].logprob == src[i].logprob;
    check(match, "ReplyText logprob values match pushed values");
  }

  // 2. Stop-string trimming: 4-token speculative push vs 1-token-at-a-time plain push.
  {
    const auto ids = tok.encode("hello STOP world tail");
    std::vector<flyx_token_logprob> src(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) src[i] = make_lp(int(i));

    auto run_grouped = [&](int step) {
      std::vector<int32_t> out_ids;
      std::vector<float> out_lps;
      std::string out_text;
      ReplyText rt(tok, {"STOP"}, [&](std::string_view t, const int32_t* ts, int n) {
        out_text += t;
        out_ids.insert(out_ids.end(), ts, ts + n);
        return true;
      });
      rt.set_logprob_sink([&](std::string_view, const int32_t*, const flyx_token_logprob* lps, int n) {
        for (int i = 0; i < n; ++i) out_lps.push_back(lps[i].logprob);
      });
      for (size_t i = 0; i < ids.size() && rt.stop_string().empty(); i += size_t(step)) {
        const int k = int(std::min(size_t(step), ids.size() - i));
        rt.push(ids.data() + i, k, src.data() + i);
      }
      rt.end();
      return std::tuple{out_text, out_ids, out_lps, rt.published()};
    };
    const auto [t1, id1, lp1, pub1] = run_grouped(1);
    const auto [t4, id4, lp4, pub4] = run_grouped(4);
    check(t1 == "hello " && t4 == t1 && id1 == id4 && lp1 == lp4 && pub1 == pub4 && lp1.size() == id1.size(),
          "ReplyText speculative 4-token push trims logprobs identically to 1-token plain push");
  }

  // 3. Partial stop-string holdback flushed on end().
  {
    const auto ids = tok.encode("prefix gam");
    std::vector<flyx_token_logprob> src(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) src[i] = make_lp(int(i));
    std::vector<float> out_lps;
    std::string out_text;
    ReplyText rt(tok, {"gamut"}, [&](std::string_view t, const int32_t*, int) {
      out_text += t;
      return true;
    });
    rt.set_logprob_sink([&](std::string_view, const int32_t*, const flyx_token_logprob* lps, int n) {
      for (int i = 0; i < n; ++i) out_lps.push_back(lps[i].logprob);
    });
    for (size_t i = 0; i < ids.size(); ++i) rt.push(&ids[i], 1, &src[i]);
    const size_t before_end = out_lps.size();
    rt.end();
    check(before_end < ids.size() && out_lps.size() == ids.size() && out_text == "prefix gam",
          "ReplyText flushes held-back partial stop-string logprobs on end()");
  }

  // 4. Multi-token UTF-8 character split across 2 tokens.
  {
    const int32_t lead = find_byte_token(tok, "\xC3");
    const int32_t cont = find_byte_token(tok, "\xA9");
    if (lead >= 0 && cont >= 0) {
      const int32_t ids[2] = {lead, cont};
      const flyx_token_logprob src[2] = {make_lp(0), make_lp(1)};
      std::vector<int32_t> out_ids;
      std::vector<float> out_lps;
      std::string out_text;
      ReplyText rt(tok, {}, [&](std::string_view t, const int32_t* ts, int n) {
        out_text += t;
        out_ids.insert(out_ids.end(), ts, ts + n);
        return true;
      });
      rt.set_logprob_sink([&](std::string_view, const int32_t*, const flyx_token_logprob* lps, int n) {
        for (int i = 0; i < n; ++i) out_lps.push_back(lps[i].logprob);
      });
      rt.push(&ids[0], 1, &src[0]);
      check(out_lps.empty(), "ReplyText holds back incomplete multi-byte UTF-8 token logprob");
      rt.push(&ids[1], 1, &src[1]);
      rt.end();
      check(out_text == "\xC3\xA9" && out_ids.size() == 2 && out_lps.size() == 2 &&
                out_lps[0] == src[0].logprob && out_lps[1] == src[1].logprob,
            "ReplyText emits both token logprobs when multi-byte UTF-8 completes");
    }
  }

  // 5. ContentLogprobAligner: <think>reasoning</think>content + long stream compaction (> 8 KB).
  {
    ContentLogprobAligner aligner;
    const auto ids_open = tok.encode("<think>");
    const auto ids_reason = tok.encode("step one two");
    const auto ids_close = tok.encode("</think>");
    const auto ids_ans = tok.encode("Final answer 42.");
    auto feed_ids = [&](const std::vector<int32_t>& ids, int base_idx) {
      std::string s;
      std::vector<flyx_token_logprob> lps(ids.size());
      for (size_t i = 0; i < ids.size(); ++i) {
        s += tok.token_bytes(ids[i]);
        lps[i] = make_lp(base_idx + int(i));
      }
      aligner.feed(tok, s, ids.data(), lps.data(), int(ids.size()));
    };
    feed_ids(ids_open, 0);
    feed_ids(ids_reason, 100);
    feed_ids(ids_close, 200);
    feed_ids(ids_ans, 300);

    const auto r_lps = aligner.match_slice("step one two", false);
    const auto c_lps = aligner.match_slice("Final answer 42.", true);
    check(r_lps.empty(), "ContentLogprobAligner omits reasoning slice when collect=false");
    check(c_lps.size() == ids_ans.size(), "ContentLogprobAligner collects exact content token count");
    bool content_ok = c_lps.size() == ids_ans.size();
    for (size_t i = 0; content_ok && i < ids_ans.size(); ++i)
      content_ok = c_lps[i].token_id == ids_ans[i] && c_lps[i].lp.logprob == make_lp(300 + int(i)).logprob;
    check(content_ok, "ContentLogprobAligner preserves exact content token ids and logprobs across <think> tags");

    // Tool call skipping: subsequent content matching text inside tool call arguments must NOT match the tool call!
    {
      ContentLogprobAligner tc_align;
      const auto ids_tc = tok.encode(R"(<tool_call>{"name":"echo","arguments":{"msg":"ok"}}</tool_call>)");
      const auto ids_tail = tok.encode("ok");
      auto feed_tc = [&](ContentLogprobAligner& dst, const std::vector<int32_t>& ids, int base_idx) {
        std::string s;
        std::vector<flyx_token_logprob> lps(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
          s += tok.token_bytes(ids[i]);
          lps[i] = make_lp(base_idx + int(i));
        }
        dst.feed(tok, s, ids.data(), lps.data(), int(ids.size()));
      };
      // Case A: separate feed chunks (kToolCall uses skip_to_end)
      feed_tc(tc_align, ids_tc, 500);
      tc_align.skip_to_end();
      feed_tc(tc_align, ids_tail, 600);
      const auto got_a = tc_align.match_slice("ok", true);
      check(got_a.size() == ids_tail.size() && !got_a.empty() && got_a[0].lp.logprob == make_lp(600).logprob,
            "ContentLogprobAligner skip_to_end prevents content from matching inside earlier tool call");

      // Case B: single combined chunk (kToolCall followed by kContent in same batch uses skip_before_tail)
      ContentLogprobAligner tc_same;
      feed_tc(tc_same, ids_tc, 700);
      feed_tc(tc_same, ids_tail, 800);
      tc_same.skip_before_tail("ok");
      const auto got_b = tc_same.match_slice("ok", true);
      check(got_b.size() == ids_tail.size() && !got_b.empty() && got_b[0].lp.logprob == make_lp(800).logprob,
            "ContentLogprobAligner skip_before_tail aligns trailing content after tool call in same batch");
    }

    // Long stream (> 8 KB) compaction test.
    const auto chunk_ids = tok.encode("abcdefgh ");
    std::string chunk_text;
    std::vector<flyx_token_logprob> chunk_lps(chunk_ids.size());
    for (size_t i = 0; i < chunk_ids.size(); ++i) {
      chunk_text += tok.token_bytes(chunk_ids[i]);
      chunk_lps[i] = make_lp(int(i));
    }
    bool compact_ok = true;
    for (int rep = 0; rep < 1200; ++rep) {
      aligner.feed(tok, chunk_text, chunk_ids.data(), chunk_lps.data(), int(chunk_ids.size()));
      const auto got = aligner.match_slice(chunk_text, true);
      if (got.size() != chunk_ids.size()) {
        compact_ok = false;
        break;
      }
    }
    check(compact_ok, "ContentLogprobAligner remains aligned past >8KB buffer compaction");
  }

  // 6. tokenize_continuation: prompt_text + continuation matches full-sequence suffix.
  {
    const std::string prompt = "The quick brown fox";
    const std::string cont = " jumps over the lazy dog";
    const auto p_ids = tok.encode_prompt(prompt);
    const auto full_ids = tok.encode_prompt(prompt + cont);
    const auto c_ids = tokenize_continuation(tok, prompt, p_ids, nullptr, cont);
    std::vector<int32_t> joined = p_ids;
    joined.insert(joined.end(), c_ids.begin(), c_ids.end());
    check(!c_ids.empty() && joined == full_ids,
          "tokenize_continuation matches full-sequence tokenization suffix");
    // Explicit prompt_tokens (no prompt_text): encodes continuation standalone.
    const auto standalone = tokenize_continuation(tok, "", p_ids, nullptr, cont);
    check(standalone == tok.encode(cont), "tokenize_continuation falls back to tok.encode without prompt_text");
  }
}

void test_tokenize_continuation_no_double_bos(const Tokenizer& llama_tok) {
  check(!llama_tok.prefix().empty(), "Llama tokenizer has BOS prefix");
  const int32_t bos = llama_tok.prefix().front();
  const std::string prompt = "Hello";
  const std::string cont = " world";
  const auto p_ids = llama_tok.encode_prompt(prompt);
  check(!p_ids.empty() && p_ids.front() == bos, "Llama encode_prompt prepends BOS");
  const auto c1 = tokenize_continuation(llama_tok, prompt, p_ids, nullptr, cont);
  const auto c2 = tokenize_continuation(llama_tok, "", p_ids, nullptr, cont);
  check(!c1.empty() && c1.front() != bos, "tokenize_continuation with prompt_text does not double-BOS");
  check(!c2.empty() && c2.front() != bos, "tokenize_continuation without prompt_text does not double-BOS");
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  test_logprobs_ref_basic();
  test_validate_score_spec();
  if (argc >= 2) {
    ModelFile mf;
    Tokenizer tok;
    std::string err;
    check(mf.open(argv[1], &err) && tok.load(mf, &err), "open tokenizer " + std::string(argv[1]) + ": " + err);
    if (tok.n_tokens() > 0) test_reply_text_and_aligner(tok);
  }
  if (argc >= 3) {
    ModelFile mf;
    Tokenizer tok;
    std::string err;
    check(mf.open(argv[2], &err) && tok.load(mf, &err), "open llama tokenizer " + std::string(argv[2]) + ": " + err);
    if (tok.n_tokens() > 0) test_tokenize_continuation_no_double_bos(tok);
  }
  return flyx::test::finish("score_unit_test");
}
