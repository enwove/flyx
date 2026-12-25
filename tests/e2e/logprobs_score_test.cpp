// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// End-to-end tests for per-token logprobs/top_logprobs and teacher-forcing scoring (cpu_ref & cuda):
//   1. Zero perturbation (Gate 4): logprobs=true, top_logprobs=5 yields bit-identical tokens (greedy & seeded)
//      vs logprobs=false on Qwen3.5 GGUF and Muse Glimmer GGUF (base and with startup --lora).
//   2. Speculative == Plain logprobs (Gate 4): Qwen3.5 MTP (base & peft_qwen35), Qwen3.5 + DFlash2 GGUF,
//      and Muse Glimmer (+ full LoRA + DFlash2 GGUF) produce identical tokens AND identical logprob + top_logprobs
//      vs plain decoding, including greedy, seeded, and stop-string cutoffs.
//   3. Score == Generation logprobs (Acceptance Criterion #5): teacher-forcing scoring matches generation-time
//      logprob & top_logprobs across cold prompt, warm prefix reuse (reused == P -> score_head fast path),
//      multi-continuation batch rewind, multi-chunk continuation (prefill_chunk_override = 8), and startup --lora.
//
//   logprobs_score_test ASSETS BACKEND
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/exec/score.h"
#include "core/session/session.h"
#include "nlohmann/json.hpp"
#include "tests/common/check.h"

namespace {

using namespace flyx;
using json = nlohmann::json;

std::unique_ptr<Engine> load_engine(const std::string& path, const std::string& backend, bool speculative = false,
                                    const std::string& drafter = "none", const std::string& drafter_file = "",
                                    const std::string& lora_file = "", int prefill_chunk = 64) {
  EngineOptions opts;
  opts.backend = backend;
  opts.max_ctx = 256;
  opts.prefill_chunk = prefill_chunk;
  opts.speculative = speculative;
  opts.drafter = drafter;
  opts.lookup = false;
  opts.kv = FLYX_KV_16;
  if (!drafter_file.empty()) opts.drafter_files = {drafter_file};
  opts.lora_file = lora_file;
  auto eng = std::make_unique<Engine>();
  std::string err;
  if (!eng->load(path, opts, &err)) throw std::runtime_error("load " + path + ": " + err);
  return eng;
}

struct GenOut {
  std::string text;
  std::vector<int32_t> tokens;
  std::vector<flyx_token_logprob> logprobs;
  GenerateResult res;
};

GenOut run_gen(Engine& eng, const std::vector<int32_t>& prompt, int n_new, bool sampled, bool want_lp, int top_k,
               const std::vector<std::string>& stop = {}) {
  Session s(&eng);
  std::string err;
  if (!s.init(&err)) throw std::runtime_error("session init: " + err);
  GenerateRequest req;
  req.prompt = prompt;
  req.max_new_tokens = n_new;
  req.ignore_eos = true;
  req.stop = stop;
  req.logprobs = want_lp;
  req.top_logprobs = want_lp ? top_k : 0;
  if (sampled) req.sampling = {0.7f, 0.9f, 20, 12345, 0.0f, 0.0f};
  GenOut out;
  if (want_lp) {
    req.on_logprobs = [&](std::string_view, const int32_t*, const flyx_token_logprob* lps, int n) {
      out.logprobs.insert(out.logprobs.end(), lps, lps + n);
    };
  }
  if (generate(s, req,
               [&](std::string_view t, const int32_t* ids, int n) {
                 out.text += t;
                 out.tokens.insert(out.tokens.end(), ids, ids + n);
                 return true;
               },
               &out.res, &err) != 0)
    throw std::runtime_error("generate: " + err);
  return out;
}

ScoreResult run_score(Session& s, const std::vector<int32_t>& prompt,
                      const std::vector<std::vector<int32_t>>& continuations, int top_k, bool no_prefix_reuse,
                      int prefill_chunk_override = 0) {
  GenerateRequest req;
  req.prompt = prompt;
  req.ignore_eos = true;
  req.prefill_chunk_override = prefill_chunk_override;
  req.prefix_reuse = !no_prefix_reuse;
  auto spec = std::make_shared<ScoreSpec>();
  spec->continuations = continuations;
  spec->top_logprobs = top_k;
  spec->no_prefix_reuse = no_prefix_reuse;
  req.score = spec;
  GenerateResult res;
  std::string err;
  if (generate(s, req, [](std::string_view, const int32_t*, int) { return true; }, &res, &err) != 0)
    throw std::runtime_error("score generate: " + err);
  if (!res.score) throw std::runtime_error("score generate: missing score result");
  return *res.score;
}

struct LpDiff {
  double max_lp = 0.0;
  double max_top = 0.0;
  int top_id_mism = 0;
  int len_mism = 0;
};

LpDiff compare_logprobs(const std::vector<flyx_token_logprob>& a, const std::vector<flyx_token_logprob>& b) {
  LpDiff d;
  if (a.size() != b.size()) {
    d.len_mism = 1;
    return d;
  }
  for (size_t i = 0; i < a.size(); ++i) {
    d.max_lp = std::max(d.max_lp, std::fabs(double(a[i].logprob) - double(b[i].logprob)));
    if (a[i].n_top != b[i].n_top) {
      ++d.len_mism;
      continue;
    }
    for (int k = 0; k < a[i].n_top; ++k) {
      if (a[i].top_ids[k] != b[i].top_ids[k]) ++d.top_id_mism;
      d.max_top = std::max(d.max_top, std::fabs(double(a[i].top_logprobs[k]) - double(b[i].top_logprobs[k])));
    }
  }
  return d;
}

std::vector<flyx_token_logprob> extract_lps(const ScoreContinuationResult& r) {
  std::vector<flyx_token_logprob> out;
  out.reserve(r.tokens.size());
  for (const auto& e : r.tokens) out.push_back(e.lp);
  return out;
}

void run_all(const std::string& dir, const std::string& backend) {
  const std::string gguf_path = dir + "/tiny_gguf.gguf";
  const std::string qwen_draft = dir + "/tiny_draft_q8.gguf";
  const std::string peft_qwen = dir + "/peft_qwen35";
  const std::string muse_path = dir + "/tiny_muse_glimmer.gguf";
  const std::string muse_draft = dir + "/tiny_muse_glimmer_draft.gguf";

  std::ifstream gf(dir + "/golden.json");
  const json golden = json::parse(gf);
  const auto q_prompt = golden.at("cases").at(0).at("prompt").get<std::vector<int32_t>>();

  std::ifstream mf(dir + "/golden_muse_glimmer_lora.json");
  const json mg = json::parse(mf);
  const auto m_prompt = mg.at("prompt").get<std::vector<int32_t>>();
  const std::string peft_muse_full = dir + "/" + mg.at("full").at("dir").get<std::string>();

  const double spec_tol = backend == "cpu_ref" ? 1e-6 : 1e-4;
  // Teacher-forcing prefill vs 1-token decode: exact on float64 cpu_ref; bounded bf16/fp16 accumulation diff on CUDA.
  const double score_tol = backend == "cpu_ref" ? 1e-5 : 2e-2;

  // =========================================================================
  // 1. Zero perturbation (Gate 4): logprobs=true, top_logprobs=5 vs false
  // =========================================================================
  {
    struct Case {
      const char* label;
      std::string model;
      std::string lora;
      std::vector<int32_t> prompt;
    };
    const std::vector<Case> cases = {
        {"Qwen3.5 base", gguf_path, "", q_prompt},
        {"Qwen3.5 + peft_qwen35", gguf_path, peft_qwen, q_prompt},
        {"Muse Glimmer base", muse_path, "", m_prompt},
        {"Muse Glimmer + full LoRA", muse_path, peft_muse_full, m_prompt},
    };
    for (const auto& c : cases) {
      auto eng = load_engine(c.model, backend, false, "none", "", c.lora);
      for (bool sampled : {false, true}) {
        const auto off = run_gen(*eng, c.prompt, 16, sampled, false, 0);
        const auto on = run_gen(*eng, c.prompt, 16, sampled, true, 5);
        const bool same = off.tokens == on.tokens && on.logprobs.size() == on.tokens.size();
        bool finite = true;
        for (const auto& lp : on.logprobs) {
          if (!std::isfinite(lp.logprob) || lp.logprob > 1e-5f || lp.n_top != 5) finite = false;
          for (int k = 1; k < lp.n_top; ++k)
            if (lp.top_logprobs[k] > lp.top_logprobs[k - 1] + 1e-6f) finite = false;
        }
        check(same && finite, std::string("(1) Zero perturbation ") + c.label + (sampled ? " [sampled]" : " [greedy]"));
      }
    }
  }

  // =========================================================================
  // 2. Speculative == Plain logprobs (Gate 4): MTP + DFlash2 + stop strings
  // =========================================================================
  {
    struct SpecCase {
      const char* label;
      std::string model;
      std::string drafter;
      std::string drafter_file;
      std::string lora;
      std::vector<int32_t> prompt;
    };
    const std::vector<SpecCase> cases = {
        {"Qwen3.5 MTP base", gguf_path, "mtp", "", "", q_prompt},
        {"Qwen3.5 MTP + peft_qwen35", gguf_path, "mtp", "", peft_qwen, q_prompt},
        {"Qwen3.5 DFlash2 GGUF", gguf_path, "dflash2", qwen_draft, "", q_prompt},
        {"Muse Glimmer DFlash2 + full LoRA", muse_path, "dflash2", muse_draft, peft_muse_full, m_prompt},
    };
    for (const auto& c : cases) {
      auto e_plain = load_engine(c.model, backend, false, "none", "", c.lora);
      auto e_spec = load_engine(c.model, backend, true, c.drafter, c.drafter_file, c.lora);
      for (bool sampled : {false, true}) {
        const auto plain = run_gen(*e_plain, c.prompt, 16, sampled, true, 5);
        const auto spec = run_gen(*e_spec, c.prompt, 16, sampled, true, 5);
        const LpDiff d = compare_logprobs(plain.logprobs, spec.logprobs);
        const bool ok = plain.tokens == spec.tokens && d.len_mism == 0 && d.top_id_mism == 0 &&
                        d.max_lp <= spec_tol && d.max_top <= spec_tol;
        std::printf("  (2) %-34s %-9s tokens=%zu max_lp=%.2e max_top=%.2e top_id_mism=%d\n", c.label,
                    sampled ? "[sampled]" : "[greedy]", plain.tokens.size(), d.max_lp, d.max_top, d.top_id_mism);
        check(ok, std::string("(2) Speculative == Plain ") + c.label + (sampled ? " [sampled]" : " [greedy]"));

        // Stop-string cutoff parity: pick a substring from the middle of plain.text so the stop fires mid-reply!
        if (!sampled && plain.text.size() >= 6) {
          const size_t cut = plain.text.size() / 2;
          const std::string stop_s = plain.text.substr(cut, std::min<size_t>(3, plain.text.size() - cut));
          if (!stop_s.empty()) {
            const auto plain_st = run_gen(*e_plain, c.prompt, 16, false, true, 5, {stop_s});
            const auto spec_st = run_gen(*e_spec, c.prompt, 16, false, true, 5, {stop_s});
            const LpDiff dst = compare_logprobs(plain_st.logprobs, spec_st.logprobs);
            const bool stop_ok = plain_st.text == spec_st.text && plain_st.tokens == spec_st.tokens &&
                                 plain_st.res.stop_string == spec_st.res.stop_string && !plain_st.res.stop_string.empty() &&
                                 dst.len_mism == 0 && dst.top_id_mism == 0 && dst.max_lp <= spec_tol &&
                                 dst.max_top <= spec_tol;
            check(stop_ok, std::string("(2) Stop-string cutoff parity ") + c.label +
                               " (published=" + std::to_string(plain_st.tokens.size()) + ")");
          }
        }
      }
    }
  }

  // =========================================================================
  // 3. Score == Generation logprobs (Acceptance Criterion #5):
  //    cold, warm (score_head!), batch multi-continuation rewind, multi-chunk, --lora
  // =========================================================================
  {
    struct ScoreCase {
      const char* label;
      std::string model;
      std::string lora;
      std::vector<int32_t> prompt;
    };
    const std::vector<ScoreCase> cases = {
        {"Qwen3.5 base", gguf_path, "", q_prompt},
        {"Qwen3.5 + peft_qwen35", gguf_path, peft_qwen, q_prompt},
        {"Muse Glimmer base", muse_path, "", m_prompt},
        {"Muse Glimmer + full LoRA", muse_path, peft_muse_full, m_prompt},
    };
    std::vector<flyx_token_logprob> qwen_base_lps, qwen_lora_lps;
    std::vector<flyx_token_logprob> muse_base_lps, muse_lora_lps;
    std::vector<int32_t> qwen_base_toks, muse_base_toks;

    for (const auto& c : cases) {
      auto eng = load_engine(c.model, backend, false, "none", "", c.lora, 64);
      const auto gen = run_gen(*eng, c.prompt, 16, false, true, 5);
      check(gen.tokens.size() == 16 && gen.logprobs.size() == 16,
            std::string("(3) generated 16 tokens for ") + c.label);

      Session s(eng.get());
      std::string err;
      if (!s.init(&err)) throw std::runtime_error("score session init: " + err);

      // (a) Cold prompt (no_prefix_reuse = true -> reused_tokens == 0)
      const ScoreResult cold = run_score(s, c.prompt, {gen.tokens}, 5, true);
      check(cold.results.size() == 1 && cold.prompt_tokens == int(c.prompt.size()) && cold.cached_tokens == 0 &&
                cold.scored_tokens == 16,
            std::string("(3a) cold score metadata ") + c.label);
      const auto cold_lps = extract_lps(cold.results[0]);
      const LpDiff d_cold = compare_logprobs(gen.logprobs, cold_lps);
      double sum_check = 0.0;
      for (const auto& lp : cold_lps) sum_check += double(lp.logprob);
      const bool cold_ok = d_cold.len_mism == 0 && d_cold.max_lp <= score_tol && d_cold.max_top <= score_tol &&
                           (backend != "cpu_ref" || d_cold.top_id_mism == 0) &&
                           std::fabs(cold.results[0].sum_logprob - sum_check) < 1e-5 &&
                           std::fabs(cold.results[0].mean_logprob - sum_check / 16.0) < 1e-5;
      std::printf("  (3a) cold  %-26s max_lp=%.2e max_top=%.2e top_id_mism=%d sum=%.4f\n", c.label, d_cold.max_lp,
                  d_cold.max_top, d_cold.top_id_mism, cold.results[0].sum_logprob);
      check(cold_ok, std::string("(3a) cold score == generation logprobs ") + c.label);

      // (b) Warm prompt reuse on same session (reused == P -> exercises score_head fast path!)
      const ScoreResult warm = run_score(s, c.prompt, {gen.tokens}, 5, false);
      const auto warm_lps = extract_lps(warm.results[0]);
      const LpDiff d_warm = compare_logprobs(cold_lps, warm_lps);
      const bool warm_ok = warm.cached_tokens == int(c.prompt.size()) && d_warm.len_mism == 0 &&
                           d_warm.top_id_mism == 0 && d_warm.max_lp <= (backend == "cpu_ref" ? 1e-6 : 1e-4) &&
                           d_warm.max_top <= (backend == "cpu_ref" ? 1e-6 : 1e-4);
      std::printf("  (3b) warm  %-26s cached=%d/%d max_lp_vs_cold=%.2e\n", c.label, warm.cached_tokens,
                  warm.prompt_tokens, d_warm.max_lp);
      check(warm_ok, std::string("(3b) warm score_head reuse matches cold score ") + c.label);

      // (c) Batch multi-continuation scoring (lengths 1, 8, 16) with prompt-end rewind/reuse!
      std::vector<int32_t> cont1 = {gen.tokens[0]};
      std::vector<int32_t> cont8(gen.tokens.begin(), gen.tokens.begin() + 8);
      // Third continuation: slightly perturbed tokens to verify non-identical continuations rewind cleanly.
      std::vector<int32_t> cont_alt = gen.tokens;
      cont_alt[0] = (cont_alt[0] + 1) % eng->model().desc().vocab;
      const ScoreResult batch = run_score(s, c.prompt, {cont1, cont8, cont_alt}, 5, false);
      check(batch.results.size() == 3 && batch.cached_tokens == int(c.prompt.size()) &&
                batch.scored_tokens == 1 + 8 + 16,
            std::string("(3c) batch score metadata ") + c.label);
      // Compare each continuation in batch against standalone scoring on fresh session!
      const auto b0_lps = extract_lps(batch.results[0]);
      const auto b1_lps = extract_lps(batch.results[1]);
      const auto b2_lps = extract_lps(batch.results[2]);
      const LpDiff db0 = compare_logprobs(std::vector<flyx_token_logprob>(cold_lps.begin(), cold_lps.begin() + 1), b0_lps);
      const LpDiff db1 = compare_logprobs(std::vector<flyx_token_logprob>(cold_lps.begin(), cold_lps.begin() + 8), b1_lps);
      Session s_alt(eng.get());
      if (!s_alt.init(&err)) throw std::runtime_error("alt session init: " + err);
      const ScoreResult solo_alt = run_score(s_alt, c.prompt, {cont_alt}, 5, true);
      const LpDiff db2 = compare_logprobs(extract_lps(solo_alt.results[0]), b2_lps);
      const double b_tol = backend == "cpu_ref" ? 1e-6 : 1e-4;
      const bool batch_ok = db0.max_lp <= b_tol && db0.top_id_mism == 0 && db1.max_lp <= b_tol &&
                            db1.top_id_mism == 0 && db2.max_lp <= b_tol && db2.top_id_mism == 0;
      std::printf("  (3c) batch %-26s db0=%.2e db1=%.2e db2=%.2e\n", c.label, db0.max_lp, db1.max_lp, db2.max_lp);
      check(batch_ok, std::string("(3c) batch rewind matches standalone scores ") + c.label);

      // (d) Multi-chunk continuation (prefill_chunk_override = 8 on 16-token continuation)
      const ScoreResult chunked = run_score(s, c.prompt, {gen.tokens}, 5, false, 8);
      const LpDiff d_chunk = compare_logprobs(cold_lps, extract_lps(chunked.results[0]));
      const bool chunk_ok = d_chunk.len_mism == 0 && d_chunk.max_lp <= (backend == "cpu_ref" ? 1e-6 : 1e-3);
      std::printf("  (3d) chunk %-26s prefill_chunk=8 max_lp=%.2e\n", c.label, d_chunk.max_lp);
      check(chunk_ok, std::string("(3d) multi-chunk continuation matches single-chunk ") + c.label);

      // Record base vs LoRA scores on the SAME continuation tokens to confirm --lora shifts logprobs!
      if (c.label == std::string("Qwen3.5 base")) {
        qwen_base_toks = gen.tokens;
        qwen_base_lps = cold_lps;
      } else if (c.label == std::string("Qwen3.5 + peft_qwen35")) {
        const ScoreResult on_base_toks = run_score(s, c.prompt, {qwen_base_toks}, 5, true);
        qwen_lora_lps = extract_lps(on_base_toks.results[0]);
      } else if (c.label == std::string("Muse Glimmer base")) {
        muse_base_toks = gen.tokens;
        muse_base_lps = cold_lps;
      } else if (c.label == std::string("Muse Glimmer + full LoRA")) {
        const ScoreResult on_base_toks = run_score(s, c.prompt, {muse_base_toks}, 5, true);
        muse_lora_lps = extract_lps(on_base_toks.results[0]);
      }
    }

    const LpDiff q_shift = compare_logprobs(qwen_base_lps, qwen_lora_lps);
    const LpDiff m_shift = compare_logprobs(muse_base_lps, muse_lora_lps);
    std::printf("  (3e) LoRA logprob shifts: Qwen3.5 max_lp=%.4g, Muse Glimmer max_lp=%.4g\n",
                q_shift.max_lp, m_shift.max_lp);
    check(q_shift.max_lp > 1e-3, "(3e) Qwen3.5 --lora shifts scored logprobs vs base");
    check(m_shift.max_lp > 1e-3, "(3e) Muse Glimmer --lora shifts scored logprobs vs base");

    // (3f) Mid-score cancel cleanliness: cancelling during prompt prefill or right at run_score entry
    // leaves session token history synced with state_pos and a subsequent score matches cold scores.
    {
      auto eng = load_engine(gguf_path, backend, false, "none", "", "", 64);
      Session s(eng.get());
      std::string err;
      if (!s.init(&err)) throw std::runtime_error("cancel score session init: " + err);

      // Cancel during multi-chunk prompt prefill (prefill_chunk_override = 2).
      {
        std::atomic<bool> cancel{false};
        GenerateRequest req;
        req.prompt = q_prompt;
        req.ignore_eos = true;
        req.prefill_chunk_override = 2;
        req.prefix_reuse = false;
        req.cancel = &cancel;
        req.on_prefill = [&](int done, int total) {
          if (done > 0 && done < total) cancel.store(true);
        };
        auto spec = std::make_shared<ScoreSpec>();
        spec->continuations = {qwen_base_toks};
        spec->top_logprobs = 5;
        spec->no_prefix_reuse = true;
        req.score = spec;
        GenerateResult res;
        const int rc = generate(s, req, [](std::string_view, const int32_t*, int) { return true; }, &res, &err);
        check(rc == 0 && res.usage.finish_reason == FLYX_FINISH_CANCEL && !res.score.has_value() &&
                  s.tokens().size() == size_t(s.state_pos()),
              "(3f) mid-prompt score cancel keeps session synced");
      }

      // Cancel right when prompt prefill completes (triggers cancel_score inside run_score).
      {
        std::atomic<bool> cancel{false};
        GenerateRequest req;
        req.prompt = q_prompt;
        req.ignore_eos = true;
        req.prefix_reuse = false;
        req.cancel = &cancel;
        req.on_prefill = [&](int done, int total) {
          if (done >= total) cancel.store(true);
        };
        auto spec = std::make_shared<ScoreSpec>();
        spec->continuations = {qwen_base_toks};
        spec->top_logprobs = 5;
        spec->no_prefix_reuse = true;
        req.score = spec;
        GenerateResult res;
        const int rc = generate(s, req, [](std::string_view, const int32_t*, int) { return true; }, &res, &err);
        check(rc == 0 && res.usage.finish_reason == FLYX_FINISH_CANCEL && !res.score.has_value() &&
                  s.tokens().size() == size_t(s.state_pos()),
              "(3f) run_score entry cancel keeps session synced");
      }

      // Follow-up normal score on the same pooled session must still match cold reference scores.
      const ScoreResult after = run_score(s, q_prompt, {qwen_base_toks}, 5, false);
      const LpDiff d_after = compare_logprobs(qwen_base_lps, extract_lps(after.results[0]));
      check(d_after.len_mism == 0 && d_after.max_lp <= (backend == "cpu_ref" ? 1e-6 : 1e-4) &&
                s.tokens().size() == size_t(s.state_pos()),
            "(3f) post-cancel score on same session matches cold logprobs");
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc != 3) {
    std::fprintf(stderr, "usage: logprobs_score_test ASSETS BACKEND\n");
    return 2;
  }
  try {
    run_all(argv[1], argv[2]);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FATAL: %s\n", e.what());
    return 1;
  }
  return flyx::test::finish("logprobs_score_test");
}
