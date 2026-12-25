// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// End-to-end intermediate activation readout tests (cpu_ref & cuda):
//   (a) Capture off matches golden baseline unchanged.
//   (b) Capture on yields 0-ULP bit-identical logits & decoded tokens vs capture off (with & without --lora,
//       on Qwen3.5 GGUF and Muse Glimmer GGUF).
//   (c) GDN TILED -> HF GROUPED canonicalization aligns tiny_gguf.gguf with tiny.flyx column-for-column.
//   (d) LoRA mathematical exactness: out_adapted - out_base == scale * B @ (A @ in) on gdn.out, attn.o, mlp.down,
//       and on full peft_qwen35 layer-0 GDN in-projections.
//   (e) Multi-chunk prefill (prefill_chunk=8) and prefix-cache reuse match fresh single-pass capture.
//   (f) Muse Glimmer (FLYX_GATE_SEPARATE + FLYX_ROPE_INTERLEAVED + has_post_norm): HF split-half order on both
//       sliding RoPE layer 0 and global NoPE layer 3, verified via gate_only / qk_sliding / qk_nope / full LoRA.
//   (g) CUDA: capture on gives capture off's logits bit for bit in a prompt pass of 700 rows on Q8_0 weights under
//       tuning=defaults, where the per-row INT8 GEMM takes the GEMMs' float32 rows (from 512 rows).
//
//   activations_e2e_test ASSETS BACKEND
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/exec/activations.h"
#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/modelfile/readers.h"
#include "core/modelfile/safetensors_write.h"
#include "core/session/session.h"
#include "nlohmann/json.hpp"
#include "ops/dtype/ref.h"
#include "tests/common/check.h"

namespace {

using namespace flyx;
using json = nlohmann::json;

std::unique_ptr<Engine> load_engine(const std::string& path, const std::string& backend, int prefill_chunk = 64,
                                    const std::string& lora_file = "", const std::string& activations = "",
                                    int max_ctx = 256, const std::string& backend_options = "") {
  EngineOptions opts;
  opts.backend = backend;
  opts.backend_options = backend_options;
  opts.max_ctx = max_ctx;
  opts.prefill_chunk = prefill_chunk;
  opts.speculative = false;
  opts.drafter = "none";
  opts.lookup = false;
  opts.kv = FLYX_KV_16;
  opts.lora_file = lora_file;
  opts.activations = activations;
  auto eng = std::make_unique<Engine>();
  std::string err;
  if (!eng->load(path, opts, &err)) throw std::runtime_error("load " + path + ": " + err);
  return eng;
}

std::vector<float> prefill_logits(Engine& eng, const std::vector<int32_t>& prompt,
                                  const std::shared_ptr<ActivationCapturePlan>& cap, const std::string& backend,
                                  int prefill_chunk, GenerateResult* out_res = nullptr) {
  Session s(&eng);
  std::string err;
  if (!s.init(&err)) throw std::runtime_error("session init: " + err);
  GenerateRequest req;
  req.prompt = prompt;
  req.max_new_tokens = 1;
  req.ignore_eos = true;
  req.capture = cap;
  GenerateResult res;
  if (generate(s, req, [](std::string_view, const int32_t*, int) { return true; }, &res, &err) != 0)
    throw std::runtime_error("prefill: " + err);
  if (out_res) *out_res = std::move(res);
  const int last_pass = int((prompt.size() - 1) % size_t(prefill_chunk)) + 1;
  const int row = backend == "cuda" ? 0 : last_pass - 1;
  std::vector<float> logits(size_t(eng.model().desc().vocab));
  if (eng.api()->logits(s.seq(), row, logits.data()) != 0)
    throw std::runtime_error(std::string("logits: ") + eng.api()->last_error());
  return logits;
}

std::vector<int32_t> decode_tokens(Engine& eng, const std::vector<int32_t>& prompt, int n_new, bool sampled,
                                   const std::shared_ptr<ActivationCapturePlan>& cap = nullptr) {
  Session s(&eng);
  std::string err;
  if (!s.init(&err)) throw std::runtime_error("session init: " + err);
  GenerateRequest req;
  req.prompt = prompt;
  req.max_new_tokens = n_new;
  req.ignore_eos = true;
  req.capture = cap;
  if (sampled) req.sampling = {0.7f, 0.9f, 20, 12345, 0.0f, 0.0f};
  GenerateResult res;
  std::vector<int32_t> toks;
  if (generate(s, req,
               [&](std::string_view, const int32_t* ids, int cnt) {
                 toks.insert(toks.end(), ids, ids + cnt);
                 return true;
               },
               &res, &err) != 0)
    throw std::runtime_error("decode: " + err);
  return toks;
}

ActivationCaptureResult run_capture(Engine& eng, Session& s, const std::vector<int32_t>& prompt,
                                    const ActivationCaptureSpec& spec) {
  std::shared_ptr<ActivationCapturePlan> plan;
  std::string err;
  if (!ActivationCapturePlan::build(eng.model(), spec, int32_t(prompt.size()), &plan, &err))
    throw std::runtime_error("build capture plan: " + err);
  GenerateRequest req;
  req.prompt = prompt;
  req.prefill_only = true;
  req.ignore_eos = true;
  req.capture = plan;
  GenerateResult res;
  if (generate(s, req, [](std::string_view, const int32_t*, int) { return true; }, &res, &err) != 0)
    throw std::runtime_error("capture generate: " + err);
  if (!res.capture) throw std::runtime_error("capture generate: missing capture result");
  return res.capture->to_result(res.usage.prompt_tokens, res.usage.reused_tokens);
}

std::unordered_map<std::string, const CapturedTensor*> index_tensors(const ActivationCaptureResult& r) {
  std::unordered_map<std::string, const CapturedTensor*> m;
  for (const auto& t : r.tensors) m[t.name] = &t;
  return m;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return 1e30;
  double w = 0.0;
  for (size_t i = 0; i < a.size(); ++i) w = std::max(w, std::fabs(double(a[i]) - double(b[i])));
  return w;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return !a.empty() && a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// Read a float32/bf16/f16 tensor from a PEFT safetensors file as double [rows, cols].
std::vector<double> read_peft_matrix(const modelfile::SafetensorsFile& sf, const std::string& key, int64_t* out_rows,
                                     int64_t* out_cols) {
  const auto& entry = sf.header.at(key);
  const int dt = modelfile::safetensors_dtype_of(entry.at("dtype").get<std::string>());
  std::vector<int64_t> shape;
  flyx_tensor_view tv{};
  std::string err;
  if (dt < 0 || !modelfile::read_safetensors_shape(entry, &shape, &err) || shape.size() != 2 ||
      !modelfile::fill_safetensors_view(sf, entry, dt, shape, &tv, &err))
    throw std::runtime_error("read_peft_matrix " + key + ": " + err);
  *out_rows = shape[0];
  *out_cols = shape[1];
  const size_t n = size_t(shape[0] * shape[1]);
  std::vector<double> vals(n);
  for (size_t i = 0; i < n; ++i) vals[i] = ops::load(&tv, i);
  return vals;
}

// Compute expected delta: scale * (B @ (A @ x)) for each row in x [n_pos, in_dim], A [r, in_dim], B [out_dim, r].
std::vector<float> expected_lora_delta(const std::vector<float>& x, int n_pos, int in_dim,
                                       const std::vector<double>& A, int rank, const std::vector<double>& B,
                                       int out_dim, double scale) {
  std::vector<float> out(size_t(n_pos * out_dim), 0.f);
  std::vector<double> mid(size_t(rank), 0.0);
  for (int p = 0; p < n_pos; ++p) {
    for (int r = 0; r < rank; ++r) {
      double s = 0.0;
      for (int c = 0; c < in_dim; ++c) s += A[size_t(r * in_dim + c)] * double(x[size_t(p * in_dim + c)]);
      mid[size_t(r)] = s;
    }
    for (int o = 0; o < out_dim; ++o) {
      double s = 0.0;
      for (int r = 0; r < rank; ++r) s += B[size_t(o * rank + r)] * mid[size_t(r)];
      out[size_t(p * out_dim + o)] = float(scale * s);
    }
  }
  return out;
}

// Create a single-linear PEFT directory keeping only `prefix.lora_A.weight` and `prefix.lora_B.weight`.
std::string make_single_linear_peft(const std::filesystem::path& src_dir, const std::filesystem::path& dst_dir,
                                    const std::string& prefix) {
  std::filesystem::create_directories(dst_dir);
  std::filesystem::copy_file(src_dir / "adapter_config.json", dst_dir / "adapter_config.json",
                             std::filesystem::copy_options::overwrite_existing);
  modelfile::SafetensorsFile sf;
  std::string err;
  if (!modelfile::open_safetensors((src_dir / "adapter_model.safetensors").string(), &sf, &err))
    throw std::runtime_error("open source PEFT safetensors: " + err);
  const std::string ka = prefix + ".lora_A.weight";
  const std::string kb = prefix + ".lora_B.weight";
  int64_t ra = 0, ca = 0, rb = 0, cb = 0;
  const auto da = read_peft_matrix(sf, ka, &ra, &ca);
  const auto db = read_peft_matrix(sf, kb, &rb, &cb);
  std::vector<float> fa(da.size()), fb(db.size());
  for (size_t i = 0; i < da.size(); ++i) fa[i] = float(da[i]);
  for (size_t i = 0; i < db.size(); ++i) fb[i] = float(db[i]);
  std::string blob;
  if (!modelfile::serialize_safetensors_f32(
          {
              {ka, {ra, ca}, fa.data(), fa.size()},
              {kb, {rb, cb}, fb.data(), fb.size()},
          },
          {}, &blob, &err)) {
    throw std::runtime_error("serialize single-linear PEFT safetensors: " + err);
  }
  std::ofstream out(dst_dir / "adapter_model.safetensors", std::ios::binary | std::ios::trunc);
  out.write(blob.data(), std::streamsize(blob.size()));
  if (!out) throw std::runtime_error("failed writing single-linear PEFT safetensors");
  return dst_dir.string();
}

void verify_lora_delta(const char* label, const std::string& peft_dir, const std::string& tensor_prefix,
                       const CapturedTensor& base_in, const CapturedTensor& base_out,
                       const CapturedTensor& adap_in, const CapturedTensor& adap_out, double tol) {
  const double in_diff = max_abs_diff(base_in.data, adap_in.data);
  check(in_diff == 0.0, std::string(label) + ": input identical between base and single-linear LoRA (diff=" +
                            std::to_string(in_diff) + ")");
  std::ifstream cf(std::filesystem::path(peft_dir) / "adapter_config.json");
  const json cfg = json::parse(cf);
  const double r_cfg = cfg.at("r").get<double>();
  const double alpha = cfg.at("lora_alpha").get<double>();
  const double scale = alpha / r_cfg;

  modelfile::SafetensorsFile sf;
  std::string err;
  if (!modelfile::open_safetensors((std::filesystem::path(peft_dir) / "adapter_model.safetensors").string(), &sf, &err))
    throw std::runtime_error("open PEFT for delta verify: " + err);
  int64_t ra = 0, ca = 0, rb = 0, cb = 0;
  const auto A = read_peft_matrix(sf, tensor_prefix + ".lora_A.weight", &ra, &ca);
  const auto B = read_peft_matrix(sf, tensor_prefix + ".lora_B.weight", &rb, &cb);
  check(ca == base_in.cols && rb == base_out.cols && ra == cb,
        std::string(label) + ": LoRA A/B dims match captured tensor shapes");
  const auto want_delta = expected_lora_delta(base_in.data, base_in.rows, base_in.cols, A, int(ra), B, int(rb), scale);
  std::vector<float> got_delta(base_out.data.size());
  double mag = 0.0;
  for (size_t i = 0; i < got_delta.size(); ++i) {
    got_delta[i] = adap_out.data[i] - base_out.data[i];
    mag = std::max(mag, std::fabs(double(got_delta[i])));
  }
  const double err_delta = max_abs_diff(got_delta, want_delta);
  std::printf("  %-44s delta_mag=%.4g max_err=%.3g (tol=%.3g)\n", label, mag, err_delta, tol);
  check(mag > 1e-4 && err_delta <= tol,
        std::string(label) + ": out_adapted - out_base == scale*B@(A@in) (err=" + std::to_string(err_delta) + ")");
}

void run_all(const std::string& dir, const std::string& backend) {
  const std::string flyx_path = dir + "/tiny.flyx";
  const std::string gguf_path = dir + "/tiny_gguf.gguf";
  const std::string peft_dir = dir + "/peft_qwen35";
  const std::string muse_path = dir + "/tiny_muse_glimmer.gguf";

  std::ifstream gf(dir + "/golden.json");
  const json golden = json::parse(gf);
  const auto prompt0 = golden.at("cases").at(0).at("prompt").get<std::vector<int32_t>>();
  const auto want_toks0 = golden.at("cases").at(0).at("tokens").get<std::vector<int32_t>>();

  // (a) Capture off == unchanged golden baseline.
  {
    auto e_flyx = load_engine(flyx_path, backend, 64);
    auto e_gguf = load_engine(gguf_path, backend, 64);
    const auto got_flyx = decode_tokens(*e_flyx, prompt0, 16, false, nullptr);
    const auto got_gguf = decode_tokens(*e_gguf, prompt0, 16, false, nullptr);
    std::vector<int32_t> want16(want_toks0.begin(), want_toks0.begin() + 16);
    check(got_flyx == want16, "(a) tiny.flyx capture-off matches golden baseline");
    check(got_gguf == want16, "(a) tiny_gguf.gguf capture-off matches golden baseline");
  }

  // (b) Capture on == 0-ULP bit-identical logits & decoded tokens vs capture off (with & without --lora).
  {
    for (const auto& [label, ldir] :
         {std::pair{"Qwen3.5 GGUF base", std::string("")}, std::pair{"Qwen3.5 GGUF + peft_qwen35", peft_dir}}) {
      auto eng = load_engine(gguf_path, backend, 64, ldir);
      ActivationCaptureSpec spec;
      for (const char* p : {"gdn.qkv", "gdn.z", "gdn.b", "gdn.a", "gdn.out", "mlp.gate", "mlp.up", "mlp.down"})
        spec.hooks.push_back({0, p, true, true, false});
      for (const char* p : {"attn.q", "attn.k", "attn.v", "attn.gate", "attn.o", "mlp.gate", "mlp.up", "mlp.down"})
        spec.hooks.push_back({3, p, true, true, false});
      spec.positions = {0, -2, -1};
      std::shared_ptr<ActivationCapturePlan> plan;
      std::string err;
      check(ActivationCapturePlan::build(eng->model(), spec, int32_t(prompt0.size()), &plan, &err),
            std::string("(b) build full hook plan for ") + label + " (" + err + ")");

      const auto z_off = prefill_logits(*eng, prompt0, nullptr, backend, 64);
      const auto z_on = prefill_logits(*eng, prompt0, plan, backend, 64);
      const double ldiff = max_abs_diff(z_off, z_on);
      std::printf("  (b) %-32s logits max_diff=%.3g bit_identical=%d\n", label, ldiff,
                  same_bits(z_off, z_on) ? 1 : 0);
      check(same_bits(z_off, z_on), std::string("(b) ") + label + ": capture-on logits 0-ULP identical to capture-off");

      // Rebuild fresh plan (since plan is single-run canonicalized) for decode parity checks.
      std::shared_ptr<ActivationCapturePlan> plan_g, plan_s;
      ActivationCapturePlan::build(eng->model(), spec, int32_t(prompt0.size()), &plan_g, &err);
      ActivationCapturePlan::build(eng->model(), spec, int32_t(prompt0.size()), &plan_s, &err);
      const auto g_off = decode_tokens(*eng, prompt0, 16, false, nullptr);
      const auto g_on = decode_tokens(*eng, prompt0, 16, false, plan_g);
      const auto s_off = decode_tokens(*eng, prompt0, 16, true, nullptr);
      const auto s_on = decode_tokens(*eng, prompt0, 16, true, plan_s);
      check(g_on == g_off, std::string("(b) ") + label + ": capture-on greedy tokens identical to capture-off");
      check(s_on == s_off, std::string("(b) ") + label + ": capture-on seeded tokens identical to capture-off");
    }
  }

  // (c) GDN TILED -> HF GROUPED canonicalization: tiny_gguf.gguf vs tiny.flyx column-for-column.
  {
    auto e_flyx = load_engine(flyx_path, backend, 64, "", "exact");
    auto e_gguf = load_engine(gguf_path, backend, 64, "", "exact");
    Session s_flyx(e_flyx.get()), s_gguf(e_gguf.get());
    std::string err;
    if (!s_flyx.init(&err) || !s_gguf.init(&err)) throw std::runtime_error("session init (c): " + err);
    ActivationCaptureSpec spec;
    for (const char* p : {"gdn.qkv", "gdn.z", "gdn.b", "gdn.a", "gdn.out", "mlp.down"})
      spec.hooks.push_back({0, p, true, true, false});
    for (const char* p : {"attn.q", "attn.k", "attn.v", "attn.gate", "attn.o", "mlp.down"})
      spec.hooks.push_back({3, p, true, true, false});
    spec.positions = {0, -1};
    const auto r_flyx = run_capture(*e_flyx, s_flyx, prompt0, spec);
    const auto r_gguf = run_capture(*e_gguf, s_gguf, prompt0, spec);
    const auto m_flyx = index_tensors(r_flyx);
    const auto m_gguf = index_tensors(r_gguf);
    check(m_flyx.size() == m_gguf.size() && !m_flyx.empty(), "(c) tiny.flyx and tiny_gguf capture same tensor set");
    // tiny.flyx stores BF16 weights whereas tiny_gguf.gguf stores F32 weights, so BF16 weight quantization introduces
    // ~1e-2 drift; mis-permuted value heads would diverge by >0.5.
    double worst_gdn = 0.0, worst_attn = 0.0;
    for (const auto& [name, tf] : m_flyx) {
      const auto* tg = m_gguf.at(name);
      check(tf->rows == tg->rows && tf->cols == tg->cols, "(c) shape matches for " + name);
      const double d = max_abs_diff(tf->data, tg->data);
      if (name.find("gdn.") != std::string::npos) worst_gdn = std::max(worst_gdn, d);
      if (name.find("attn.") != std::string::npos) worst_attn = std::max(worst_attn, d);
      check(d < 0.05, "(c) " + name + " aligns between tiny_gguf (TILED) and tiny.flyx (GROUPED), max_diff=" +
                          std::to_string(d));
    }
    std::printf("  (c) tiny_gguf vs tiny.flyx canonicalized: worst_gdn=%.4g worst_attn=%.4g\n", worst_gdn, worst_attn);
  }

  // (d) LoRA mathematical exactness on tiny_gguf.gguf: out_adapted - out_base == scale * B @ (A @ in)
  //     for gdn.out (layer 0), attn.o (layer 3), mlp.down (layer 0), plus full peft_qwen35 layer-0 GDN in-projs!
  {
    const auto tmp_root = std::filesystem::temp_directory_path() / ("flyx_act_lora_" + backend);
    std::error_code ec;
    std::filesystem::remove_all(tmp_root, ec);
    const double lora_tol = backend == "cpu_ref" ? 1e-4 : 5e-3;
    try {
      auto e_base = load_engine(gguf_path, backend, 64, "", "exact");
      Session s_base(e_base.get());
      std::string err;
      if (!s_base.init(&err)) throw std::runtime_error("base session init (d): " + err);

      struct SingleCase {
        const char* label;
        int layer;
        const char* proj;
        const char* canonical;
        const char* hf_prefix;
      };
      const SingleCase single_cases[] = {
          {"(d) Qwen3.5 GGUF L0 gdn.out", 0, "linear_attn.out_proj", "gdn.out",
           "base_model.model.model.layers.0.linear_attn.out_proj"},
          {"(d) Qwen3.5 GGUF L3 attn.o", 3, "self_attn.o_proj", "attn.o",
           "base_model.model.model.layers.3.self_attn.o_proj"},
          {"(d) Qwen3.5 GGUF L0 mlp.down", 0, "mlp.down_proj", "mlp.down",
           "base_model.model.model.layers.0.mlp.down_proj"},
      };
      for (const SingleCase& sc : single_cases) {
        const std::string sdir =
            make_single_linear_peft(peft_dir, tmp_root / sc.canonical, sc.hf_prefix);
        auto e_adap = load_engine(gguf_path, backend, 64, sdir, "exact");
        Session s_adap(e_adap.get());
        if (!s_adap.init(&err)) throw std::runtime_error("adap session init (d): " + err);
        ActivationCaptureSpec spec;
        spec.hooks.push_back({sc.layer, sc.proj, true, true, false});
        spec.positions = {0, -2, -1};
        spec.no_prefix_reuse = true;
        const auto rb = run_capture(*e_base, s_base, prompt0, spec);
        const auto ra = run_capture(*e_adap, s_adap, prompt0, spec);
        const auto mb = index_tensors(rb);
        const auto ma = index_tensors(ra);
        const std::string key = "layers." + std::to_string(sc.layer) + "." + sc.canonical;
        verify_lora_delta(sc.label, sdir, sc.hf_prefix, *mb.at(key + ".in"), *mb.at(key + ".out"),
                          *ma.at(key + ".in"), *ma.at(key + ".out"), lora_tol);
      }

      // Full peft_qwen35 on layer-0 GDN in-projections (whose input is unadapted RMSNorm(embed)).
      {
        auto e_full = load_engine(gguf_path, backend, 64, peft_dir, "exact");
        Session s_full(e_full.get());
        if (!s_full.init(&err)) throw std::runtime_error("full peft session init (d): " + err);
        ActivationCaptureSpec spec;
        spec.hooks = {
            {0, "gdn.qkv", true, true, false},
            {0, "gdn.z", true, true, false},
            {0, "gdn.a", true, true, false},
        };
        spec.positions = {0, -1};
        spec.no_prefix_reuse = true;
        const auto rb = run_capture(*e_base, s_base, prompt0, spec);
        const auto rf = run_capture(*e_full, s_full, prompt0, spec);
        const auto mb = index_tensors(rb);
        const auto mf = index_tensors(rf);
        verify_lora_delta("(d) full peft L0 gdn.qkv", peft_dir,
                          "base_model.model.model.layers.0.linear_attn.in_proj_qkv", *mb.at("layers.0.gdn.qkv.in"),
                          *mb.at("layers.0.gdn.qkv.out"), *mf.at("layers.0.gdn.qkv.in"),
                          *mf.at("layers.0.gdn.qkv.out"), lora_tol);
        verify_lora_delta("(d) full peft L0 gdn.z", peft_dir,
                          "base_model.model.model.layers.0.linear_attn.in_proj_z", *mb.at("layers.0.gdn.z.in"),
                          *mb.at("layers.0.gdn.z.out"), *mf.at("layers.0.gdn.z.in"), *mf.at("layers.0.gdn.z.out"),
                          lora_tol);
        verify_lora_delta("(d) full peft L0 gdn.a", peft_dir,
                          "base_model.model.model.layers.0.linear_attn.in_proj_a", *mb.at("layers.0.gdn.a.in"),
                          *mb.at("layers.0.gdn.a.out"), *mf.at("layers.0.gdn.a.in"), *mf.at("layers.0.gdn.a.out"),
                          lora_tol);
      }
    } catch (...) {
      std::filesystem::remove_all(tmp_root, ec);
      throw;
    }
    std::filesystem::remove_all(tmp_root, ec);
  }

  // (e) Multi-chunk prefill (prefill_chunk=8) + prefix-cache reuse match fresh capture.
  {
    std::vector<int32_t> long_prompt;
    for (int i = 0; i < 20; ++i) long_prompt.push_back(prompt0[size_t(i) % prompt0.size()] + (i % 5));

    auto e_c8 = load_engine(gguf_path, backend, 8);
    auto e_c16 = load_engine(gguf_path, backend, 16);
    Session s_c8(e_c8.get()), s_c16(e_c16.get());
    std::string err;
    if (!s_c8.init(&err) || !s_c16.init(&err)) throw std::runtime_error("session init (e): " + err);

    ActivationCaptureSpec multi_spec;
    multi_spec.hooks = {
        {0, "gdn.out", true, true, false},
        {3, "attn.o", true, true, false},
        {3, "mlp.down", true, true, false},
    };
    multi_spec.positions = {1, 7, 8, 15, 19};  // spans all 3 chunks of size 8
    multi_spec.no_prefix_reuse = true;

    const auto r_c8 = run_capture(*e_c8, s_c8, long_prompt, multi_spec);
    const auto r_c16 = run_capture(*e_c16, s_c16, long_prompt, multi_spec);
    const auto m_c8 = index_tensors(r_c8);
    const auto m_c16 = index_tensors(r_c16);
    double chunk_worst = 0.0;
    for (const auto& [name, t8] : m_c8) chunk_worst = std::max(chunk_worst, max_abs_diff(t8->data, m_c16.at(name)->data));
    std::printf("  (e) multi-chunk (8 vs 16 across 5 pos) max_diff=%.3g\n", chunk_worst);
    check(chunk_worst <= (backend == "cpu_ref" ? 0.0 : 1e-4),
          "(e) prefill_chunk=8 capture across 3 chunks matches prefill_chunk=16 (max_diff=" +
              std::to_string(chunk_worst) + ")");

    // Prefix-cache reuse: warm [0..12) on s_reuse, then capture [12, 15, 19] with reuse on vs off.
    Session s_reuse(e_c8.get()), s_fresh(e_c8.get());
    if (!s_reuse.init(&err) || !s_fresh.init(&err)) throw std::runtime_error("session init reuse (e): " + err);
    {
      GenerateRequest warm;
      warm.prompt.assign(long_prompt.begin(), long_prompt.begin() + 12);
      warm.prefill_only = true;
      warm.ignore_eos = true;
      GenerateResult wres;
      if (generate(s_reuse, warm, [](std::string_view, const int32_t*, int) { return true; }, &wres, &err) != 0)
        throw std::runtime_error("warm prefix (e): " + err);
    }
    ActivationCaptureSpec tail_spec;
    tail_spec.hooks = {
        {0, "gdn.out", true, true, false},
        {3, "attn.o", true, true, false},
        {3, "mlp.down", true, true, false},
    };
    tail_spec.positions = {12, 15, 19};
    tail_spec.no_prefix_reuse = false;
    const auto r_reused = run_capture(*e_c8, s_reuse, long_prompt, tail_spec);
    tail_spec.no_prefix_reuse = true;
    const auto r_noreuse = run_capture(*e_c8, s_reuse, long_prompt, tail_spec);
    const auto r_fresh = run_capture(*e_c8, s_fresh, long_prompt, tail_spec);

    const auto m_reused = index_tensors(r_reused);
    const auto m_noreuse = index_tensors(r_noreuse);
    const auto m_fresh = index_tensors(r_fresh);
    double reuse_worst = 0.0, noreuse_worst = 0.0;
    for (const auto& [name, tf] : m_fresh) {
      reuse_worst = std::max(reuse_worst, max_abs_diff(tf->data, m_reused.at(name)->data));
      noreuse_worst = std::max(noreuse_worst, max_abs_diff(tf->data, m_noreuse.at(name)->data));
    }
    std::printf("  (e) prefix reuse: reused=%d noreuse=%d reuse_diff=%.3g noreuse_diff=%.3g\n",
                r_reused.reused_tokens, r_noreuse.reused_tokens, reuse_worst, noreuse_worst);
    check(r_reused.reused_tokens > 0 && r_noreuse.reused_tokens == 0,
          "(e) prefix reuse skips [0..p0) when allowed and resets to 0 when no_prefix_reuse=true");
    check(reuse_worst <= (backend == "cpu_ref" ? 0.0 : 1e-4) && noreuse_worst <= (backend == "cpu_ref" ? 0.0 : 1e-4),
          "(e) reused and no_prefix_reuse captures match fresh capture");
  }

  // (f) Muse Glimmer: FLYX_GATE_SEPARATE + FLYX_ROPE_INTERLEAVED + has_post_norm (sliding L0 & global NoPE L3).
  {
    std::ifstream mf(dir + "/golden_muse_glimmer_lora.json");
    const json mg = json::parse(mf);
    const auto mprompt = mg.at("prompt").get<std::vector<int32_t>>();
    const double lora_tol = backend == "cpu_ref" ? 1e-4 : 5e-3;

    auto e_mbase = load_engine(muse_path, backend, 64, "", "exact");
    Session s_mbase(e_mbase.get());
    std::string err;
    if (!s_mbase.init(&err)) throw std::runtime_error("muse base session init (f): " + err);

    // 1. gate_only LoRA -> attn.gate exact math on layer 0
    {
      const std::string gate_dir = dir + "/" + mg.at("gate_only").at("dir").get<std::string>();
      auto e_gate = load_engine(muse_path, backend, 64, gate_dir, "exact");
      Session s_gate(e_gate.get());
      if (!s_gate.init(&err)) throw std::runtime_error("muse gate_only session init: " + err);
      ActivationCaptureSpec spec;
      spec.hooks = {{0, "self_attn.gate_proj", true, true, false}};
      spec.positions = {0, -1};
      spec.no_prefix_reuse = true;
      const auto rb = run_capture(*e_mbase, s_mbase, mprompt, spec);
      const auto ra = run_capture(*e_gate, s_gate, mprompt, spec);
      const auto mb = index_tensors(rb);
      const auto ma = index_tensors(ra);
      verify_lora_delta("(f) Muse L0 attn.gate (FLYX_GATE_SEPARATE)", gate_dir,
                        "base_model.model.model.language_model.layers.0.self_attn.gate_proj",
                        *mb.at("layers.0.attn.gate.in"), *mb.at("layers.0.attn.gate.out"),
                        *ma.at("layers.0.attn.gate.in"), *ma.at("layers.0.attn.gate.out"), lora_tol);
    }

    // 2. qk_sliding (layer 0 RoPE) and qk_nope (layer 3 global NoPE) -> attn.q & attn.k HF split-half order!
    for (const auto& [key, layer, tag] :
         {std::tuple{"qk_sliding", 0, "(f) Muse L0 RoPE"}, std::tuple{"qk_nope", 3, "(f) Muse L3 NoPE"}}) {
      const std::string qk_dir = dir + "/" + mg.at(key).at("dir").get<std::string>();
      auto e_qk = load_engine(muse_path, backend, 64, qk_dir, "exact");
      Session s_qk(e_qk.get());
      if (!s_qk.init(&err)) throw std::runtime_error("muse qk session init: " + err);
      ActivationCaptureSpec spec;
      spec.hooks = {
          {layer, "self_attn.q_proj", true, true, false},
          {layer, "self_attn.k_proj", true, true, false},
      };
      spec.positions = {0, -1};
      spec.no_prefix_reuse = true;
      const auto rb = run_capture(*e_mbase, s_mbase, mprompt, spec);
      const auto ra = run_capture(*e_qk, s_qk, mprompt, spec);
      const auto mb = index_tensors(rb);
      const auto ma = index_tensors(ra);
      const std::string lstr = std::to_string(layer);
      verify_lora_delta((std::string(tag) + " attn.q (HF order)").c_str(), qk_dir,
                        "base_model.model.model.language_model.layers." + lstr + ".self_attn.q_proj",
                        *mb.at("layers." + lstr + ".attn.q.in"), *mb.at("layers." + lstr + ".attn.q.out"),
                        *ma.at("layers." + lstr + ".attn.q.in"), *ma.at("layers." + lstr + ".attn.q.out"), lora_tol);
      verify_lora_delta((std::string(tag) + " attn.k (HF order)").c_str(), qk_dir,
                        "base_model.model.model.language_model.layers." + lstr + ".self_attn.k_proj",
                        *mb.at("layers." + lstr + ".attn.k.in"), *mb.at("layers." + lstr + ".attn.k.out"),
                        *ma.at("layers." + lstr + ".attn.k.in"), *ma.at("layers." + lstr + ".attn.k.out"), lora_tol);
    }

    // 3. Muse Glimmer full LoRA: capture-on vs capture-off 0-ULP logits & identical decoded tokens.
    {
      const std::string full_dir = dir + "/" + mg.at("full").at("dir").get<std::string>();
      auto e_mfull = load_engine(muse_path, backend, 64, full_dir);
      ActivationCaptureSpec spec;
      for (int layer : {0, 3}) {
        for (const char* p : {"attn.q", "attn.k", "attn.v", "attn.gate", "attn.o", "mlp.gate", "mlp.up", "mlp.down"})
          spec.hooks.push_back({layer, p, true, true, false});
      }
      spec.positions = {0, -1};
      std::shared_ptr<ActivationCapturePlan> p_z, p_g, p_s;
      check(ActivationCapturePlan::build(e_mfull->model(), spec, int32_t(mprompt.size()), &p_z, &err),
            "(f) build Muse full hook plan (" + err + ")");
      ActivationCapturePlan::build(e_mfull->model(), spec, int32_t(mprompt.size()), &p_g, &err);
      ActivationCapturePlan::build(e_mfull->model(), spec, int32_t(mprompt.size()), &p_s, &err);

      const auto z_off = prefill_logits(*e_mfull, mprompt, nullptr, backend, 64);
      const auto z_on = prefill_logits(*e_mfull, mprompt, p_z, backend, 64);
      std::printf("  (f) Muse full LoRA capture-on vs off logits max_diff=%.3g bit_identical=%d\n",
                  max_abs_diff(z_off, z_on), same_bits(z_off, z_on) ? 1 : 0);
      check(same_bits(z_off, z_on), "(f) Muse full LoRA: capture-on logits 0-ULP identical to capture-off");
      check(decode_tokens(*e_mfull, mprompt, 16, false, p_g) == decode_tokens(*e_mfull, mprompt, 16, false, nullptr),
            "(f) Muse full LoRA: capture-on greedy tokens identical to capture-off");
      check(decode_tokens(*e_mfull, mprompt, 16, true, p_s) == decode_tokens(*e_mfull, mprompt, 16, true, nullptr),
            "(f) Muse full LoRA: capture-on seeded tokens identical to capture-off");
    }
  }

  // (g) A captured block runs the generic producers, which read float32 rows; the fused ones beside it must give the
  // same bits (Gate 2) where the per-row INT8 GEMM takes those rows: from 512 rows under tuning=defaults, whatever the
  // GPU's table names.  The tiny Qwen3.5 quantized (gated delta nets, gated attention) and Muse Glimmer, in Q8_0.
  if (backend == "cuda") {
    std::vector<int32_t> wide(700);
    for (size_t i = 0; i < wide.size(); ++i) wide[i] = int32_t(32 + (i * 37 + i / 7) % 200);  // byte tokens
    const std::pair<const char*, std::vector<std::pair<int, const char*>>> files[] = {
        {"tiny_q8", {{0, "gdn.qkv"}, {0, "gdn.out"}, {0, "mlp.down"}, {3, "attn.q"}, {3, "attn.o"}, {3, "mlp.up"}}},
        {"tiny_muse_glimmer", {{0, "attn.q"}, {0, "attn.o"}, {0, "mlp.down"}, {3, "attn.v"}, {3, "mlp.gate"}}},
    };
    for (const auto& [stem, hooks] : files) {
      auto eng = load_engine(dir + "/" + stem + ".gguf", backend, 1024, "", "", 1024, "tuning=defaults");
      ActivationCaptureSpec spec;
      for (const auto& [layer, proj] : hooks) spec.hooks.push_back({layer, proj, true, true, false});
      spec.positions = {0, 511, -1};
      std::shared_ptr<ActivationCapturePlan> plan;
      std::string err;
      check(ActivationCapturePlan::build(eng->model(), spec, int32_t(wide.size()), &plan, &err),
            std::string("(g) ") + stem + ": build the hook plan (" + err + ")");
      const auto z_off = prefill_logits(*eng, wide, nullptr, backend, 1024);
      const auto z_on = prefill_logits(*eng, wide, plan, backend, 1024);
      size_t differ = z_on.size() == z_off.size() ? 0 : z_off.size();
      for (size_t i = 0; i < z_off.size() && z_on.size() == z_off.size(); ++i)
        differ += std::memcmp(&z_on[i], &z_off[i], 4) != 0;
      check(same_bits(z_off, z_on), std::string("(g) ") + stem + ": a pass of 700 rows, capture-on logits " +
                                        "capture-off's bits (" + std::to_string(differ) + " of " +
                                        std::to_string(z_off.size()) + " differ)");
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc != 3) {
    std::fprintf(stderr, "usage: activations_e2e_test ASSETS BACKEND\n");
    return 2;
  }
  try {
    run_all(argv[1], argv[2]);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FATAL: %s\n", e.what());
    return 1;
  }
  return flyx::test::finish("activations_e2e_test");
}
