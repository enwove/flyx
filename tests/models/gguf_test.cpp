// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// One model, two files: the description models/<arch> builds from a GGUF file
// (llama.cpp's names and layout, said in the description's flags) must mean
// the weights of the description built from the .flyx file of the same
// model.  The flags are read here as backend_abi.h defines them, so this pins
// what they mean without a backend.  And files no model here can be built
// from are refused with a message; and NVFP4 matrices take NVFP4 inputs on a
// device with FP4 tensor cores where their K allows, bf16 ones on a device
// without them or with another word, NVFP4 ones when asked for by name.  And
// GgufMeta's per-block arrays and signed reals, from a header made here.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#include "core/interfaces/model.h"
#include "core/modelfile/modelfile.h"
#include "models/gguf.h"
#include "ops/dtype/ref.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

struct Side {
  const flyx_model_desc* d;
  double at(int w, size_t i) const { return ops::load(d->weights[w].t, i); }
  size_t cols(int w) const { return size_t(d->weights[w].t->shape[d->weights[w].t->ndim - 1]); }
  // What whole() compares of a weight: a matrix's rows, every value of any other.
  size_t whole_rows(int w) const {
    const flyx_tensor_view* t = d->weights[w].t;
    if (t->ndim == 2) return size_t(t->shape[0]);
    size_t n = 1;
    for (int i = 0; i < t->ndim; ++i) n *= size_t(t->shape[i]);
    return n;
  }
};

struct Compare {
  Side a, b;
  double tolerance;
  std::string where;
  bool ok = true;

  void same(double x, double y, const char* what) {
    if (ok && !(std::abs(x - y) <= tolerance * std::max(1.0, std::abs(x)))) {
      ok = false;
      std::printf("  %s %s: %.9g / %.9g\n", where.c_str(), what, x, y);
    }
  }
  // Rows [ra, ra + n) of a's weight against rows [rb, rb + n) of b's (a vector: its elements).
  void rows(int wa, size_t ra, int wb, size_t rb, size_t n, const char* what) {
    const bool matrix = a.d->weights[wa].t->ndim == 2;
    const size_t k = matrix ? a.cols(wa) : 1;
    if (matrix && k != b.cols(wb)) return same(double(k), double(b.cols(wb)), "columns");
    for (size_t i = 0; ok && i < n * k; ++i) same(a.at(wa, ra * k + i), b.at(wb, rb * k + i), what);
  }
  // The whole weight (every value of a 3D one, as experts' are); none (-1) on both sides, or a weight on both.
  void whole(int wa, int wb, const char* what) {
    if (wa < 0 || wb < 0) return same(wa < 0, wb < 0, what);
    same(double(a.whole_rows(wa)), double(b.whole_rows(wb)), "rows");
    if (ok) rows(wa, 0, wb, 0, a.whole_rows(wa), what);
  }
  // A norm; its weight none (-1: no weight, or no norm, as its block says) on both sides, or one on both.
  void norm(const flyx_norm& x, const flyx_norm& y, size_t n, const char* what) {
    same(x.eps, y.eps, "eps");
    same(x.w < 0, y.w < 0, what);
    for (size_t i = 0; ok && x.w >= 0 && i < n; ++i) same(x.offset + a.at(x.w, i), y.offset + b.at(y.w, i), what);
  }
};

// The stored row where head h's q (part 0) or gate (part 1) rows start.
size_t q_row(const flyx_attn_block& b, int h, int part) {
  return size_t(b.gate == FLYX_GATE_PER_HEAD ? 2 * h + part : part * b.n_heads + h) * b.head_dim;
}
// Where a file keeps value head i of key head kh.
size_t value_head(const flyx_gdn_block& b, int kh, int i) {
  return size_t(b.head_order == FLYX_GDN_HEADS_TILED ? i * b.nk + kh : kh * (b.nv / b.nk) + i);
}

void attention(Compare& c, const flyx_attn_block& x, const flyx_attn_block& y) {
  c.same(x.hidden, y.hidden, "hidden");
  c.same(x.n_heads, y.n_heads, "heads");
  c.same(x.n_kv, y.n_kv, "kv heads");
  c.same(x.head_dim, y.head_dim, "head dim");
  c.same(x.rot_dim, y.rot_dim, "rotary dims");
  c.same(x.theta, y.theta, "theta");
  c.same(x.gate != FLYX_GATE_NONE, y.gate != FLYX_GATE_NONE, "gate");
  c.same(x.window, y.window, "window");
  for (auto [p, q] : {std::pair{x.rope_kind, y.rope_kind}, {x.yarn.orig_ctx, y.yarn.orig_ctx},
                      {x.yarn.truncate, y.yarn.truncate}})
    c.same(p, q, "rotary kind and scaling");
  for (auto [p, q] : {std::pair{x.yarn.factor, y.yarn.factor}, {x.yarn.beta_fast, y.yarn.beta_fast},
                      {x.yarn.beta_slow, y.yarn.beta_slow}, {x.yarn.attn_factor, y.yarn.attn_factor},
                      {x.yarn.ext_factor, y.yarn.ext_factor}})
    c.same(p, q, "rotary scaling");
  c.same(x.scale, y.scale, "q.k scale");
  for (auto [p, q] : {std::pair{x.v_norm, y.v_norm}, {x.v_from_k, y.v_from_k}, {x.has_post_norm, y.has_post_norm},
                      {x.kv_shared, y.kv_shared}, {x.kv, y.kv}})
    c.same(p, q, "v norm, v from k, post norm, shared K/V, K/V state");
  if (!c.ok) return;
  const size_t hd = size_t(x.head_dim);
  c.norm(x.norm, y.norm, size_t(x.hidden), "norm");
  c.norm(x.q_norm, y.q_norm, hd, "q norm");
  c.norm(x.k_norm, y.k_norm, hd, "k norm");  // none where the K/V are another block's
  for (int h = 0; h < x.n_heads; ++h)
    for (int part = 0; part < (x.gate ? 2 : 1); ++part) c.rows(x.q, q_row(x, h, part), y.q, q_row(y, h, part), hd, "q");
  c.whole(x.k, y.k, "k");  // none where the K/V are another block's
  c.whole(x.v, y.v, "v");  // none there too, and where v is k's projection
  c.whole(x.o, y.o, "o");
  for (auto [p, q] : {std::pair{x.q_b, y.q_b}, {x.k_b, y.k_b}, {x.v_b, y.v_b}, {x.o_b, y.o_b}, {x.sinks, y.sinks}})
    c.whole(p, q, "biases and sinks");
  if (x.has_post_norm) c.norm(x.post_norm, y.post_norm, size_t(x.hidden), "post norm");
}

void mlp(Compare& c, const flyx_mlp_block& x, const flyx_mlp_block& y) {
  for (auto [p, q] : {std::pair{x.hidden, y.hidden}, {x.inter, y.inter}, {x.act, y.act},
                      {x.has_post_norm, y.has_post_norm}, {x.has_out_scale, y.has_out_scale},
                      {x.has_per_layer, y.has_per_layer}})
    c.same(p, q, "dimensions, activation, post norm, output scale and per-layer input");
  if (!c.ok) return;
  const size_t H = size_t(x.hidden);
  c.norm(x.norm, y.norm, H, "norm");
  c.whole(x.gate, y.gate, "gate");
  c.whole(x.up, y.up, "up");
  c.whole(x.down, y.down, "down");
  if (x.has_post_norm) c.norm(x.post_norm, y.post_norm, H, "post norm");
  if (x.has_out_scale) c.whole(x.out_scale, y.out_scale, "output scale");
  if (x.has_per_layer) {
    c.same(x.per_layer_input, y.per_layer_input, "per-layer input block");
    c.same(x.per_layer_index, y.per_layer_index, "per-layer input's slice");
    c.whole(x.per_layer_gate, y.per_layer_gate, "per-layer gate");
    c.whole(x.per_layer_proj, y.per_layer_proj, "per-layer projection");
    c.norm(x.per_layer_norm, y.per_layer_norm, H, "per-layer norm");
  }
}

// Every layer's input of its own (Gemma 4's E2B and E4B).
void per_layer_input(Compare& c, const flyx_per_layer_input_block& x, const flyx_per_layer_input_block& y) {
  for (auto [p, q] : {std::pair{x.hidden, y.hidden}, {x.layers, y.layers}, {x.dim, y.dim}, {x.vocab, y.vocab}})
    c.same(p, q, "dimensions");
  for (auto [p, q] : {std::pair{x.table_scale, y.table_scale}, {x.proj_scale, y.proj_scale}, {x.mix, y.mix}})
    c.same(p, q, "scales");
  if (!c.ok) return;
  c.whole(x.table, y.table, "table");
  c.whole(x.proj, y.proj, "projection");
  c.norm(x.norm, y.norm, size_t(x.dim), "norm");
}

// Experts as Gemma 4's 26B-A4B has them: the router over its own normed and scaled input, every expert's scale, the
// dense MLP block beside them, the norms after both.
void moe(Compare& c, const flyx_moe_block& x, const flyx_moe_block& y) {
  for (auto [p, q] : {std::pair{x.hidden, y.hidden}, {x.inter, y.inter}, {x.n_experts, y.n_experts},
                      {x.top_k, y.top_k}, {x.gating, y.gating}, {x.norm_weights, y.norm_weights}, {x.act, y.act},
                      {x.has_router_norm, y.has_router_norm}, {x.has_expert_scale, y.has_expert_scale},
                      {x.has_mlp, y.has_mlp}, {x.mlp, y.mlp}, {x.has_post_norm, y.has_post_norm},
                      {x.has_out_norm, y.has_out_norm}})
    c.same(p, q, "dimensions, routing and the blocks around the experts");
  for (auto [p, q] : {std::pair{x.route_scale, y.route_scale}, {x.norm_eps, y.norm_eps}, {x.router_mul, y.router_mul}})
    c.same(p, q, "routing scales");
  if (!c.ok) return;
  const size_t H = size_t(x.hidden);
  c.norm(x.norm, y.norm, H, "norm");
  c.whole(x.router, y.router, "router");
  c.whole(x.gate_up, y.gate_up, "gate and up");
  c.whole(x.gate, y.gate, "gate");
  c.whole(x.up, y.up, "up");
  c.whole(x.down, y.down, "down");
  if (x.has_router_norm) {
    c.norm(x.router_norm, y.router_norm, H, "router norm");
    c.whole(x.router_in, y.router_in, "router input scale");
  }
  if (x.has_expert_scale) c.whole(x.expert_scale, y.expert_scale, "expert scale");
  if (x.has_post_norm) c.norm(x.post_norm, y.post_norm, H, "post norm");
  if (x.has_out_norm) {
    c.norm(x.out_norm, y.out_norm, H, "output norm");
    c.whole(x.out_scale, y.out_scale, "output scale");
  }
}

void gdn(Compare& c, const flyx_gdn_block& x, const flyx_gdn_block& y) {
  for (auto [p, q] : {std::pair{x.hidden, y.hidden}, {x.nk, y.nk}, {x.nv, y.nv}, {x.dk, y.dk}, {x.dv, y.dv}, {x.conv, y.conv}})
    c.same(p, q, "dimensions");
  c.same(c.a.d->states[x.state].head_order, x.head_order, "state head order (a)");
  c.same(c.b.d->states[y.state].head_order, y.head_order, "state head order (b)");
  if (!c.ok) return;
  const size_t kd = size_t(2) * x.nk * x.dk, dv = size_t(x.dv), H = size_t(x.hidden);
  c.norm(x.norm, y.norm, H, "norm");
  c.norm(x.out_norm, y.out_norm, dv, "output norm");
  c.rows(x.qkv, 0, y.qkv, 0, kd, "q and k");
  c.rows(x.conv_w, 0, y.conv_w, 0, kd, "conv of q and k");
  for (int kh = 0; kh < x.nk; ++kh)
    for (int i = 0; i < x.nv / x.nk; ++i) {
      const size_t hx = value_head(x, kh, i), hy = value_head(y, kh, i);
      c.rows(x.qkv, kd + hx * dv, y.qkv, kd + hy * dv, dv, "v");
      c.rows(x.conv_w, kd + hx * dv, y.conv_w, kd + hy * dv, dv, "conv of v");
      c.rows(x.z, hx * dv, y.z, hy * dv, dv, "z");
      c.rows(x.b, hx, y.b, hy, 1, "b");
      c.rows(x.a, hx, y.a, hy, 1, "a");
      c.rows(x.dt_bias, hx, y.dt_bias, hy, 1, "dt bias");
      auto neg_exp = [](const Side& s, const flyx_gdn_block& g, size_t h) {
        const double v = s.at(g.A_log, h);
        return g.decay == FLYX_GDN_DECAY_NEG_EXP ? v : -std::exp(v);
      };
      c.same(neg_exp(c.a, x, hx), neg_exp(c.b, y, hy), "decay");
      for (size_t r = 0; c.ok && r < H; ++r)  // the output projection's columns of this head
        for (size_t j = 0; c.ok && j < dv; ++j)
          c.same(c.a.at(x.out, r * c.a.cols(x.out) + hx * dv + j), c.b.at(y.out, r * c.b.cols(y.out) + hy * dv + j), "out");
    }
}

void same_model(const std::string& canonical, const std::string& gguf, double tolerance = 4e-7) {
  ModelFile fa, fb;
  std::string error;
  if (!fa.open(canonical, &error) || !fb.open(gguf, &error)) return check(false, error);
  const interfaces::ModelOptions opts{fa.header().contains("mtp") && !fa.header()["mtp"].is_null() ? "mtp" : "none", true,
                                      ""};
  const auto ma = interfaces::open_model(fa, opts, &error);
  const auto mb = interfaces::open_model(fb, opts, &error);
  if (!ma || !mb) return check(false, gguf + ": " + error);
  const auto& da = ma->desc();
  const auto& db = mb->desc();
  // Two models of the same weights are still two instances: a backend keeps what it read under one (ABI 79).
  check(da.instance != 0 && db.instance != 0 && da.instance != db.instance,
        gguf + ": each model's description has an instance of its own");
  bool ok = da.hidden == db.hidden && da.vocab == db.vocab && da.n_blocks == db.n_blocks && da.n_states == db.n_states;
  for (int i = 0; ok && i < da.n_blocks; ++i) {
    const auto& x = da.blocks[i];
    const auto& y = db.blocks[i];
    Compare c{{&da}, {&db}, tolerance, "block " + std::to_string(i)};
    if (x.kind != y.kind) {
      ok = false;
      break;
    }
    switch (x.kind) {
      case FLYX_BLOCK_EMBED:
        c.whole(x.embed.table, y.embed.table, "table");
        c.same(x.embed.scale, y.embed.scale, "scale");
        c.same(x.embed.has_norm, y.embed.has_norm, "a norm after it");
        if (x.embed.has_norm) c.norm(x.embed.norm, y.embed.norm, size_t(da.hidden), "norm");
        break;
      case FLYX_BLOCK_HEAD:
        c.norm(x.head.norm, y.head.norm, size_t(da.hidden), "norm");
        c.same(x.head.w == da.blocks[0].embed.table, y.head.w == db.blocks[0].embed.table, "tied head");
        c.whole(x.head.w, y.head.w, "head");
        c.same(x.head.softcap, y.head.softcap, "softcap");
        c.same(x.head.logit_scale, y.head.logit_scale, "logit scale");
        c.same(x.head.vocab_out, y.head.vocab_out, "vocabulary out");
        break;
      case FLYX_BLOCK_ATTN: attention(c, x.attn, y.attn); break;
      case FLYX_BLOCK_GDN: gdn(c, x.gdn, y.gdn); break;
      case FLYX_BLOCK_MLP: mlp(c, x.mlp, y.mlp); break;
      case FLYX_BLOCK_PER_LAYER_INPUT: per_layer_input(c, x.per_layer_input, y.per_layer_input); break;
      case FLYX_BLOCK_MOE: moe(c, x.moe, y.moe); break;
      case FLYX_BLOCK_MTP:
        c.norm(x.mtp.norm_emb, y.mtp.norm_emb, size_t(da.hidden), "embedding norm");
        c.norm(x.mtp.norm_hidden, y.mtp.norm_hidden, size_t(da.hidden), "hidden norm");
        c.norm(x.mtp.norm, y.mtp.norm, size_t(da.hidden), "norm");
        c.whole(x.mtp.fc, y.mtp.fc, "fc");
        for (auto [p, q] : {std::pair{x.mtp.embed, y.mtp.embed}, {x.mtp.head, y.mtp.head}, {x.mtp.attn, y.mtp.attn}, {x.mtp.mlp, y.mtp.mlp}})
          c.same(p, q, "blocks");
        break;
      default: c.ok = false;
    }
    ok = c.ok;
  }
  auto programs = [](const interfaces::Model& m) {
    std::vector<int> all;
    for (const auto& p : {m.prefill_program(), m.round_program(0, -1, false), m.round_program(2, -1, true)})
      for (const auto& n : p) all.insert(all.end(), {n.kind, n.block, n.arg0, n.arg1});
    for (int d = 0; d < m.drafters(); ++d) {
      const std::vector<int> widths = m.draft_widths(d);
      all.insert(all.end(), widths.begin(), widths.end());
      for (const auto& n : m.round_program(widths.back(), d, false)) all.insert(all.end(), {n.kind, n.block, n.arg0, n.arg1});
    }
    return all;
  };
  check(ok, "the GGUF description means the .flyx description's weights: " + gguf);
  check(programs(*ma) == programs(*mb) && ma->drafters() == mb->drafters() && std::string(ma->drafter()) == mb->drafter(),
        "the same programs and drafters");
}

// A GGUF the reader reads and no model can be built from: the fixture with
// the bytes after `key` changed by `change`; the error says `because`.
void refused(const std::string& gguf, const std::string& dir, const std::string& what, const std::string& key,
             const std::function<void(char*)>& change, const std::string& because = "") {
  std::ifstream in(gguf, std::ios::binary);
  std::vector<char> data{std::istreambuf_iterator<char>(in), {}};
  const auto at = std::search(data.begin(), data.end(), key.begin(), key.end());
  if (at == data.end()) return check(false, "fixture has no " + key);
  change(&*at + key.size());
  const std::string path = dir + "/refused.gguf";
  std::ofstream(path, std::ios::binary).write(data.data(), std::streamsize(data.size()));
  ModelFile f;
  std::string error;
  const bool opened = f.open(path, &error);
  const auto m = opened ? interfaces::open_model(f, {}, &error) : nullptr;
  check(opened && !m && !error.empty() && error.find(because) != std::string::npos, "refuse " + what + ": " + error);
}

// A copy of a GGUF file with `n` more metadata records (`kv`, GGUF's key-value bytes) after its own: its tensors'
// infos and data as they were, the data at the file's alignment after the longer header.
bool gguf_with_keys(const std::string& in, const std::string& out, const std::string& kv, uint64_t n,
                    std::string* err) {
  std::ifstream f(in, std::ios::binary);
  const std::string b{std::istreambuf_iterator<char>(f), {}};
  size_t p = 0;
  bool ok = true;
  auto take = [&](void* dst, size_t bytes) {
    if (p + bytes > b.size()) ok = false;
    else if (dst) std::memcpy(dst, b.data() + p, bytes);
    p = ok ? p + bytes : b.size();
  };
  auto u32 = [&] { uint32_t v = 0; take(&v, 4); return v; };
  auto u64 = [&] { uint64_t v = 0; take(&v, 8); return v; };
  auto text = [&] { const uint64_t len = u64(); std::string s(ok && len <= b.size() - p ? len : 0, '\0'); take(s.data(), s.size()); return s; };
  constexpr size_t kSize[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};  // GGUF value types 0..12 (8 string, 9 array)
  auto skip = [&](auto&& self, uint32_t t) -> void {
    if (t == 8) {
      text();
    } else if (t == 9) {
      const uint32_t et = u32();
      const uint64_t count = u64();
      if (et < 13 && kSize[et]) take(nullptr, size_t(count * kSize[et]));
      else for (uint64_t i = 0; ok && i < count; ++i) self(self, et);
    } else if (t < 13) {
      take(nullptr, kSize[t]);
    } else {
      ok = false;
    }
  };
  const uint32_t magic = u32(), version = u32();
  const uint64_t n_tensors = u64(), n_kv = u64();
  uint64_t align = 32;
  for (uint64_t i = 0; ok && i < n_kv; ++i) {
    const std::string key = text();
    const uint32_t t = u32();
    if (key == "general.alignment" && t == 4) align = u32();
    else skip(skip, t);
  }
  const size_t kv_end = p;
  for (uint64_t i = 0; ok && i < n_tensors; ++i) {
    text();
    take(nullptr, size_t(u32()) * 8 + 12);  // its dimensions, type and offset
  }
  const size_t infos_end = p, data_begin = (infos_end + align - 1) / align * align;
  if (!ok || magic != 0x46554747u || version < 2 || data_begin > b.size())
    return *err = in + ": not a GGUF this test reads", false;
  std::string o = b.substr(0, kv_end);
  const uint64_t more = n_kv + n;
  std::memcpy(o.data() + 16, &more, 8);
  o += kv;
  o += b.substr(kv_end, infos_end - kv_end);
  o.resize((o.size() + align - 1) / align * align, '\0');
  o += b.substr(data_begin);
  std::ofstream w(out, std::ios::binary | std::ios::trunc);
  w.write(o.data(), std::streamsize(o.size()));
  return w.good() ? true : (*err = out + ": not written", false);
}

// GGUF key-value records: a string array, a boolean array.
std::string gguf_text(const std::string& s) {
  const uint64_t len = s.size();
  return std::string(reinterpret_cast<const char*>(&len), 8) + s;
}
std::string gguf_array(const std::string& key, uint32_t element, uint64_t n, const std::string& values) {
  const uint32_t array = 9;
  return gguf_text(key) + std::string(reinterpret_cast<const char*>(&array), 4) +
         std::string(reinterpret_cast<const char*>(&element), 4) + std::string(reinterpret_cast<const char*>(&n), 8) +
         values;
}
std::string gguf_strings(const std::string& key, const std::vector<std::string>& values) {
  std::string v;
  for (const std::string& s : values) v += gguf_text(s);
  return gguf_array(key, 8, values.size(), v);
}
std::string gguf_bools(const std::string& key, size_t n, bool value) {
  return gguf_array(key, 7, n, std::string(n, value ? '\1' : '\0'));
}

// The inputs a model's weights take by device: 2D NVFP4 weights take NVFP4 ones where the device computes them (those
// of a K the W4A4 kernels take, whatever the file declares) and bf16 ones where it does not; every other weight's stay
// as the file has them.
void fp4_inputs_by_device(const std::string& path) {
  ModelFile f;
  std::string error;
  if (!f.open(path, &error)) return check(false, error);
  auto inputs = [&](bool fp4) {
    interfaces::ModelOptions o{"none", true, ""};
    o.fp4_inputs = fp4;
    std::vector<int32_t> act;
    if (const auto m = interfaces::open_model(f, o, &error))
      for (int i = 0; i < m->desc().n_weights; ++i) act.push_back(m->desc().weights[i].activations);
    return act;
  };
  const std::vector<int32_t> on = inputs(true), off = inputs(false);
  check(std::count(on.begin(), on.end(), FLYX_ACT_NVFP4_BF16) > 0,
        path + ": NVFP4 inputs where the device computes them");
  bool same = !off.empty() && off.size() == on.size();
  for (size_t i = 0; same && i < on.size(); ++i)
    same = off[i] == (on[i] == FLYX_ACT_NVFP4_BF16 ? FLYX_ACT_FORMAT : on[i]);
  check(same, path + ": bf16 inputs for those weights alone where it does not");
}

// The inputs of NVFP4 weights in passes of more than 16 rows by device and word (--activations):
// - unset, on a device with FP4 tensor cores: NVFP4 inputs for every 2D NVFP4 weight whose K the W4A4 kernels take (a
//   multiple of 128) whatever its file declares (bf16 inputs; a GGUF's general.tensor_extra.prec_a4 flags, every one
//   false), bf16 ones for those of another K (the tiny Qwen3.5's 64-wide layers beside its 128-wide ones);
// - unset, on a device without them: bf16 inputs for all of them;
// - bf16, exact, q8, mxfp8, mxfp8/q8, on any device: bf16 inputs for all of them;
// - nvfp4/bf16, or nvfp4 alone: NVFP4 inputs for every 2D one whatever its file, its K and the device: a backend that
//   cannot compute them refuses the model at open (the CUDA backend's nvfp4_inputs; gguf_e2e_test and
//   residual_decision hold its refusals);
// every other weight what it takes without the word, 3D NVFP4 experts what their backend's kernels give them
// (FLYX_ACT_FORMAT) whatever the word.  A model without NVFP4 weights is what it is without the word; an unknown word
// is refused, and so is a file whose prec_a4 flags do not name one tensor each.
void activations_asked(const std::string& dir) {
  struct Weight {
    int32_t dtype, ndim;
    int64_t k;  // a matrix's K (its last dimension)
    int32_t inputs;
  };
  auto weights = [](const std::string& path, const std::string& how, bool fp4, std::string* error) {
    std::vector<Weight> w;  // empty: refused, *error says why
    ModelFile f;
    if (!f.open(path, error)) return w;
    interfaces::ModelOptions o{"none", true, how};
    o.fp4_inputs = fp4;
    if (const auto m = interfaces::open_model(f, o, error))
      for (int i = 0; i < m->desc().n_weights; ++i) {
        const flyx_weight& x = m->desc().weights[i];
        w.push_back({x.t ? x.t->dtype : -1, x.t ? x.t->ndim : 0, x.t && x.t->ndim ? x.t->shape[x.t->ndim - 1] : 0,
                     x.activations});
      }
    return w;
  };
  auto nvfp4 = [](const Weight& x) { return x.dtype == FLYX_DT_NVFP4 || x.dtype == FLYX_DT_GGML_NVFP4; };
  auto nvfp4_inputs = [](const std::vector<Weight>& w) {
    return int(std::count_if(w.begin(), w.end(), [](const Weight& x) { return x.inputs == FLYX_ACT_NVFP4_BF16; }));
  };
  // a's weights are b's, each NVFP4 one's inputs as `nvfp4_in` says (true: NVFP4, false: as the format has them) and
  // every other one's as b's
  auto as = [&](const std::vector<Weight>& a, const std::vector<Weight>& b, const std::function<bool(const Weight&)>& nvfp4_in) {
    bool same = !a.empty() && a.size() == b.size();
    for (size_t i = 0; same && i < a.size(); ++i)
      same = a[i].dtype == b[i].dtype && a[i].ndim == b[i].ndim && a[i].k == b[i].k &&
             a[i].inputs == (!nvfp4(a[i]) ? b[i].inputs : nvfp4_in(a[i]) ? FLYX_ACT_NVFP4_BF16 : FLYX_ACT_FORMAT);
    return same;
  };
  const auto by_k = [&](const Weight& x) { return x.ndim == 2 && x.k % 128 == 0; };
  const auto every_2d = [&](const Weight& x) { return x.ndim == 2; };
  const auto none = [](const Weight&) { return false; };
  // tiny_w4a4.flyx says NVFP4 inputs, tiny_w4a4_a16.flyx the same weights bf16 ones (every K a multiple of 128);
  // tiny_nvfp4.flyx says bf16 ones, its 64-wide layers beside 128-wide ones (attention's out projection, the MLP's
  // down), as tiny_nvfp4.gguf has them in GGML's NVFP4
  for (const char* name : {"tiny_w4a4_a16.flyx", "tiny_nvfp4.flyx", "tiny_nvfp4.gguf", "tiny_w4a4.flyx"}) {
    const std::string path = dir + "/" + name;
    const bool narrow = std::string(name).starts_with("tiny_nvfp4");
    std::string error;
    const std::vector<Weight> unset = weights(path, "", true, &error);
    int matrices = 0, wide = 0;
    for (const Weight& x : unset) {
      matrices += nvfp4(x) && x.ndim == 2;
      wide += nvfp4(x) && by_k(x);
    }
    check(matrices > 0 && wide > 0 && (wide < matrices) == narrow,
          path + ": " + std::to_string(wide) + " of its " + std::to_string(matrices) +
              " NVFP4 matrices of a K the W4A4 kernels take" + (error.empty() ? "" : " (" + error + ")"));
    // 1. unset, FP4 tensor cores: NVFP4 inputs by K, whatever the file declares
    check(as(unset, unset, by_k) && nvfp4_inputs(unset) == wide,
          path + ": unset, NVFP4 inputs for its " + std::to_string(wide) + " NVFP4 matrices of such a K, bf16 for the " +
              std::to_string(matrices - wide) + " others, whatever the file declares");
    // 2. a word but nvfp4, FP4 tensor cores: bf16 inputs for all of them
    for (const char* word : {"bf16", "exact", "q8", "mxfp8", "mxfp8/q8"}) {
      error.clear();
      const std::vector<Weight> asked = weights(path, word, true, &error);
      check(nvfp4_inputs(asked) == 0 && as(asked, asked, none),
            path + ": --activations " + word + ", bf16 inputs for its NVFP4 weights" +
                (error.empty() ? "" : " (" + error + ")"));
    }
    // 3. unset, no FP4 tensor cores: bf16 inputs for all of them, the others as with them
    error.clear();
    check(as(weights(path, "", false, &error), unset, none),
          path + ": unset, without FP4 tensor cores, bf16 inputs for its NVFP4 weights, the others' as with them" +
              (error.empty() ? "" : " (" + error + ")"));
    // 4. nvfp4/bf16 on either device: NVFP4 inputs for every NVFP4 matrix (the backend refuses what it cannot compute)
    for (bool fp4 : {true, false}) {
      error.clear();
      check(as(weights(path, "nvfp4/bf16", fp4, &error), unset, every_2d),
            path + ": --activations nvfp4/bf16 " + (fp4 ? "with" : "without") + " FP4 tensor cores, NVFP4 inputs for " +
                "all " + std::to_string(matrices) + " NVFP4 matrices, the others' as unset" +
                (error.empty() ? "" : " (" + error + ")"));
    }
  }
  auto same_weights = [](const std::vector<Weight>& a, const std::vector<Weight>& b) {
    bool same = !a.empty() && a.size() == b.size();
    for (size_t i = 0; same && i < a.size(); ++i) same = a[i].dtype == b[i].dtype && a[i].inputs == b[i].inputs;
    return same;
  };
  std::string error;
  // a GGUF's prec_a4 flags (llama.cpp's: false, a tensor it keeps from FP4 inputs), every tensor named false: the
  // inputs of the file without them; flags that do not name one tensor each: refused whatever the word
  {
    const std::string nv = dir + "/tiny_nvfp4.gguf";
    ModelFile f;
    std::vector<std::string> names;
    if (f.open(nv, &error)) names = f.tensor_names();
    check(!names.empty(), nv + ": its tensors' names (" + error + ")");
    const std::string flagged = dir + "/prec_a4.gguf", short_flags = dir + "/prec_a4_short.gguf";
    const std::string named = gguf_strings("general.tensor_extra.name", names);
    const bool made =
        gguf_with_keys(nv, flagged, named + gguf_bools("general.tensor_extra.prec_a4", names.size(), false), 2,
                       &error) &&
        gguf_with_keys(nv, short_flags, named + gguf_bools("general.tensor_extra.prec_a4", names.size() - 1, false), 2,
                       &error);
    check(made, "prec_a4 fixtures written (" + error + ")");
    if (made) {
      ModelFile g;
      check(g.open(flagged, &error) && g.header().at("gguf").at("general.tensor_extra.prec_a4").size() == names.size(),
            flagged + ": its " + std::to_string(names.size()) + " prec_a4 flags read (" + error + ")");
      const std::vector<Weight> unset = weights(flagged, "", true, &error);
      check(same_weights(unset, weights(nv, "", true, &error)) && nvfp4_inputs(unset) > 0,
            flagged + ": every tensor flagged false, unset: NVFP4 inputs by K as without the flags (" + error + ")");
      check(same_weights(weights(flagged, "", false, &error), weights(nv, "", false, &error)),
            flagged + ": ... and bf16 ones without FP4 tensor cores (" + error + ")");
      for (const char* word : {"", "exact", "nvfp4"}) {
        error.clear();
        check(weights(short_flags, word, true, &error).empty() && error.find("prec_a4") != std::string::npos,
              short_flags + ": prec_a4 flags not one a named tensor, refused with --activations '" + word + "' (" +
                  error + ")");
      }
    }
    std::error_code gone;
    for (const std::string& made_here : {flagged, short_flags}) std::filesystem::remove(made_here, gone);
  }
  // 3D NVFP4 experts (the tiny Gemma 4's MoE in GGML's NVFP4): their format's inputs whatever the word and the device
  {
    const std::string moe = dir + "/tiny_gemma4_moe_nvfp4.gguf";
    int experts = 0;
    bool kept = true;
    for (const char* word : {"", "nvfp4/bf16", "exact", "bf16"})
      for (bool fp4 : {true, false}) {
        error.clear();
        const std::vector<Weight> w = weights(moe, word, fp4, &error);
        kept = kept && !w.empty();
        experts = 0;
        for (const Weight& x : w)
          if (nvfp4(x) && x.ndim == 3) {
            ++experts;
            kept = kept && x.inputs == FLYX_ACT_FORMAT;
          }
      }
    check(kept && experts > 0, moe + ": its " + std::to_string(experts) +
                                   " 3D NVFP4 expert stacks keep their format's inputs whatever the word and device" +
                                   (error.empty() ? "" : " (" + error + ")"));
  }
  for (const char* name : {"tiny.flyx", "tiny_q8.gguf"}) {
    const std::string path = dir + "/" + name;
    error.clear();
    const std::vector<Weight> asked = weights(path, "nvfp4/bf16", true, &error);
    check(same_weights(asked, weights(path, "", true, &error)) && nvfp4_inputs(asked) == 0,
          path + ": no NVFP4 weights, asked for or not the same inputs" + (error.empty() ? "" : " (" + error + ")"));
  }
  // PREFILL[/DECODE]: a mode named once or twice is the same, and nvfp4 alone is nvfp4/bf16 (the files that keep bf16
  // inputs unasked: NVFP4 ones asked for so); a pair no backend computes (NVFP4 rounds) and an unknown word are
  // refused, naming the modes
  const std::string w4 = dir + "/tiny_w4a4.flyx";
  check(same_weights(weights(w4, "q8/q8", true, &error), weights(w4, "q8", true, &error)) &&
            same_weights(weights(w4, "nvfp4/bf16", true, &error), weights(w4, "", true, &error)),
        "q8/q8 is q8; nvfp4/bf16 is what a file that says NVFP4 gives" + (error.empty() ? "" : " (" + error + ")"));
  for (const char* name : {"tiny_w4a4_a16.flyx", "tiny_nvfp4.gguf"}) {
    const std::string path = dir + "/" + name;
    error.clear();
    const std::vector<Weight> bare = weights(path, "nvfp4", true, &error);
    check(same_weights(bare, weights(path, "nvfp4/bf16", true, &error)) && nvfp4_inputs(bare) > 0,
          path + ": nvfp4 alone is nvfp4/bf16, NVFP4 inputs for its NVFP4 weights" +
              (error.empty() ? "" : " (" + error + ")"));
  }
  for (const char* word : {"fp4", "nvfp4/nvfp4", "bf16/q8", "mxfp8-prefill"}) {
    error.clear();
    const bool turned_down = weights(w4, word, true, &error).empty();
    check(turned_down && error.find("PREFILL[/DECODE]") != std::string::npos,
          std::string("activations '") + word + "': refused (" + error + ")");
  }
}

// One drafter, two files: tiny.flyx's DFlash2 drafter as llama.cpp's GGUF file (arch "dflash", its own tensor
// names and keys) beside the tiny Qwen3.5 means the drafter file python/convert writes, block for block and weight
// for weight, and the model's programs are the same nodes.
void same_drafter(const std::string& dir) {
  auto open_with = [&](ModelFile* f, const std::string& model, const std::string& comp, std::string* err) {
    if (!f->open(model, err) || !f->add(comp, err)) return std::unique_ptr<interfaces::Model>{};
    interfaces::ModelOptions o;
    o.drafter = "dflash2";
    return interfaces::open_model(*f, o, err);
  };
  std::string err;
  ModelFile fa, fb;
  const auto ma = open_with(&fa, dir + "/tiny_gguf.gguf", dir + "/tiny_draft.flyx", &err);
  const auto mb = open_with(&fb, dir + "/tiny_gguf.gguf", dir + "/tiny_draft.gguf", &err);
  check(ma && mb, "DFlash2 GGUF opens beside Qwen3.5 GGUF: " + err);
  if (ma && mb) {
    const auto& da = ma->desc();
    const auto& db = mb->desc();
    bool ok = da.n_blocks == db.n_blocks && da.n_states == db.n_states &&
              std::string(ma->drafter()) == std::string(mb->drafter());
    for (int i = 0; ok && i < da.n_blocks; ++i) {
      const auto& x = da.blocks[i];
      const auto& y = db.blocks[i];
      if (x.kind != y.kind) {
        ok = false;
        break;
      }
      Compare c{{&da}, {&db}, 1e-6, "dflash block " + std::to_string(i)};
      if (x.kind == FLYX_BLOCK_DFLASH2_LAYER) {
        const auto &a = x.dflash2_layer, &b = y.dflash2_layer;
        c.norm(a.norm, b.norm, size_t(da.hidden), "norm");
        c.norm(a.post_norm, b.post_norm, size_t(da.hidden), "post_norm");
        c.norm(a.q_norm, b.q_norm, size_t(da.weights[a.q_norm.w].t->shape[0]), "q_norm");
        c.norm(a.k_norm, b.k_norm, size_t(da.weights[a.k_norm.w].t->shape[0]), "k_norm");
        c.whole(a.q, b.q, "q");
        c.whole(a.k, b.k, "k");
        c.whole(a.v, b.v, "v");
        c.whole(a.o, b.o, "o");
        c.whole(a.gate, b.gate, "gate");
        c.whole(a.up, b.up, "up");
        c.whole(a.down, b.down, "down");
        c.whole(a.attn_conv_proj, b.attn_conv_proj, "attn_conv_proj");
        c.whole(a.mlp_conv_proj, b.mlp_conv_proj, "mlp_conv_proj");
        auto numel = [&](int w) {
          size_t n = 1;
          const auto* t = da.weights[w].t;
          for (int d = 0; d < t->ndim; ++d) n *= size_t(t->shape[d]);
          return n;
        };
        c.rows(a.attn_conv_base, 0, b.attn_conv_base, 0, numel(a.attn_conv_base), "attn_conv_base");
        c.rows(a.mlp_conv_base, 0, b.mlp_conv_base, 0, numel(a.mlp_conv_base), "mlp_conv_base");
      } else if (x.kind == FLYX_BLOCK_DFLASH2) {
        const auto &a = x.dflash2, &b = y.dflash2;
        c.same(a.hidden, b.hidden, "hidden");
        c.same(a.n_heads, b.n_heads, "n_heads");
        c.same(a.n_kv, b.n_kv, "n_kv");
        c.same(a.head_dim, b.head_dim, "head_dim");
        c.same(a.inter, b.inter, "inter");
        c.same(a.block, b.block, "block");
        c.same(a.mask_token, b.mask_token, "mask_token");
        c.same(a.window, b.window, "window");
        c.same(a.n_taps, b.n_taps, "n_taps");
        c.same(a.conv_taps, b.conv_taps, "conv_taps");
        c.same(a.conv_group, b.conv_group, "conv_group");
        c.same(a.sel_rank, b.sel_rank, "sel_rank");
        c.same(a.sel_topk, b.sel_topk, "sel_topk");
        c.same(a.theta, b.theta, "theta");
        c.whole(a.fc, b.fc, "fc");
        c.norm(a.hidden_norm, b.hidden_norm, size_t(a.hidden), "hidden_norm");
        c.norm(a.norm, b.norm, size_t(a.hidden), "norm");
        c.whole(a.sel_pred, b.sel_pred, "sel_pred");
        c.whole(a.sel_succ, b.sel_succ, "sel_succ");
        c.whole(a.sel_hid, b.sel_hid, "sel_hid");
      }
      ok = ok && c.ok;
    }
    auto prog_eq = [](const std::vector<flyx_node>& p, const std::vector<flyx_node>& q) {
      if (p.size() != q.size()) return false;
      for (size_t i = 0; i < p.size(); ++i)
        if (p[i].kind != q[i].kind || p[i].block != q[i].block || p[i].arg0 != q[i].arg0 || p[i].arg1 != q[i].arg1)
          return false;
      return true;
    };
    check(ok && prog_eq(ma->prefill_program(), mb->prefill_program()) &&
              prog_eq(ma->round_program(7, 0, false), mb->round_program(7, 0, false)),
          "DFlash2 GGUF matches DFlash2 .flyx block-for-block, weight-for-weight, and program-for-program");
  }
}

// GgufMeta's per-block integer arrays (counts: per-layer keys, read as llama.cpp's get_key_or_arr reads them) and signed
// reals (signed_real): an array as it is, its zeros kept; a scalar given for every block; an array of another length, an
// entry below the minimum, above the maximum, of another kind or past int64 refused, naming the entry; a real of either
// sign, an integer read as one, the fallback where the key is absent, a string or an infinity refused.
void meta_arrays() {
  const nlohmann::json header = {
      {"source", {{"format", "gguf"}}},
      {"arch", "nemochonk"},
      {"gguf",
       {{"nemochonk.attention.head_count_kv", {0, 1, 0, 0, 1}},
        {"nemochonk.feed_forward_length", 0},
        {"nemochonk.expert_feed_forward_length", 1856},
        {"nemochonk.mixed", {1, -2, 3, 4, 5}},
        {"nemochonk.texts", {1, "two", 3, 4, 5}},
        {"nemochonk.huge", std::numeric_limits<uint64_t>::max()},
        {"nemochonk.ssm.decay_min", -20.0},
        {"nemochonk.rope.freq_base", 1000000.0},
        {"nemochonk.far", std::numeric_limits<double>::infinity()},
        {"nemochonk.name", "tiny"}}}};
  const models::GgufMeta m(header);
  // Whether read() throws, its message holding `because`.
  auto refuses = [](const std::function<void()>& read, const std::string& because) {
    try {
      read();
    } catch (const std::runtime_error& e) {
      return std::string(e.what()).find(because) != std::string::npos;
    }
    return false;
  };
  check(m.counts("attention.head_count_kv", 5) == std::vector<int>{0, 1, 0, 0, 1},
        "a per-block array as it is, its zeros kept");
  check(m.counts("feed_forward_length", 5) == std::vector<int>(5, 0), "a scalar 0 given for every block");
  check(m.counts("expert_feed_forward_length", 3, 1) == std::vector<int>(3, 1856),
        "a scalar given for every block");
  check(m.counts("mixed", 5, -2) == std::vector<int>{1, -2, 3, 4, 5}, "a minimum below 0 keeps a negative entry");
  check(refuses([&] { m.counts("attention.head_count_kv", 4); }, "nemochonk.attention.head_count_kv: 5 entries"),
        "an array of another length than the blocks' is refused");
  check(refuses([&] { m.counts("attention.head_count_kv", 5, 1); },
                "nemochonk.attention.head_count_kv[0]: not an integer from 1 to"),
        "an entry below the minimum is refused, named");
  check(refuses([&] { m.counts("mixed", 5); }, "nemochonk.mixed[1]: not an integer from 0 to"),
        "a negative entry is refused at 0");
  check(refuses([&] { m.counts("texts", 5); }, "nemochonk.texts[1]: not an integer"),
        "an entry of another kind is refused");
  check(refuses([&] { m.counts("huge", 2); }, "nemochonk.huge: not an integer from 0 to"),
        "an integer past int64 is refused");
  check(refuses([&] { m.counts("huge", 2, -2); }, "nemochonk.huge: not an integer from -2 to"),
        "an integer past int64 is not read as a negative one");
  check(refuses([&] { m.counts("mixed", 5, -2, 4); }, "nemochonk.mixed[4]: not an integer from -2 to 4"),
        "an entry above the maximum is refused, named");
  check(refuses([&] { m.counts("ssm.decay_min", 5); }, "not an integer"), "a real is no integer array");
  check(refuses([&] { m.counts("block_count", 5); }, "GGUF without nemochonk.block_count"), "an absent key is refused");
  check(m.signed_real("ssm.decay_min", 0.0) == -20.0, "a negative real");
  check(m.signed_real("rope.freq_base", 0.0) == 1e6, "a positive real");
  check(m.signed_real("feed_forward_length", 1.0) == 0.0, "an integer read as a real");
  check(m.signed_real("ssm.absent", -1.5) == -1.5, "the fallback where the key is absent");
  check(refuses([&] { m.signed_real("name", 0.0); }, "nemochonk.name: not a finite number"), "a string is refused");
  check(refuses([&] { m.signed_real("far", 0.0); }, "nemochonk.far: not a finite number"), "an infinity is refused");
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc != 2) return 2;
  const std::string dir = argv[1];
  meta_arrays();
  for (const char* name : {"tiny_w4a4.flyx", "tiny_w4a4_a16.flyx", "tiny_nvfp4.flyx", "tiny_nvfp4.gguf"})
    fp4_inputs_by_device(dir + "/" + name);
  activations_asked(dir);
  same_drafter(dir);
  same_model(dir + "/tiny.flyx", dir + "/tiny_gguf.gguf");
  same_model(dir + "/tiny.flyx", dir + "/tiny_qwen35_merged.gguf");
  same_model(dir + "/tiny.flyx", dir + "/tiny_bf16.gguf");
  {
    ModelFile f;
    std::string err;
    check(f.open(dir + "/tiny_qwen35_merged.gguf", &err) && f.tensor("blk.0.attn_qkv_gate.weight") &&
              !f.tensor("blk.0.attn_qkv.weight") && f.tensor("blk.0.ssm_beta_alpha.weight") &&
              !f.tensor("blk.0.ssm_beta.weight") && f.tensor("blk.0.ffn_gate_up.weight") &&
              !f.tensor("blk.0.ffn_gate.weight"),
          "tiny_qwen35_merged.gguf stores merged GDN and MLP matrices");
  }
  same_model(dir + "/tiny_explicit_hd.flyx", dir + "/tiny_explicit_hd.gguf");
  same_model(dir + "/tiny_qwen3.flyx", dir + "/tiny_qwen3_gguf.gguf");
  same_model(dir + "/tiny_qwen3.flyx", dir + "/tiny_qwen3_f16.gguf", 1e-3);
  // Gemma 4 (tiny_gemma4.py): python/convert's .flyx files of the values the GGUF files hold (their blocks decoded)
  same_model(dir + "/tiny_gemma4.flyx", dir + "/tiny_gemma4.gguf");
  same_model(dir + "/tiny_gemma4_e.flyx", dir + "/tiny_gemma4_e.gguf");
  same_model(dir + "/tiny_gemma4_moe_f32.flyx", dir + "/tiny_gemma4_moe_f32.gguf");
  const std::string q3 = dir + "/tiny_qwen3_gguf.gguf";
  // A metadata value follows its key and a uint32 type; a string value, a uint64 length more.  The fixture's
  // architecture, qwen3, has five letters.
  auto arch = [](const char* five) { return [five](char* p) { std::memcpy(p + 12, five, 5); }; };
  refused(q3, dir, "an architecture without a model", "general.architecture", arch("bloom"),
          "unsupported architecture 'bloom'");
  // Llama is a model this build reads from .flyx only: llama.cpp's converter permutes its q and k rows.
  refused(q3, dir, "a Llama GGUF file", "general.architecture", arch("llama"), "a Llama GGUF file");
  // ... so a Hub repository of Llama GGUFs is not said to run here (the dashboard's library, before a fetch).
  const std::vector<std::string> archs = flyx::interfaces::model_architectures();
  const auto lists = [&](const char* name) { return std::find(archs.begin(), archs.end(), name) != archs.end(); };
  check(lists("qwen35") && lists("qwen3") && lists("gemma4") && !lists("llama"),
        "the architectures whose GGUFs open: qwen35, qwen3, gemma4");
  refused(q3, dir, "a zero hidden size", "qwen3.embedding_length", [](char* p) { std::memset(p + 4, 0, 4); });
  refused(q3, dir, "a missing tensor", "blk.0.attn_k", [](char* p) { p[-1] = 'x'; });
  refused(dir + "/tiny_qwen35_merged.gguf", dir, "qwen35 merged matrix with wrong row count",
          "qwen35.feed_forward_length", [](char* p) {
            uint32_t v = 0;
            std::memcpy(&v, p + 4, 4);
            v += 4;
            std::memcpy(p + 4, &v, 4);
          },
          "rows");
  return flyx::test::finish("gguf_models_test");
}
