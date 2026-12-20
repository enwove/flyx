// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The expert path's decode-option helpers and rates cache file (expert_path.h); nothing here touches the device.
#include "backends/cuda/runtime/offload/expert_path.h"

#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <vector>

#include "backends/cuda/runtime/offload/expert_profile.h"

namespace flyx::cuda {
namespace {
// 1: the rates' method (64 MiB of pinned copies; 256 MiB of NVFP4 rows on the CPU path's and the hybrid's threads).
// 2: the CPU path's NVFP4 dot in ggml's arithmetic.  3: every choice's CPU-side rates (ggml and GPU order; vec and q8).
// 4: visit-level CPU rates at 1 and 4 round rows (with GPU<->Host ticket handoff) and concurrent GPU+CPU hybrid rates.
// 5: fast cold_dot/cold_q8 split-plane kernels (removed GPU-order CPU rates stay 0) with both q8 and vec hybrid rates.
// 6: multi-row L2-resident CPU cold-expert compute ceilings (exact_vec_gflops, exact_q8_gflops) for roofline pricing.
// 7: prune unread CPU-visit (cpu_*_r1/r4) and concurrent hybrid (hybrid_link_*/hybrid_exact_*) probe fields.
constexpr unsigned kVersion = 7;
constexpr const char* kMagic = "flyx expert path rates";
constexpr unsigned kQ4KCacheVersion = 1;
constexpr const char* kQ4KMagic = "flyx q4k panel rates";
// Upper bound for plausible GB/s rates (1 PB/s): orders of magnitude above hardware, well below binary64 overflow.
constexpr double kMaxPlausibleRateGBs = 1e6;
constexpr int kMaxRateThreads = 4096;

bool rate_valid(double v) { return std::isfinite(v) && v >= 0.0 && v <= kMaxPlausibleRateGBs; }
bool threads_valid(int n) { return n >= 1 && n <= kMaxRateThreads; }

bool parse_hex_u64(std::string_view s, uint64_t* out) {
  if (s.empty() || s.size() > 16) return false;
  uint64_t v = 0;
  for (const char c : s) {
    unsigned d = 0;
    if (c >= '0' && c <= '9') d = unsigned(c - '0');
    else if (c >= 'a' && c <= 'f') d = unsigned(c - 'a' + 10);
    else if (c >= 'A' && c <= 'F') d = unsigned(c - 'A' + 10);
    else return false;
    v = (v << 4) | d;
  }
  *out = v;
  return true;
}

bool parse_strict_double(std::string_view s, double* out) {
  if (s.empty() || s.front() == ' ' || s.front() == '\t') return false;
  std::string tmp(s);
  char* end = nullptr;
  errno = 0;
  const double v = std::strtod(tmp.c_str(), &end);
  if (errno == ERANGE || !end || end != tmp.c_str() + tmp.size() || !rate_valid(v)) return false;
  *out = v;
  return true;
}

bool parse_strict_int(std::string_view s, int* out) {
  if (s.empty() || s.front() == ' ' || s.front() == '\t') return false;
  std::string tmp(s);
  char* end = nullptr;
  errno = 0;
  const long long v = std::strtoll(tmp.c_str(), &end, 10);
  if (errno == ERANGE || !end || end != tmp.c_str() + tmp.size() || v < INT_MIN || v > INT_MAX) return false;
  *out = int(v);
  return true;
}

bool split_line_tokens(std::string_view line, std::string_view* tokens, size_t want) {
  size_t pos = 0, got = 0;
  while (pos < line.size()) {
    if (line[pos] == ' ') {
      if (got == 0) return false;  // no leading spaces
      ++pos;
      if (pos >= line.size() || line[pos] == ' ') return false;  // single-space delimiter, no trailing space
    }
    const size_t start = pos;
    while (pos < line.size() && line[pos] != ' ') {
      if (static_cast<unsigned char>(line[pos]) <= 0x20 || static_cast<unsigned char>(line[pos]) >= 0x7f) return false;
      ++pos;
    }
    if (got >= want) return false;
    tokens[got++] = line.substr(start, pos - start);
  }
  return got == want;
}
}  // namespace

const char* expert_path_name(ExpertPath path) {
  switch (path) {
    case ExpertPath::mapped: return "mapped";
    case ExpertPath::hybrid: return "hybrid";
    case ExpertPath::cpu: return "cpu";
    default: return "auto";
  }
}

// What of an MoE layer no cold-expert path takes (expert_path.h says why): by what the block is, never by its model.
std::string cold_refusal(const flyx_moe_block& f) {
  std::string why;
  auto add = [&](const char* what) { why += (why.empty() ? "" : ", ") + std::string(what); };
  if (f.act == FLYX_MOE_GELU_TANH) add("GELU experts");
  if (f.has_expert_scale) add("a per-expert route scale");
  if (f.has_router_norm) add("a router norm of its own");
  if (f.has_mlp) add("an MLP beside the experts");
  if (f.has_post_norm) add("a norm after the experts");
  if (f.has_out_norm) add("a norm after their sum");
  return why;
}

bool nvfp4_expert_file(const flyx_model_desc& d, std::optional<bool> packed_blocks) {
  bool nvfp4 = false;
  if (d.n_blocks < 0 || (d.n_blocks && !d.blocks) || d.n_weights < 0 || (d.n_weights && !d.weights)) return false;
  // Draft-only MTP MoE blocks (e.g. Q8_0 or requantized Q4_K) must not alter target NVFP4 decode arithmetic:
  // plain decoding has no MTP block, so Gate 4 requires target rounds to resolve from target MoE blocks alone.
  std::vector<char> draft_moe(size_t(d.n_blocks), 0);
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    if (b.kind == FLYX_BLOCK_MTP && b.mtp.mlp >= 0 && b.mtp.mlp < d.n_blocks &&
        d.blocks[b.mtp.mlp].kind == FLYX_BLOCK_MOE) {
      draft_moe[size_t(b.mtp.mlp)] = 1;
    }
  }
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE || draft_moe[size_t(i)]) continue;
    const auto& f = d.blocks[i].moe;
    // The q8exact bundle (the q8 rounds and the exact SiTU) is SwiGLU's and SiTU's with no expert
    // bias: the CPU path computes no other activation nor biases, and the exact SiTU has no form of another.
    if ((f.act != FLYX_MOE_SWIGLU && f.act != FLYX_MOE_SITU) || f.gate_b >= 0 || f.up_b >= 0 || f.down_b >= 0)
      return false;
    for (int w : {f.gate_up < 0 ? f.gate : f.gate_up, f.gate_up < 0 ? f.up : -1, f.down}) {
      if (w < 0) continue;
      if (w >= d.n_weights || !d.weights[w].t) return false;
      const auto& t = *d.weights[w].t;
      if (t.dtype != FLYX_DT_GGML_NVFP4 && t.dtype != FLYX_DT_GGML_Q8_0) return false;
      if (packed_blocks && t.dtype == FLYX_DT_GGML_Q8_0 &&
          (!*packed_blocks || d.weights[w].activations != FLYX_ACT_Q8))
        return false;
      nvfp4 |= t.dtype == FLYX_DT_GGML_NVFP4;
    }
  }
  return nvfp4;
}

bool dense_q4k_file(const flyx_model_desc& d, std::optional<bool> packed_blocks) {
  if (d.n_blocks < 0 || (d.n_blocks && !d.blocks) || d.n_weights < 0 || (d.n_weights && !d.weights)) return false;
  if (packed_blocks && !*packed_blocks) return false;
  std::vector<char> non_target(size_t(d.n_blocks), 0);
  auto mark = [&](int bi) {
    if (bi >= 0 && bi < d.n_blocks) non_target[size_t(bi)] = 1;
  };
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    if (b.kind == FLYX_BLOCK_MTP) {
      mark(b.mtp.mlp);
    } else if (b.kind == FLYX_BLOCK_KV_SHARED_MTP) {
      for (int l = 0; l < b.kv_shared_mtp.layers; ++l) {
        mark(b.kv_shared_mtp.first_layer + 2 * l);
        mark(b.kv_shared_mtp.first_layer + 2 * l + 1);
      }
    } else if (b.kind == FLYX_BLOCK_MOE && b.moe.has_mlp) {
      mark(b.moe.mlp);
    }
  }
  bool any_q4k_mlp = false;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (non_target[size_t(i)]) continue;
    const flyx_block& b = d.blocks[i];
    if (b.kind == FLYX_BLOCK_MOE) return false;
    if (b.kind != FLYX_BLOCK_MLP) continue;
    const auto& f = b.mlp;
    const bool has_lora = f.lora[0].rank > 0 || f.lora[1].rank > 0 || f.lora[2].rank > 0;
    if (f.body_only || f.has_per_layer || has_lora || f.act != FLYX_MOE_SWIGLU || f.norm.w < 0) continue;
    if (f.hidden <= 0 || f.inter <= 0 || (f.hidden % 256) != 0 || (f.inter % 256) != 0) continue;
    auto is_q4k_q8 = [&](int w) {
      if (w < 0 || w >= d.n_weights || !d.weights[w].t) return false;
      return d.weights[w].t->dtype == FLYX_DT_GGML_Q4_K && d.weights[w].activations == FLYX_ACT_Q8;
    };
    if (is_q4k_q8(f.gate) && is_q4k_q8(f.up) && is_q4k_q8(f.down)) any_q4k_mlp = true;
  }
  return any_q4k_mlp;
}

Nvfp4Decode nvfp4_decode_for(bool nvfp4_file, int rounds_given, int situ_exact_given) {
  constexpr int kMma = 0, kQ8 = 2;  // kNvfp4RoundsMma, kNvfp4RoundsQ8 (kernels.cuh, not CUDA-free)
  Nvfp4Decode c;
  c.rounds = rounds_given >= 0 ? rounds_given : nvfp4_file ? kQ8 : kMma;
  c.exact_situ = situ_exact_given >= 0 ? situ_exact_given != 0 : nvfp4_file && c.rounds == kQ8;
  return c;
}

std::filesystem::path expert_path_folder(const std::string& option) {
  if (option == "0") return {};
  if (option != "auto") return std::filesystem::path(std::u8string(option.begin(), option.end()));
  const auto profiles = expert_profile_folder("auto");
  return profiles.empty() ? std::filesystem::path() : profiles.parent_path() / "expert_paths";
}

uint64_t expert_path_key(const std::string& machine) {
  return fingerprint_bytes(kFingerprintSeed ^ kVersion, machine.data(), machine.size());
}

uint64_t expert_path_machine_id_from_string(const std::string& machine) {
  constexpr unsigned kMachineKeyVersion = 3;
  return machine.empty() ? 0 : fingerprint_bytes(kFingerprintSeed ^ kMachineKeyVersion, machine.data(), machine.size());
}

std::filesystem::path expert_path_file(const std::filesystem::path& folder, uint64_t key) {
  char name[40];
  std::snprintf(name, sizeof(name), "v%u-%016llx.txt", kVersion, static_cast<unsigned long long>(key));
  return folder / name;
}

std::string encode_path_rates(uint64_t key, const PathRates& r) {
  if (!rate_valid(r.link) || !rate_valid(r.link_mapped) || !rate_valid(r.cpu_ggml) || !rate_valid(r.cpu_gpu) ||
      !rate_valid(r.exact_vec) || !rate_valid(r.exact_q8) || !rate_valid(r.exact_vec_gflops) ||
      !rate_valid(r.exact_q8_gflops) || !threads_valid(r.cpu_threads) || !threads_valid(r.hybrid_threads))
    return {};
  char body[512];
  const int nb = std::snprintf(
      body, sizeof(body),
      "%s %u\nkey %016llx\nrates %.4f %.4f %d %d\nchoices %.4f %.4f %.4f %.4f\nflops %.4f %.4f\n",
      kMagic, kVersion, static_cast<unsigned long long>(key), r.link, r.link_mapped, r.cpu_threads, r.hybrid_threads,
      r.cpu_ggml, r.cpu_gpu, r.exact_vec, r.exact_q8, r.exact_vec_gflops, r.exact_q8_gflops);
  if (nb <= 0 || size_t(nb) >= sizeof(body)) return {};
  const std::string text(body, size_t(nb));
  char sum[40];
  const int ns = std::snprintf(sum, sizeof(sum), "sum %016llx\n",
                               static_cast<unsigned long long>(fingerprint_bytes(kFingerprintSeed, text.data(),
                                                                                 text.size())));
  if (ns <= 0 || size_t(ns) >= sizeof(sum)) return {};
  return text + std::string(sum, size_t(ns));
}

bool decode_path_rates(const std::string& text, uint64_t key, PathRates* out) {
  if (text.find('\0') != std::string::npos) return false;
  const size_t at = text.rfind("sum ");
  if (at == std::string::npos || (at > 0 && text[at - 1] != '\n')) return false;
  const std::string_view body(text.data(), at);
  std::string_view tail(text.data() + at, text.size() - at);
  if (!tail.empty() && tail.back() == '\n') tail.remove_suffix(1);
  if (!tail.empty() && tail.back() == '\r') tail.remove_suffix(1);
  if (tail.size() <= 4 || tail.substr(0, 4) != "sum ") return false;
  uint64_t sum = 0;
  if (!parse_hex_u64(tail.substr(4), &sum) ||
      sum != fingerprint_bytes(kFingerprintSeed, body.data(), body.size()))
    return false;
  // Split body into exactly 5 LF/CRLF-terminated lines (no trailing garbage).
  std::string_view lines[5];
  size_t pos = 0, n_lines = 0;
  while (pos < body.size()) {
    const size_t nl = body.find('\n', pos);
    if (nl == std::string_view::npos || n_lines >= 5) return false;
    std::string_view line = body.substr(pos, nl - pos);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    lines[n_lines++] = line;
    pos = nl + 1;
  }
  if (n_lines != 5) return false;

  std::string_view tok[5];
  // Line 0: "flyx expert path rates <version>"
  const std::string_view magic(kMagic);
  if (lines[0].size() <= magic.size() + 1 || lines[0].substr(0, magic.size()) != magic ||
      lines[0][magic.size()] != ' ')
    return false;
  int version = 0;
  if (!parse_strict_int(lines[0].substr(magic.size() + 1), &version) || version != int(kVersion)) return false;

  // Line 1: "key <hex>"
  uint64_t file_key = 0;
  if (!split_line_tokens(lines[1], tok, 2) || tok[0] != "key" || !parse_hex_u64(tok[1], &file_key) ||
      file_key != key)
    return false;

  PathRates r;
  // Line 2: "rates <link> <link_mapped> <cpu_threads> <hybrid_threads>"
  if (!split_line_tokens(lines[2], tok, 5) || tok[0] != "rates" || !parse_strict_double(tok[1], &r.link) ||
      !parse_strict_double(tok[2], &r.link_mapped) || !parse_strict_int(tok[3], &r.cpu_threads) ||
      !parse_strict_int(tok[4], &r.hybrid_threads) || !threads_valid(r.cpu_threads) ||
      !threads_valid(r.hybrid_threads))
    return false;

  // Line 3: "choices <cpu_ggml> <cpu_gpu> <exact_vec> <exact_q8>"
  if (!split_line_tokens(lines[3], tok, 5) || tok[0] != "choices" || !parse_strict_double(tok[1], &r.cpu_ggml) ||
      !parse_strict_double(tok[2], &r.cpu_gpu) || !parse_strict_double(tok[3], &r.exact_vec) ||
      !parse_strict_double(tok[4], &r.exact_q8))
    return false;

  // Line 4: "flops <exact_vec_gflops> <exact_q8_gflops>"
  if (!split_line_tokens(lines[4], tok, 3) || tok[0] != "flops" ||
      !parse_strict_double(tok[1], &r.exact_vec_gflops) || !parse_strict_double(tok[2], &r.exact_q8_gflops))
    return false;

  if (out) *out = r;
  return true;
}

uint64_t q4k_panel_rates_key(const std::string& cpu_identity) {
  return fingerprint_bytes(kFingerprintSeed ^ (uint64_t(kQ4KCacheVersion) << 8), cpu_identity.data(),
                           cpu_identity.size());
}

std::filesystem::path q4k_panel_rates_file(const std::filesystem::path& folder, uint64_t key) {
  char name[44];
  std::snprintf(name, sizeof(name), "q4k-v%u-%016llx.txt", kQ4KCacheVersion, static_cast<unsigned long long>(key));
  return folder / name;
}

std::string encode_q4k_panel_rates(uint64_t key, const Q4KPanelRates& r) {
  if (!rate_valid(r.bw_gbs) || !rate_valid(r.gflops)) return {};
  char body[256];
  const int nb = std::snprintf(body, sizeof(body), "%s %u\nkey %016llx\nq4k %.4f %.4f\n", kQ4KMagic,
                               kQ4KCacheVersion, static_cast<unsigned long long>(key), r.bw_gbs, r.gflops);
  if (nb <= 0 || size_t(nb) >= sizeof(body)) return {};
  const std::string text(body, size_t(nb));
  char sum[40];
  const int ns = std::snprintf(sum, sizeof(sum), "sum %016llx\n",
                               static_cast<unsigned long long>(fingerprint_bytes(kFingerprintSeed, text.data(),
                                                                                 text.size())));
  if (ns <= 0 || size_t(ns) >= sizeof(sum)) return {};
  return text + std::string(sum, size_t(ns));
}

bool decode_q4k_panel_rates(const std::string& text, uint64_t key, Q4KPanelRates* out) {
  if (text.find('\0') != std::string::npos) return false;
  const size_t at = text.rfind("sum ");
  if (at == std::string::npos || (at > 0 && text[at - 1] != '\n')) return false;
  const std::string_view body(text.data(), at);
  std::string_view tail(text.data() + at, text.size() - at);
  if (!tail.empty() && tail.back() == '\n') tail.remove_suffix(1);
  if (!tail.empty() && tail.back() == '\r') tail.remove_suffix(1);
  if (tail.size() <= 4 || tail.substr(0, 4) != "sum ") return false;
  uint64_t sum = 0;
  if (!parse_hex_u64(tail.substr(4), &sum) ||
      sum != fingerprint_bytes(kFingerprintSeed, body.data(), body.size()))
    return false;
  std::string_view lines[3];
  size_t pos = 0, n_lines = 0;
  while (pos < body.size()) {
    const size_t nl = body.find('\n', pos);
    if (nl == std::string_view::npos || n_lines >= 3) return false;
    std::string_view line = body.substr(pos, nl - pos);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    lines[n_lines++] = line;
    pos = nl + 1;
  }
  if (n_lines != 3) return false;
  const std::string_view magic(kQ4KMagic);
  if (lines[0].size() <= magic.size() + 1 || lines[0].substr(0, magic.size()) != magic ||
      lines[0][magic.size()] != ' ')
    return false;
  int version = 0;
  if (!parse_strict_int(lines[0].substr(magic.size() + 1), &version) || version != int(kQ4KCacheVersion)) return false;
  std::string_view tok[5];
  uint64_t file_key = 0;
  if (!split_line_tokens(lines[1], tok, 2) || tok[0] != "key" || !parse_hex_u64(tok[1], &file_key) ||
      file_key != key)
    return false;
  Q4KPanelRates r;
  if (!split_line_tokens(lines[2], tok, 3) || tok[0] != "q4k" || !parse_strict_double(tok[1], &r.bw_gbs) ||
      !parse_strict_double(tok[2], &r.gflops))
    return false;
  if (out) *out = r;
  return true;
}

}  // namespace flyx::cuda
