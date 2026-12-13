// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Typed configuration option enums and canonical string parsers shared by core, models, and apps.
#pragma once

#include <algorithm>
#include <charconv>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>

#include "flyx/backend_abi.h"

namespace flyx::interfaces {

// Same representable context range for the CLI, HTTP and automatic capacity search.
inline constexpr int kMaxContext = 1 << 24;


enum class DrafterMode { kAuto, kMtp, kDFlash2, kDv, kDSpark, kDSpine, kDFlash, kEagle4, kAll, kNone };

// --drafter's words (FLYX_DRAFTER's, the server's "drafter"); "" is kAuto.
inline constexpr std::pair<std::string_view, DrafterMode> kDrafterModes[] = {
    {"mtp", DrafterMode::kMtp},       {"dflash2", DrafterMode::kDFlash2}, {"dflash", DrafterMode::kDFlash},
    {"dspark", DrafterMode::kDSpark}, {"dspine", DrafterMode::kDSpine},   {"eagle4", DrafterMode::kEagle4},
    {"dv", DrafterMode::kDv},         {"all", DrafterMode::kAll},         {"none", DrafterMode::kNone},
};

// The word for a mode ("" for kAuto).
inline const char* drafter_mode_word(DrafterMode m) {
  for (const auto& [word, mode] : kDrafterModes)
    if (mode == m) return word.data();  // literals: NUL-terminated
  return "";
}

// The words as a message lists them: "mtp, dflash2, dflash, dspark, dspine, eagle4, dv, all or none".
inline std::string drafter_mode_words() {
  std::string out;
  const size_t n = std::size(kDrafterModes);
  for (size_t i = 0; i < n; ++i)
    out += (i == 0 ? "" : i + 1 == n ? " or " : ", ") + std::string(kDrafterModes[i].first);
  return out;
}

inline bool parse_drafter_mode(std::string_view value, DrafterMode* out) {
  if (value.empty()) {
    *out = DrafterMode::kAuto;
    return true;
  }
  for (const auto& [word, mode] : kDrafterModes)
    if (value == word) {
      *out = mode;
      return true;
    }
  return false;
}

enum class KvMethodKind { kExact, kAuto, kStrata };

struct KvMethodSpec {
  KvMethodKind kind = KvMethodKind::kExact;
  int bits = 0;  // 2, 3, or 4 when kind != kExact
};

// Parses "exact", "strata[:BITS]", or "auto[:BITS]" (BITS in 2..4; default: 2).
inline bool parse_kv_method(std::string_view value, KvMethodSpec* out, std::string* err) {
  if (value == "exact") {
    *out = {KvMethodKind::kExact, 0};
    return true;
  }
  const size_t colon = value.find(':');
  const std::string_view method = value.substr(0, colon);
  const bool strata = method == "strata";
  if (!strata && method != "auto") {
    if (err) *err = "--kv-method " + std::string(value) + ": exact, strata[:BITS] or auto[:BITS]";
    return false;
  }
  int bits = 2;
  if (colon != std::string_view::npos) {
    const char* end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data() + colon + 1, end, bits);
    if (parsed.ec != std::errc{} || parsed.ptr != end || bits < 2 || bits > 4) {
      if (err) *err = "--kv-method " + std::string(value) + ": 2, 3 or 4 bits";
      return false;
    }
  }
  *out = {strata ? KvMethodKind::kStrata : KvMethodKind::kAuto, bits};
  return true;
}

// The least device memory the CUDA backend's load keeps beside `weights` bytes of weights on the device (its estimate's
// min_runtime_bytes: the CUDA context, the kernels' modules, workspace, a minimal K/V and graphs).  The engine fits the
// weights it keeps on the GPU under the budget less at least this; the model library's fit counts it the same way.
inline uint64_t device_runtime_floor(uint64_t weights) {
  return std::clamp<uint64_t>(weights / 20, 384ull << 20, 1ull << 30);
}

// The page-locked host memory a load may still pin on Windows: the WDDM non-local segment's budget (Windows' lend to
// the process, about half the RAM) less the process's usage of it and a reserve of max(512 MiB, budget / 16), so DWM,
// driver pools and lazy checkpoints stay inside the cap.  The CUDA backend's pinned budget (host_pinned_budget) and the
// model library's fit (plan::fit_file through the server's DXGI reading) both count it so.
inline uint64_t pinned_left(uint64_t budget, uint64_t usage) {
  const uint64_t reserve = std::max<uint64_t>(512ull << 20, budget / 16);
  const uint64_t used = usage + std::min(reserve, UINT64_MAX - usage);
  return budget > used ? budget - used : 0;
}

// Where auto keeps a PLE table off the GPU: whole on the host where it fits the host room and the page-locked room
// (`pinned_room`: what a backend that pins a host table, so the kernels read its rows in place, can still pin once
// the plan's other pinned memory is counted; UINT64_MAX where none bounds it), else its rows read from the file on
// demand, through a row cache of `hot_bytes` where there is one.  A table with no file to read stays whole on the host.
inline int host_ple_placement(uint64_t bytes, bool file_backed, uint64_t room, uint64_t hot_bytes,
                              uint64_t pinned_room = UINT64_MAX) {
  if (!file_backed || (bytes <= room && bytes <= pinned_room)) return FLYX_PLE_HOST;
  return hot_bytes ? FLYX_PLE_HYBRID : FLYX_PLE_DISK;
}

// Host memory a PLE table of `bytes` takes at a placement: all of it on the host, at most its row cache in hybrid.
inline uint64_t ple_host_bytes(int placement, uint64_t bytes, uint64_t hot_bytes) {
  return placement == FLYX_PLE_HOST ? bytes : placement == FLYX_PLE_HYBRID ? std::min(bytes, hot_bytes) : 0;
}

inline bool parse_ple_placement(std::string_view value, int* out, std::string* err) {
  constexpr std::pair<std::string_view, int> modes[] = {{"auto", FLYX_PLE_AUTO},
                                                        {"gpu", FLYX_PLE_GPU},
                                                        {"host", FLYX_PLE_HOST},
                                                        {"disk", FLYX_PLE_DISK},
                                                        {"hybrid", FLYX_PLE_HYBRID}};
  for (const auto& [name, mode] : modes)
    if (value == name) {
      *out = mode;
      return true;
    }
  if (err) *err = "unknown PLE placement '" + std::string(value) + "' (auto, gpu, host, disk, or hybrid)";
  return false;
}

enum class VisionDeviceMode { kDisk, kHost, kGpu, kAuto };

inline bool parse_vision_device(std::string_view value, VisionDeviceMode* out, std::string* canonical,
                                std::string* err) {
  std::string lo(value);
  for (char& c : lo)
    if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
  if (lo.empty() || lo == "disk" || lo == "file") {
    if (out) *out = VisionDeviceMode::kDisk;
    if (canonical) *canonical = "disk";
    return true;
  }
  if (lo == "host" || lo == "cpu") {
    if (out) *out = VisionDeviceMode::kHost;
    if (canonical) *canonical = "host";
    return true;
  }
  if (lo == "gpu") {
    if (out) *out = VisionDeviceMode::kGpu;
    if (canonical) *canonical = "gpu";
    return true;
  }
  if (lo == "auto") {
    if (out) *out = VisionDeviceMode::kAuto;
    if (canonical) *canonical = "auto";
    return true;
  }
  if (err) *err = "unknown --vision-device '" + std::string(value) + "' (disk, host, gpu, or auto)";
  return false;
}

enum class VisionQuantMode { kQ8, kExact, kNvfp4 };

inline bool parse_vision_quant(std::string_view value, VisionQuantMode* out, std::string* canonical,
                               std::string* err) {
  std::string lo(value);
  for (char& c : lo)
    if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
  if (lo.empty() || lo == "q8" || lo == "q8_0") {
    if (out) *out = VisionQuantMode::kQ8;
    if (canonical) *canonical = "q8";
    return true;
  }
  if (lo == "exact" || lo == "bf16") {
    if (out) *out = VisionQuantMode::kExact;
    if (canonical) *canonical = "exact";
    return true;
  }
  if (lo == "nvfp4" || lo == "fp4") {
    if (out) *out = VisionQuantMode::kNvfp4;
    if (canonical) *canonical = "nvfp4";
    return true;
  }
  if (err) *err = "unknown --vision-quant '" + std::string(value) + "' (q8, exact, or nvfp4)";
  return false;
}

enum class DraftWeightsMode { kAuto, kNvfp4, kQ8, kExact };

inline const char* draft_weights_name(DraftWeightsMode m) {
  switch (m) {
    case DraftWeightsMode::kAuto: return "auto";
    case DraftWeightsMode::kNvfp4: return "nvfp4";
    case DraftWeightsMode::kQ8: return "q8";
    case DraftWeightsMode::kExact: return "exact";
  }
  return "auto";
}

inline bool parse_draft_weights(std::string_view value, DraftWeightsMode* out, std::string* canonical,
                                std::string* err) {
  std::string lo(value);
  for (char& c : lo)
    if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
  if (lo.empty() || lo == "auto") {
    if (out) *out = DraftWeightsMode::kAuto;
    if (canonical) *canonical = "auto";
    return true;
  }
  if (lo == "nvfp4" || lo == "fp4") {
    if (out) *out = DraftWeightsMode::kNvfp4;
    if (canonical) *canonical = "nvfp4";
    return true;
  }
  if (lo == "q8" || lo == "q8_0") {
    if (out) *out = DraftWeightsMode::kQ8;
    if (canonical) *canonical = "q8";
    return true;
  }
  if (lo == "exact" || lo == "bf16") {
    if (out) *out = DraftWeightsMode::kExact;
    if (canonical) *canonical = "exact";
    return true;
  }
  if (err) *err = "bad value \"" + std::string(value) + "\" for draft_weights (auto, nvfp4, q8, or exact)";
  return false;
}

inline bool normalize_image_detail(std::string_view value, std::string* canonical, std::string* err) {
  std::string lo(value);
  for (char& c : lo)
    if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
  if (lo.empty() || lo == "auto") {
    if (canonical) *canonical = "auto";
    return true;
  }
  if (lo == "low" || lo == "high") {
    if (canonical) *canonical = std::move(lo);
    return true;
  }
  if (err) *err = "invalid image detail '" + std::string(value) + "' (expected auto, low, or high)";
  return false;
}

enum class EnginePolicyMode { kAuto, kOn, kOff };

inline bool parse_engine_policy(std::string_view name, std::string_view value, EnginePolicyMode* out,
                                std::string* canonical, std::string* err) {
  if (value.empty() || value == "auto") {
    if (out) *out = EnginePolicyMode::kAuto;
    if (canonical) *canonical = "auto";
    return true;
  }
  if (value == "on") {
    if (out) *out = EnginePolicyMode::kOn;
    if (canonical) *canonical = "on";
    return true;
  }
  if (value == "off") {
    if (out) *out = EnginePolicyMode::kOff;
    if (canonical) *canonical = "off";
    return true;
  }
  if (err) *err = "invalid " + std::string(name) + " '" + std::string(value) + "' (expected auto, on, or off)";
  return false;
}

// Helpers for comma-separated "key=value,key=value" backend option strings (last value wins).
inline std::string backend_opt_get(std::string_view opts, std::string_view key) {
  std::string val;
  size_t i = 0;
  while (i < opts.size()) {
    size_t j = opts.find(',', i);
    if (j == std::string_view::npos) j = opts.size();
    const std::string_view kv = opts.substr(i, j - i);
    i = j + 1;
    const size_t eq = kv.find('=');
    if (eq != std::string_view::npos && kv.substr(0, eq) == key) val = std::string(kv.substr(eq + 1));
  }
  return val;
}

inline std::string backend_opt_strip(std::string_view opts, std::string_view key) {
  std::string out;
  size_t i = 0;
  while (i < opts.size()) {
    size_t j = opts.find(',', i);
    if (j == std::string_view::npos) j = opts.size();
    const std::string_view kv = opts.substr(i, j - i);
    i = j + 1;
    if (kv.empty()) continue;
    const size_t eq = kv.find('=');
    if (eq != std::string_view::npos && kv.substr(0, eq) == key) continue;
    if (!out.empty()) out += ',';
    out.append(kv);
  }
  return out;
}

inline std::string backend_opt_set(std::string_view opts, std::string_view key, std::string_view value) {
  std::string out = backend_opt_strip(opts, key);
  if (!out.empty()) out += ',';
  out.append(key);
  out += '=';
  out.append(value);
  return out;
}

// kv_full_precision_rows (§11.1) is the new name for the AUTO switch quote-time
// position; strata_from stays as the compatibility alias. Both spellings park
// the same hard semantics (a pinned AUTO switch per new sequence; existing
// sequences keep theirs per §3.3). Last value wins across both spellings, as
// within one spelling above; unknown keys are untouched here and still fail
// loudly at the backend's option table (D5).
inline std::string backend_opt_get_switch(std::string_view opts) {
  std::string val;
  size_t i = 0;
  while (i < opts.size()) {
    size_t j = opts.find(',', i);
    if (j == std::string_view::npos) j = opts.size();
    const std::string_view kv = opts.substr(i, j - i);
    i = j + 1;
    const size_t eq = kv.find('=');
    if (eq == std::string_view::npos) continue;
    const std::string_view k = kv.substr(0, eq);
    if (k == "kv_full_precision_rows" || k == "strata_from") val = std::string(kv.substr(eq + 1));
  }
  return val;
}

inline std::string backend_opt_strip_switch(std::string_view opts) {
  return backend_opt_strip(backend_opt_strip(opts, "strata_from"), "kv_full_precision_rows");
}

// True when a strata-profile-controlled disk cache may read and write under `dir`: disabled when `dir` is empty or
// when the last `strata_profile=...` token in `backend_opts` is `off` or `nocache` (case-insensitive, comma/space
// separated).
inline bool strata_cache_enabled(std::string_view dir, std::string_view backend_opts) {
  if (dir.empty()) return false;
  auto eq_ascii_ci = [](std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
      unsigned char ca = static_cast<unsigned char>(a[i]);
      unsigned char cb = static_cast<unsigned char>(b[i]);
      if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca - 'A' + 'a');
      if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb - 'A' + 'a');
      if (ca != cb) return false;
    }
    return true;
  };
  auto is_sep = [](char c) { return c == ',' || c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
  bool enabled = true;
  size_t i = 0;
  while (i < backend_opts.size()) {
    while (i < backend_opts.size() && is_sep(backend_opts[i])) ++i;
    size_t j = i;
    while (j < backend_opts.size() && !is_sep(backend_opts[j])) ++j;
    const std::string_view tok = backend_opts.substr(i, j - i);
    const size_t eq = tok.find('=');
    if (eq != std::string_view::npos && eq_ascii_ci(tok.substr(0, eq), "strata_profile")) {
      const std::string_view val = tok.substr(eq + 1);
      enabled = !eq_ascii_ci(val, "off") && !eq_ascii_ci(val, "nocache");
    }
    i = j;
  }
  return enabled;
}

}  // namespace flyx::interfaces
