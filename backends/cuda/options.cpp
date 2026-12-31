// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The backend's options (backend.h lists them): one table says each option's name, the member that holds it and the
// values it takes, and both the parser and the description read it there.
#include <algorithm>
#include <charconv>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "backends/cuda/backend.h"
#include "core/interfaces/options.h"

namespace flyx::cuda {
namespace {

struct OptionSpec {
  const char* name;
  std::function<bool(const std::string& key, const std::string& val, BackendOptions* o, std::string* err)> parse;
  std::function<std::string(const BackendOptions& o, const BackendOptions& def)> describe;
};

// The member that holds an option: one of the backend's, or of the kernels' among them.
template <class T>
class Field {
 public:
  Field(T BackendOptions::*m) : own_(m) {}
  Field(T KernelOptions::*m) : kernel_(m) {}
  T& of(BackendOptions& o) const { return own_ ? o.*own_ : o.kernels.*kernel_; }
  const T& of(const BackendOptions& o) const { return own_ ? o.*own_ : o.kernels.*kernel_; }

 private:
  T BackendOptions::*own_ = nullptr;
  T KernelOptions::*kernel_ = nullptr;
};

// The flag of an option that a load sets (from the GPU's table, or by the model) unless it was given; null: no flag.
using Given = bool BackendOptions::*;

// An option held in one member: `read` takes its value from the text, `say` writes it again.  The description says
// it where it is not the default or was given.
template <class T>
OptionSpec value_opt(const char* name, Field<T> field, Given given,
                     std::function<bool(const std::string& key, const std::string& val, T* v, std::string* err)> read,
                     std::function<std::string(const T& v)> say) {
  return {name,
          [=](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
            if (!read(key, val, &field.of(*o), err)) return false;
            if (given) o->*given = true;
            return true;
          },
          [=](const BackendOptions& o, const BackendOptions& def) -> std::string {
            if (field.of(o) == field.of(def) && !(given && o.*given)) return "";
            return std::string(name) + "=" + say(field.of(o));
          }};
}

// An option of named values: the first name of a value is the one the description says.
template <class S, class T>
OptionSpec names_opt(const char* name, T S::*field, std::vector<std::pair<const char*, std::type_identity_t<T>>> names,
                     Given given = nullptr) {
  return value_opt<T>(
      name, field, given,
      [names](const std::string& key, const std::string& val, T* v, std::string* err) {
        for (const auto& [text, value] : names)
          if (val == text) return *v = value, true;
        *err = key + " takes ";
        for (size_t i = 0; i < names.size(); ++i)
          *err += (i == 0 ? "" : i + 1 < names.size() ? ", " : " or ") + std::string(names[i].first);
        *err += ", not \"" + val + "\"";
        return false;
      },
      [names](const T& v) -> std::string {
        for (const auto& [text, value] : names)
          if (v == value) return text;
        return "?";
      });
}

template <class S>
OptionSpec flag_opt(const char* name, bool S::*field, Given given = nullptr) {
  return names_opt(name, field, {{"0", false}, {"1", true}}, given);
}

// The whole numbers an option takes: from least to most, those of them `takes` takes (it says why not in err).
struct Whole {
  int least = 0, most = INT_MAX;
  bool (*takes)(const std::string& key, int v, std::string* err) = nullptr;
};

OptionSpec whole_opt(const char* name, Field<int> field, Whole range = {}, Given given = nullptr) {
  return value_opt<int>(
      name, field, given,
      [range](const std::string& key, const std::string& val, int* v, std::string* err) {
        char* end = nullptr;
        const long long n = std::strtoll(val.c_str(), &end, 10);
        if (val.empty() || *end || n < 0 || n > INT_MAX)
          return *err = key + " takes a whole number, not \"" + val + "\"", false;
        if (n < range.least || n > range.most)
          return *err = key + " takes " + std::to_string(range.least) +
                        (range.most == INT_MAX ? " or more" : " to " + std::to_string(range.most)),
                 false;
        if (range.takes && !range.takes(key, int(n), err)) return false;
        *v = int(n);
        return true;
      },
      [](const int& v) { return std::to_string(v); });
}

// Text as it is: a file, a folder; `none` says what an option that refuses an empty one takes.
OptionSpec text_opt(const char* name, std::string BackendOptions::*field, const char* none = nullptr) {
  return value_opt<std::string>(
      name, field, nullptr,
      [none](const std::string& key, const std::string& val, std::string* v, std::string* err) {
        if (none && val.empty()) return *err = key + " takes " + none, false;
        *v = val;
        return true;
      },
      [](const std::string& v) { return v; });
}

// An option with a `given` flag that takes "auto" too, the default: not given, the member's own value until a load
// resolves it.
template <class S, class T>
OptionSpec or_auto(OptionSpec spec, T S::*member, Given given) {
  spec.parse = [field = Field<T>(member), given, parse = std::move(spec.parse)](
                   const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
    if (val != "auto") return parse(key, val, o, err);
    const BackendOptions def{};
    field.of(*o) = field.of(def);
    o->*given = false;
    return true;
  };
  return spec;
}

bool not_compiled(const std::string& key, const std::string& val, std::string* err) {
  *err = key + "=" + val + " is not compiled in this build (configure with -DFLYX_TUNE_CANDIDATES=ON)";
  return false;
}

// An option some of whose values (`candidates`) ask for kernels only a build with the tuning candidates has
// (FLYX_TUNE_CANDIDATES): a release build refuses them, so that no measurement times another kernel than it asked for.
OptionSpec with_candidates(OptionSpec spec, [[maybe_unused]] std::initializer_list<const char*> candidates) {
#if !FLYX_TUNE_CANDIDATES
  spec.parse = [parse = std::move(spec.parse), names = std::vector<std::string>(candidates.begin(), candidates.end())](
                   const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
    if (std::find(names.begin(), names.end(), val) == names.end()) return parse(key, val, o, err);
    return not_compiled(key, val, err);
  };
#endif
  return spec;
}

// round_wide's rows: 16, or the split kernel's where the loaded code has the kernel of a launch of them (a release
// build compiles it, for every block type, into the code of an architecture where a GPU table that this code runs
// names blocks_round_wide: tables::bucket_runs).
bool round_wide_takes(const std::string& key, int rows, std::string* err) {
  if (rows != 16 && rows != kRoundWideRows) return *err = key + " takes 16 or " + std::to_string(kRoundWideRows), false;
  if (rows > 16 && !gemm_blocks_round_kernel_compiled(FLYX_DT_GGML_Q8_0, 3, rows))
    return *err = key + "=" + std::to_string(rows) + ": the kernel of a " + std::to_string(rows) +
                  "-row launch is not compiled for loaded sm_" + std::to_string(compiled_arch()) +
                  " code in this release build (configure with -DFLYX_TUNE_CANDIDATES=ON)",
           false;
  return true;
}

bool strata_hot_takes(const std::string& key, int pairs, std::string* err) {
  if (pairs == 0 || (pairs >= 32 && pairs <= (1 << 20) && !(pairs & (pairs - 1)))) return true;
  return *err = key + " takes 0 or a power of two from 32", false;
}

bool strata_copy_chunks_takes(const std::string& key, int n, std::string* err) {
  if (n <= kStrataMaxChunks && !(n & (n - 1))) return true;
  *err = key + " takes 0 (where the ring keeps copies on the GPU) or a power of two from 1 to " +
         std::to_string(kStrataMaxChunks);
  return false;
}

bool stage_window_takes(const std::string& key, int rows, std::string* err) {
  if (rows >= kFlashWindowAlign && rows % kFlashWindowAlign == 0) return true;
  return *err = key + " takes a multiple of " + std::to_string(kFlashWindowAlign), false;
}

bool warm_takes(const std::string& key, int mask, std::string* err) {
  return !(mask & ~kWarmAll) || (*err = key + " takes a sum of 1, 2, 4 and 16", false);
}

// Every type, op kind and row band must compile the configuration: a release build compiles only the fused gate|up ones
// its tables reach, so another than the original needs FLYX_TUNE_CANDIDATES=ON.
bool read_moe_dp4a(const std::string& key, const std::string& val, int* v, std::string* err) {
  for (int i = -1; i < kMoeDp4aConfigCount; ++i) {
    if (val != moe_dp4a_name(i)) continue;
    if (i >= 0)
      for (int dtype : kMoeDp4aTypes)
        for (bool fused : {false, true})
          for (int r : {1, 2})
            if (!moe_dp4a_compiled(dtype, i, fused, r)) return not_compiled(key, val, err);
    return *v = i, true;
  }
  return *err = "bad value \"" + val + "\" for " + key, false;
}

bool read_moe_down_half(const std::string& key, const std::string& val, int* v, std::string* err) {
  for (int c : {-1, 0, 1, 2, 4}) {
    if (val != moe_down_half_name(c)) continue;
    if (c > 0)
      for (int dtype : kMoeDp4aHalfTypes)
        for (int r : {1, 2})
          if (!moe_down_half_compiled(dtype, c, r)) return not_compiled(key, val, err);
    return *v = c, true;
  }
  return *err = "bad value \"" + val + "\" for " + key, false;
}

// Every applicable (kv, hd) in {fp8, nvfp4} x {32, 64, 128, 256} (skipping hd > 128 when max_warps > 8) must compile
// the configuration: a release build compiles only those a GPU table reaches for that (kv, hd).
bool read_rows_attention_cfg(const std::string& key, const std::string& val, int* v, std::string* err) {
  const int idx = attention_rows_cfg_index(val.c_str());
  if (idx < -1) return *err = "bad value \"" + val + "\" for " + key, false;
  if (idx > 0 && !attention_rows_cfg_compiled(idx))
    return *err = key + "=" + val +
                  " is not compiled for every format/head dim in this build (configure with -DFLYX_TUNE_CANDIDATES=ON)",
           false;
  *v = idx;
  return true;
}

// BEAMxSTEPS, in two members.  STEPS is 0 (by the width) or at least the trunk: a shallower tree would cut the chain
// its trunk is, whose acceptance the controller counts to its 7th draft (Model::block_drafts).
OptionSpec tree_opt(const char* name) {
  return {name,
          [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
            int beam = 0, steps = 0;
            const char *p = val.data(), *end = p + val.size();
            auto r = std::from_chars(p, end, beam);
            bool ok = r.ec == std::errc() && r.ptr < end && *r.ptr == 'x';
            if (ok) {
              r = std::from_chars(r.ptr + 1, end, steps);
              ok = r.ec == std::errc() && r.ptr == end;
            }
            if (!ok || beam < 1 || beam > kEagleBeamMax || (steps != 0 && steps < kEagleTrunk) ||
                int64_t(steps) * beam + 1 > kEagleSlots) {
              *err = "bad value \"" + val + "\" for " + key + " (BEAMxSTEPS: BEAM 1.." + std::to_string(kEagleBeamMax) +
                     ", STEPS 0 or " + std::to_string(kEagleTrunk) + " or more, 1 + BEAM * STEPS <= " +
                     std::to_string(kEagleSlots) + ")";
              return false;
            }
            o->eagle4_beam = beam;
            o->eagle4_steps = steps;
            return true;
          },
          [name](const BackendOptions& o, const BackendOptions& def) -> std::string {
            if (o.eagle4_beam == def.eagle4_beam && o.eagle4_steps == def.eagle4_steps) return "";
            return std::string(name) + "=" + std::to_string(o.eagle4_beam) + "x" + std::to_string(o.eagle4_steps);
          }};
}

// The GPU's own table (the default), the defaults without one, or a named table, in two members.
OptionSpec tuning_opt(const char* name) {
  return {name,
          [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
            if (val.empty()) return *err = key + ": table, defaults or a table's name", false;
            o->tuning_defaults = val == "defaults";
            o->tuning_table = val == "table" || val == "defaults" ? "" : val;
            return true;
          },
          [name](const BackendOptions& o, const BackendOptions&) -> std::string {
            if (!o.tuning_defaults && o.tuning_table.empty()) return "";
            return std::string(name) + "=" + (o.tuning_defaults ? "defaults" : o.tuning_table);
          }};
}

// 0, 1 or auto; what auto comes to for an NVFP4 expert file (resolve_nvfp4_decode) is not said, as reading it back
// would make it given.
OptionSpec pairs_opt(const char* name) {
  using B = BackendOptions;
  OptionSpec spec = or_auto(flag_opt(name, &KernelOptions::moe_pairs_f16, &B::moe_pairs_f16_given),
                            &KernelOptions::moe_pairs_f16, &B::moe_pairs_f16_given);
  spec.describe = [say = std::move(spec.describe)](const B& o, const B& def) {
    return o.moe_pairs_f16_given ? say(o, def) : std::string();
  };
  return spec;
}

const std::vector<OptionSpec>& option_specs() {
  using B = BackendOptions;
  using K = KernelOptions;
  static const std::vector<OptionSpec> specs = {
      text_opt("alloc_audit", &B::alloc_audit),
      text_opt("paged_step_trace", &B::paged_step_trace),
      whole_opt("bus_bill", &B::bus_bill),
      whole_opt("checkpoint_ahead", &B::checkpoint_ahead),
      whole_opt("expert_threads", &B::expert_threads),
      whole_opt("expert_simd", &B::expert_simd),
      names_opt("dense_cpu", &B::dense_cpu, {{"auto", -1}, {"0", 0}, {"1", 1}}),
      names_opt("expert_path", &B::expert_path, {{"auto", 0}, {"mapped", 1}, {"hybrid", 2}, {"exact", 3}}),
      text_opt("expert_path_cache", &B::expert_path_cache, "auto, 0 or a folder"),
      whole_opt("expert_hybrid_threads", &B::expert_hybrid_threads),
      whole_opt("expert_hybrid_wait_us", &B::expert_hybrid_wait_us),
      flag_opt("expert_gather", &B::expert_gather),
      flag_opt("expert_overlap", &B::expert_overlap),
      flag_opt("pass_gather", &B::pass_gather),
      flag_opt("expert_cache", &B::expert_cache),
      whole_opt("expert_cache_cpu_share", &B::expert_cache_cpu_share, {0, 1000}),  // thousandths
      text_opt("expert_profile", &B::expert_profile, "auto, 0 or a folder"),
      flag_opt("expert_cpu_kernels", &B::expert_cpu_kernels),
      whole_opt("expert_cpu_spin_us", &B::expert_cpu_spin_us),
      flag_opt("profile", &B::profile),
      flag_opt("graphs", &B::graphs),
      flag_opt("fusion", &B::fusion),
      flag_opt("sampled_last", &B::sampled_last),
      flag_opt("head_screen", &B::head_screen, &B::head_screen_given),
      flag_opt("gdn_round", &K::gdn_round),
      flag_opt("gdn_round_cluster", &K::gdn_round_cluster),
      flag_opt("round_glu", &K::round_glu),
      value_opt<int>("moe_dp4a", &K::moe_dp4a, nullptr, read_moe_dp4a, moe_dp4a_name),
      value_opt<int>("moe_down_half", &K::moe_down_half, nullptr, read_moe_down_half, moe_down_half_name),
      flag_opt("side_stream", &K::side_stream),
      flag_opt("side_ahead", &B::side_ahead, &B::side_ahead_given),
      flag_opt("scatter_ahead", &B::scatter_ahead, &B::scatter_ahead_given),
      names_opt("lora_lanes", &K::lora_lanes, {{"0", 0}, {"1", 1}, {"2", 2}, {"4", 4}, {"8", 8}}),
      flag_opt("lora_glu", &K::lora_glu),
      names_opt("attention", &K::attention, {{"auto", kAttnAuto}, {"split", kAttnSplit}, {"head", kAttnPerHead}}),
      with_candidates(names_opt("qsa_union", &K::qsa_union,
                                {{"auto", kQsaUnionAuto},
                                 {"off", kQsaUnionOff},
                                 {"f16", kQsaUnionF16},
                                 {"e4m3", kQsaUnionE4m3}}),
                      {"f16"}),
      with_candidates(names_opt("index_prec", &K::index_prec,
                                {{"fp32", kIndexFp32}, {"fp16", kIndexFp16}, {"fp8", kIndexFp8}}),
                      {"fp32", "fp16"}),
      names_opt("gemm", &K::row_gemms, {{"rows", true}, {"auto", false}}),
      with_candidates(names_opt("rows_attention", &K::rows_mma, {{"mma", true}, {"cores", false}}), {"cores"}),
      whole_opt("rows_attention_from", &K::rows_mma_from),
      // A release build has the default's parts alone: one, and a QSA layer's three (qsa_decode_tc_parts).
      with_candidates(names_opt("rows_attention_parts", &K::rows_mma_parts, {{"1", 1}, {"2", 2}, {"3", 3}}),
                      {"1", "2", "3"}),
      with_candidates(names_opt("rows_attention_q", &K::rows_mma_q8, {{"fp8", true}, {"16", false}}), {"fp8"}),
      value_opt<int>("rows_attention_cfg", &K::rows_mma_cfg, nullptr, read_rows_attention_cfg, attention_rows_cfg_name),
      flag_opt("pdl", &K::pdl, &B::pdl_given),
      names_opt("skinny_l1", &K::skinny_l1, {{"0", 0}, {"1", 1}}),
      names_opt("wait", &B::wait,
                {{"poll", WaitMode::poll}, {"spin", WaitMode::spin}, {"auto", WaitMode::automatic}}),
      value_opt<interfaces::DraftWeightsMode>(
          "draft_weights", &B::draft_weights, nullptr,
          [](const std::string&, const std::string& val, interfaces::DraftWeightsMode* v, std::string* err) {
            return interfaces::parse_draft_weights(val, v, nullptr, err);
          },
          interfaces::draft_weights_name),
      names_opt("draft_experts", &B::draft_experts,
                {{"auto", -1}, {"exact", 0}, {"q4_k", FLYX_DT_GGML_Q4_K}, {"iq4_xs", FLYX_DT_GGML_IQ4_XS}}),
      names_opt("draft_head", &B::full_draft_head, {{"full", true}, {"pick", false}}),
      tree_opt("eagle4_tree"),
      names_opt("draft_kv", &B::draft_kv16, {{"16", true}, {"fp8", false}}),
      names_opt("blocks", &B::packed_blocks, {{"packed", true}, {"bf16", false}}),
      names_opt("hc_quant", &B::hc_quant, {{"auto", -1}, {"0", 0}, {"1", 1}}),
      names_opt("embed", &B::embed, {{"auto", 0}, {"host", 1}, {"gpu", 2}}),
      names_opt("vision", &B::vision,
                {{"disk", FLYX_VISION_DEV_DISK},
                 {"file", FLYX_VISION_DEV_DISK},
                 {"host", FLYX_VISION_DEV_HOST},
                 {"cpu", FLYX_VISION_DEV_HOST},
                 {"gpu", FLYX_VISION_DEV_GPU},
                 {"auto", FLYX_VISION_DEV_AUTO}}),
      names_opt("vision_quant", &B::vision_quant,
                {{"exact", FLYX_VISION_QUANT_EXACT},
                 {"bf16", FLYX_VISION_QUANT_EXACT},
                 {"q8", FLYX_VISION_QUANT_Q8},
                 {"q8_0", FLYX_VISION_QUANT_Q8},
                 {"nvfp4", FLYX_VISION_QUANT_NVFP4},
                 {"fp4", FLYX_VISION_QUANT_NVFP4}}),
      names_opt("wide", &B::wide, {{"auto", 0}, {"0", 1}, {"1", 2}}),
      tuning_opt("tuning"),
      flag_opt("log_shapes", &K::log_shapes),
      whole_opt("strata_denom", &K::strata_denom),  // 0: no pairs refined (the copy alone)
      whole_opt("strata_least", &K::strata_least, {1}),
      whole_opt("strata_recent", &K::strata_recent),
      whole_opt("strata_most", &K::strata_most),
      whole_opt("strata_chunk", &K::strata_chunk, {1}),
      whole_opt("strata_hot", &K::strata_hot, {0, INT_MAX, strata_hot_takes}),
      whole_opt("strata_from", &K::strata_from),
      flag_opt("strata_cta2", &K::strata_cta2),
      flag_opt("stage_ahead", &K::stage_ahead),
      flag_opt("stage_dma", &B::stage_dma),
      flag_opt("hc_wide16", &B::hc_wide16),
      flag_opt("moe_act16", &B::moe_act16),
      names_opt("moe_a4_gu_terms", &B::moe_a4_gu_terms, {{"1", 1}, {"2", 2}}),
      names_opt("moe_a4_dn_terms", &B::moe_a4_dn_terms, {{"1", 1}, {"2", 2}}),
      flag_opt("strata_compact", &B::strata_compact),
      flag_opt("strata_copy_timing", &B::strata_copy_timing),
      flag_opt("wddm_budget", &B::wddm_budget),
      whole_opt("copy_lead", &B::copy_lead),
      whole_opt("copy_dma_us", &B::copy_dma_us),
      whole_opt("ple_io_depth", &B::ple_io_depth),
      names_opt("ple_unpinned", &B::ple_unpinned, {{"copy", 0}, {"file", 1}}),
      names_opt("strata_copy_slots", &B::strata_copy_slots, {{"2", 2}, {"3", 3}}),
      whole_opt("strata_copy_chunks", &B::strata_copy_chunks, {0, INT_MAX, strata_copy_chunks_takes}),
      whole_opt("stage_blocks", &K::stage_blocks, {1}),
      whole_opt("stage_window", &K::stage_window, {0, INT_MAX, stage_window_takes}),
      whole_opt("mtp_window", &K::mtp_window),
      whole_opt("mtp_copy", &K::mtp_copy),
      whole_opt("mtp_sink", &K::mtp_sink),
      flag_opt("mtp_ring", &K::mtp_ring),
      flag_opt("dflash_ring", &K::dflash_ring),
      flag_opt("kept_taps", &K::kept_taps),
      flag_opt("select_loads16", &K::select_loads16, &B::select_loads16_given),
      flag_opt("fold_ahead", &K::fold_ahead),
      flag_opt("context_beside", &K::context_beside, &B::context_beside_given),
      names_opt("flash_sums", &K::flash_sums, {{"0", 0}, {"16", 16}, {"32", 32}}),
      flag_opt("flash_fp8", &K::flash_fp8),
      // Inkling-2's rounds (some also read from the environment: kEnvAliases).
      with_candidates(names_opt("sc_cluster", &K::sc_cluster, {{"1", 1}, {"4", 4}, {"8", 8}}), {"4"}),
      names_opt("loop_gate_outs", &K::loop_gate_outs, {{"0", 0}, {"1", 1}, {"2", 2}, {"4", 4}}),
      flag_opt("attn_round_lean", &K::attn_round_lean),
      whole_opt("attn_round_ctas", &K::attn_round_ctas, {0, kAttnRelMaxSplits}),
      whole_opt("attn_round_far", &K::attn_round_far, {}, &B::attn_round_far_given),
      // auto (the default): resolve_nvfp4_decode's choice at load (q8 and exact on an NVFP4 expert file, else mma and
      // fast).
      or_auto(names_opt("moe_nvfp4_rounds", &K::moe_nvfp4_rounds, {{"mma", kNvfp4RoundsMma}, {"q8", kNvfp4RoundsQ8}},
                        &B::nvfp4_rounds_given),
              &K::moe_nvfp4_rounds, &B::nvfp4_rounds_given),
      or_auto(names_opt("moe_situ", &K::moe_situ, {{"fast", kSituFast}, {"exact", kSituExact}}, &B::moe_situ_given),
              &K::moe_situ, &B::moe_situ_given),
      flag_opt("moe_mmq", &K::moe_mmq),
      flag_opt("moe_pass_mxfp8", &K::moe_pass_mxfp8),
      names_opt("moe_nvfp4", &K::moe_nvfp4, {{"0", 0}, {"1", 1}, {"2", 2}}),
      names_opt("moe_nvfp4_tile", &K::moe_nvfp4_tile, {{"16", 16}, {"64", 64}}),
      flag_opt("moe_q8_fast", &K::moe_q8_fast),
      flag_opt("moe_group_wide", &K::moe_group_wide),
      flag_opt("moe_tables", &K::moe_tables),
      flag_opt("norm_a4", &K::norm_a4),
      flag_opt("prefill_proj_fuse", &K::prefill_proj_fuse),
      flag_opt("attn_rb_stage", &K::attn_rb_stage),
      flag_opt("attn_kv_prefetch", &K::attn_kv_prefetch),
      names_opt("attn_gqa_block", &K::attn_gqa_block, {{"0", 0}, {"1", 1}}),
      with_candidates(flag_opt("attn_full_tiles", &K::attn_full_tiles), {"0"}),
      flag_opt("attn_far_tiles", &K::attn_far_tiles),
      whole_opt("attn_far_pairs", &K::attn_far_pairs, {}, &B::attn_far_pairs_given),
      flag_opt("attn_prep_warp", &K::attn_prep_warp),
      flag_opt("proj_norm_q8", &K::proj_norm_q8),
      flag_opt("attn_out_q8", &K::attn_out_q8),
      flag_opt("loop_ctrl_up_fuse", &K::loop_ctrl_up_fuse),
      flag_opt("loop_ctrl_stack", &K::loop_ctrl_stack),
      flag_opt("attn_res_lean", &K::attn_res_lean),
      pairs_opt("moe_pairs_f16"),
      flag_opt("q8_tma", &K::q8_tma),
      names_opt("i8_row", &K::i8_row, {{"0", 0}, {"1", 1}, {"2", 2}}),
      whole_opt("warm", &K::warm, {0, INT_MAX, warm_takes}),
      names_opt("expert_prefetch", &K::expert_prefetch, {{"0", 0}, {"1", 1}, {"2", 2}}),
      whole_opt("guess", &K::guess, {0, 15}),
      whole_opt("guess_k", &K::guess_k, {}, &B::guess_k_given),
      whole_opt("prefetch", &K::prefetch, {0, 15}),
      whole_opt("prefetch_k", &K::prefetch_k, {}, &B::prefetch_k_given),
      whole_opt("round_wide", &K::round_wide, {16, kRoundWideRows, round_wide_takes}, &B::round_wide_given),
      flag_opt("side_loop_msg", &K::side_loop_msg),
      flag_opt("side_companion", &K::side_companion),
      flag_opt("side_kv", &K::side_kv),
      flag_opt("attn_group", &K::attn_group),
      whole_opt("ahead_blocks", &K::ahead_blocks, {0, 64}, &B::ahead_blocks_given),
      whole_opt("gdn_ahead_blocks", &K::gdn_ahead_blocks, {0, 64}, &B::gdn_ahead_blocks_given),
      whole_opt("mixer_ahead_blocks", &K::mixer_ahead_blocks, {0, 64}, &B::mixer_ahead_blocks_given),
      names_opt("pageable_kv", &B::pageable_kv,
                {{"auto", PageableKvMode::automatic}, {"on", PageableKvMode::on}, {"off", PageableKvMode::off}}),
      names_opt("qsa_host", &B::qsa_host, {{"auto", -1}, {"0", 0}, {"1", 1}}),
      names_opt("qsa_rows_cap", &B::qsa_rows_cap, {{"auto", -1}, {"0", 0}}),
      names_opt("qsa_stage", &B::qsa_stage, {{"auto", -1}, {"0", 0}, {"1", 1}}),
      whole_opt("qsa_slots", &B::qsa_slots),
      whole_opt("qsa_window", &B::qsa_window),
      whole_opt("qsa_protect", &B::qsa_protect),
      flag_opt("qsa_stats", &B::qsa_stats),
      whole_opt("qsa_trace", &B::qsa_trace),
      names_opt("qsa_host_store", &B::qsa_host_store,
                {{"auto", kQsaStoreAuto},
                 {"exact", kQsaStoreExact},
                 {"0", kQsaStoreExact},
                 {"q4_0", kQsaStoreQ4_0},
                 {"k8v4", kQsaStoreK8V4}}),
      flag_opt("qsa_reuse", &B::qsa_reuse),
      names_opt("strata_profile", &B::strata_profile, {{"auto", "auto"}, {"off", "off"}, {"nocache", "nocache"}}),
      whole_opt("pinned_host_mb", &B::pinned_host_mb),
  };
  return specs;
}

// The environment spellings some options had while the kernels that take them read them at first use, FLYX_<NAME>
// for option <name> (docs/server.md).  resolve_options reads them at every load, before the options given, which
// override them; unset, empty or not an integer (the whole value): the option keeps its default.  An integer keeps
// the meaning it had there, among the option's values.
struct EnvAlias {
  const char* env;
  const char* option;
  void (*set)(BackendOptions* o, int v);
};
const EnvAlias kEnvAliases[] = {
    // (4 in a build without its kernels, FLYX_TUNE_CANDIDATES off: one block, which is what would run)
    {"FLYX_SC_CLUSTER", "sc_cluster",
     [](BackendOptions* o, int v) { o->kernels.sc_cluster = v == 8 || (FLYX_TUNE_CANDIDATES && v == 4) ? v : 1; }},
    {"FLYX_WARM", "warm", [](BackendOptions* o, int v) { o->kernels.warm = v & kWarmAll; }},
    {"FLYX_EXPERT_PREFETCH", "expert_prefetch",
     [](BackendOptions* o, int v) { o->kernels.expert_prefetch = v == 0 || v == 2 ? v : 1; }},
    {"FLYX_GUESS", "guess", [](BackendOptions* o, int v) { o->kernels.guess = v > 0 ? v & 15 : 0; }},
    {"FLYX_SIDE_LOOP_MSG", "side_loop_msg", [](BackendOptions* o, int v) { o->kernels.side_loop_msg = v != 0; }},
    {"FLYX_SIDE_COMPANION", "side_companion", [](BackendOptions* o, int v) { o->kernels.side_companion = v != 0; }},
    {"FLYX_SIDE_KV", "side_kv", [](BackendOptions* o, int v) { o->kernels.side_kv = v != 0; }},
    {"FLYX_WDDM_BUDGET", "wddm_budget", [](BackendOptions* o, int v) { o->wddm_budget = v != 0; }},
};

}  // namespace

void apply_env_aliases(BackendOptions* o, EnvLookup lookup) {
  for (const EnvAlias& a : kEnvAliases) {
    const char* text = lookup ? lookup(a.env) : std::getenv(a.env);
    if (!text || !*text) continue;
    const char* end = text + std::strlen(text);
    int v = 0;
    const auto [stop, ec] = std::from_chars(text, end, v);
    if (ec != std::errc{} || stop != end) {
      std::fprintf(stderr, "flyx-cuda: %s=\"%s\" is not an integer: ignored (option %s keeps its default)\n", a.env,
                   text, a.option);
      continue;
    }
    a.set(o, v);
  }
}

bool resolve_options(const char* text, BackendOptions* o, std::string* err, EnvLookup lookup) {
  apply_env_aliases(o, lookup);
  return parse_options(text, o, err);
}

bool parse_options(const char* text, BackendOptions* o, std::string* err) {
  const auto& specs = option_specs();
  std::string s = text ? text : "";
  size_t i = 0;
  while (i < s.size()) {
    size_t j = s.find(',', i);
    if (j == std::string::npos) j = s.size();
    const std::string kv = s.substr(i, j - i);
    i = j + 1;
    if (kv.empty()) continue;
    const size_t eq = kv.find('=');
    const std::string key = kv.substr(0, eq), val = eq == std::string::npos ? "" : kv.substr(eq + 1);
    const OptionSpec* found = nullptr;
    for (const OptionSpec& spec : specs)
      if (key == spec.name) {
        found = &spec;
        break;
      }
    if (!found) return *err = "unknown option \"" + key + "\"", false;
    if (!found->parse(key, val, o, err)) return false;
  }
  if (o->profile) o->graphs = false;  // a timed node needs its kernels launched one by one
  // expert_path=exact (the engine's pick beside a named drafter, where auto's CPU path would keep plain decoding's
  // split): a path whose tokens no split moves, the GPU's bits.  The hybrid under the rounds the options name, or under
  // the q8 rounds where they name none (the owner's choice of 2026-11-30: of those the nearest to the CPU path's
  // speed), and the mapped path where they name the tensor cores' (the hybrid hands no gate|up to the CPU under them).
  // Resolved here, after every option of the text, so the rest of the backend sees only mapped or hybrid.
  if (o->expert_path == 3) {
    if (!o->nvfp4_rounds_given) {
      o->kernels.moe_nvfp4_rounds = kNvfp4RoundsQ8;
      o->nvfp4_rounds_given = true;
    }
    o->expert_path = o->kernels.moe_nvfp4_rounds == kNvfp4RoundsMma ? 1 : 2;
  }
  return true;
}

std::string describe(const BackendOptions& o) {
  const BackendOptions def{};
  std::string s;
  for (const OptionSpec& spec : option_specs()) {
    const std::string item = spec.describe(o, def);
    if (!item.empty()) s += (s.empty() ? "" : ",") + item;
  }
  return s.empty() ? "defaults" : s;
}

}  // namespace flyx::cuda
