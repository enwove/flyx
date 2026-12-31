// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The matrices of a model file the tuner weighs its rules by (tune.cu): plain C++, so the file reader's JSON stays
// out of the CUDA compiler.
#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdint>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "bench/microbench/tune_files.h"
#include "core/modelfile/modelfile.h"
#include "flyx/backend_abi.h"
#include "models/drafters/directory.h"

namespace flyx::bench {
namespace {

bool starts_with(std::string_view s, std::string_view p) {
  return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}

bool ends_with(std::string_view s, std::string_view suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

// Open a model file, standalone drafter file/directory, or tokenizer-less companion GGUF and expose its Contents.
bool open_contents(const std::string& path, ModelFile* file, const ModelFile::Contents** contents, std::string* err) {
  if (holds_drafter_alone(path)) {
    if (!file->add(path, err)) return false;
    *contents = &file->companion(0);
    return true;
  }
  if (file->open(path, err)) {
    *contents = &file->contents();
    return true;
  }
  // Fallback for standalone GGUF companions without a tokenizer (e.g., standalone MTP GGUF, mmproj, or test GGUFs).
  std::string add_err;
  if (file->add(path, &add_err)) {
    *contents = &file->companion(0);
    if (err) err->clear();
    return true;
  }
  return false;
}

const flyx_tensor_view* find_tensor(const ModelFile::Contents& c, const std::string& name) {
  const auto it = c.index.find(name);
  return it == c.index.end() ? nullptr : &c.tensors[it->second];
}

// Weight form as WeightLoader::lin_stack classifies a 2-D linear: packed GGML blocks, NVFP4 planes, or dense floats.
enum class WeightForm { kBlocks = 0, kFp4 = 1, kDense = 2 };

bool is_fp4_dtype(int dtype) { return dtype == FLYX_DT_NVFP4 || dtype == FLYX_DT_GGML_NVFP4; }

bool is_packed_block(int dtype, int64_t K) {
  if (dtype == FLYX_DT_GGML_NVFP4) return false;
  const int blk = flyx_block_values(dtype);
  return blk > 0 && K > 0 && K % blk == 0;
}

WeightForm weight_form(int dtype, int64_t K) {
  if (is_packed_block(dtype, K)) return WeightForm::kBlocks;
  if (is_fp4_dtype(dtype)) return WeightForm::kFp4;
  return WeightForm::kDense;
}

struct StackMember {
  std::string full_name;
  std::string tag;
  const flyx_tensor_view* t = nullptr;
};

// Mirrors WeightLoader::lin_stack (backends/cuda/loader/weights.cpp) and stack_majority / stack_run_end
// (backends/cuda/loader/layout.h): merges a stack into the exact contiguous matrix run(s) the CUDA backend executes.
// When `require_compatible` is true (can_stack groups), requires every member to share the same WeightForm.
bool emit_stack(const std::vector<StackMember>& members, bool require_compatible, const std::string& label_prefix,
                const std::string& explicit_label, std::vector<FileMatrix>* out) {
  if (members.size() < 2) return false;
  const int64_t K0 = members[0].t->shape[1];
  if (K0 <= 0 || K0 > INT_MAX) return false;
  std::vector<WeightForm> forms;
  forms.reserve(members.size());
  int64_t total_n = 0;
  for (const StackMember& m : members) {
    if (!m.t || m.t->ndim != 2 || m.t->shape[0] <= 0 || m.t->shape[0] > INT_MAX || m.t->shape[1] != K0) return false;
    if (total_n > INT_MAX - m.t->shape[0]) return false;
    total_n += m.t->shape[0];
    forms.push_back(weight_form(m.t->dtype, K0));
  }
  if (require_compatible) {
    for (size_t i = 1; i < forms.size(); ++i)
      if (forms[i] != forms[0]) return false;
  }

  uint64_t elems[3] = {0, 0, 0};
  for (size_t i = 0; i < members.size(); ++i)
    elems[int(forms[i])] += uint64_t(members[i].t->shape[0]) * uint64_t(K0);
  // stack_majority: packed blocks before NVFP4 before dense floats on a tie.
  const WeightForm major =
      elems[int(WeightForm::kBlocks)] >= std::max(elems[int(WeightForm::kFp4)], elems[int(WeightForm::kDense)])
          ? WeightForm::kBlocks
          : elems[int(WeightForm::kFp4)] >= elems[int(WeightForm::kDense)] ? WeightForm::kFp4
                                                                           : WeightForm::kDense;

  auto run_label = [&](size_t i, size_t end) {
    if (!explicit_label.empty() && i == 0 && end == members.size()) return explicit_label;
    std::string s = label_prefix;
    for (size_t j = i; j < end; ++j) {
      if (j > i) s += "+";
      s += members[j].tag;
    }
    return s;
  };

  if (major == WeightForm::kBlocks) {
    for (size_t i = 0; i < members.size();) {
      const bool kept = forms[i] == WeightForm::kBlocks;
      size_t end = i + 1;
      while (end < members.size() &&
             (kept ? (forms[end] == WeightForm::kBlocks && members[end].t->dtype == members[i].t->dtype)
                   : forms[end] != WeightForm::kBlocks)) {
        ++end;
      }
      int64_t run_n = 0;
      for (size_t j = i; j < end; ++j) run_n += members[j].t->shape[0];
      if (kept) {
        const std::string lbl = (end - i == 1 && explicit_label.empty()) ? members[i].full_name : run_label(i, end);
        out->push_back({members[i].t->dtype, int(run_n), int(K0), lbl});
      } else if (K0 % 32 == 0) {
        // WeightLoader::lin_stack quantizes non-block members of a block-majority stack to Q8_0.
        out->push_back({FLYX_DT_GGML_Q8_0, int(run_n), int(K0), run_label(i, end)});
      } else {
        for (size_t j = i; j < end; ++j)
          out->push_back({members[j].t->dtype, int(members[j].t->shape[0]), int(K0), members[j].full_name});
      }
      i = end;
    }
    return true;
  }

  if (major == WeightForm::kFp4) {
    if (K0 % 32 != 0) return false;
    int fp4_dtype = FLYX_DT_GGML_NVFP4;
    for (size_t i = 0; i < members.size(); ++i) {
      if (forms[i] == WeightForm::kFp4) {
        fp4_dtype = members[i].t->dtype;
        break;
      }
    }
    out->push_back({fp4_dtype, int(total_n), int(K0), run_label(0, members.size())});
    return true;
  }

  // Dense float stack (BF16 / F16 / F32 -> uploaded as BF16 in WeightLoader; keep uniform dtype if all agree).
  int dense_dtype = members[0].t->dtype;
  for (size_t i = 1; i < members.size(); ++i) {
    if (members[i].t->dtype != dense_dtype) {
      dense_dtype = FLYX_DT_BF16;
      break;
    }
  }
  out->push_back({dense_dtype, int(total_n), int(K0), run_label(0, members.size())});
  return true;
}

enum class LayerStyle { kNone, kGguf, kFlyx, kHf };

// Split a per-layer tensor name into its layer prefix (including trailing '.'), suffix, numeric layer index, and style.
bool split_layer_name(const std::string& name, std::string* prefix, std::string* suffix, int* layer_idx,
                      LayerStyle* style) {
  auto parse_after = [&](size_t start, LayerStyle st) -> bool {
    size_t d = start;
    while (d < name.size() && name[d] >= '0' && name[d] <= '9') ++d;
    if (d == start || d >= name.size() || name[d] != '.') return false;
    int idx = 0;
    for (size_t i = start; i < d; ++i) {
      if (idx > (INT_MAX - 9) / 10) return false;
      idx = idx * 10 + (name[i] - '0');
    }
    *prefix = name.substr(0, d + 1);
    *suffix = name.substr(d + 1);
    *layer_idx = idx;
    *style = st;
    return !suffix->empty();
  };

  // .flyx canonical prefixes: target.L<i>., draft.L<i>., mtp.L<i>.
  for (const char* p : {"target.L", "draft.L", "mtp.L"}) {
    const std::string_view pv(p);
    if (starts_with(name, pv) && parse_after(pv.size(), LayerStyle::kFlyx)) return true;
  }
  // GGUF layer prefixes: blk.<i>., v.blk.<i>., etc.
  for (size_t pos = 0; (pos = name.find("blk.", pos)) != std::string::npos; pos += 4) {
    if ((pos == 0 || name[pos - 1] == '.') && parse_after(pos + 4, LayerStyle::kGguf)) return true;
  }
  // Hugging Face / safetensors drafter layer prefixes: layers.<i>., model.layers.<i>., etc.
  for (size_t pos = 0; (pos = name.find("layers.", pos)) != std::string::npos; pos += 7) {
    if ((pos == 0 || name[pos - 1] == '.') && parse_after(pos + 7, LayerStyle::kHf)) return true;
  }
  return false;
}

bool is_non_gemm_2d(const std::string& name, bool own_head, bool drafter_only) {
  if (ends_with(name, ".scale") || ends_with(name, ".bias")) return true;
  if ((own_head || drafter_only) &&
      (starts_with(name, "token_embd") || name == "target.embed" || starts_with(name, "embed_tokens") ||
       starts_with(name, "model.embed_tokens"))) {
    return true;
  }
  if (starts_with(name, "per_layer_token_embd") || name == "target.per_layer.table") return true;
  static constexpr const char* kExactSkip[] = {
      "selector_predecessor.weight", "selector_successor.weight", "draft.sel.pred",
      "draft.sel.succ",              "draft.bridge.codebook",     "mask_embd.weight",
  };
  for (const char* s : kExactSkip)
    if (name == s) return true;
  static constexpr const char* kSuffixSkip[] = {
      "markov_w1.weight",     "ssm_conv1d.weight",
      ".gdn.conv",            "attn_k_conv.weight", "attn_v_conv.weight",   "attn_post_conv.weight",
      "ffn_post_conv.weight", "attn_q_clip.weight", "attn_rel_clip.weight", "attn_rel_bias.weight",
      "ffn_gate_inp_shexp.weight",
  };
  for (const char* s : kSuffixSkip)
    if (ends_with(name, s)) return true;
  return false;
}

bool is_dflash_ctx_drafter(const ModelFile::Contents& c) {
  if (c.arch == "dflash") {
    const bool markov = c.header.is_object() && c.header.contains("gguf") && c.header["gguf"].is_object() &&
                        c.header["gguf"].value("dflash.has_markov_context", false);
    return !markov;
  }
  if (c.header.is_object() && c.header.contains("draft") && c.header["draft"].is_object()) {
    const std::string kind = c.header["draft"].value("kind", "");
    return kind == "dflash2" || kind == "dflash" || kind == "dspine";
  }
  return false;
}

// A block drafter with its own config.json as the engine reads it: its canonical config and "draft.*" tensors.
ModelFile::Contents canonical_drafter(const ModelFile::Contents& published) {
  models::drafters::DirectoryDraft d = models::drafters::directory_draft(published);
  ModelFile::Contents c;
  c.header = {{"kind", "drafter"}, {"draft", std::move(d.config)}};
  for (const auto& [name, view] : d.tensors) {
    c.index[name] = c.tensors.size();
    c.names.push_back(name);
    c.tensors.push_back(view);
  }
  return c;
}

void contents_matrices(const ModelFile::Contents& contents, std::vector<FileMatrix>* out) {
  ModelFile::Contents canonical;
  const ModelFile::Contents* c = &contents;
  if (!c->directory_config.is_null() && c->header["draft"]["kind"] != "gemma4_mtp")  // which reads its own names
    c = &(canonical = canonical_drafter(contents));

  // The embedding's rows are read, not multiplied, unless it is the head too (no output head tensor).
  const bool own_head = find_tensor(*c, "output.weight") != nullptr || find_tensor(*c, "target.lm_head") != nullptr ||
                        find_tensor(*c, "lm_head.weight") != nullptr;
  const bool drafter_only =
      c->arch == "dflash" || (c->header.is_object() && c->header.value("kind", "") == "drafter");

  // Collect per-layer prefixes in file order so every stack is emitted deterministically.
  struct LayerInfo {
    std::string prefix;
    int index = 0;
    LayerStyle style = LayerStyle::kNone;
  };
  std::vector<LayerInfo> layers;
  std::set<std::string> seen_layers;
  for (const std::string& name : c->names) {
    const flyx_tensor_view* t = find_tensor(*c, name);
    if (!t || t->ndim != 2 || t->shape[0] <= 0 || t->shape[1] <= 0 || is_non_gemm_2d(name, own_head, drafter_only))
      continue;
    std::string pfx, suf;
    int idx = 0;
    LayerStyle st = LayerStyle::kNone;
    if (split_layer_name(name, &pfx, &suf, &idx, &st) && seen_layers.insert(pfx).second)
      layers.push_back({pfx, idx, st});
  }

  std::set<std::string> consumed;
  auto lookup_2d = [&](const std::string& name) -> const flyx_tensor_view* {
    if (consumed.count(name) || is_non_gemm_2d(name, own_head, drafter_only)) return nullptr;
    const flyx_tensor_view* t = find_tensor(*c, name);
    return (t && t->ndim == 2 && t->shape[0] > 0 && t->shape[1] > 0) ? t : nullptr;
  };

  auto try_stack = [&](const std::string& layer_pfx, const std::string& group_pfx,
                       const std::vector<std::pair<std::string, std::string>>& specs, bool require_compatible) {
    std::vector<StackMember> ms;
    for (const auto& [suf, tag] : specs) {
      const std::string full = layer_pfx + suf;
      if (const flyx_tensor_view* t = lookup_2d(full)) ms.push_back({full, tag, t});
    }
    if (emit_stack(ms, require_compatible, layer_pfx + group_pfx, "", out)) {
      for (const StackMember& m : ms) consumed.insert(m.full_name);
    }
  };

  // 1. Per-layer engine stacks (mirrors backends/cuda/loader/bind.cpp and backends/common/target_stacks.h).
  for (const LayerInfo& li : layers) {
    const std::string& p = li.prefix;
    if (li.style == LayerStyle::kGguf) {
      if (lookup_2d(p + "attn_qkv.weight") || lookup_2d(p + "attn_qkv_gate.weight")) {
        // GDN in-projection: qkv | z (attn_gate) | beta | alpha (or pre-merged qkv_gate / beta_alpha).
        std::vector<std::pair<std::string, std::string>> specs;
        if (lookup_2d(p + "attn_qkv.weight")) specs.push_back({"attn_qkv.weight", "qkv"});
        else specs.push_back({"attn_qkv_gate.weight", "qkv_gate"});
        if (lookup_2d(p + "attn_gate.weight")) specs.push_back({"attn_gate.weight", "z"});
        if (lookup_2d(p + "ssm_beta.weight")) specs.push_back({"ssm_beta.weight", "b"});
        else if (lookup_2d(p + "ssm_beta_alpha.weight")) specs.push_back({"ssm_beta_alpha.weight", "ba"});
        if (lookup_2d(p + "ssm_alpha.weight")) specs.push_back({"ssm_alpha.weight", "a"});
        try_stack(p, "gdn_", specs, /*require_compatible=*/false);
      } else if (lookup_2d(p + "attn_q.weight") && lookup_2d(p + "attn_rel.weight")) {
        // Relative attention (e.g., Inkling-2): q | gate | rel stacked when compatible; k and v remain separate.
        try_stack(p, "attn_",
                  {{"attn_q.weight", "q"}, {"attn_gate.weight", "gate"}, {"attn_rel.weight", "rel"}},
                  /*require_compatible=*/true);
      } else if (lookup_2d(p + "attn_q.weight")) {
        // Standard attention: q | [k] | [v] | [separate gate].
        try_stack(p, "attn_",
                  {{"attn_q.weight", "q"},
                   {"attn_k.weight", "k"},
                   {"attn_v.weight", "v"},
                   {"attn_gate.weight", "gate"}},
                  /*require_compatible=*/false);
      }
      try_stack(p, "ffn_", {{"ffn_gate.weight", "gate"}, {"ffn_up.weight", "up"}}, /*require_compatible=*/false);
      try_stack(p, "ffn_shexp_", {{"ffn_gate_shexp.weight", "gate"}, {"ffn_up_shexp.weight", "up"}},
                /*require_compatible=*/false);
      try_stack(p, "indexer_", {{"indexer.q_proj.weight", "q"}, {"indexer.k_proj.weight", "k"}},
                /*require_compatible=*/false);
      try_stack(p, "attn_ctx_", {{"attn_k_ctx.weight", "k"}, {"attn_v_ctx.weight", "v"}}, /*require_compatible=*/true);
      try_stack(p, "hc_attn_", {{"hc_attn_down.weight", "down"}, {"hc_attn_inject.weight", "inject"}},
                /*require_compatible=*/true);
      try_stack(p, "hc_ffn_", {{"hc_ffn_down.weight", "down"}, {"hc_ffn_inject.weight", "inject"}},
                /*require_compatible=*/true);
      for (const char* ctrl : {"loop_q_ctrl", "loop_k_ctrl", "loop_v_ctrl", "loop_ffn_ctrl"}) {
        const std::string cstr(ctrl);
        try_stack(p, cstr + "_", {{cstr + "_gain.weight", "gain"}, {cstr + "_forget.weight", "forget"}},
                  /*require_compatible=*/true);
      }
    } else if (li.style == LayerStyle::kFlyx) {
      if (lookup_2d(p + "gdn.qkv")) {
        try_stack(p, "gdn.", {{"gdn.qkv", "qkv"}, {"gdn.z", "z"}, {"gdn.b", "b"}, {"gdn.a", "a"}},
                  /*require_compatible=*/false);
      }
      if (lookup_2d(p + "attn.q")) {
        try_stack(p, "attn.", {{"attn.q", "q"}, {"attn.k", "k"}, {"attn.v", "v"}, {"attn.gate", "gate"}},
                  /*require_compatible=*/false);
      }
      try_stack(p, "mlp.", {{"mlp.gate", "gate"}, {"mlp.up", "up"}}, /*require_compatible=*/false);
    } else if (li.style == LayerStyle::kHf) {
      if (lookup_2d(p + "self_attn.q_proj.weight")) {
        try_stack(p, "attn_",
                  {{"self_attn.q_proj.weight", "q"},
                   {"self_attn.k_proj.weight", "k"},
                   {"self_attn.v_proj.weight", "v"},
                   {"self_attn.gate_proj.weight", "gate"}},
                  /*require_compatible=*/false);
      }
      try_stack(p, "mlp_", {{"mlp.gate_proj.weight", "gate"}, {"mlp.up_proj.weight", "up"}},
                /*require_compatible=*/false);
    }
  }

  // 2. DFlash2 / DFlash / DSpine cross-layer context k|v GEMM (bind_drafters.cpp block_common: every draft layer's k and v
  // stacked into one projection, executed in addition to each layer's own q|k|v).
  if (is_dflash_ctx_drafter(*c)) {
    std::vector<const LayerInfo*> draft_layers;
    for (const LayerInfo& li : layers) {
      if (li.style == LayerStyle::kGguf && starts_with(li.prefix, "blk.")) draft_layers.push_back(&li);
      else if (li.style == LayerStyle::kFlyx && starts_with(li.prefix, "draft.L")) draft_layers.push_back(&li);
    }
    std::sort(draft_layers.begin(), draft_layers.end(),
              [](const LayerInfo* a, const LayerInfo* b) { return a->index < b->index; });
    std::vector<StackMember> ctx_ms;
    for (const LayerInfo* li : draft_layers) {
      const std::string k_suf = li->style == LayerStyle::kGguf ? "attn_k.weight" : "attn.k";
      const std::string v_suf = li->style == LayerStyle::kGguf ? "attn_v.weight" : "attn.v";
      const std::string kn = li->prefix + k_suf, vn = li->prefix + v_suf;
      const flyx_tensor_view* tk = find_tensor(*c, kn);
      const flyx_tensor_view* tv = find_tensor(*c, vn);
      if (tk && tv && tk->ndim == 2 && tv->ndim == 2 && tk->shape[0] > 0 && tv->shape[0] > 0) {
        ctx_ms.push_back({kn, "L" + std::to_string(li->index) + "_k", tk});
        ctx_ms.push_back({vn, "L" + std::to_string(li->index) + "_v", tv});
      }
    }
    (void)emit_stack(ctx_ms, /*require_compatible=*/false, "dflash_ctx_", "dflash_ctx_kv", out);
  }

  // 3. Remaining unstacked 2-D GEMM matrices in file order.
  for (const std::string& name : c->names) {
    if (consumed.count(name) || is_non_gemm_2d(name, own_head, drafter_only)) continue;
    const flyx_tensor_view* t = find_tensor(*c, name);
    if (!t || t->ndim != 2 || t->shape[0] <= 0 || t->shape[1] <= 0 || t->shape[0] > INT_MAX || t->shape[1] > INT_MAX)
      continue;
    out->push_back({t->dtype, int(t->shape[0]), int(t->shape[1]), name});
  }
}

}  // namespace

bool file_matrices(const std::string& path, std::vector<FileMatrix>* out, std::string* err) {
  ModelFile file;
  const ModelFile::Contents* c = nullptr;
  if (!open_contents(path, &file, &c, err)) return false;
  try {
    contents_matrices(*c, out);
    for (int i = 0; i < file.bundled(); ++i)
      if (file.companion_role(i) == ModelFile::CompanionRole::Drafter) contents_matrices(file.companion(i), out);
  } catch (const std::exception& e) {  // a drafter whose config or tensors its reader refuses
    return *err = path + ": " + e.what(), false;
  }
  return true;
}

bool file_experts(const std::string& path, std::vector<FileExperts>* out, std::string* err) {
  ModelFile file;
  const ModelFile::Contents* c = nullptr;
  if (!open_contents(path, &file, &c, err)) return false;
  const std::string fused = "ffn_gate_up_exps.weight", gate = "ffn_gate_exps.weight", up = "ffn_up_exps.weight";
  const std::string key = c->arch + ".expert_used_count";
  for (const std::string& name : c->names) {
    const flyx_tensor_view* t = find_tensor(*c, name);
    if (!t || t->ndim != 3) continue;
    // gate and up apart (gpt-oss's): the pair as the engine stacks them, an expert's gate rows then its up rows
    int rows_per = 1;
    if (ends_with(name, gate)) {
      const flyx_tensor_view* u = find_tensor(*c, name.substr(0, name.size() - gate.size()) + up);
      if (!u || u->dtype != t->dtype || u->ndim != 3 || u->shape[0] != t->shape[0] || u->shape[1] != t->shape[1] ||
          u->shape[2] != t->shape[2]) {
        *err = name + " without an up matrix of its shape";
        return false;
      }
      rows_per = 2;
    } else if (!ends_with(name, fused)) {
      continue;
    }
    const nlohmann::json& h = c->header;
    if (!h.contains("gguf") || !h.at("gguf").contains(key) || !h.at("gguf").at(key).is_number_integer()) {
      *err = "expert matrices without " + key;
      return false;
    }
    const int n_experts = int(t->shape[0]), N = rows_per * int(t->shape[1]), K = int(t->shape[2]);
    const int top_k = h.at("gguf").at(key).get<int>();
    const int blk = flyx_block_values(t->dtype);
    if (n_experts <= 0 || top_k <= 0 || top_k > n_experts || N <= 0 || (N & 1) != 0 || K <= 0 ||
        (blk > 0 && K % blk != 0)) {
      *err = "invalid expert matrix " + name + " (" + std::to_string(n_experts) + "x" + std::to_string(N) + "x" +
             std::to_string(K) + ", top_k=" + std::to_string(top_k) + ")";
      return false;
    }
    out->push_back({t->dtype, n_experts, N, K, top_k});
  }
  return true;
}

bool parse_gemm_shape_arg(const std::string& arg, int default_fmt, int* fmt, int* N, int* K, std::string* err) {
  err->clear();
  std::string_view rest = arg;
  int f = default_fmt;
  bool prefixed = false;
  auto match_prefix = [&](std::string_view p, int val) -> bool {
    if (rest.size() < p.size()) return false;
    for (size_t i = 0; i < p.size(); ++i)
      if (std::tolower(static_cast<unsigned char>(rest[i])) != p[i]) return false;
    rest.remove_prefix(p.size());
    f = val;
    prefixed = true;
    return true;
  };
  (void)(match_prefix("nvfp4:", 1) || match_prefix("bf16:", 0));

  const size_t x = rest.find('x');
  auto parse_pos = [](std::string_view sv, int* out) -> bool {
    if (sv.empty()) return false;
    int64_t v = 0;
    for (char ch : sv) {
      if (ch < '0' || ch > '9') return false;
      if (v > (INT_MAX - 9) / 10) return false;
      v = v * 10 + (ch - '0');
    }
    if (v <= 0) return false;
    *out = int(v);
    return true;
  };
  int n = 0, k = 0;
  if (x == std::string_view::npos || !parse_pos(rest.substr(0, x), &n) || !parse_pos(rest.substr(x + 1), &k)) {
    if (prefixed) {
      *err = arg + ": expected [bf16:|nvfp4:]NxK with positive integers";
      return true;
    }
    return false;
  }
  const int mult = f == 1 ? 64 : 32;
  if (k % mult != 0) {
    *err = arg + (f == 1 ? ": NVFP4 K must be a multiple of 64" : ": K must be a multiple of 32");
    return true;
  }
  *fmt = f;
  *N = n;
  *K = k;
  return true;
}

std::string matrix_role_label(const std::string& name) {
  std::string pfx, suf;
  int idx = 0;
  LayerStyle st = LayerStyle::kNone;
  std::string out = split_layer_name(name, &pfx, &suf, &idx, &st) ? suf : name;
  if (ends_with(out, ".weight")) out.resize(out.size() - 7);
  return out;
}

}  // namespace flyx::bench
