// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/model.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "core/interfaces/options.h"
#include "models/gemma4/gemma4.h"
#include "models/gguf.h"
#include "models/gpt_oss/gpt_oss.h"
#include "models/nemotron_h/nemotron_h.h"
#include "models/inkling2/inkling2.h"
#include "models/llama/llama.h"
#include "models/muse_glimmer/muse_glimmer.h"
#include "models/nemochonk/nemochonk.h"
#include "models/qwen35/qwen35.h"
#include "models/qwen4exp/qwen4exp.h"

namespace flyx::models {

namespace {
// Structural properties of a drafter kind; policy functions (draft_widths, drafter_stop, block_drafts) decide from
// these traits plus target properties (verify_scales_with_width) rather than per-drafter branches.
struct DrafterTraits {
  bool sequential;        // drafts one token per step; stopping early saves both draft and verify work
  bool block;             // a parallel block drafter (models/drafters/registry.h)
  bool tapped;            // drafts from the target's taps in the registry's slot without being a block (EAGLE-4)
  bool trees_by_default;  // its trees beside its chains pay on attention-only targets (drafts_trees_by_default)
  bool trees_beside_recurrence;  // ... on a gated delta net's too, whose tree recurrence a tree's rows run
  bool widest_trees;      // its trees are of FLYX_MAX_ROWS - 1 drafts only (EAGLE-4's: its chain and the branches)
  // How its adaptive rounds stop (flyx_program::stop_mode; drafter_stop says where they pay):
  // - FLYX_STOP_STEP: a step a draft, each a pass of a layer (MTP, EAGLE-4), and what is drafted is verified.  With
  //   earlier checkpoints allowed Qwen3.8-27B's MTP rounds gave up drafts that paid (RTX 5070 Ti, 24 chat prompts of
  //   256 tokens: 3.06 -> 2.99 tokens a round, 144.4 -> 142.4 tok/s), the checkpoints' costs counting as saved the
  //   draft steps a stop has paid.
  // - FLYX_STOP_STEP_EARLIER: a block drafted at once whose drafts a small head then refines one at a time (DSpark): a
  //   step costs little beside the verify row its draft adds, so a round that stops may verify fewer drafts than it
  //   has.
  // - FLYX_STOP_BLOCK: a block drafted in one pass (DFlash2, DFlash, DSpine): the stop chooses how much of it to
  //   verify, none of it included (its first checkpoint 0).
  flyx_stop_mode stop;
};

// Every drafter kind: the --drafter mode naming it (its word: interfaces::kDrafterModes), its name in messages, its
// traits.
struct DrafterInfo {
  Drafter kind;
  interfaces::DrafterMode mode;
  const char* title;
  DrafterTraits traits;
};
constexpr DrafterInfo kDrafters[] = {
    {Drafter::kMtp, interfaces::DrafterMode::kMtp, "MTP", {.sequential = true, .stop = FLYX_STOP_STEP}},
    {Drafter::kDFlash2, interfaces::DrafterMode::kDFlash2, "DFlash2",
     {.block = true, .trees_by_default = true, .stop = FLYX_STOP_BLOCK}},
    {Drafter::kDFlash, interfaces::DrafterMode::kDFlash, "DFlash", {.block = true, .stop = FLYX_STOP_BLOCK}},
    {Drafter::kDSpark, interfaces::DrafterMode::kDSpark, "DSpark",
     {.block = true, .trees_by_default = true, .stop = FLYX_STOP_STEP_EARLIER}},
    {Drafter::kDSpine, interfaces::DrafterMode::kDSpine, "DSpine", {.block = true, .stop = FLYX_STOP_BLOCK}},
    {Drafter::kEagle4, interfaces::DrafterMode::kEagle4, "EAGLE-4",
     {.sequential = true,
      .tapped = true,
      .trees_by_default = true,
      .trees_beside_recurrence = true,
      .widest_trees = true,
      .stop = FLYX_STOP_STEP}},
};

const DrafterInfo* info(Drafter d) {
  for (const DrafterInfo& i : kDrafters)
    if (i.kind == d) return &i;
  return nullptr;
}

DrafterTraits drafter_traits(Drafter d) {
  const DrafterInfo* i = info(d);
  return i ? i->traits : DrafterTraits{};
}

// The kind a --drafter mode names (kNone: auto, all, none).
Drafter drafter_of(interfaces::DrafterMode m) {
  for (const DrafterInfo& i : kDrafters)
    if (i.mode == m) return i.kind;
  return Drafter::kNone;
}
}  // namespace

const char* drafter_name(Drafter d) {
  const DrafterInfo* i = info(d);
  return i ? interfaces::drafter_mode_word(i->mode) : "none";
}

const char* drafter_title(Drafter d) {
  const DrafterInfo* i = info(d);
  return i ? i->title : "no";
}

Drafter drafter_named(std::string_view name) {
  interfaces::DrafterMode m = interfaces::DrafterMode::kAuto;
  return interfaces::parse_drafter_mode(name, &m) ? drafter_of(m) : Drafter::kNone;
}

bool is_tapped_drafter(Drafter d) { return drafter_traits(d).block || drafter_traits(d).tapped; }
bool drafts_trees_by_default(Drafter d, bool recurrent) {
  const DrafterTraits& t = drafter_traits(d);
  return t.trees_by_default && (!recurrent || t.trees_beside_recurrence);
}

bool target_drafts_trees_by_default(const std::vector<flyx_block>& blocks, const std::vector<Drafter>& drafters) {
  bool recurrent = false;
  for (const flyx_block& b : blocks) {
    if (b.kind == FLYX_BLOCK_REL_ATTN || (b.kind == FLYX_BLOCK_MOE && b.moe.sconv >= 0)) return false;
    recurrent = recurrent || b.kind == FLYX_BLOCK_GDN;
  }
  return std::any_of(drafters.begin(), drafters.end(),
                     [recurrent](Drafter d) { return drafts_trees_by_default(d, recurrent); });
}

namespace {
// The widths short of `widest` a block drafter's adaptive round stops at by its block (FLYX_STOP_BLOCK), on a target
// whose verify cost climbs with width: 1, 2, 3, 5 and 7 (one or two drafts often pay on a sparse MoE where three do
// not), then 4 and 6 while its stop's checkpoints (0, these and `widest`) fit FLYX_MAX_STOP_BUCKETS.  Each verified
// row costs its own experts, so a stop between 3 and 5 or 5 and 7 drafts verifies the drafts its confidence says pay
// and no row more (Qwen4-35B-A3B NVFP4 at 260K tokens on an RTX 5090: rounds of 3 to 7 drafts 5.29, 5.80, 6.06, 6.31
// and 6.57 ms).
std::vector<int> block_stop_ladder(int widest) {
  std::vector<int> ladder;
  for (int k : {1, 2, 3, 5, 7})
    if (k < widest) ladder.push_back(k);
  for (int k : {4, 6})
    if (k < widest && int(ladder.size()) + 2 < FLYX_MAX_STOP_BUCKETS) ladder.push_back(k);
  std::sort(ladder.begin(), ladder.end());
  return ladder;
}
}  // namespace

// Width ladder, driven by drafter traits + target structure (drafter_stop: the checkpoints of its adaptive rounds):
// - Sequential drafters (MTP, EAGLE-4): tensor-core aligned 1, 3, 5, 7, ..., max_drafts (<= 15).
// - Parallel block drafters: {1, 2, 3, 5, 7} when target verify cost scales steeply with width (e.g. sparse MoE, where
//   each draft row reads its own experts: one or two drafts often pay where three do not), those whose adaptive
//   rounds stop by the block 4 and 6 as well (block_stop_ladder); {3, 7} on dense targets; plus FLYX_MAX_ROWS - 1 when
//   its block stretches past max_drafts (DrafterReach::stretch).
std::vector<int> drafter_widths(Drafter d, DrafterReach reach, bool verify_scales_with_width) {
  if (reach.max_drafts <= 0) return {};
  const DrafterTraits tr = drafter_traits(d);
  const int widest = reach.stretch ? reach.max_drafts : std::min(FLYX_MAX_ROWS - 1, reach.max_drafts);
  const std::vector<int> ladder = tr.sequential                   ? std::vector<int>{1, 3, 5, 7}
                                  : !verify_scales_with_width     ? std::vector<int>{3, 7}
                                  : tr.stop == FLYX_STOP_BLOCK    ? block_stop_ladder(widest)
                                                                  : std::vector<int>{1, 2, 3, 5, 7};
  std::vector<int> widths;
  for (int k : ladder)
    if (k < widest) widths.push_back(k);
  widths.push_back(widest);
  if (reach.stretch && widest < FLYX_MAX_ROWS - 1) widths.push_back(FLYX_MAX_ROWS - 1);
  return widths;
}

std::vector<int> Model::draft_widths(int d) const {
  const DrafterBlock& b = drafters_.at(size_t(d));
  return drafter_widths(b.kind, {b.max_drafts, b.stretch}, verify_scales_with_width_);
}

DrafterStop drafter_stop(Drafter d, const std::vector<int>& widths, int max_drafts, bool verify_scales_with_width) {
  const flyx_stop_mode mode = drafter_traits(d).stop;
  // Intra-round GPU confidence stopping (stop_decide_step / stop_decide_block) pays whenever cutting verify width
  // saves substantial work:
  // - step drafters (FLYX_STOP_STEP) save both remaining draft steps and verify rows, on any target;
  // - targets with steep verify-cost scaling (e.g. sparse MoE active-expert fan-out) benefit on any drafter.
  // Dense targets paired with block drafters have nearly flat verify cost across widths (RTX PRO 6000, QUASAR NVFP4
  // 27B + DFlash2: adaptive 425-439 vs fixed 443-494 tok/s on code) and avoid extra verify subgraphs in VRAM; DSpark's
  // refinement steps cost little beside a verify row, so the same holds for it.
  if (mode == FLYX_STOP_NONE || max_drafts <= 0) return {};
  if (mode != FLYX_STOP_STEP && !verify_scales_with_width) return {};
  // Keep a drafter's adaptive graph within its trained block (max_drafts); stretching every adaptive round past the
  // trained block degrades bidirectional draft quality and adds draft/verify work (stretched widths stay in
  // draft_widths for explicit --width or widened high-acceptance runs).
  int widest = 0;
  for (int w : widths)
    if (w <= max_drafts) widest = std::max(widest, w);
  // Of its widths up to the widest: a step drafter's tensor-core aligned 1, 3, 5, 7; a block drafter's
  // block_stop_ladder, after 0: its block is drafted before the stop, which may verify none of it where its confidence
  // says none pays.
  const std::vector<int> ladder = mode == FLYX_STOP_BLOCK ? block_stop_ladder(widest) : std::vector<int>{1, 3, 5, 7};
  DrafterStop out{mode, {}};
  if (mode == FLYX_STOP_BLOCK) out.checkpoints.push_back(0);
  for (int w : widths)
    if (w > 0 && w <= widest && (w == widest || std::find(ladder.begin(), ladder.end(), w) != ladder.end()))
      out.checkpoints.push_back(w);
  if (out.checkpoints.size() < 2 || out.checkpoints.size() > size_t(FLYX_MAX_STOP_BUCKETS)) return {};
  return out;
}

DrafterStop Model::stop(int d) const {
  const DrafterBlock& b = drafters_.at(size_t(d));
  return drafter_stop(b.kind, draft_widths(d), b.max_drafts, verify_scales_with_width_);
}

bool Model::drafts_sequentially(int d) const { return drafter_traits(drafters_.at(size_t(d)).kind).sequential; }

int Model::block_drafts(int d) const {
  const DrafterBlock& b = drafters_.at(size_t(d));
  return drafter_traits(b.kind).sequential ? std::min(FLYX_SEQUENTIAL_TRUNK, b.max_drafts) : b.max_drafts;
}

bool Model::widest_trees(int d) const { return drafter_traits(drafters_.at(size_t(d)).kind).widest_trees; }

std::vector<std::string> Model::drafter_fallbacks() const {
  std::vector<std::string> modes;
  bool tapped = false;
  for (const auto& d : drafters_) {
    if (tables_.blocks[size_t(d.block)].kind == FLYX_BLOCK_DSPARK) {
      if (drafters_.size() > 1) modes.emplace_back(models::drafter_name(d.kind));
    } else if (is_tapped_drafter(d.kind)) {
      tapped = true;
    }
  }
  if (tapped || drafters_.size() > 1) modes.emplace_back(models::drafter_name(Drafter::kMtp));
  for (const Drafter d : passed_over_) modes.emplace_back(models::drafter_name(d));
  return modes;
}

void Model::add_drafter(Drafter kind, int block, DrafterReach reach) {
  drafters_.push_back({kind, block, reach.max_drafts, reach.stretch});
  drafter_names_.clear();
  for (const DrafterBlock& d : drafters_)
    drafter_names_ += (drafter_names_.empty() ? "" : "+") + std::string(models::drafter_name(d.kind));
}

bool choose_drafters(const ModelOptions& o, const DrafterSources& has, std::vector<Drafter>* out, std::string* err,
                     std::vector<Drafter>* passed_over) {
  out->clear();
  if (passed_over) passed_over->clear();
  interfaces::DrafterMode mode = interfaces::DrafterMode::kAuto;
  if (!interfaces::parse_drafter_mode(o.drafter, &mode))
    return *err = "unknown drafter '" + o.drafter + "' (" + interfaces::drafter_mode_words() + ")", false;
  if (!o.speculative || mode == interfaces::DrafterMode::kNone) return true;
  bool mtp = false, block = false, dspark_gguf = false;
  const bool has_block = has.block != Drafter::kNone;
  switch (mode) {
    case interfaces::DrafterMode::kMtp:
      if (!has.mtp) return *err = "the model file has no MTP layer", false;
      mtp = true;
      break;
    case interfaces::DrafterMode::kAll:
      mtp = has.mtp;
      block = has_block;
      dspark_gguf = has.dspark_gguf;
      break;
    case interfaces::DrafterMode::kAuto: {
      // Every drafter given in a file of its own; of the model file's own, the MTP layer if it has one, else its block
      // drafter (MTP was measured faster on the 4B than DFlash2, 462 against 341 tok/s: a file with both keeps it until
      // choosing between them every round is measured there).
      const bool own_mtp = has.mtp && !has.mtp_beside, own_block = has_block && !has.block_beside;
      mtp = has.mtp_beside || own_mtp;
      block = has.block_beside || (own_block && !own_mtp);
      dspark_gguf = has.dspark_gguf;  // always a file of its own
      break;
    }
    case interfaces::DrafterMode::kNone: break;
    default: {  // a drafter of the target's taps of the kind named (DFlash2's block, DSpine's, EAGLE-4), or
                // llama.cpp's DSpark GGUF
      const Drafter want = drafter_of(mode);
      block = has.block == want;
      dspark_gguf = want == Drafter::kDSpark && has.dspark_gguf;
      if (!block && !dspark_gguf)
        return *err = std::string("the model file has no ") + drafter_title(want) + " drafter", false;
      break;
    }
  }
  // EAGLE-4 and llama.cpp's DSpark GGUF keep per-position state in the one ring a sequence has, where an MTP layer
  // keeps the target's hidden: a model drafts with one of them, the companion when both are there (auto, all).  Of
  // the two companions none was measured against the other here: the caller names one.
  if (block && has.block == Drafter::kEagle4 && dspark_gguf)
    return *err = "EAGLE-4 and llama.cpp's DSpark GGUF each keep a sequence's one hidden ring: name one drafter "
                  "(eagle4 or dspark)",
           false;
  if ((block && has.block == Drafter::kEagle4) || dspark_gguf) mtp = false;
  if (mtp) out->push_back(Drafter::kMtp);
  if (block) out->push_back(has.block);  // its drafter of the target's taps
  if (dspark_gguf) out->push_back(Drafter::kDSpark);
  // The model file's own drafter of the target's taps where AUTO keeps its MTP layer instead: the load tries it where
  // the MTP layer does not fit (Model::drafter_fallbacks).
  if (passed_over && mode == interfaces::DrafterMode::kAuto && mtp && !block && has_block && !has.block_beside)
    passed_over->push_back(has.block);
  return true;
}

std::string declared_activations(const ModelFile& file) {
  const auto& h = file.header();
  if (!h.is_object() || !h.contains("quant") || !h.at("quant").is_object()) return "";
  const auto& q = h.at("quant");
  return q.contains("activations") && q.at("activations").is_string() ? q.at("activations").get<std::string>() : "";
}

bool is_lora_companion(const ModelFile& file, int i) {
  return file.companion_role(i) == ModelFile::CompanionRole::Lora;
}

CompanionLora find_lora(const ModelFile& file, const std::set<std::string>& linears, int layers) {
  CompanionLora l;
  for (int i = 0; i < file.companions(); ++i) {
    if (!is_lora_companion(file, i)) continue;
    if (l) throw std::runtime_error("more than one LoRA adapter (--lora): one is run");
    const nlohmann::json& d = file.header().at("companions").at(size_t(i)).at("lora");
    l.companion = i;
    l.rank = d.at("rank").get<int>();
    l.scale = d.at("scale").get<float>();
    l.layers = d.at("layers").get<int>();
    l.packed = d.value("packed", false);
    if (d.value("layout", "") != "hf") throw std::runtime_error("lora: an adapter in a row order other than hf's");
    if (d.contains("modules") && !d.at("modules").is_null()) {
      const nlohmann::json& mods = d.at("modules");
      if (!mods.is_object()) throw std::runtime_error("lora: modules must be a JSON object");
      for (auto it = mods.begin(); it != mods.end(); ++it) {
        if (!it.value().is_object()) throw std::runtime_error("lora: module entry must be a JSON object");
        const int r = it.value().at("rank").get<int>();
        const int r8 = it.value().value("rank8", 0);
        const float sc = it.value().at("scale").get<float>();
        if (!l.packed && r8 != 0)
          throw std::runtime_error("lora: module " + it.key() + " has rank8 without packed format");
        if (r < 1 || r8 < 0 || r + r8 > kMaxHeadDim || !std::isfinite(sc) || sc == 0.f)
          throw std::runtime_error("lora: module " + it.key() + " has rank " + std::to_string(r) + ", rank8 " +
                                   std::to_string(r8) + ", scale " + std::to_string(sc) + " (total rank 1 to " +
                                   std::to_string(kMaxHeadDim) + ", a finite scale other than 0)");
        l.modules.emplace(it.key(), CompanionLora::Entry{r, r8, sc});
      }
    }
    const bool global_ok = l.rank >= 1 && l.rank <= kMaxHeadDim && std::isfinite(l.scale) && l.scale != 0.f;
    const bool override_ok = !l.modules.empty() && l.rank >= 0 && l.rank <= kMaxHeadDim && std::isfinite(l.scale);
    if (!global_ok && !override_ok)
      throw std::runtime_error("lora: rank " + std::to_string(l.rank) + ", scale " + std::to_string(l.scale) +
                               " (a rank of 1 to " + std::to_string(kMaxHeadDim) + ", a finite scale other than 0)");
    if (l.layers > layers)
      throw std::runtime_error("lora: adapters on " + std::to_string(l.layers) + " layers, the model has " +
                               std::to_string(layers));
    for (const auto& n : d.at("linears")) {
      const std::string s = n.get<std::string>();
      if (!linears.count(s)) throw std::runtime_error("lora: an adapter on " + s + ", a linear this model does not have");
    }
  }
  return l;
}

flyx_lora Tables::lora(const CompanionLora& l, const std::string& name, std::vector<int64_t> a_shape,
                       std::vector<int64_t> b_shape) {
  if (!l) return flyx_lora{-1, -1, 0, l.scale, -1, -1, 0, 0};
  const std::string c = ModelFile::companion_name(l.companion, name);
  if (!has(c + ".lora_a")) return flyx_lora{-1, -1, 0, l.scale, -1, -1, 0, 0};
  const auto [r, r8, sc] = l.for_linear(name);
  if (r < 1 || r8 < 0 || r + r8 > kMaxHeadDim || !std::isfinite(sc) || sc == 0.f)
    throw std::runtime_error(name + ": invalid adapter rank " + std::to_string(r) + " (rank8 " + std::to_string(r8) +
                             ") or scale " + std::to_string(sc));
  if (l.packed) {
    if (a_shape.size() != 2 || b_shape.size() != 2)
      throw std::runtime_error(name + ": packed LoRA adapters support 2D linears only");
    const int64_t in_dim = a_shape[1], out_dim = b_shape[1];
    const int wa = weight(c + ".lora_a", std::move(a_shape));
    const int wb = weight(c + ".lora_b", std::move(b_shape));
    const int dta = weights[size_t(wa)].t->dtype, dtb = weights[size_t(wb)].t->dtype;
    if (!flyx_dtype_is_lora_packed(dta) || dta != dtb)
      throw std::runtime_error(std::string(weights[size_t(wa)].t->name) +
                               ": packed adapter must use matching FLYX_DT_LORA_Q4_64 or FLYX_DT_LORA_Q8_64");
    int wa8 = -1, wb8 = -1;
    if (r8 > 0) {
      if (dta != FLYX_DT_LORA_Q4_64)
        throw std::runtime_error(name + ": rank8 anchor requires 4-bit primary adapter");
      wa8 = weight(c + ".lora_a8", {r8, in_dim});
      wb8 = weight(c + ".lora_b8", {r8, out_dim});
      if (weights[size_t(wa8)].t->dtype != FLYX_DT_LORA_Q8_64 ||
          weights[size_t(wb8)].t->dtype != FLYX_DT_LORA_Q8_64)
        throw std::runtime_error(name + ": anchor adapter must use FLYX_DT_LORA_Q8_64");
    } else if (has(c + ".lora_a8") || has(c + ".lora_b8")) {
      throw std::runtime_error(name + ": unexpected .lora_a8 / .lora_b8 with rank8 == 0");
    }
    return flyx_lora{wa, wb, r, sc, wa8, wb8, r8, 0};
  }
  const flyx_lora a{weight(c + ".lora_a", std::move(a_shape)), weight(c + ".lora_b", std::move(b_shape)), r, sc,
                    -1, -1, 0, 0};
  for (int w : {a.a, a.b}) {
    const int dt = weights[size_t(w)].t->dtype;
    if (dt != FLYX_DT_BF16 && dt != FLYX_DT_F16 && dt != FLYX_DT_F32)
      throw std::runtime_error(std::string(weights[size_t(w)].t->name) + ": an adapter that is not bf16, f16 or f32");
  }
  return a;
}

void Tables::add_f32(const std::string& name, std::vector<float> values) {
  if (has(name)) throw std::runtime_error(name + ": the model names a tensor of its own that it already has");
  const std::vector<float>& kept = owned_.emplace_back(std::move(values));
  flyx_tensor_view v{};
  v.dtype = FLYX_DT_F32;
  v.ndim = 1;
  v.shape[0] = int64_t(kept.size());
  v.data = kept.data();
  v.nbytes = uint64_t(kept.size()) * sizeof(float);
  add_view(name, v);
}

// llama.cpp's converter writes two matrices that read the same input as one, their rows one after the other
// (ggml-org/llama.cpp#31028, #32102: [a | b] along the output rows), from an unquantized checkpoint: a GDN layer's
// attn_qkv and attn_gate as attn_qkv_gate, ssm_beta and ssm_alpha as ssm_beta_alpha, a dense MLP's ffn_gate and
// ffn_up as ffn_gate_up, and a hyper-connection's down and inject as hc_{attn,ffn}_down_inject.  Here each part is a
// zero-copy view of its rows of the merged matrix under the part's own name (rows are whole blocks in every GGUF type:
// a row range is a byte range), so the blocks read the weights they read from a file with them apart; no tensor is
// rewritten.
namespace {
std::string ggml_scale_key(std::string_view name) {
  constexpr std::string_view kWeight = ".weight";
  if (name.ends_with(kWeight)) name.remove_suffix(kWeight.size());
  return std::string(name) + ".scale";
}
}  // namespace

void Tables::split_merged(const std::string& prefix, const char* merged, const char* first, int64_t first_rows,
                          const char* second, int64_t second_rows) {
  const std::string full = prefix + merged;
  const flyx_tensor_view* m = tensor(full);
  if (!m || !split_.insert(full).second) return;
  if (has(prefix + first) || has(prefix + second))
    throw std::runtime_error(full + ": the file also holds its parts apart");
  // Propagate a per-tensor scalar scale (GGML NVFP4 / F8_E4M3 NAME.scale [1] F32) to each split part so nested
  // splits (e.g. Nemotron-H's ssm_in.weight -> z | conv | dt) and Tables::weight inherit it cleanly.
  const flyx_tensor_view* sc = tensor(prefix + ggml_scale_key(merged));
  if (sc) {
    if (sc->dtype != FLYX_DT_F32 || sc->ndim != 1 || sc->shape[0] != 1)
      throw std::runtime_error(full + ": a merged matrix with a non-scalar scale is not read");
    if (has(prefix + ggml_scale_key(first)) || has(prefix + ggml_scale_key(second)))
      throw std::runtime_error(full + ": the file also holds its parts' scales");
  }
  if (m->ndim != 2 || m->shape[0] != first_rows + second_rows || m->nbytes % uint64_t(m->shape[0]) != 0)
    throw std::runtime_error(full + ": not " + std::to_string(first_rows) + " + " + std::to_string(second_rows) +
                             " rows");
  const uint64_t row_bytes = m->nbytes / uint64_t(m->shape[0]);
  int64_t at = 0;
  for (const auto& [name, rows] : {std::pair{first, first_rows}, std::pair{second, second_rows}}) {
    flyx_tensor_view part = *m;
    part.shape[0] = rows;
    part.data = static_cast<const uint8_t*>(m->data) + uint64_t(at) * row_bytes;
    part.nbytes = uint64_t(rows) * row_bytes;
    part.file_offset = m->file_offset + uint64_t(at) * row_bytes;
    add_view(prefix + name, part);
    if (sc) add_view(prefix + ggml_scale_key(name), *sc);
    at += rows;
  }
}

int Tables::weight(const std::string& name, std::vector<int64_t> shape, const std::string& ggml_scale_name) {
  auto it = index_.find(name);
  if (it != index_.end()) return it->second;
  const flyx_tensor_view* t = tensor(name);
  if (!t) throw std::runtime_error("missing tensor " + name);
  bool same = t->ndim == int32_t(shape.size());
  for (size_t i = 0; same && i < shape.size(); ++i) same = t->shape[i] == shape[i];
  if (!same) {
    std::string have, want;
    for (int i = 0; i < t->ndim; ++i) have += (i ? "x" : "") + std::to_string(t->shape[i]);
    for (size_t i = 0; i < shape.size(); ++i) want += (i ? "x" : "") + std::to_string(shape[i]);
    throw std::runtime_error(name + ": shape " + have + ", the config says " + want);
  }
  flyx_weight w{t, nullptr, nullptr, FLYX_ACT_FORMAT, 0};
  // In passes of more rows GGML block weights take 8-bit inputs, and NVFP4 matrices (ModelOpt's or GGML's) NVFP4 ones
  // where set_activations says (rounded once from float32, as llama.cpp's FP4 ones), bf16 in rounds (finer than its
  // 8 bits).
  const bool fp4 = t->dtype == FLYX_DT_NVFP4 || t->dtype == FLYX_DT_GGML_NVFP4;
  if (flyx_block_values(t->dtype) && !fp4 && !exact_) w.activations = FLYX_ACT_Q8;
  // Asked for, MXFP4 weights (gpt-oss's experts) take bf16 inputs in prefill and rounds, as vLLM gives them, or MXFP8
  // ones, as SGLang does, or MXFP8 in prefill and 8 bits in rounds.
  if (t->dtype == FLYX_DT_GGML_MXFP4 && mxfp4_inputs_ == "bf16") w.activations = FLYX_ACT_BF16;
  if (t->dtype == FLYX_DT_GGML_MXFP4 && mxfp4_inputs_ == "mxfp8") w.activations = FLYX_ACT_MXFP8;
  if (t->dtype == FLYX_DT_GGML_MXFP4 && mxfp4_inputs_ == "mxfp8/q8") w.activations = FLYX_ACT_MXFP8_Q8;
  // A matrix whose K the W4A4 kernels do not take keeps bf16 inputs by default; asked for by name, every one takes
  // NVFP4 ones (its backend refuses what it cannot compute).  3D NVFP4 expert tensors keep FLYX_ACT_FORMAT: their
  // backend's expert kernels say how they round their inputs (the CUDA option moe_nvfp4).
  if (fp4 && t->ndim == 2 &&
      (nvfp4_inputs_ == Nvfp4Inputs::kAll ||
       (nvfp4_inputs_ == Nvfp4Inputs::kByK && t->shape[1] % kNvfp4InputTile == 0)))
    w.activations = FLYX_ACT_NVFP4_BF16;
  if (t->dtype == FLYX_DT_NVFP4) {
    w.scale = file_->tensor(name + ".scale");
    w.scale2 = file_->tensor(name + ".scale2");
    const bool ok_scale = w.scale && w.scale->dtype == FLYX_DT_F8E4M3 && t->ndim == 2 && t->shape[1] % 16 == 0 &&
                          w.scale->ndim == 2 && w.scale->shape[0] == t->shape[0] &&
                          w.scale->shape[1] == t->shape[1] / 16 &&
                          w.scale->nbytes == uint64_t(t->shape[0]) * uint64_t(t->shape[1] / 16);
    const bool ok_scale2 = w.scale2 && w.scale2->dtype == FLYX_DT_F32 && w.scale2->nbytes >= sizeof(float);
    if (!ok_scale || !ok_scale2)
      throw std::runtime_error(name + ": NVFP4 without valid scales");
  } else {
    // A GGUF's NVFP4 and F8_E4M3 matrices carry their scale as NAME.scale (llama.cpp's, float32: [1], ModelOpt's
    // weight_scale_2, about 1e-4; [E] for an expert stack, one an expert); the other GGML types have none unless the
    // model names one.
    std::string scale_name = ggml_scale_name;
    if (scale_name.empty() && (t->dtype == FLYX_DT_GGML_NVFP4 || t->dtype == FLYX_DT_F8E4M3) &&
        (t->ndim == 2 || t->ndim == 3))
      scale_name = ggml_scale_key(name);
    if (const flyx_tensor_view* s2 = scale_name.empty() ? nullptr : tensor(scale_name)) {
      const bool ok_s2 = s2->dtype == FLYX_DT_F32 && s2->ndim == 1 &&
                         (s2->shape[0] == 1 || (t->ndim == 3 && s2->shape[0] == t->shape[0]));
      if (!ok_s2) throw std::runtime_error(scale_name + ": invalid GGML scale tensor");
      // A scale multiplies every value it covers: finite, and a per-tensor NAME.scale positive (a model's own
      // per-expert scales may zero an expert). A matrix without one is read as stored.
      for (int64_t i = 0; i < s2->shape[0]; ++i) {
        float g;
        std::memcpy(&g, static_cast<const uint8_t*>(s2->data) + size_t(i) * sizeof(float), sizeof(float));
        if (!std::isfinite(g) || (ggml_scale_name.empty() && !(g > 0)))
          throw std::runtime_error(scale_name + ": scale " + std::to_string(g) + " is not a positive finite number");
      }
      w.scale2 = s2;
    }
  }
  weights.push_back(w);
  return index_[name] = int(weights.size()) - 1;
}

bool Tables::set_activations(const std::string& how, const std::string& declared, bool fp4_inputs,
                              std::string* err) {
  // PREFILL[/DECODE]: the inputs of prefill passes, then of rounds (the same where left out).  "nvfp4" alone names
  // nvfp4/bf16: NVFP4 inputs are a mode of prefill passes alone, so "nvfp4/nvfp4" is refused.
  const std::string spelled = how == "nvfp4" ? "nvfp4/bf16" : how;
  const size_t slash = spelled.find('/');
  const std::string pre = spelled.substr(0, slash), dec = slash == std::string::npos ? pre : spelled.substr(slash + 1);
  const std::string mode = pre == dec ? pre : pre + "/" + dec;
  if (mode != "" && mode != "exact" && mode != "q8" && mode != "bf16" && mode != "mxfp8" && mode != "mxfp8/q8" &&
      mode != "nvfp4/bf16")
    return *err = "activations: '" + how + "' (PREFILL[/DECODE]: q8, bf16, mxfp8, mxfp8/q8, nvfp4/bf16 or exact)",
           false;
  if (!declared.empty() && declared != "bf16" && declared != "nvfp4")
    return *err = "the file's activations: '" + declared + "' (bf16 or nvfp4)", false;
  exact_ = mode == "exact";
  mxfp4_inputs_ = mode == "bf16" || mode == "mxfp8" || mode == "mxfp8/q8" ? mode : "";
  // A GGUF file may name tensors llama.cpp keeps from FP4 inputs (general.tensor_extra.prec_a4, false for them).
  // They take NVFP4 inputs here as the others do (below); a file whose flags do not name one tensor each is refused
  // whatever the word.
  const auto& h = file_->header();
  if (h.contains("gguf") && h.at("gguf").contains("general.tensor_extra.prec_a4")) {
    const auto& g = h.at("gguf");
    const auto& flags = g.at("general.tensor_extra.prec_a4");
    if (!g.contains("general.tensor_extra.name") || !flags.is_array() ||
        g.at("general.tensor_extra.name").size() != flags.size())
      return *err = "general.tensor_extra.prec_a4: not one flag a named tensor", false;
  }
  // The inputs of 2D NVFP4 weights in passes of more than 16 rows (FLYX_ACT_NVFP4_BF16; bf16 in rounds either way):
  // - Unset: NVFP4 on a device that computes them (the FP4 tensor cores of sm_120a, RTX 50 series), for each matrix
  //   whose K the W4A4 kernels take (kNvfp4InputTile), whatever the file declares (a file converted with bf16 inputs,
  //   a GGUF's prec_a4 flags): the owner's choice (2026-12-19), for the W4A4 prefill's speed there.  A matrix of
  //   another K (a tiny model's 64-wide layers) keeps bf16 inputs (finer), as does every one on any other device
  //   (W4A16: finer than the 8 bits llama.cpp gives them there).
  // - "nvfp4/bf16" (or "nvfp4"): NVFP4 for every one, whatever the file and the device.  A backend that cannot compute
  //   them (no FP4 tensor cores, a K its kernels do not take) refuses the model at open rather than giving bf16 ones
  //   (no silent change of contract).  A model without NVFP4 weights is what it is without the word, as with "exact"
  //   on a bf16 model: a server that switches models keeps it.
  // - Any other word (exact, bf16, q8, mxfp8, mxfp8/q8): bf16 for every one.
  nvfp4_inputs_ = mode == "nvfp4/bf16"         ? Nvfp4Inputs::kAll
                  : mode.empty() && fp4_inputs ? Nvfp4Inputs::kByK
                                               : Nvfp4Inputs::kNone;
  return true;
}

int Tables::state(const flyx_state& s) {
  states.push_back(s);
  return int(states.size()) - 1;
}

int Tables::block(const flyx_block& b) {
  blocks.push_back(b);
  return int(blocks.size()) - 1;
}

int Tables::embed_block(int hidden, int vocab, const NameFn& n) {
  flyx_block e{};
  e.kind = FLYX_BLOCK_EMBED;
  e.embed = {hidden, vocab, weight(n("target.embed"), {vocab, hidden})};
  return block(e);
}

int Tables::head_block(int hidden, int vocab, int embed_block_idx, double norm_offset, double eps, const NameFn& n) {
  flyx_block hb{};
  hb.kind = FLYX_BLOCK_HEAD;
  hb.head.hidden = hidden;
  hb.head.vocab = vocab;
  hb.head.norm = norm(n("target.norm"), hidden, norm_offset, eps);
  // No output matrix: the head is the embedding table.
  hb.head.w = has(n("target.lm_head")) ? weight(n("target.lm_head"), {vocab, hidden}) : at(embed_block_idx).embed.table;
  return block(hb);
}

int Tables::attn_block(const std::string& prefix, const AttnBlockSpec& s, const NameFn& n) {
  const int H = s.hidden, q = s.n_heads * s.head_dim, kv = s.n_kv * s.head_dim;
  // q's weight holds the gate's rows too, except where the gate has a weight of its own ("attn.gate")
  const int q_rows = (s.gate == FLYX_GATE_NONE || s.gate == FLYX_GATE_SEPARATE ? 1 : 2) * q;
  flyx_state st{};
  st.kind = FLYX_STATE_KV;
  st.draft = s.draft;
  st.layers = 1;
  st.n_kv = s.n_kv;
  st.head_dim = s.head_dim;
  st.window = s.window;
  flyx_block b{};
  b.kind = FLYX_BLOCK_ATTN;
  auto& a = b.attn;
  a.hidden = H;
  a.n_heads = s.n_heads;
  a.n_kv = s.n_kv;
  a.head_dim = s.head_dim;
  a.rot_dim = s.rot_dim;
  a.gate = s.gate;
  a.theta = s.theta;
  const bool shared = s.kv_from >= 0;
  if (shared && (s.v_from_k || s.v_norm || s.bias))
    throw std::logic_error("an attention block reading another's K/V with a k or v of its own");
  a.norm = norm(n(prefix + "in_norm"), H, s.norm_offset, s.eps);
  a.q = weight(n(prefix + "attn.q"), {q_rows, H});
  a.gate_w = s.gate == FLYX_GATE_SEPARATE ? weight(n(prefix + "attn.gate"), {q, H}) : -1;
  a.k = shared ? -1 : weight(n(prefix + "attn.k"), {kv, H});
  a.v = shared || s.v_from_k ? -1 : weight(n(prefix + "attn.v"), {kv, H});
  a.o = weight(n(prefix + "attn.o"), {H, q});
  a.q_norm = a.k_norm = flyx_norm{-1, 0, 0.0, 0.0};  // none: the heads go to the rotary as projected (backend_abi.h)
  if (s.qk_norm) {
    a.q_norm = norm(n(prefix + "attn.q_norm"), s.head_dim, s.norm_offset, s.eps);
    if (!shared) a.k_norm = norm(n(prefix + "attn.k_norm"), s.head_dim, s.norm_offset, s.eps);
  }
  a.kv = shared ? s.kv_from : state(st);
  a.kv_shared = shared ? 1 : 0;
  for (int i = 0; i < 3; ++i) a.mrope_section[i] = s.mrope_section[i];
  a.mrope_interleaved = s.mrope_interleaved ? 1 : 0;
  a.q_b = s.bias ? weight(n(prefix + "attn.q.bias"), {q}) : -1;
  a.k_b = s.bias ? weight(n(prefix + "attn.k.bias"), {kv}) : -1;
  a.v_b = s.bias ? weight(n(prefix + "attn.v.bias"), {kv}) : -1;
  a.o_b = s.bias ? weight(n(prefix + "attn.o.bias"), {H}) : -1;
  a.sinks = s.sinks ? weight(n(prefix + "attn.sinks"), {s.n_heads}) : -1;
  a.window = s.window;
  a.rope_kind = s.rope_kind;
  a.scale = s.scale;
  a.v_from_k = s.v_from_k ? 1 : 0;
  a.v_norm = s.v_norm ? 1 : 0;
  a.has_post_norm = s.post_norm ? 1 : 0;
  if (s.post_norm) a.post_norm = norm(n(prefix + "attn.post_norm"), H, s.norm_offset, s.eps);
  return block(b);
}

int Tables::mlp_block(const std::string& prefix, int hidden, int inter, double norm_offset, double eps, const NameFn& n) {
  flyx_block b{};
  b.kind = FLYX_BLOCK_MLP;
  auto& f = b.mlp;
  f.hidden = hidden;
  f.inter = inter;
  f.norm = norm(n(prefix + "post_norm"), hidden, norm_offset, eps);
  f.gate = weight(n(prefix + "mlp.gate"), {inter, hidden});
  f.up = weight(n(prefix + "mlp.up"), {inter, hidden});
  f.down = weight(n(prefix + "mlp.down"), {hidden, inter});
  return block(b);
}

void Model::finish(int hidden, int vocab) {
  // Each description its own instance, never one another model of the process had: the file's bytes its weights
  // point at stay mapped, unchanged, while this model lives, so a backend may keep what it read from them under it.
  static std::atomic<uint64_t> instances{0};
  desc_ = {};
  desc_.instance = instances.fetch_add(1, std::memory_order_relaxed) + 1;
  desc_.hidden = hidden;
  desc_.vocab = vocab;
  desc_.n_weights = int32_t(tables_.weights.size());
  desc_.n_states = int32_t(tables_.states.size());
  desc_.n_blocks = int32_t(tables_.blocks.size());
  desc_.weights = tables_.weights.data();
  desc_.states = tables_.states.data();
  desc_.blocks = tables_.blocks.data();
  std::vector<Drafter> kinds;
  for (const DrafterBlock& d : drafters_) kinds.push_back(d.kind);
  draft_trees_by_default_ = target_drafts_trees_by_default(tables_.blocks, kinds);
}

namespace {

// The parts a file says a reader must not ignore (a .flyx header's "requires", format 2: core/modelfile), each one
// the model of its architecture reads (`reads`); a companion's never, as no model reads them from one.
bool reads_required(const ModelFile& file, const std::vector<std::string>& reads, std::string* err) {
  const nlohmann::json& h = file.header();
  if (!h.is_object()) return true;
  if (h.contains("requires"))
    for (const auto& r : h.at("requires"))
      if (std::find(reads.begin(), reads.end(), r.get<std::string>()) == reads.end())
        return *err = "the file requires its part \"" + r.get<std::string>() + "\", which this build's " + file.arch() +
                      " model does not read (a later build may)",
               false;
  if (h.contains("companions"))
    for (const auto& c : h.at("companions"))
      if (c.is_object() && c.contains("requires"))
        return *err = "a file beside the model requires its parts " + c.at("requires").dump() +
                      ", which no model reads from a companion",
               false;
  return true;
}

struct ArchEntry {
  const char* name;
  std::unique_ptr<Model> (*open)(const ModelFile&, const ModelOptions&, std::string*);
  bool gguf;    // its GGUF files read too (a Llama's are not: llama.cpp's converter permutes its q and k rows)
  bool vision;  // its build opens a vision projector (--mmproj)
  bool lora;    // its build runs a PEFT adapter given beside the model (--lora: find_lora)
  const char* reads;  // a part a file may require (format 2's "requires") that the model reads, or null
  const char* ple_table = nullptr;
};

constexpr ArchEntry kArchitectures[] = {
    {"qwen35", qwen35::open, true, true, true, nullptr},
    {"qwen4exp", qwen4exp::open, true, true, false, nullptr, qwen4exp::kPleTable},
    {"qwen3", llama::open, true, false, true, "lora"},  // Llama's layer with q/k norms; their own adapters (a V-LoRA)
    {"llama", llama::open, false, false, true, "lora"},
    {"inkling2_loop", inkling2::open, true, true, true, nullptr},
    {"gpt-oss", gpt_oss::open, true, false, false, nullptr},
    {"gemma4", gemma4::open, true, false, false, nullptr},
    {"muse-glimmer", muse_glimmer::open, true, true, true, nullptr},
    {"nemotron_h_moe", nemotron_h::open, true, false, false, nullptr},
    {"nemochonk", nemochonk::open, true, true, false, nullptr},
};

// Other names a GGUF's general.architecture gives a model one of the entries above reads, as llama.cpp names a
// family's next release before its own loader is written: the file opens as the entry's model, its metadata read
// under its own name (GgufMeta's prefix is the file's architecture).  Qwen4 (Qwen/Qwen4-35B-A3B-1118) is
// Qwen3.8-Flash-Next's network, served as qwen4_exp until transformers names it (sgl-project/sglang#54234).  llama.cpp
// names a dense release qwen<N> and its sparse MoE qwen<N>moe (qwen3, qwen3moe, qwen35, qwen35moe), but its hybrid MoE
// families without the suffix (qwen3next, qwen4exp), so the 35B-A3B may come as either.  The dense Qwen4 releases
// (4B, 27B) are the same network with a dense FFN for the routed experts, which qwen4exp's model reads from a file
// without expert_count; the names other converters may give them (qwen4dense, and with Transformers' underscore) open
// as it too.
struct ArchAlias {
  const char* name;
  const char* canonical;  // an entry's name
};
constexpr ArchAlias kArchAliases[] = {
    {"qwen4", "qwen4exp"},
    {"qwen4moe", "qwen4exp"},
    {"qwen4_moe", "qwen4exp"},
    {"qwen4dense", "qwen4exp"},
    {"qwen4_dense", "qwen4exp"},
};

const ArchEntry* find_architecture(std::string_view name) {
  for (const ArchAlias& a : kArchAliases)
    if (name == a.name) name = a.canonical;
  for (const ArchEntry& entry : kArchitectures)
    if (name == entry.name) return &entry;
  return nullptr;
}

// Whether `entry`'s model runs the file's LoRA adapter (--lora), if it was given one.  An architecture whose build
// never looks for one (Qwen4Exp's, gpt-oss's, Gemma 4's) would take it for a drafter it does not know.
bool lora_runs(const ArchEntry& entry, const ModelFile& file, std::string* err) {
  if (entry.lora) return true;
  for (int i = 0; i < file.companions(); ++i) {
    if (!is_lora_companion(file, i)) continue;
    std::string run;
    for (const ArchEntry& e : kArchitectures)
      if (e.lora) run += (run.empty() ? "" : ", ") + std::string(e.name);
    return *err = std::string("a LoRA adapter (--lora): ") + entry.name + " models run none (" + run + " do)", false;
  }
  return true;
}

// Every name a file may carry for `entry`: its own, then its aliases.
std::vector<std::string> names_of(const ArchEntry& entry) {
  std::vector<std::string> names{entry.name};
  for (const ArchAlias& a : kArchAliases)
    if (std::string_view(a.canonical) == entry.name) names.emplace_back(a.name);
  return names;
}

}  // namespace

std::string canonical_architecture(std::string_view name) {
  const ArchEntry* entry = find_architecture(name);
  return entry ? entry->name : std::string(name);
}

int32_t find_added_token(const ModelFile& file, std::string_view content) {
  const std::string_view raw = file.blob("tokenizer.added");
  if (raw.empty()) return -1;
  const nlohmann::json j = nlohmann::json::parse(raw.begin(), raw.end(), nullptr, false);
  if (!j.is_array()) return -1;
  for (const auto& item : j) {
    if (!item.is_object()) continue;
    if (item.contains("content") && item["content"].is_string() && item["content"].get<std::string>() == content &&
        item.contains("id") && item["id"].is_number_integer()) {
      return item["id"].get<int32_t>();
    }
  }
  return -1;
}

std::unique_ptr<Model> open(const ModelFile& file, const ModelOptions& o, std::string* err) {
  if (const ArchEntry* entry = find_architecture(file.arch())) {
    const std::string alias_note =
        file.arch() != entry->name ? "'" + file.arch() + "' is read as " + entry->name + ": " : "";
    std::vector<std::string> reads;
    if (entry->reads) reads.emplace_back(entry->reads);
    if (!reads_required(file, reads, err)) return nullptr;
    if (!lora_runs(*entry, file, err)) return *err = alias_note + *err, nullptr;
    try {
      if (std::string why = GgufMeta::rotated_basis(file.header()); !why.empty())
        return *err = "bad model file: " + alias_note + why, nullptr;
      auto m = entry->open(file, o, err);
      if (!m && err && !err->empty() && !alias_note.empty()) *err = alias_note + *err;
      return m;
    } catch (const std::exception& e) {
      *err = "bad model file: " + alias_note + e.what();
      return nullptr;
    }
  }
  std::string known;
  for (const ArchEntry& entry : kArchitectures)
    for (const std::string& name : names_of(entry)) known += (known.empty() ? "" : ", ") + name;
  *err = "unsupported architecture '" + file.arch() + "' (this build knows " + known + ")";
  return nullptr;
}

std::vector<std::string> architectures() {
  std::vector<std::string> names;
  for (const ArchEntry& entry : kArchitectures)
    if (entry.gguf)
      for (std::string& name : names_of(entry)) names.push_back(std::move(name));
  return names;
}

std::vector<std::string> vision_architectures() {
  std::vector<std::string> names;
  for (const ArchEntry& entry : kArchitectures)
    if (entry.vision)
      for (std::string& name : names_of(entry)) names.push_back(std::move(name));
  return names;
}

}  // namespace flyx::models

namespace flyx::interfaces {

bool Model::resolve_projection(int layer, std::string_view name, ResolvedHook* out, std::string* err,
                               ProjectionResolveStatus* status) const {
  auto fail = [&](ProjectionResolveStatus st, std::string msg) {
    if (status) *status = st;
    if (err) *err = std::move(msg);
    return false;
  };
  const int n_layers = target_layers();
  if (layer < 0 || layer >= n_layers) {
    return fail(ProjectionResolveStatus::kInvalidLayer,
                "layer " + std::to_string(layer) + " out of range [0, " + std::to_string(n_layers) + ")");
  }

  struct Spec {
    std::string_view canonical;
    std::string_view alias;
    flyx_proj_kind proj;
    int group;  // 0 = attn, 1 = gdn, 2 = mlp
  };
  static constexpr Spec kSpecs[] = {
      {"gdn.out", "linear_attn.out_proj", FLYX_PROJ_GDN_OUT, 1},
      {"gdn.qkv", "linear_attn.in_proj_qkv", FLYX_PROJ_GDN_QKV, 1},
      {"gdn.z", "linear_attn.in_proj_z", FLYX_PROJ_GDN_Z, 1},
      {"gdn.b", "linear_attn.in_proj_b", FLYX_PROJ_GDN_B, 1},
      {"gdn.a", "linear_attn.in_proj_a", FLYX_PROJ_GDN_A, 1},
      {"attn.o", "self_attn.o_proj", FLYX_PROJ_ATTN_O, 0},
      {"attn.q", "self_attn.q_proj", FLYX_PROJ_ATTN_Q, 0},
      {"attn.k", "self_attn.k_proj", FLYX_PROJ_ATTN_K, 0},
      {"attn.v", "self_attn.v_proj", FLYX_PROJ_ATTN_V, 0},
      {"attn.gate", "self_attn.gate_proj", FLYX_PROJ_ATTN_GATE, 0},
      {"mlp.down", "mlp.down_proj", FLYX_PROJ_MLP_DOWN, 2},
      {"mlp.gate", "mlp.gate_proj", FLYX_PROJ_MLP_GATE, 2},
      {"mlp.up", "mlp.up_proj", FLYX_PROJ_MLP_UP, 2},
  };
  const Spec* spec = nullptr;
  for (const Spec& s : kSpecs) {
    if (name == s.canonical || name == s.alias) {
      spec = &s;
      break;
    }
  }
  if (!spec) {
    return fail(ProjectionResolveStatus::kUnknownProjection, "unknown projection '" + std::string(name) + "'");
  }

  const LayerBlocks lb = layer_blocks(layer);
  const flyx_model_desc& d = desc();
  const int32_t blk_idx = spec->group == 2 ? lb.ffn : lb.mixer;
  if (blk_idx < 0 || blk_idx >= d.n_blocks || !d.blocks) {
    return fail(ProjectionResolveStatus::kNotOnLayer,
                "layer " + std::to_string(layer) + " has no block for projection '" + std::string(name) + "'");
  }
  const flyx_block& blk = d.blocks[blk_idx];

  ResolvedHook r{};
  r.block = blk_idx;
  r.proj = spec->proj;
  r.canonical = std::string(spec->canonical);

  if (spec->group == 0) {
    if (blk.kind != FLYX_BLOCK_ATTN) {
      return fail(ProjectionResolveStatus::kNotOnLayer,
                  "layer " + std::to_string(layer) + " is not an attention layer (cannot hook '" + std::string(name) +
                      "')");
    }
    const flyx_attn_block& a = blk.attn;
    switch (spec->proj) {
      case FLYX_PROJ_ATTN_Q:
        r.in_dim = a.hidden;
        r.out_dim = a.n_heads * a.head_dim;
        break;
      case FLYX_PROJ_ATTN_K:
        if (a.kv_shared)
          return fail(ProjectionResolveStatus::kNotOnLayer,
                      "layer " + std::to_string(layer) + " shares K/V (no '" + std::string(name) + "' projection)");
        r.in_dim = a.hidden;
        r.out_dim = a.n_kv * a.head_dim;
        break;
      case FLYX_PROJ_ATTN_V:
        if (a.kv_shared || a.v_from_k)
          return fail(ProjectionResolveStatus::kNotOnLayer,
                      "layer " + std::to_string(layer) + " has no separate V projection ('" + std::string(name) + "')");
        r.in_dim = a.hidden;
        r.out_dim = a.n_kv * a.head_dim;
        break;
      case FLYX_PROJ_ATTN_O:
        r.in_dim = a.n_heads * a.head_dim;
        r.out_dim = a.hidden;
        break;
      case FLYX_PROJ_ATTN_GATE:
        if (a.gate == FLYX_GATE_NONE)
          return fail(ProjectionResolveStatus::kNotOnLayer,
                      "layer " + std::to_string(layer) + " has no attention output gate ('" + std::string(name) + "')");
        r.in_dim = a.hidden;
        r.out_dim = a.n_heads * a.head_dim;
        break;
      default: break;
    }
  } else if (spec->group == 1) {
    if (blk.kind != FLYX_BLOCK_GDN) {
      return fail(ProjectionResolveStatus::kNotOnLayer,
                  "layer " + std::to_string(layer) + " is not a GDN layer (cannot hook '" + std::string(name) + "')");
    }
    const flyx_gdn_block& g = blk.gdn;
    const int32_t u = std::max(g.updates, 1);
    const int32_t cdim = flyx_gdn_channels(&g);
    const int32_t vdim = g.nv * g.dv;
    switch (spec->proj) {
      case FLYX_PROJ_GDN_QKV:
        r.in_dim = g.hidden;
        r.out_dim = cdim;
        break;
      case FLYX_PROJ_GDN_Z:
        r.in_dim = g.hidden;
        r.out_dim = vdim;
        break;
      case FLYX_PROJ_GDN_B:
        r.in_dim = g.hidden;
        r.out_dim = u * g.nv;
        break;
      case FLYX_PROJ_GDN_A:
        if (g.rule == FLYX_GDN_RULE_SSM || g.a < 0)
          return fail(ProjectionResolveStatus::kNotOnLayer,
                      "layer " + std::to_string(layer) + " has no GDN 'a' projection ('" + std::string(name) + "')");
        r.in_dim = g.hidden;
        r.out_dim = g.nv;
        break;
      case FLYX_PROJ_GDN_OUT:
        r.in_dim = vdim;
        r.out_dim = g.hidden;
        break;
      default: break;
    }
  } else {
    if (blk.kind != FLYX_BLOCK_MLP) {
      return fail(ProjectionResolveStatus::kNotOnLayer,
                  "layer " + std::to_string(layer) + " has no dense MLP block (cannot hook '" + std::string(name) +
                      "')");
    }
    const flyx_mlp_block& f = blk.mlp;
    switch (spec->proj) {
      case FLYX_PROJ_MLP_GATE:
        if (f.act == FLYX_MOE_RELU2 || f.gate < 0)
          return fail(ProjectionResolveStatus::kNotOnLayer,
                      "layer " + std::to_string(layer) + " is a gateless MLP (no '" + std::string(name) +
                          "' projection)");
        r.in_dim = f.hidden;
        r.out_dim = f.inter;
        break;
      case FLYX_PROJ_MLP_UP:
        r.in_dim = f.hidden;
        r.out_dim = f.inter;
        break;
      case FLYX_PROJ_MLP_DOWN:
        r.in_dim = f.inter;
        r.out_dim = f.hidden;
        break;
      default: break;
    }
  }

  if (out) *out = std::move(r);
  if (status) *status = ProjectionResolveStatus::kOk;
  return true;
}

const flyx_tensor_view* ple_table(const ModelFile& file) {
  const models::ArchEntry* entry = models::find_architecture(file.arch());
  return entry && entry->ple_table ? file.tensor(entry->ple_table) : nullptr;
}

std::string ple_table_name(std::string_view arch) {
  const models::ArchEntry* entry = models::find_architecture(arch);
  return entry && entry->ple_table ? entry->ple_table : "";
}

std::unique_ptr<Model> open_model(const ModelFile& file, const ModelOptions& o, std::string* err) {
  return models::open(file, o, err);
}

std::vector<std::string> model_architectures() { return models::architectures(); }
std::vector<std::string> vision_architectures() { return models::vision_architectures(); }

}  // namespace flyx::interfaces
