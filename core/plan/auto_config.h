// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The one place a load's open settings are chosen (--auto): the K/V caches' format, whether a long context is read
// through their low-bit copy, the draft trees, which of the drafters nobody named are loaded (the block drafters, and
// the MTP layer beside them), and how prompt passes round their attention's and experts' inputs.  What the caller named
// is a condition, not a choice.  The rest is computed from this machine and this model:
//   1. load_setups lists the setups allowed.  One that loses precision is allowed by what was measured of it
//      (precision_records) at the level asked for (AutoLevel), and those come in order of that loss, the least first;
//   2. the engine opens each setup without reading a weight (the model with its drafters: SetupModels), solves its
//      decode layout and quotes it (SetupQuote: the context it holds, what a round costs there, whether anything is
//      left off the GPU);
//   3. SetupSearch weighs each setup against the best before it (a later, lossier one wins only for a longer context
//      or faster rounds, or for cheaper prompts at rounds no slower: SetupOption::cheaper_prompts) and stops at one
//      that is the best so far and holds the whole context with nothing off the GPU but the embedding table, with its
//      block drafters, or without them where they held it too and their rounds were weighed or where no setup keeps
//      them; else it takes the best of all quoted.  A block drafter nobody named stays where the model drafts nothing
//      without it and it costs the model nothing on the GPU (the same caches are quoted without it), or where the
//      rounds of both give more tokens a second with it: as measured on the model (draft_records), else, where it
//      drafts nothing without them, as the quotes rate them by the acceptance a session starts from (what the engine
//      itself weighs its decode layouts by until replies tell).  Beside the model's MTP layer a setup that holds
//      everything with it is weighed by those rounds too, and where they were not measured no setup keeps it: none
//      with it is opened, and the search runs as the load without it would.  Beside it, the model's MTP layer stays
//      only where the rounds of the two, as measured, give more tokens a second than the block drafter's alone (the
//      same caches are quoted without it): it costs every prompt its context pass and the prompt passes the room of
//      its bytes, which no quote of a round sees.  Where the two's records give at most 5% more tokens a round than
//      the block drafter's alone, the setup with both is not opened: a round with the MTP layer costs no less, so no
//      quote makes it pay.  Draft trees nobody asked for stay where everything is on the GPU beside them; else the
//      same caches are quoted with chains, taken where they leave nothing off the GPU or are the better setup (the
//      room the trees' rounds take can put a layer off the GPU that chains keep there).  Past a setup that holds
//      everything without the block drafter, the lossier caches are opened for its room alone: one that leaves it out
//      too is not taken;
//   4. the setup taken rounds its prompt passes' attention inputs to e4m3 where that is allowed over its K/V
//      and beside them its routed experts' inputs to MXFP8 where the two together are (prompt_precision).
//      They change neither what fits nor a round's cost, so no quote weighs them.
// The table here holds measurements alone (a setup's loss), never an answer for a card: the same card holds less under
// a desktop, under WSL2 or beside another program, which the quotes see and a table would not.
//
// A setup is fixed for the load and the same for every session and round, so speculation never changes the output
// within it.  Two loads may take different setups (a drafter's bytes count in what fits): the log names the one taken,
// and naming it (--kv, --kv-method, --drafter) fixes it.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "flyx/kv_storage.h"

namespace flyx::interfaces {
class Model;
}

namespace flyx::plan {

// How much precision --auto may give for speed or context.
enum class AutoLevel : uint8_t {
  kDefault,     // only what was verified on this model at this context: PrecisionRecord::verified_ctx
  kAggressive,  // a small loss (kAggressiveMostKl) measured on this architecture, at any context
};
// A setup's loss is the KL it adds to the model's own K/V format read exactly, which the engine takes unasked.  A
// default loss is one nobody notices: kDefaultMostKl at most, or the model's own rounding noise.
inline constexpr double kDefaultMostKl = 0.01, kAggressiveMostKl = 0.03;
bool parse_auto_level(std::string_view word, AutoLevel* out);
const char* auto_level_name(AutoLevel level);

// The model a measurement was taken on (model_shape): its fine-tunes and its quantizations have the same shape and
// share its records, as does another model of the architecture only where every field below is the same.
struct ModelShape {
  // The architecture its files open as (interfaces::canonical_architecture of ModelFile::arch): a file naming it
  // otherwise (qwen4moe for qwen4exp) shares the record.
  std::string_view arch;
  int hidden = 0;         // flyx_model_desc::hidden
  int layers = 0;         // interfaces::Model::target_layers
  // Of its first layer that attends over the whole context (the caches a K/V format is measured on): the query heads,
  // the K/V heads and the head dim
  int heads = 0, kv_heads = 0, head_dim = 0;
  int experts = 0;  // the routed experts of its MoE layers, the most of any (0: none)
  bool operator==(const ModelShape&) const = default;
};
// The shape of `model`, from its description and its layers' blocks; `arch` names its architecture.
ModelShape model_shape(std::string_view arch, const interfaces::Model& model);

// How a session's K/V is kept and read.  copy: the positions the GPU does not keep lie in host memory and are read
// through a 2-bit copy of the caches on the GPU, each row's most attended pairs from the caches themselves
// (--kv-gpu N under --kv-method auto).
struct KvSetup {
  kv_storage::KvFormat format = kv_storage::KvFormat::binary16;
  bool copy = false;
  bool operator==(const KvSetup&) const = default;
};

// The measured input roundings of a prompt pass. The MXFP8 records all have e4m3 attention.
enum class PromptInputs { kOwn, kE4m3, kE4m3Mxfp8 };

// A K/V setup's KL against exact reads of binary16 K/V on a model and a text, all else equal (docs/design/numerics.md
// has the runs).  The model's own format read exactly has records of its own, from the same runs: what a loss counts
// from, text by text.
struct PrecisionRecord {
  ModelShape model;
  KvSetup kv;
  double kl = 0;         // the mean KL, the worst of the contexts measured
  double noise_kl = 0;   // what two equally precise settings of the model differ by on the text (0: not measured)
  int measured_ctx = 0;  // the longest context the KL was measured at, tokens
  // The longest context at which it was also found to recall a long text and to do real tasks (code, math) as well as
  // exact binary16; 0: not checked.
  int verified_ctx = 0;
  std::string_view text;  // what it was measured on ("code", "prose")
  PromptInputs prompt = PromptInputs::kOwn;
};
std::span<const PrecisionRecord> precision_records();

// Drafters' rounds on a model and a text: the tokens a round gives (the drafts accepted and the target's own), as
// `flyx bench` reports them (tokens_per_round), a round chosen among the drafters and plain decoding every time.
struct DraftRecord {
  ModelShape model;
  std::string_view drafters;  // the drafters loaded, as Model::drafter names them ("dflash2", "mtp+dflash2")
  double tokens_per_round = 0;
  std::string_view text;  // what it was measured on ("code", "prose")
};
std::span<const DraftRecord> draft_records();
// The tokens a round of these drafters gives on the model: the least of its records, 0 where none was measured ("":
// no drafter, a token a round).
double draft_tokens(const ModelShape& model, std::string_view drafters,
                    std::span<const DraftRecord> records = draft_records());

// The tokens a round gives with the block drafters offered, and without them (draft_tokens): with 0, the rounds of one
// of the two were not measured on the model; without 1, the model's without them were not, or it drafts nothing
// without them.  mtp_layer: without them the model drafts with its MTP layer, its rounds measured or not.  alone: the
// block drafters' without the MTP layer beside them (0: not measured, or no MTP layer beside them: the model has none,
// or they draft in its place, as EAGLE-4 and llama.cpp's DSpark GGUF do; no setup leaves it out).
struct DraftTokens {
  double with = 0, without = 1, alone = 0;
  bool mtp_layer = false;
};
// The DraftTokens of a load offered its block drafters `blocks`: `drafters`, all it drafts with beside them
// (Model::drafter, "mtp+dflash2"; `blocks` where they draft in the MTP layer's place); `others`, what it drafts with
// without them ("mtp", "": nothing).
DraftTokens offered_draft_tokens(const ModelShape& model, std::string_view drafters, std::string_view others,
                                 std::string_view blocks, std::span<const DraftRecord> records = draft_records());

struct PrecisionVerdict {
  bool allowed = false;
  bool verified = false;  // on this model at this context
  double loss = 0;        // the KL it adds to the base, the largest of a text's (below 0: less than the base's)
  std::string why;        // for the log: the measurement it rests on, or what is missing
};
// base: the model's own format, read exactly.  The loss is the largest of a text's; a text without a record of the base
// counts the setup's whole KL.
PrecisionVerdict kv_precision(AutoLevel level, const ModelShape& model, const KvSetup& kv, const KvSetup& base, int ctx,
                              std::span<const PrecisionRecord> records = precision_records());

// A named rounding wins. Otherwise the attention and then the experts must each have a measurement
// over the K/V taken, including the attention's rounding for the experts.
struct PromptOverrides {
  std::optional<bool> e4m3, mxfp8;
};
struct PromptPrecision {
  bool e4m3 = false, mxfp8 = false;
  std::string why;  // the selected combination's record, empty where --auto chose nothing
};
PromptPrecision prompt_precision(AutoLevel level, const ModelShape& model, const KvSetup& kv, const KvSetup& base,
                                 int ctx, PromptOverrides named = {},
                                 std::span<const PrecisionRecord> records = precision_records());

struct LoadSetup {
  KvSetup kv;
  bool draft_trees = false;
  bool block_drafters = true;  // false: the model's block drafters (DFlash2, DSpark ...) left out
  bool mtp_layer = true;       // false: beside its block drafters, the model's MTP layer left out
  bool operator==(const LoadSetup&) const = default;
};
std::string setup_name(const LoadSetup& setup);  // "FP8 K/V with draft trees"

// What load_setups chooses from.
struct SetupFacts {
  AutoLevel level = AutoLevel::kDefault;
  ModelShape model;
  int ctx = 0;  // the context asked for (--ctx max: the model's own)
  // The K/V format the caller named (kv_given), else the model's own (interfaces::Model::default_kv_format).
  kv_storage::KvFormat kv = kv_storage::KvFormat::fp8;
  bool kv_given = false;
  bool copy_named = false;    // the caller asked for reads through the copy: another format's loss under it adds up
  bool copy_allowed = false;  // the caller left how the K/V is read open
  // Trees asked for, or on by default for the model's drafter (draft_trees_given: the caller said which).
  bool draft_trees = false;
  bool draft_trees_given = false;
  // The model has block drafters nobody named (no --drafter given): every setup is also offered without them, which
  // drafts with its MTP layer alone where it has one, and trees only where they were asked for.
  bool block_drafters_offered = false;
  // Beside them, its MTP layer, the rounds of the two and of the block drafters alone measured (DraftTokens::alone):
  // every setup with the block drafters is also offered without the MTP layer, right after it.
  bool mtp_layer_offered = false;
};
struct SetupOption {
  LoadSetup setup;
  bool fallback = false;       // tried only where the format before it does not open: the next finer one
  // Draft trees nobody asked for: where they leave something off the GPU, weighed against the same caches with chains
  bool trees_offered = false;
  // its block drafters stay where the model drafts nothing without them and they cost it nothing (drafters_cost), or
  // where the rounds of both pay for them
  bool drafters_offered = false;
  std::string why;                // the measurement a lossier setup rests on; "" for the first
  // aggressive's FP8 K/V in place of a model's own binary16, at a loss nobody notices (kDefaultMostKl): a prompt pass's
  // attention reads half the bytes, which no quote prices, so rounds no slower are enough to take it
  bool cheaper_prompts = false;
};
std::vector<SetupOption> load_setups(const SetupFacts& facts,
                                     std::span<const PrecisionRecord> records = precision_records());

// A setup opened and solved on this machine, no weight read.
struct SetupQuote {
  int ctx = 0;          // the context it holds
  int kv_on_gpu = 0;    // of them, the positions whose K/V is kept on the GPU where the setup splits it (copy)
  double start_ms = 0;  // a decode round where a conversation starts, and
  double end_ms = 0;    // where that context ends (0: not priced)
  // What a round reads over the link or leaves to the CPU (plan::bytes_off_gpu) where a conversation starts, and
  // where the context ends
  uint64_t start_off_gpu = 0, end_off_gpu = 0;
  // Where the context ends, every weight but the embedding table and all of the K/V are on the GPU
  // (plan::holds_weights_and_kv)
  bool all_on_gpu = true;
  // The tokens a millisecond of the best round where a conversation starts and where the context ends, by the
  // acceptance a session starts from (Engine::layout_rate; 0: not rated)
  double start_rate = 0, end_rate = 0;
};

// The walk over a load's setups.  next() is the setup to open; the engine then says what came of it: take() with its
// quote (true: go on and load it; false: close it and ask next()), or refuse() with why it does not load.
class SetupSearch {
 public:
  // A later (lossier) setup is taken for a context longer by this share, or for rounds faster by this one (one with
  // cheaper prompts for rounds no slower).
  static constexpr double kLongerCtx = 0.05, kFasterRound = 0.05;
  enum class Refusal {
    kFormat,  // the backend does not take the setup's K/V format for this model
    kLoad,    // anything else: it does not fit, a wrong option ...
  };

  // ctx: the context asked for (SetupFacts::ctx); tokens: a round's with the block drafters offered and without.
  SetupSearch(std::vector<SetupOption> options, int ctx, DraftTokens tokens = {});
  // What block drafters cost the model on the GPU: a setup `with` them against the same caches `without`, for the
  // log; "" where nothing (a context as long, as many of its positions on the GPU, nothing more read over the link).
  static std::string drafters_cost(const SetupQuote& with, const SetupQuote& without);
  const LoadSetup* next();  // null: none is left
  bool take(const SetupQuote& quote);
  void refuse(Refusal kind, std::string why);

  // The setup next() gave has had no outcome yet, or is the one taken: a load that fails there is to be refused.
  bool undecided() const { return open_ || state_ == State::kChosen; }
  int opened() const { return opened_; }
  bool chosen() const { return state_ == State::kChosen; }
  // Why nothing loads: the first refused setup's reason, or where the setup chosen (or opened again to be chosen) does
  // not load, that load's own.
  const std::string& refusal() const { return refusal_; }
  // The setup taken and why, a line for the log; "" where no setup but the first was tried and nothing was left out.
  std::string reason() const;

 private:
  enum class State { kSearching, kReopening, kChosen, kFailed };
  struct Tried {
    size_t option = 0;
    SetupQuote quote;
    // where the same caches were quoted without the block drafters or the MTP layer: which was taken, and why
    std::string drafters;
  };
  bool beats(const Tried& later, const Tried& best) const;
  double tokens(const Tried& t) const;       // a round's, as measured with the setup's drafters
  // The tokens a millisecond: a round's as measured over its mean cost, else as the quote rates its rounds (0:
  // neither).
  double tokens_a_ms(const Tried& t) const;
  bool rated(const Tried& a, const Tried& b) const;  // both have a tokens_a_ms
  bool more_to_try() const;
  // The quote holds the whole context with nothing off the GPU but the embedding table.
  bool holds_all(const SetupQuote& q) const { return q.all_on_gpu && q.ctx >= ctx_; }
  // The setup next() gave holds the block drafters and the MTP layer, and the same caches without the MTP layer come
  // next (its twin).
  bool twin_next() const;
  // The rounds with the MTP layer give more tokens than the block drafters' alone by kFasterRound.  Where they do not,
  // no quote makes them pay (a round with it costs no less, and its context is no longer): its setups are not opened.
  bool mtp_layer_may_pay() const;
  // A setup may keep the block drafters: the model drafts nothing without them, or the rounds of both were measured.
  // Beside the model's MTP layer, where either was not measured, none keeps them: their setups are not opened.
  bool block_drafters_may_stay() const;
  // Of the twins quoted, the one kept: the one with the MTP layer where it beats the one without (a longer context, or
  // rounds that give more tokens a second), else the one without.
  Tried choose_twin(const Tried& with, Tried without) const;
  // Chains with the same caches and block drafters come next: the setup next() gave drafts trees, or chains whose twin
  // is left.
  bool chains_next() const;
  // Of draft trees nobody asked for that leave something off the GPU and the same caches with chains, the one kept:
  // the chains where they leave nothing, or are the better setup (beats: a longer context or faster rounds), else the
  // trees.
  Tried choose_trees(Tried trees, const Tried& chains);
  // What came of a setup quoted (or of the twin kept), and of the better of trees and chains: take()'s answer.
  bool settle(Tried tried);
  bool settle_drafters(Tried tried);
  // Quoted: `tried`, or the setup with the block drafters (drafted_) where they stay: the model drafts nothing without
  // them and they cost the same caches nothing, or the rounds of both pay for them (tokens_a_ms).
  void enter(Tried tried);
  // The same caches without the block drafters are not quoted: the setup with them stands.
  void keep_drafted();

  std::vector<SetupOption> options_;
  int ctx_;
  DraftTokens tokens_;
  State state_ = State::kSearching;
  size_t at_ = 0;  // the option next() gives, options_.size() at the end
  std::vector<Tried> quoted_;
  size_t best_ = 0;  // of quoted_
  // A setup whose block drafters leave something off the GPU, or stand beside the model's MTP layer, until the same
  // caches are quoted without them.
  std::optional<Tried> drafted_;
  // A setup whose draft trees nobody asked for leave something off the GPU, until the same caches are quoted with
  // chains.
  std::optional<Tried> trees_;
  // A setup with the MTP layer beside the block drafters, until its twin without it is quoted.
  std::optional<Tried> twin_;
  bool open_ = false;  // next() gave a setup that neither take() nor refuse() answered
  int opened_ = 0;
  std::string refusal_, left_out_;
};

// Which of a load's models a setup opens: the one with every drafter, the one without its block drafters, or the one
// with its block drafters but not the MTP layer beside them.
enum class SetupDrafters : uint8_t { kEvery, kNoBlockDrafters, kNoMtpLayer };
SetupDrafters setup_drafters(const LoadSetup& setup);

// A load's models by SetupDrafters: the engine holds the one the setup it opens names, the others wait here.
template <typename Model>
class SetupModels {
 public:
  // The engine holds the model with every drafter; one that no setup names may be empty.
  SetupModels(Model no_block_drafters, Model no_mtp_layer)
      : parked_{Model{}, std::move(no_block_drafters), std::move(no_mtp_layer)} {}
  // Puts the model `setup` opens in `held`, and the one there back in its place.
  void swap_in(const LoadSetup& setup, Model& held) {
    const SetupDrafters want = setup_drafters(setup);
    if (want == in_) return;
    std::swap(held, parked_[size_t(want)]);
    std::swap(parked_[size_t(in_)], parked_[size_t(want)]);
    in_ = want;
  }
  SetupDrafters in() const { return in_; }  // the model the engine holds
  const Model& parked(SetupDrafters drafters) const { return parked_[size_t(drafters)]; }

 private:
  std::array<Model, 3> parked_;  // empty where in_ is
  SetupDrafters in_ = SetupDrafters::kEvery;
};

}  // namespace flyx::plan
