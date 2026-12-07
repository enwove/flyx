// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A block drafter read from its authors' directory (config.json and safetensors) is what
// python/convert makes of it as a drafter file: the same "draft" description and the same tensors, byte for byte.
// The tiny assets hold the drafter as z-lab publishes it (hf_draft_zlab), with a sliding window (hf_draft_window)
// and in speculators' layout (hf_draft), and python/convert's files of the first two; a DSpine drafter as tencent
// publishes it (hf_dspine) and a DFlash drafter as z-lab publishes it (hf_dflash), with python/convert's files of them.
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/modelfile/modelfile.h"
#include "core/os/os.h"
#include "models/drafters/directory.h"
#include "core/interfaces/model.h"
#include "nlohmann/json.hpp"
#include "tests/common/check.h"

namespace {

// The model with one companion added from `path`.
bool with(const std::string& model, const std::string& path, flyx::ModelFile* f) {
  std::string err;
  if (!f->open(model, &err) || !f->add(path, &err)) {
    std::printf("FAIL %s: %s\n", path.c_str(), err.c_str());
    ++flyx::test::failures;
    return false;
  }
  return true;
}

// speculators' layout does not say how many layers the target has: the description's target.layers is null there.
void same(const std::string& dir, const std::string& model, const std::string& published, const std::string& file,
          bool target_layers = true) {
  flyx::ModelFile a, b;
  if (!with(model, dir + "/" + published, &a) || !with(model, dir + "/" + file, &b)) return;
  const auto& da = a.header()["companions"][0], &db = b.header()["companions"][0];
  auto selected = flyx::models::drafters::directory_draft(a.companion(0));
  auto want = db["draft"];
  if (!target_layers) want["target"]["layers"] = nullptr;
  check(da.value("kind", "") == "drafter" && selected.config == want,
        published + ": the draft description python/convert wrote into " + file);
  int tensors = 0, differ = 0;
  for (auto it = db["tensors"].begin(); it != db["tensors"].end(); ++it, ++tensors) {
    const std::string name = flyx::ModelFile::companion_name(0, it.key());
    const auto it_view = selected.tensors.find(it.key());
    const flyx_tensor_view *x = it_view == selected.tensors.end() ? nullptr : &it_view->second, *y = b.tensor(name);
    const bool equal = x && y && x->dtype == y->dtype && x->ndim == y->ndim && x->nbytes == y->nbytes &&
                       std::memcmp(x->shape, y->shape, sizeof x->shape) == 0 &&
                       std::memcmp(x->data, y->data, size_t(x->nbytes)) == 0;
    if (!equal) std::printf("     %s differs\n", it.key().c_str());
    differ += !equal;
  }
  check(tensors > 0 && differ == 0, published + ": its " + std::to_string(tensors) + " tensors, byte for byte");
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc < 2) return std::fprintf(stderr, "usage: drafter_dir_test ASSETS\n"), 2;
  const std::string dir = argv[1], model = dir + "/tiny_gguf.gguf";
  same(dir, model, "hf_draft_zlab", "tiny_draft.flyx");
  same(dir, model, "hf_draft_window", "tiny_draft_window.flyx");
  same(dir, model, "hf_draft", "tiny_draft.flyx", false);  // speculators' layout: the same drafter
  same(dir, model, "hf_dspine", "tiny_draft_dspine.flyx");   // DSpine, its stacked bridge tensors cut per layer
  same(dir, model, "hf_dspine1", "tiny_draft_dspine1.flyx");  // one layer: no early reads ([0, code, hidden])
  {
    flyx::ModelFile file;
    if (!with(model, dir + "/hf_dspine", &file)) return 1;
    auto raw = file.companion(0);
    uint32_t bits = 0x80000000u;
    flyx_tensor_view terminal{"selected_prefix_bridge.out.weight", FLYX_DT_F32, 1, {1}, &bits, sizeof(bits)};
    for (auto it = raw.tensors.begin(); it != raw.tensors.end(); ++it)
      if (flyx::models::drafters::inner_name(it->name) == terminal.name) { raw.tensors.erase(it); break; }
    raw.tensors.push_back(terminal);
    check(!flyx::models::drafters::directory_draft(raw).tensors.empty(), "negative floating zero is a zero terminal");
    raw.tensors.back().dtype = FLYX_DT_I32;
    bool rejected = false;
    try { flyx::models::drafters::directory_draft(raw); }
    catch (const std::runtime_error& e) { rejected = std::string(e.what()).find("floating point") != std::string::npos; }
    check(rejected, "the integer with only its sign bit set is an invalid terminal projection");
  }
  same(dir, model, "hf_dflash", "tiny_draft_dflash.flyx");    // DFlash: DFlash2's layers, no convolutions or selector
  same(dir, model, "hf_eagle4", "tiny_draft_eagle4.flyx");    // EAGLE-4: its layer, tap norms and candidate head
  same(dir, model, "hf_eagle4_window", "tiny_draft_eagle4_window.flyx");  // a sliding window
  {
    flyx::ModelFile f;
    std::string err;
    const bool opened = f.open(dir + "/hf_draft_zlab", &err);
    check(!opened && err.find("a drafter alone") != std::string::npos, "a drafter's directory is no model (" + err + ")");
  }
  {
    // Null optional draft_vocab_size / rope_theta fall back cleanly, and deeply nested config.json is rejected.
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / ("flyx-drafter-dir-test-" + std::to_string(flyx::os::process_id()));
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::copy(fs::path(dir) / "hf_draft", tmp, fs::copy_options::recursive, ec);
    check(!ec, "copy hf_draft fixture: " + ec.message());
    int vocab = 0;
    {
      std::ifstream in(tmp / "config.json");
      auto cfg = nlohmann::json::parse(in);
      cfg["draft_vocab_size"] = nullptr;
      vocab = cfg["transformer_layer_config"].at("vocab_size").get<int>();
      cfg["transformer_layer_config"].erase("rope_parameters");
      cfg["transformer_layer_config"]["rope_theta"] = nullptr;
      std::ofstream out(tmp / "config.json", std::ios::binary | std::ios::trunc);
      out << cfg.dump();
    }
    {
      flyx::ModelFile f;
      if (with(model, tmp.string(), &f)) {
        const auto draft = flyx::models::drafters::directory_draft(f.companion(0));
        check(draft.config.at("target").at("vocab") == vocab && draft.config.at("rope_theta") == 10000.0,
              "explicit null draft_vocab_size and rope_theta select the layer vocabulary and default theta");
      }
    }
    {
      std::ofstream out(tmp / "config.json", std::ios::binary | std::ios::trunc);
      out << R"({"dflash_config":{},"architectures":["DFlash2DraftModel"],"x":)" << std::string(200, '[')
          << std::string(200, ']') << "}";
    }
    {
      flyx::ModelFile f2;
      std::string err;
      check(f2.open(model, &err) && !f2.add(tmp.string(), &err) && err.find("nest") != std::string::npos,
            "deeply nested drafter config.json is rejected cleanly: " + err);
    }
    // A config whose target_layer_ids reach num_target_layers counts the target's hidden states (Inco's drafter for
    // Inkling-2): its ids are the taps as they are, the last the final norm's output; the selector's soft cap and its
    // mode come along.
    fs::remove_all(tmp, ec);
    fs::copy(fs::path(dir) / "hf_draft_zlab", tmp, fs::copy_options::recursive, ec);
    {
      std::ifstream in(tmp / "config.json");
      auto cfg = nlohmann::json::parse(in);
      const int n_target = cfg.at("num_target_layers").get<int>();
      cfg["dflash_config"]["target_layer_ids"] = {1, 2, n_target};
      cfg["dflash_config"]["final_logit_softcapping"] = 30.0;
      cfg["dflash_config"]["selector_softcap_mode"] = "after_correction";
      std::ofstream out(tmp / "config.json", std::ios::binary | std::ios::trunc);
      out << cfg.dump();
    }
    {
      flyx::ModelFile f3;
      std::string err;
      const bool ok = f3.open(model, &err) && f3.add(tmp.string(), &err);
      const auto draft = ok ? flyx::models::drafters::directory_draft(f3.companion(0)).config : nlohmann::json::object();
      const auto taps = ok ? draft["taps"].get<std::vector<int>>() : std::vector<int>{};
      const int n_target = ok ? draft["target"]["layers"].get<int>() : -1;
      check(ok && taps == std::vector<int>({1, 2, n_target}) && draft.value("softcap", 0.0) == 30.0 &&
                draft.value("softcap_mode", "") == "after_correction",
            "target_layer_ids that reach num_target_layers are the taps as they are, with the soft cap and its mode: " +
                err);
    }
    fs::remove_all(tmp, ec);
  }
  {
    // DSpine's training-only fields (the refinement's weight, the bridge's kappa) take Tencent's readers' values, and
    // nothing else is read: a negative weight, a bridge key of another kind or a kappa that is no number is refused.
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / ("flyx-dspine-dir-test-" + std::to_string(flyx::os::process_id()));
    std::error_code ec;
    auto refused = [&](const char* what, auto edit) {
      fs::remove_all(tmp, ec);
      fs::copy(fs::path(dir) / "hf_dspine", tmp, fs::copy_options::recursive, ec);
      nlohmann::json cfg;
      {
        std::ifstream in(tmp / "config.json");
        cfg = nlohmann::json::parse(in);
      }
      edit(cfg["dflash_config"]);
      {
        std::ofstream out(tmp / "config.json", std::ios::binary | std::ios::trunc);
        out << cfg.dump();
      }
      flyx::ModelFile f;
      std::string err;
      const bool added = f.open(model, &err) && f.add(tmp.string(), &err);
      flyx::interfaces::ModelOptions o;
      o.drafter = "none";
      check(added && flyx::interfaces::open_model(f, o, &err), "unselected directory skips unsupported semantics: " + err);
      o.speculative = true;
      o.drafter = "dspine";
      check(added && !flyx::interfaces::open_model(f, o, &err) && err.find("DSpine") != std::string::npos,
            std::string("a DSpine config with ") + what + " refused: " + err);
    };
    refused("a negative refinement weight",
            [](nlohmann::json& dc) { dc["selected_prefix_last_write_refine"]["weight"] = -1; });
    refused("a bridge key of another kind", [](nlohmann::json& dc) { dc["selected_prefix_code_bridge"]["scale"] = 2; });
    refused("a kappa that is no number", [](nlohmann::json& dc) { dc["selected_prefix_code_bridge"]["kappa"] = "10"; });
    fs::remove_all(tmp, ec);
  }
  {
    // Another architecture's own drafter (Gemma 4's assistant, tiny_gemma4.py's) beside a model whose hooks do not
    // claim it: refused by its kind, chosen or not.
    for (const char* drafter : {"mtp", "none"}) {
      flyx::ModelFile f;
      std::string err;
      flyx::interfaces::ModelOptions o;
      o.speculative = true;
      o.drafter = drafter;
      const bool refused = with(model, dir + "/tiny_gemma4_assistant", &f) && !flyx::interfaces::open_model(f, o, &err) &&
                           err.find("a drafter of kind 'gemma4_mtp', which a qwen35 model does not run") !=
                               std::string::npos;
      check(refused, std::string("Gemma 4's assistant beside a Qwen3.5, --drafter ") + drafter + ": refused (" + err +
                         ")");
    }
    // Its directory as read: the draft description's kind gemma4_mtp (what models/gemma4 claims), made for the width
    // and vocabulary its config gives its target; and what --drafter calls it (the model lists, a load's mode): mtp.
    const std::string assistant = dir + "/tiny_gemma4_assistant";
    nlohmann::json cfg;
    {
      std::ifstream in(assistant + "/config.json");
      cfg = nlohmann::json::parse(in);
    }
    flyx::ModelFile f;
    if (with(model, assistant, &f)) {
      const auto& draft = f.header()["companions"][0]["draft"];
      check(draft.value("kind", "") == "gemma4_mtp" &&
                draft["target"] == nlohmann::json({{"hidden", cfg.at("backbone_hidden_size")},
                                                   {"vocab", cfg.at("text_config").at("vocab_size")}}),
            "Gemma 4's assistant's directory: kind gemma4_mtp, its target's width and vocabulary: " + draft.dump());
    }
    check(flyx::drafter_source_kind(assistant) == "mtp", "and --drafter's word for it: mtp");
  }
  {
    // Its rotary as transformers reads its config.json (python/convert reads a target's alike: converter), beside
    // the tiny Gemma 4, whose global layers turn a quarter of their heads of 64 at theta 1e6, its sliding ones the
    // whole head at 1e4: a global rotary without partial_rotary_factor turns the whole head (refused beside that
    // target), the config's own share stands in for it, and a config without rope_parameters is Gemma4TextConfig's
    // (the target's); what transformers fails on or turns another way is refused.
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / ("flyx-gemma4-rope-test-" + std::to_string(flyx::os::process_id()));
    std::error_code ec;
    auto opens = [&](const auto& edit, std::string* err) {
      fs::remove_all(tmp, ec);
      fs::copy(fs::path(dir) / "tiny_gemma4_assistant", tmp, fs::copy_options::recursive, ec);
      nlohmann::json cfg;
      {
        std::ifstream in(tmp / "config.json");
        cfg = nlohmann::json::parse(in);
      }
      edit(cfg["text_config"]);
      {
        std::ofstream out(tmp / "config.json", std::ios::binary | std::ios::trunc);
        out << cfg.dump();
      }
      flyx::ModelFile f;
      flyx::interfaces::ModelOptions o;
      o.speculative = true;
      o.drafter = "mtp";
      err->clear();
      return f.open(dir + "/tiny_gemma4.gguf", err) && f.add(tmp.string(), err) &&
             flyx::interfaces::open_model(f, o, err) != nullptr;
    };
    using Edit = std::function<void(nlohmann::json&)>;
    auto global = [](nlohmann::json& tc) -> nlohmann::json& { return tc["rope_parameters"]["full_attention"]; };
    const Edit unshared = [&](nlohmann::json& tc) { global(tc).erase("partial_rotary_factor"); };
    const std::vector<std::pair<std::string, Edit>> opened = {
        {"as transformers wrote it", [](nlohmann::json&) {}},
        {"with its global rotary's share left out and the config's own share of a quarter in its place",
         [&](nlohmann::json& tc) {
           unshared(tc);
           tc["partial_rotary_factor"] = 0.25;
         }},
        {"without rope_parameters (Gemma4TextConfig's, the target's)",
         [](nlohmann::json& tc) { tc.erase("rope_parameters"); }}};
    std::string err;
    for (const auto& [what, edit] : opened) {
      const bool ok = opens(edit, &err);
      check(ok, "Gemma 4's assistant " + what + ": opens beside the tiny Gemma 4" + (ok ? "" : " (" + err + ")"));
    }
    const std::vector<std::tuple<std::string, std::string, Edit>> refusals = {
        {"its global rotary without partial_rotary_factor: the whole head, not the target's quarter",
         "rotary is not its target's (64 dims at theta 1000000; the target's 16 dims at theta 1000000)", unshared},
        {"its global rotary without its rope_type (transformers' default rotary: the whole head)",
         "a rotary its layers do not take", [&](nlohmann::json& tc) { global(tc).erase("rope_type"); }},
        {"its global rotary scaled", "a rotary its layers do not take",
         [&](nlohmann::json& tc) { global(tc)["factor"] = 2.0; }},
        {"its global rotary without its theta", "without full_attention's rope_theta",
         [&](nlohmann::json& tc) { global(tc).erase("rope_theta"); }},
        {"no sliding rotary", "without sliding_attention's rope_theta",
         [](nlohmann::json& tc) { tc["rope_parameters"].erase("sliding_attention"); }}};
    for (const auto& [what, because, edit] : refusals) {
      const bool refused = !opens(edit, &err) && err.find(because) != std::string::npos;
      check(refused, "Gemma 4's assistant, " + what + ": refused (" + err + ")");
    }
    fs::remove_all(tmp, ec);
  }
  return flyx::test::finish("drafter_dir_test");
}
