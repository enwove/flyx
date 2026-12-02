// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A repository's flyx-tiers.json choosing its .flyx tier for a machine (apps/common/model_source.h: pick_tier): the
// largest card measured that the GPU holds with its display state, the RAM column the machine has, the long-context
// or the quality pick and the other where one is missing or does not load, a card too small, and manifests refused.
#include <string>
#include <vector>

#include "apps/common/model_source.h"
#include "tests/common/check.h"

using namespace flyx::apps;
using flyx::test::check;

namespace {

constexpr uint64_t kGiB = 1ull << 30;

const std::vector<std::string> kFiles = {"Qwen3.8-27B-UD-IQ3_XXS.flyx", "Qwen3.8-27B-UD-IQ3_S.flyx",
                                         "Qwen3.8-27B-IQ4_XS.flyx"};

std::string ctx(int r16, int r32, int r48, int r64) {
  return R"({"16": )" + std::to_string(r16) + R"(, "32": )" + std::to_string(r32) + R"(, "48": )" +
         std::to_string(r48) + R"(, "64": )" + std::to_string(r64) + "}";
}

std::string pick(const std::string& file, const std::string& ctx_json) {
  return R"({"file": ")" + file + R"(", "drafter": "mtp", "tok_s": 200.0, "ctx": )" + ctx_json + "}";
}

// 16 GB with a display and headless, 24 GB with a display (its quality tier alone, not loading under 48 GB of RAM).
std::string manifest(const std::string& format = "1", const std::string& extra_card = "") {
  return R"({"format": )" + format + R"(, "model": "Qwen3.8-27B",
    "measured": {"flyx": "abc123", "date": "2026-11-30", "min_ctx": 32768, "vram_others_gib": 2.5},
    "rams": [16, 32, 48, 64], "smaller": "Enwove/Qwen3.5-9B-flyx",
    "cards": [
      {"vram_gb": 16, "card_mib": 16303, "headless": false,
       "quality": )" + pick("Qwen3.8-27B-UD-IQ3_S.flyx", ctx(54272, 54272, 54272, 54272)) + R"(,
       "long_context": )" + pick("Qwen3.8-27B-UD-IQ3_XXS.flyx", ctx(201728, 262144, 262144, 262144)) + R"(},
      {"vram_gb": 16, "card_mib": 16303, "headless": true,
       "quality": )" + pick("Qwen3.8-27B-UD-IQ3_S.flyx", ctx(65536, 65536, 65536, 65536)) + R"(,
       "long_context": )" + pick("Qwen3.8-27B-UD-IQ3_XXS.flyx", ctx(262144, 262144, 262144, 262144)) + R"(},
      {"vram_gb": 24, "card_mib": 24564, "headless": false,
       "quality": )" + pick("Qwen3.8-27B-IQ4_XS.flyx", ctx(0, 0, 131072, 131072)) + "}" + extra_card + "]}";
}

Machine machine(uint64_t gpu_mib, std::optional<bool> display, double ram_gib) {
  return {gpu_mib, display, uint64_t(ram_gib * double(kGiB)), {}};
}

struct Got {
  bool ok = false;
  TierPick pick;
  std::string err;
};
Got choose(const std::string& text, const Machine& m, bool prefer_quality = false) {
  Got g;
  g.ok = pick_tier(text, kFiles, m, prefer_quality, &g.pick, &g.err);
  return g;
}

bool refused(const std::string& text, const std::string& why) {
  const Got g = choose(text, machine(16303, true, 32));
  return !g.ok && g.err.find(why) != std::string::npos;
}

}  // namespace

int main() {
  const std::string m = manifest();
  // A 16 GB card with a display, 32 GB of RAM: the long-context tier, the quality one named beside it.
  Got g = choose(m, machine(16303, true, 32));
  check(g.ok && g.pick.file == "Qwen3.8-27B-UD-IQ3_XXS.flyx", "16 GB with a display: the long-context tier");
  check(g.pick.drafter == "mtp", "the pick's drafter, as the entry measured it: " + g.pick.drafter);
  check(g.pick.reason == "16 GB card (16303 MiB, a display on it), 32 GB RAM: UD-IQ3_XXS, 262144 tokens with mtp "
                         "(long context; --prefer quality: UD-IQ3_S, 54272 tokens)",
        "the reason: " + g.pick.reason);
  g = choose(m, machine(16303, true, 32), /*prefer_quality=*/true);
  check(g.ok && g.pick.file == "Qwen3.8-27B-UD-IQ3_S.flyx", "--prefer quality: the quality tier");
  check(g.pick.reason.ends_with("UD-IQ3_S, 54272 tokens with mtp (quality; --prefer context: UD-IQ3_XXS, 262144 "
                                "tokens)"),
        "its reason names the long-context one: " + g.pick.reason);

  // Headless: the entry measured headless; a display not known of: taken as one.
  g = choose(m, machine(16303, false, 16));
  check(g.ok && g.pick.file == "Qwen3.8-27B-UD-IQ3_XXS.flyx" &&
            g.pick.reason.starts_with("16 GB card (16303 MiB, headless), 16 GB RAM: UD-IQ3_XXS, 262144 tokens"),
        "headless: the headless entry's context: " + g.pick.reason);
  // Of a card size, a headless card's own entry before one with a display that has more MiB.
  std::string more_mib = m;
  const std::string headless_entry = R"("card_mib": 16303, "headless": true)";
  more_mib.replace(more_mib.find(headless_entry), headless_entry.size(), R"("card_mib": 16300, "headless": true)");
  g = choose(more_mib, machine(16303, false, 16));
  check(g.ok && g.pick.reason.starts_with("16 GB card (16303 MiB, measured on 16300, headless), 16 GB RAM: UD-IQ3_XXS, "
                                          "262144 tokens"),
        "headless: its own entry of the size before a display's with more MiB: " + g.pick.reason);
  g = choose(m, machine(16303, std::nullopt, 16));
  check(g.ok && g.pick.reason.starts_with("16 GB card (16303 MiB, a display taken to be on it), 16 GB RAM: "
                                          "UD-IQ3_XXS, 201728 tokens"),
        "display unknown: the entry with a display: " + g.pick.reason);

  // The RAM column: the most the machine has, a few percent short of what is fitted counted as fitted.
  check(choose(m, machine(16303, true, 15.5)).pick.reason.find("16 GB RAM: UD-IQ3_XXS, 201728") != std::string::npos,
        "15.5 GiB reported: the 16 GB column");
  check(choose(m, machine(16303, true, 31.1)).pick.reason.find("32 GB RAM: UD-IQ3_XXS, 262144") != std::string::npos,
        "31.1 GiB reported: the 32 GB column");
  check(choose(m, machine(16303, true, 8)).pick.reason.find(", 16 GB RAM:") != std::string::npos,
        "less RAM than every column: the smallest");
  check(choose(m, machine(16303, true, 128)).pick.reason.find(", 64 GB RAM:") != std::string::npos,
        "more RAM than every column: the largest");

  // A larger card takes the largest entry it holds; with no long-context pick there, the quality one.
  g = choose(m, machine(24564, true, 64));
  check(g.ok && g.pick.file == "Qwen3.8-27B-IQ4_XS.flyx", "24 GB: its entry's quality tier");
  check(g.pick.reason == "24 GB card (24564 MiB, a display on it), 64 GB RAM: IQ4_XS, 131072 tokens with mtp "
                         "(quality: no long context tier measured for this card)",
        "the reason says the long-context tier is missing: " + g.pick.reason);
  g = choose(m, machine(32607, true, 48));
  check(g.ok && g.pick.file == "Qwen3.8-27B-IQ4_XS.flyx" &&
            g.pick.reason.starts_with("24 GB card (32607 MiB, measured on 24564, a display on it), 48 GB RAM"),
        "a card larger than every entry: the largest: " + g.pick.reason);
  // Its pick does not load with 32 GB of RAM: the next smaller entry's.
  g = choose(m, machine(24564, true, 32));
  check(g.ok && g.pick.file == "Qwen3.8-27B-UD-IQ3_XXS.flyx" && g.pick.reason.starts_with("16 GB card (24564 MiB, "),
        "nothing of the 24 GB entry loads with 32 GB RAM: the 16 GB entry's: " + g.pick.reason);
  // The preferred pick does not load with this RAM, the other does.
  const std::string tight = manifest("1", R"(, {"vram_gb": 32, "card_mib": 32607, "headless": true,
       "quality": )" + pick("Qwen3.8-27B-IQ4_XS.flyx", ctx(0, 98304, 98304, 98304)) + R"(,
       "long_context": )" + pick("Qwen3.8-27B-UD-IQ3_XXS.flyx", ctx(262144, 262144, 262144, 262144)) + "}");
  g = choose(tight, machine(32607, false, 16), /*prefer_quality=*/true);
  check(g.ok && g.pick.file == "Qwen3.8-27B-UD-IQ3_XXS.flyx" &&
            g.pick.reason.ends_with("(long context: the quality tier does not load with 16 GB RAM)"),
        "the quality tier not loading with 16 GB: the long-context one: " + g.pick.reason);
  g = choose(tight, machine(32607, true, 64));
  check(g.ok && g.pick.reason.starts_with("24 GB card"), "a headless entry is not a card with a display's");

  // A card smaller than every entry: the smaller repository named.
  g = choose(m, machine(12227, true, 32));
  check(!g.ok && g.err == "this card (12227 MiB) is smaller than the smallest this repository was measured for "
                          "(16303 MiB); try Enwove/Qwen3.5-9B-flyx",
        "too small: " + g.err);
  const std::string headless_only = R"({"format": 1, "rams": [32], "cards": [{"vram_gb": 16, "card_mib": 16303,
      "headless": true, "long_context": )" + pick("Qwen3.8-27B-UD-IQ3_XXS.flyx", R"({"32": 131072})") + "}]}";
  g = choose(headless_only, machine(16303, true, 32));
  check(!g.ok && g.err == "this repository's tiers were measured on headless cards alone, and this card "
                          "(16303 MiB) has a display on it; move the display to another GPU",
        "headless only: " + g.err);
  std::string headless_smaller = headless_only;
  headless_smaller.replace(headless_smaller.find(R"("cards")"), 0, R"("smaller": "Enwove/Qwen3.5-9B-flyx", )");
  g = choose(headless_smaller, machine(16303, std::nullopt, 32));
  check(!g.ok && g.err == "this repository's tiers were measured on headless cards alone, and this card "
                          "(16303 MiB) has a display on it as far as flyx can tell; try Enwove/Qwen3.5-9B-flyx, "
                          "or move the display to another GPU",
        "headless only, the smaller repository named: " + g.err);
  g = choose(headless_only, machine(16303, false, 32));
  check(g.ok && g.pick.file == "Qwen3.8-27B-UD-IQ3_XXS.flyx", "headless only, on a headless card");
  const std::string none_loads = R"({"format": 1, "rams": [32], "cards": [{"vram_gb": 16, "card_mib": 16303,
      "headless": false, "long_context": )" + pick("Qwen3.8-27B-UD-IQ3_XXS.flyx", R"({"32": 0})") + "}]}";
  g = choose(none_loads, machine(16303, true, 32));
  check(!g.ok && g.err.find("no tier this repository was measured with loads") != std::string::npos,
        "nothing loads: " + g.err);

  // No GPU: nothing picked, the repository asks for a name as before.
  g = choose(m, machine(0, std::nullopt, 32));
  check(g.ok && g.pick.file.empty(), "no GPU: no pick");

  // Manifests refused: another format, a field of the wrong type, a file that is no tier, ctx keys not the rams.
  check(refused(manifest("2"), "format 2, and this flyx reads format 1"), "format 2");
  check(refused(manifest("\"1\""), "no format number"), "a format that is no number");
  check(refused("not json", "no JSON object"), "no JSON");
  check(refused(R"({"format": 1, "rams": [16, 16], "cards": []})", "holds 16 twice"), "a ram twice");
  check(refused(R"({"format": 1, "rams": [16.5], "cards": []})", "no whole number of GB"), "a ram of a fraction");
  check(refused(R"({"format": 1, "rams": [16], "cards": []})", "\"cards\" is no list of cards"), "no cards");
  check(refused(R"({"format": 1, "rams": [16], "smaller": 3, "cards": []})", "\"smaller\" is no string"),
        "a smaller repository that is no string");
  const auto one_card = [](const std::string& fields) {
    return R"({"format": 1, "rams": [16], "cards": [{)" + fields + "}]}";
  };
  const std::string good_pick = pick("Qwen3.8-27B-UD-IQ3_XXS.flyx", R"({"16": 65536})");
  check(!refused(one_card(R"("vram_gb": 16, "card_mib": 16303, "headless": false, "quality": )" + good_pick), "x"),
        "a well-formed card read");
  check(refused(one_card(R"("vram_gb": 16, "card_mib": -1, "headless": false)"), "card_mib is no whole number"),
        "card_mib negative");
  check(refused(one_card(R"("vram_gb": 16, "card_mib": 16303.5, "headless": false)"), "card_mib is no whole number"),
        "card_mib a fraction");
  check(refused(one_card(R"("vram_gb": "16", "card_mib": 16303, "headless": false)"), "vram_gb is no positive"),
        "vram_gb a string");
  check(refused(one_card(R"("vram_gb": 16, "card_mib": 16303, "headless": "no")"), "headless is neither"),
        "headless a string");
  check(refused(one_card(R"("vram_gb": 16, "card_mib": 16303, "headless": false, "quality": )" +
                         pick("Qwen3.8-27B-Q8_0.flyx", R"({"16": 65536})")),
                "names Qwen3.8-27B-Q8_0.flyx, which is no .flyx tier"),
        "a file not in the repository");
  check(refused(one_card(R"("vram_gb": 16, "card_mib": 16303, "headless": false, "quality": )" +
                         pick("Qwen3.8-27B-UD-IQ3_XXS.flyx", R"({"16": 65536, "24": 65536})")),
                "has \"24\", which is none of the rams"),
        "a ctx key that is no ram");
  check(refused(one_card(R"("vram_gb": 16, "card_mib": 16303, "headless": false, "quality": )" +
                         pick("Qwen3.8-27B-UD-IQ3_XXS.flyx", "{}")),
                "ctx lacks one of the rams"),
        "a ram without its ctx");
  check(refused(one_card(R"("vram_gb": 16, "card_mib": 16303, "headless": false, "quality": )" +
                         pick("Qwen3.8-27B-UD-IQ3_XXS.flyx", R"({"16": -5})")),
                "no whole number of tokens"),
        "a negative ctx");
  check(refused(one_card(R"("vram_gb": 16, "card_mib": 16303, "headless": false, "quality": {"file": 7})"),
                "quality.file is no string"),
        "a file that is no string");
  const auto with_drafter = [&](const std::string& drafter_field) {
    return one_card(R"("vram_gb": 16, "card_mib": 16303, "headless": false, "long_context": )"
                    R"({"file": "Qwen3.8-27B-UD-IQ3_XXS.flyx", )" + drafter_field + R"("ctx": {"16": 1}})");
  };
  for (const std::string bad : {R"("drafter": 1, )", "", R"("drafter": "", )", R"("drafter": "plain", )"})
    check(refused(with_drafter(bad), "long_context.drafter is no --drafter word (mtp, dflash2"),
          "a drafter absent, empty, no string or no --drafter word refused: " + bad);
  TierPick plain;
  std::string why;
  check(pick_tier(with_drafter(R"("drafter": "none", )"), kFiles, machine(16303, true, 16), false, &plain, &why) &&
            plain.drafter == "none" && plain.reason.find("UD-IQ3_XXS, 1 tokens, no drafter (") != std::string::npos,
        "a pick measured decoding plainly: drafter none, the log says no drafter: " + plain.reason + why);
  check(refused(one_card(R"("vram_gb": 16, "card_mib": 16303, "headless": false, "quality": )"
                         R"({"file": "Qwen3.8-27B-UD-IQ3_XXS.flyx", "drafter": "mtp", "tok_s_card": "yes", )"
                         R"("ctx": {"16": 1}})"),
                "quality.tok_s_card is neither true nor false"),
        "a tok_s_card that is no boolean");
  check(refused(R"({"format": 1, "rams": [16, [[1]]], "cards": []})", "\"rams\" holds an array, no whole number"),
        "a ram that is an array named by its type, not written out");
  check(refused(R"({"format": 1, "rams": [32, 16, 32], "cards": []})", "holds 32 twice"), "a ram twice, unsorted");
  check(refused(R"({"format": 1, "model": )" + std::string(100, '[') + std::string(100, ']') + "}",
                "nested more than 64 deep"),
        "a manifest nested past 64 levels refused before it is parsed");
  // The repository's listing not known (a snapshot read offline): any name a tier can have, as the Hub's listing takes
  // them (".flyx" in any case), and no other.
  const auto named = [&](const std::string& file) {
    TierPick p;
    std::string e;
    const std::string text = one_card(R"("vram_gb": 16, "card_mib": 16303, "headless": false, "long_context": )"
                                      R"({"file": ")" + file + R"(", "drafter": "mtp", "ctx": {"16": 1}})");
    return pick_tier(text, {}, machine(16303, true, 16), false, &p, &e) ? p.file : "refused: " + e;
  };
  check(named("Tiny-Q8_0.FLYX") == "Tiny-Q8_0.FLYX", "listing not known: .FLYX taken as the Hub takes it");
  for (const std::string bad : {"sub/Tiny-Q8_0.flyx", "Tiny Q8_0.flyx", "Tiny@Q8_0.flyx", "Tiny-Q8_0.gguf"})
    check(named(bad).find("which is no .flyx tier at the repository's top") != std::string::npos,
          "listing not known: a name no tier can have refused: " + bad);
  return flyx::test::finish("pick_tier_test");
}
