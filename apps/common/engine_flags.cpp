// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "apps/common/engine_flags.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <filesystem>

#include "apps/common/defaults.h"
#include "apps/common/model_source.h"
#include "apps/common/numbers.h"
#include "core/interfaces/options.h"
#include "core/os/path.h"

namespace flyx::apps {

namespace {

// Whether `path` names a file as given, or with its leading "~" expanded (as fetch_model reads a --shard path).
bool names_file(const std::string& path) {
  std::error_code ec;
  if (std::filesystem::is_regular_file(os::to_path(path), ec)) return true;
  const std::string expanded = expand_user_path(path);
  return expanded != path && std::filesystem::is_regular_file(os::to_path(expanded), ec);
}

}  // namespace

interfaces::ojson chat_template_kwargs_flag(const std::string& value) {
  auto kwargs = interfaces::parse_json(value);
  std::string err;
  if (!valid_chat_kwargs(kwargs, &err)) {
    std::fprintf(stderr, "error: --chat-template-kwargs %s\n", err.c_str());
    std::exit(2);
  }
  return kwargs;
}

SamplingMode thinking_profile_flag(const std::string& value) {
  if (value == "thinking") return SamplingMode::Thinking;
  if (value == "thinking_coding") return SamplingMode::ThinkingCoding;
  std::fprintf(stderr, "error: --sampling-profile expects thinking or thinking_coding\n");
  std::exit(2);
}

void SamplingOverrides::apply(SamplingParams* sp) const {
  if (temperature) sp->temperature = *temperature;
  if (top_p) sp->top_p = *top_p;
  if (top_k) sp->top_k = *top_k;
  if (presence_penalty) sp->presence_penalty = *presence_penalty;
  if (frequency_penalty) sp->frequency_penalty = *frequency_penalty;
  apply_controls(sp);
}

bool sampling_flag(const std::string& a, const std::function<std::string()>& value, SamplingOverrides* out,
                   bool cli_only) {
  if (a == "--temperature") out->temperature = float(number_flag("--temperature", value(), 0, 100));
  else if (a == "--top-p") out->top_p = float(number_flag("--top-p", value(), 0, 1));
  else if (a == "--top-k") out->top_k = whole_flag("--top-k", value(), 0, INT_MAX);
  else if (a == "--presence-penalty") out->presence_penalty = float(number_flag("--presence-penalty", value(), -2, 2));
  else if (a == "--frequency-penalty")
    out->frequency_penalty = float(number_flag("--frequency-penalty", value(), -2, 2));
  else if (cli_only && a == "--seed") out->seed = seed_flag("--seed", value());
  else if (cli_only && a == "--accept-min-p") out->accept_min_p = float(number_flag("--accept-min-p", value(), 0, 1));
  else if (cli_only && a == "--accept-typical")
    out->accept_typical = float(number_flag("--accept-typical", value(), 0, 1));
  else return false;
  return true;
}

void add_shard_files(const std::string& value, std::vector<std::string>* shards) {
  if (names_file(value)) {
    shards->push_back(value);
    return;
  }
  for (size_t at = 0; at <= value.size();) {
    const size_t comma = std::min(value.find(',', at), value.size());
    if (comma > at) shards->push_back(value.substr(at, comma - at));
    at = comma + 1;
  }
}

bool engine_flag(const std::string& a, const std::function<std::string()>& value, EngineOptions* eo) {
  if (a == "--ctx") {
    const std::string v = value();
    eo->ctx_max = v == "max";
    if (!eo->ctx_max) eo->max_ctx = whole_flag("--ctx", v, 1, kMaxCtx);
    eo->ctx_given = true;
  } else if (a == "--auto") {
    const std::string v = value();
    if (!plan::parse_auto_level(v, &eo->auto_level))
      std::fprintf(stderr, "error: --auto default or aggressive, not '%s'\n", v.c_str()), std::exit(2);
  } else if (a == "--prefill-chunk") {
    eo->prefill_chunk = whole_flag("--prefill-chunk", value(), 1, INT_MAX);
  } else if (a == "--kv") {
    const std::string v = value();
    if (v != "fp8" && v != "nvfp4" && v != "16")
      std::fprintf(stderr, "error: --kv fp8, nvfp4 or 16\n"), std::exit(2);
    eo->kv = v == "fp8" ? FLYX_KV_FP8 : v == "nvfp4" ? FLYX_KV_NVFP4 : FLYX_KV_16;
  } else if (a == "--kv-gpu") {
    eo->kv_gpu = whole_flag("--kv-gpu", value(), 0, INT_MAX);
  } else if (a == "--kv-copy-gpu") {
    eo->kv_copy_gpu = whole_flag("--kv-copy-gpu", value(), 0, INT_MAX);
  } else if (a == "--kv-ram") {
    eo->kv_ram = gb_or_auto_flag("--kv-ram", value());
  } else if (a == "--vram-reserve") {
    eo->vram_reserve = gb_or_auto_flag("--vram-reserve", value());
  } else if (a == "--ram-reserve") {
    eo->ram_reserve = gb_or_auto_flag("--ram-reserve", value());
  } else if (a == "--kv-method") {
    const std::string v = value();
    interfaces::KvMethodSpec spec;
    std::string err;
    if (!interfaces::parse_kv_method(v, &spec, &err))
      std::fprintf(stderr, "error: %s\n", err.c_str()), std::exit(2);
    eo->kv_method = v;
  } else if (a == "--ple") {
    std::string error;
    if (!interfaces::parse_ple_placement(value(), &eo->ple_placement, &error))
      std::fprintf(stderr, "error: %s\n", error.c_str()), std::exit(2);
  } else if (a == "--ple-hot-mb") {
    eo->ple_hot_bytes = uint64_t(whole_flag("--ple-hot-mb", value(), 0, INT_MAX)) << 20;
  } else if (a == "--backend-opt") {
    eo->backend_options += (eo->backend_options.empty() ? "" : ",") + value();
  } else if (a == "--backend") {
    eo->backend = value();
  } else if (a == "--no-spec") {
    eo->speculative = false;
  } else if (a == "--no-lookup") {
    eo->lookup = false;
    eo->lookup_given = true;
  } else if (a == "--draft-trees" || a == "--no-draft-trees") {
    eo->draft_trees = a == "--draft-trees";
    eo->draft_trees_given = true;
  } else if (a == "--width") {
    eo->width = whole_flag("--width", value(), 0, kMaxDraftWidth);
  } else if (a == "--cycle") {
    const std::string v = value();
    eo->cycle.clear();
    for (size_t at = 0; at <= v.size();) {
      const size_t comma = std::min(v.find(',', at), v.size());
      eo->cycle.push_back(size_t(whole_flag("--cycle", v.substr(at, comma - at), 0, INT_MAX)));
      at = comma + 1;
    }
  } else if (a == "--drafter") {
    const std::string v = value();
    interfaces::DrafterMode mode;
    if (!interfaces::parse_drafter_mode(v, &mode))
      std::fprintf(stderr, "error: unknown drafter '%s' (%s)\n", v.c_str(), interfaces::drafter_mode_words().c_str()),
          std::exit(2);
    eo->drafter = v;
  } else if (a == "--drafter-file") {
    eo->drafter_files.push_back(value());
  } else if (a == "--shard" || a == "--ple-file") {
    add_shard_files(value(), &eo->shards);
  } else if (a == "--lora") {
    eo->lora_file = value();
  } else if (a == "--mmproj") {
    eo->mmproj_file = value();
  } else if (a == "--prefer") {
    const std::string v = value();
    if (v != "context" && v != "quality")
      std::fprintf(stderr, "error: --prefer takes context or quality, not '%s'\n", v.c_str()), std::exit(2);
    eo->prefer_quality = v == "quality";
  } else if (a == "--workload") {
    const std::string v = value();
    plan::WorkloadKind kind;
    if (!plan::parse_workload_kind(v, &kind))
      std::fprintf(stderr, "error: --workload takes auto, chat, agent or batch, not '%s'\n", v.c_str()), std::exit(2);
    eo->workload.kind = kind;
  } else if (a == "--first-output-weight") {
    // Refused with the range as the help and a request's refusal write it (number_flag's %g writes 1e+06).
    const std::string v = value();
    double weight = 0.0;
    if (!parse_number(v, 0.0, plan::kMaxFirstOutputWeight, &weight))
      std::fprintf(stderr, "error: --first-output-weight %s: takes a number from 0 to 1e6\n", v.c_str()), std::exit(2);
    eo->workload.first_output_weight = weight;
  } else if (a == "--no-vision") {
    eo->vision = false;
  } else if (a == "--vision-offload") {
    eo->vision_device = "disk";
  } else if (a == "--vision-device") {
    const std::string v = value();
    std::string err;
    if (!interfaces::parse_vision_device(v, nullptr, &eo->vision_device, &err))
      std::fprintf(stderr, "error: %s\n", err.c_str()), std::exit(2);
  } else if (a == "--vision-quant") {
    const std::string v = value();
    std::string err;
    if (!interfaces::parse_vision_quant(v, nullptr, &eo->vision_quant, &err))
      std::fprintf(stderr, "error: %s\n", err.c_str()), std::exit(2);
  } else if (a == "--vision-max-tokens") {
    eo->vision_max_tokens = whole_flag("--vision-max-tokens", value(), 16, kMaxCtx);
  } else if (a == "--activations") {
    eo->activations = value();
  } else if (a == "--chat-template") {
    const std::string path = value();
    if (!read_text_file(path, &eo->chat_template))
      std::fprintf(stderr, "error: cannot read %s\n", path.c_str()), std::exit(2);
  } else if (a == "--resource-plan-file" || a == "--resource-plan") {
    eo->resource_plan_file = value();
  } else {
    return false;
  }
  return true;
}

std::string engine_flags_help() {
  return "  --auto LEVEL         flyx chooses what no flag below names from the GPU, the memory and the model, by what each\n"
         "                       choice would do there; LEVEL says how much precision that may cost: default (only what\n"
         "                       was verified on this model at this context) or aggressive (any small measured loss)\n"
         "  --ctx N|max          default max fits the largest context up to the training limit\n"
         "                       an explicit length must fit without shrinking\n"
         "  --prefill-chunk N    request a prefill width in rows, adjusted for backend alignment\n"
         "                       by default the planner chooses a split for each prompt\n"
         "  --kv fp8|nvfp4|16    the K/V cache: fp8 (e4m3, a scale per position and head: half the memory and\n"
         "                       attention reads), nvfp4 (4-bit K/V, about 0.58x FP8's bytes; CUDA, not on Inkling-2)\n"
         "                       or 16 (binary16, llama.cpp's); by default --auto's choice, from the model's own:\n"
         "                       nvfp4 on Muse Glimmer 1.5 global layers, 16 on Gemma 4 (which has no head-dim-512\n"
         "                       scaled kernels yet), else fp8 where the kernels support it\n"
         "  --kv-ram GB|auto     host memory for the K/V a context's GPU part does not hold: the GPU reads it over\n"
         "                       the bus, the same bits, slower past that part (default auto: what the machine can\n"
         "                       spare, serve's --host-cache getting what it leaves; 0: none, the context shrinks\n"
         "                       to fit the GPU)\n"
         "  --vram-reserve GB|auto\n"
         "                       VRAM kept free for the driver and desktop (default auto: max 384 MiB or 2.5% of\n"
         "                       VRAM, 832 MiB on WSL2; 0 lets a dedicated/headless machine use all free VRAM)\n"
         "  --ram-reserve GB|auto\n"
         "                       host RAM kept free when --kv-ram is auto (default auto: max 2 GiB or 1/16 of RAM;\n"
         "                       0 lets a dedicated/headless machine use all available RAM)\n"
         "  --kv-gpu N           keep at most N tokens' K/V on the GPU, the rest in host memory (default: as many\n"
         "                       as fit)\n"
         "  --kv-copy-gpu N      with K/V in host memory: keep the strata copy of at most N layers on the GPU, the\n"
         "                       others' in host memory, each copied to the GPU while the layers before it run\n"
         "                       (default: as many as fit)\n"
         "  --kv-method M       how rounds read the K/V: auto[:BITS] (the default: every position while the K/V\n"
         "                       is on the GPU, then strata once it spills to host memory; BITS default 2),\n"
         "                       exact (every position, every step) or strata[:BITS] (a BITS-bit\n"
         "                       copy of every position on the GPU, the positions a row attends to most read again\n"
         "                       from the cache; BITS 2 to 4, default 2); draft trees read every position: a\n"
         "                       DSpark drafter reads so under auto, EAGLE-4 drafts its trees there only where\n"
         "                       the whole context reads exactly\n"
         "  --backend B          cuda | cpu_ref (default: the build's cuda, cpu_ref in a build without it; a CUDA\n"
         "                       backend that cannot run here is an error, never cpu_ref in its place); cuda runs on\n"
         "                       the first GPU CUDA lists: CUDA_VISIBLE_DEVICES=N in the environment makes that GPU N\n"
         "  --ple PLACE          n-gram table placement: auto, gpu, host or disk\n"
         "  --ple-hot-mb N       maximum RAM for cached n-gram rows on disk, in MiB (default 96; 0: none)\n"
         "  --backend-opt K=V    a backend option (repeatable; also FLYX_BACKEND_OPTIONS=K=V,...)\n"
         "  --no-spec            plain decoding, ignore the drafter\n"
         "  --no-lookup          no rounds drafted from the text itself where it repeats\n"
         "  --draft-trees        the drafter also drafts trees (DFlash2, DSpark: its candidates, best first by\n"
         "                       their calibrated probabilities; EAGLE-4: a beam a step), chosen per round by cost and\n"
         "                       acceptance like its chains (also FLYX_DRAFT_TREES=1); with --width N, its tree of N\n"
         "                       drafts in place of its chain; on by default (without --width) with a DFlash2,\n"
         "                       DSpark or EAGLE-4 drafter on an attention-only target (Qwen3, Llama, Muse\n"
         "                       Glimmer), and with EAGLE-4 beside a gated delta net (Qwen3.5) too, where the GPU\n"
         "                       holds every layer beside them (else chains); never on a target whose layers\n"
         "                       read a round's rows in order (Inkling-2)\n"
         "  --no-draft-trees     chains only (also FLYX_DRAFT_TREES=0)\n"
         "  --drafter D          mtp | dflash2 | dflash | dspark | dspine | eagle4 | all | none; with several, the\n"
         "                       drafter is chosen every round (default: every drafter given in a file of its own,\n"
         "                       and the model file's MTP layer if it has one, else its block drafter (DFlash2,\n"
         "                       DFlash, DSpark, DSpine or EAGLE-4); on CUDA a block drafter only where it costs\n"
         "                       the model no room on the GPU and the model has no MTP layer, or where its rounds\n"
         "                       pay for it, its and the model's without it both measured; the MTP layer beside it\n"
         "                       only where its measured rounds pay for it too (--auto); --backend cpu_ref keeps\n"
         "                       every drafter nobody named).\n"
         "                       Where EAGLE-4 drafts (eagle4, all, or kept by --auto), MTP does not.\n"
         "  --drafter-file F     a drafter in a file of its own (repeatable): the MTP layer from a GGUF, for a GGUF\n"
         "                       without it (unsloth's MTP/mtp-*.gguf; a Gemma 4 model's is its assistant), Gemma 4's\n"
         "                       assistant as Google ships it (its directory: the model's MTP drafter), or a block\n"
         "                       drafter: DFlash2 (its .flyx file from python/convert --draft alone, its authors'\n"
         "                       directory, or its GGUF file), z-lab's DFlash, DeepSpec's DSpark, Tencent's DSpine or\n"
         "                       EAGLE-4 (its directory or .flyx file), for a model of either format\n"
         "  --shard F[,F...]     more files of a GGUF model (repeatable; also --ple-file): one of its split's\n"
         "                       files from another directory, or an extra shard such as llama.cpp's PLE-only\n"
         "                       GGUF (--ple-only) beside its PLE-less one (--no-ple); an extra file of one tensor\n"
         "                       replaces that tensor, a split holding only it may be absent (llama.cpp's --shard;\n"
         "                       its --ple alias is --ple-file here: --ple is the table's placement); a value\n"
         "                       that names a file is that one file, commas in its path and all\n"
         "  --lora PATH|HF       a LoRA adapter: a Hugging Face PEFT folder (adapter_config.json and\n"
         "                       adapter_model.safetensors), a packed 4-bit/8-bit patch-packed-1 .safetensors file\n"
         "                       (or folder holding one), or org/name[:FOLDER] on the Hub; run unmerged beside the\n"
         "                       model's linears\n"
         "  --mmproj F           multimodal vision projector GGUF (mmproj-*.gguf) beside the model file\n"
         "  --prefer P           context | quality: the tier a Hub repository of .flyx tiers measured for this\n"
         "                       card takes when the name says none (default context: the longest context; quality:\n"
         "                       the finer quantization)\n"
         "  --workload W         who reads the replies, and so what their time is worth: chat (a person reading the\n"
         "                       stream: the time to its first output weighs 10 beside the whole reply's), agent (a\n"
         "                       program taking the whole reply: its whole time), batch (throughput: the whole time,\n"
         "                       the queue's wait not counted) or auto (the default: a streamed reply as chat, one\n"
         "                       returned whole as agent); a request's \"workload\" overrides it\n"
         "  --first-output-weight X\n"
         "                       what the time to a reply's first output weighs beside its whole time, in place of\n"
         "                       the workload's (0 to 1e6); a request's \"workload\" or \"first_output_weight\"\n"
         "                       overrides it\n"
         "  --no-vision          do not load a vision encoder even if a projector is available\n"
         "  --vision-offload     offload vision weights to an auto-deleted temp file on disk (0 VRAM, 0 locked RAM)\n"
         "  --vision-device D    disk | host | gpu | auto (default disk: 0 VRAM & 0 locked RAM, streamed via OS page\n"
         "                       cache; host keeps pinned RAM; auto uses GPU when >= 8 GB free after weights)\n"
         "  --vision-quant Q     q8 | exact | nvfp4 (default q8: Q8_0 linear weights, ~46% smaller; exact keeps\n"
         "                       file precision; nvfp4 ~70% smaller)\n"
         "  --vision-max-tokens N cap merged visual tokens per image (default: auto by context and detail)\n"
         "  --width N            fix the model drafter's width at N, up to its maximum (default: chosen per round;\n"
         "                       with --draft-trees, a tree of N drafts, at most 15)\n"
         "                       prompt lookup can still verify 15 drafts from earlier text (disable with --no-lookup)\n"
         "  --cycle I,J,...      measurements: launch these rounds in turn (indices into the rounds -v lists),\n"
         "                       no lookup round, instead of choosing\n"
         "  --activations P[/D]  the inputs of prefill passes / of rounds (D = P where left out): q8 (GGML\n"
         "                       blocks, their default: llama.cpp's), bf16 or mxfp8 or mxfp8/q8 (gpt-oss's MXFP4\n"
         "                       experts: as vLLM, as SGLang (sm_120), or SGLang's prefill with llama.cpp's rounds),\n"
         "                       nvfp4/bf16 or nvfp4 (NVFP4 weights' NVFP4 prefill whatever the file says),\n"
         "                       exact (every format's own rounding everywhere); default: as the file has it\n"
         "  --chat-template F    a Jinja chat template file instead of the model's\n"
          "  --resource-plan-file F hand-written JSON plan (tools/plans/README.md): the shape, per-object placement\n"
          "                       and pull-ahead the resource walk runs; validated against the manifest and the\n"
          "                       device/pinned budgets at load, and refused if the request runs another shape;\n"
          "                       default is automatic placement (--resource-plan is the same flag)\n";
}

}  // namespace flyx::apps
