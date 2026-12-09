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

bool engine_flag(const std::string& a, const std::function<std::string()>& value, EngineOptions* eo) {
  if (a == "--ctx") {
    const std::string v = value();
    eo->ctx_max = v == "max";
    if (!eo->ctx_max) eo->max_ctx = whole_flag("--ctx", v, 1, kMaxCtx);
    eo->ctx_given = true;
  } else if (a == "--prefill-chunk") {
    eo->prefill_chunk = whole_flag("--prefill-chunk", value(), 1, INT_MAX);
  } else if (a == "--kv") {
    const std::string v = value();
    if (v != "fp8" && v != "16") std::fprintf(stderr, "error: --kv fp8 or --kv 16\n"), std::exit(2);
    eo->kv = v == "fp8" ? FLYX_KV_FP8 : FLYX_KV_16;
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
  } else if (a == "--gpu-experts" || a == "--gpu-layers") {
    const auto cap = whole_flag(a.c_str(), value(), 0, INT_MAX);
    if (a == "--gpu-experts") eo->gpu_experts = int(cap);
    else eo->gpu_layers = int(cap);
  } else if (a == "--joint-fit" || a == "--plan-switch") {
    const std::string v = value();
    std::string canonical, err;
    if (!interfaces::parse_engine_policy(a, v, nullptr, &canonical, &err))
      std::fprintf(stderr, "error: %s\n", err.c_str()), std::exit(2);
    if (a == "--joint-fit") eo->joint_fit = canonical;
    else eo->plan_switch = canonical;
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
    // One file where the whole value names one (a folder "local, tables" holds it), else a comma-separated list.
    const std::string v = value();
    if (names_file(v)) {
      eo->shards.push_back(v);
    } else {
      for (size_t at = 0; at <= v.size();) {
        const size_t comma = std::min(v.find(',', at), v.size());
        if (comma > at) eo->shards.push_back(v.substr(at, comma - at));
        at = comma + 1;
      }
    }
  } else if (a == "--lora") {
    eo->lora_file = value();
  } else if (a == "--mmproj") {
    eo->mmproj_file = value();
  } else if (a == "--prefer") {
    const std::string v = value();
    if (v != "context" && v != "quality")
      std::fprintf(stderr, "error: --prefer takes context or quality, not '%s'\n", v.c_str()), std::exit(2);
    eo->prefer_quality = v == "quality";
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
  } else if (a == "--plan-trace") {
    eo->plan_trace_path = value();
  } else if (a == "--resource-plan-file" || a == "--resource-plan") {
    eo->resource_plan_file = value();
  } else {
    return false;
  }
  return true;
}

std::string engine_flags_help(int ctx) {
  const std::string ctx_line =
      ctx > 0
          ? "  --ctx N              context per session (default " + std::to_string(ctx) + ", or the most that fits in\n" +
                "                       GPU memory, at least " + std::to_string(kMinFittedCtx) + ")\n" +
                "  --ctx max            the model's own context (its file says), or the longest the GPU and host memory\n"
                "                       hold together when that does not fit\n"
          : "  --ctx N|max          context per session (default max: the model's own context, or the longest the\n"
            "                       GPU and host memory hold together when that does not fit)\n";
  return ctx_line +
         "  --prefill-chunk N    prompt rows per prefill pass (default 1024 to 4096 by the GPU memory the weights\n"
         "                       leave, wider where the backend names wider passes for the model and GPU: gpt-oss\n"
         "                       8192 on an RTX PRO 6000 or H100; more is faster, up to the backend's pass limit,\n"
         "                       which a longer one names at load)\n"
         "  --kv fp8|16          the K/V cache: fp8 (e4m3, a scale per position and head: half the memory and\n"
         "                       attention reads) or 16 (binary16, llama.cpp's); default 16 where 32 GB of GPU\n"
         "                       memory are left after the weights or on Llama models such as MiniCPM5 (where fp8\n"
         "                       moves the next tokens visibly), Qwen4Exp, gpt-oss and Gemma 4 models, else fp8\n"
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
         "                       file with DV or DSpark reads so under auto, EAGLE-4 drafts its trees there only\n"
         "                       where the whole context reads exactly\n"
         "  --backend B          cuda | cpu_ref (default: the build's cuda, cpu_ref in a build without it; a CUDA\n"
         "                       backend that cannot run here is an error, never cpu_ref in its place); cuda runs on\n"
         "                       the first GPU CUDA lists: CUDA_VISIBLE_DEVICES=N in the environment makes that GPU N\n"
         "  --ple PLACE          n-gram table placement: auto, gpu, host, disk or hybrid\n"
         "  --ple-hot-mb N       maximum RAM for cached n-gram rows, in MiB (default 64)\n"
         "  --gpu-layers N       keep N dense layers on GPU and stream later layers through VRAM\n"
         "  --gpu-experts N      keep up to N routed experts per layer on GPU (default: fit to VRAM)\n"
         "  --joint-fit M        joint fit of expert residency and K/V at load: auto (default: off), on or off\n"
         "  --plan-switch M      per-request residency and K/V placement switching: auto (default: on), on or off\n"
         "  --backend-opt K=V    a backend option (repeatable; also FLYX_BACKEND_OPTIONS=K=V,...)\n"
         "  --no-spec            plain decoding, ignore the drafter\n"
         "  --no-lookup          no rounds drafted from the text itself where it repeats\n"
         "  --draft-trees        the drafter also drafts trees (DFlash2, DSpark: its candidates, best first; EAGLE-4:\n"
         "                       a beam a step), chosen per round by cost and acceptance like its chains (also\n"
         "                       FLYX_DRAFT_TREES=1); on by default with a DSpark drafter on a Qwen3 or Llama target\n"
         "                       and with an EAGLE-4 drafter (under --kv-method auto where the context reads exactly)\n"
         "  --no-draft-trees     chains only (also FLYX_DRAFT_TREES=0)\n"
         "  --drafter D          mtp | dflash2 | dflash | dspark | dspine | eagle4 | dv | all | none; with several,\n"
         "                       the drafter is chosen every round (default: every drafter given in a file of its\n"
         "                       own, and the model file's MTP layer if it has one, else its block drafter (DFlash2,\n"
         "                       DFlash, DSpark, DSpine or EAGLE-4); its DV drafter, which drafts alone, only when\n"
         "                       named; EAGLE-4 drafts in MTP's place, the two never beside each other)\n"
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
         "  --lora DIR|HF        a LoRA adapter as Hugging Face PEFT saves it (adapter_config.json and\n"
         "                       adapter_model.safetensors): its folder, or org/name[:FOLDER] on the Hub; run\n"
         "                       unmerged beside the model's linears\n"
         "  --mmproj F           multimodal vision projector GGUF (mmproj-*.gguf) beside the model file\n"
         "  --prefer P           context | quality: the tier a Hub repository of .flyx tiers measured for this\n"
         "                       card takes when the name says none (default context: the longest context; quality:\n"
         "                       the finer quantization)\n"
         "  --no-vision          do not load a vision encoder even if a projector is available\n"
         "  --vision-offload     offload vision weights to an auto-deleted temp file on disk (0 VRAM, 0 locked RAM)\n"
         "  --vision-device D    disk | host | gpu | auto (default disk: 0 VRAM & 0 locked RAM, streamed via OS page\n"
         "                       cache; host keeps pinned RAM; auto uses GPU when >= 8 GB free after weights)\n"
         "  --vision-quant Q     q8 | exact | nvfp4 (default q8: Q8_0 linear weights, ~46% smaller; exact keeps\n"
         "                       file precision; nvfp4 ~70% smaller)\n"
         "  --vision-max-tokens N cap merged visual tokens per image (default: auto by context and detail)\n"
         "  --width N            fix the model drafter's width at N, up to its maximum (default: chosen per round)\n"
         "                       prompt lookup can still verify 15 drafts from earlier text (disable with --no-lookup)\n"
         "                       but not beside a DV drafter, whose rounds then run alone: its widest of at most N\n"
         "                       every round\n"
         "  --cycle I,J,...      measurements: launch these rounds in turn (indices into the rounds -v lists),\n"
         "                       no lookup round, instead of choosing\n"
         "  --activations P[/D]  the inputs of prefill passes / of rounds (D = P where left out): q8 (GGML\n"
         "                       blocks, their default: llama.cpp's), bf16 or mxfp8 or mxfp8/q8 (gpt-oss's MXFP4\n"
         "                       experts: as vLLM, as SGLang (sm_120), or SGLang's prefill with llama.cpp's rounds),\n"
         "                       nvfp4/bf16 or nvfp4 (NVFP4 weights' NVFP4 prefill whatever the file says),\n"
         "                       exact (every format's own rounding everywhere); default: as the file has it\n"
         "  --chat-template F    a Jinja chat template file instead of the model's\n"
          "  --plan-trace F       JSONL plan trace file for planner decisions (startup, prices built, decode_layout,\n"
          "                       load admission, opened placement, and per-unit picks); off by default (zero overhead)\n"
          "  --resource-plan-file F hand-written JSON plan (tools/plans/README.md): the shape, per-object placement\n"
          "                       and pull-ahead the resource walk runs; validated against the manifest and the\n"
          "                       device/pinned budgets at load, and refused if the request runs another shape;\n"
          "                       default is floor placement (--resource-plan is the same flag)\n";
}

}  // namespace flyx::apps
