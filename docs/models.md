# Models, Drafters, and Long-Context Sizing

Reference for supported model architectures (Qwen3.5 / Qwen3.8, Qwen3, Qwen4Exp, Inkling-2, Llama), file formats, Hugging Face Hub loading, speculative drafters, and GPU/RAM/disk KV sizing.

---

## 1. Supported Models and Formats

| Format | Supported Architectures | Supported Weight Types | Refused / Unsupported |
|---|---|---|---|
| **GGUF** (native, zero conversion) | `qwen35` (Qwen3.5 / Qwen3.8 hybrid GDN + gated attention, plus multimodal vision via `--mmproj` `qwen3vl_merger` `mmproj-*.gguf`), `qwen3` (dense), `qwen4exp` (Qwen3.8-Flash-Coder and Flash-Next, and every Qwen4 size: 4B and 27B dense, 35B-A3B MoE; Qwen4's `qwen4` / `qwen4moe` names, and `qwen4_moe` / `qwen4dense` / `qwen4_dense`, open as it, plus multimodal vision via `--mmproj` `qwen3vl_merger` `mmproj-*.gguf`), `inkling2_loop` (Inkling-2 looped ShortConv + RelAttn + sparse MoE, with an optional `inkling2v` projector) | `F32`, `F16`, `BF16`, `Q2_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`–`Q6_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, mixed quants (a stack's members in several formats included: [gguf](design/gguf.md#packed-device-execution-backendscuda)), `MXFP4`, GGML `NVFP4`, `F8_E4M3` (with their per-tensor `NAME.scale`); a split file (`-00001-of-0000N.gguf`) with all its parts in one folder, or some elsewhere, and extra shards such as a PLE-only GGUF (`--shard`) | scaled RoPE outside Qwen4 YaRN, Llama GGUFs, PrismML's Hadamard-rotated weights (`prism.hadamard.*`: Ternary-Bonsai) |
| **`.flyx`** (via `python/convert`) | Qwen3.5 / Qwen3.8, Qwen3, Llama (e.g. MiniCPM5-1B) | `BF16`, NVIDIA ModelOpt `NVFP4` | Vision / MoE; a Llama GGUF |
| **`.flyx` packed from a GGUF** (via `flyx pack`, [section 4](#packing-a-gguf-with-its-drafters)) | Every GGUF architecture above | Every GGUF type above, byte for byte, with the model's drafters bundled | What its GGUF is refused for |

Qwen4Exp loads the Coder GGUF and the text trunk of the parent's split GGUF. Its hyper-connections mix four residual streams around the attention, GDN and expert layers. A zero compression ratio uses dense causal attention. Positive ratios rank complete groups and retain the trailing tokens. Parent files can contain a per-layer n-gram table. `--ple gpu|host|disk|hybrid|auto` selects its placement, and `--ple-hot-mb N` sets the hybrid 8-way set-associative CLOCK cache budget. CUDA reads resident and staged rows with one packed-row decoder, overlapping disk and hybrid fetches with compute on a dedicated side stream and double-buffered staging. Disk and hybrid placements keep the original GGUF shards open for unbuffered direct positioned reads (`O_DIRECT` on Linux, `F_NOCACHE` on macOS, `FILE_FLAG_NO_BUFFERING` on Windows, falling back to buffered positioned reads when a filesystem rejects unbuffered I/O) with 4 KiB page coalescing so large tables do not bloat the OS page cache. Coder files omit the table. Both models run every drafter family: their own hyper-connection MoE MTP layer (embedded, or a full or shared MTP file), DFlash2 and DSpark (Hub safetensors, SpecForge's `DSparkDraftModel` included, or GGUF), DSpine, EAGLE-4 chains and trees, and prompt lookup. Images go through the ViT and merger Qwen3.5 uses, with 3D MRoPE positions.

Inkling-2-Mini stores 24 layers. Running its 12-layer core three times gives 48 effective layer applications. It combines sliding-window and global relative attention, ShortConv and AttnRes with 128 experts, routing each token to eight. Its trained window is 1,048,576 tokens. The usable window depends on available VRAM and host RAM.

Key execution properties:
- **Packed GGUF blocks:** GGML block weights remain packed on GPU, decoded in registers, and multiplied by 8-bit quantized activations (matching `llama.cpp` precision; `--activations exact` forces exact activations).
- **Host-resident untied embeddings:** When output head and token embedding are untied (e.g., Qwen3.8-27B's 0.42 GB embedding), the embedding stays in host RAM where under 32 GB of GPU memory are left after the weights, its rows fetched over PCIe at negligible cost; above that it goes to the GPU (`--backend-opt embed=host` or `embed=gpu` chooses).
- **Vision encoder offload and quantization:** Vision weights (`mmproj-*.gguf`, BF16/F16/F32 or pre-quantized GGML blocks) default to `--vision-device disk` + `--vision-quant q8`: floating-point vision linears are quantized on the fly to `Q8_0` (~46% smaller; 0.50 GB on Qwen3.8-27B, KL 0.00125 / 98.75% top-1 vs BF16 over 800 multimodal positions; pre-quantized `mmproj` files stay packed) and written to an auto-deleted temp file flushed clean to OS Standby/Page Cache (**0 bytes resident VRAM, 0 bytes locked host RAM at KV-budget time** — zero impact on `--kv-ram auto` context capacity). During `encode_vision`, weights stream through a 3-stage pipeline (lazy read-only OS page-cache map → 16 MiB lazy pinned host ring → double-buffered GPU staging) with **bit-identical outputs** to GPU-resident execution (~54–64 ms warm ViT on RTX 5070 Ti). Override with `--vision-device host|gpu|auto` (`host`: pinned host RAM; `auto`: GPU when >= 8 GB free after weights, else `disk`) and `--vision-quant exact|nvfp4` (`exact`: file precision; `nvfp4`: ~70% smaller, opt-in).
- **GGUF format details:** See [docs/design/gguf.md](design/gguf.md).
- **Llama (MiniCPM5-1B):** Qwen3's layers without the per-head q/k RMSNorms (`LlamaForCausalLM`), from `.flyx` only (llama.cpp's converter reorders a Llama's q and k rows, so a Llama GGUF is refused). MiniCPM5-1B's pre-tokenizer cuts numbers into groups of three before the Qwen2 split, and its `<s>` goes before every raw prompt as its tokenizer puts it; its chat template renders as transformers renders it (tool calls are not read back yet, so a request with tools is refused). Its K/V cache is binary16 by default: FP8 moved its next-token distributions visibly (KL 0.0064, top-1 97.2%, perplexity +1.4% against binary16), so a Llama keeps binary16 unless `--kv fp8`; Qwen3.5 and Qwen3 keep FP8.
- **`.flyx` format 2:** a file whose header requires a part a reader must not ignore (`"requires": ["lora"]`, the V-LoRA below) is written as format 2, so builds that read only format 1 refuse it instead of decoding the plain model; every other file stays format 1. A file packed from a GGUF (`flyx pack`) requires `"gguf"`: format 2 as well.
- **LoRA adapters (PEFT, `--lora DIR|org/name[:FOLDER]`):** an adapter as Hugging Face PEFT saves it (`adapter_config.json`, `adapter_model.safetensors`) runs unmerged beside the model's linears on every pass, its products summed in float32: attention q/k/v/o, MLP gate/up/down and the gated delta net's five in-projections and output (Qwen3, Qwen3.5 / Qwen3.8, Llama; `.flyx` and GGUF, GGML block weights included), any rank, scale alpha / r or alpha / sqrt(r) (rsLoRA). F32 and F16 tensors are rounded to bf16 at load (KL against their float32 products in [numerics](design/numerics.md#against-llamacpp)). Refused with the reason, never run in part: DoRA, ranks or alphas per module, `modules_to_save`, a bias, an activated LoRA (`alora_invocation_tokens`), retrained token embeddings, PiSSA / OLoRA / CorDA / LoftQ initializations not converted on saving (they assume a base those initializations changed), the head's, an embedding's or a vision tower's adapters, layers past the model's, tensors in F8, integers or a pickle (`adapter_model.bin`). The dashboard's LoRA tab lists the ones Hugging Face files for the model's base (`GET /v1/hub/loras`, `GET /v1/hub/lora`: [server](server.md)).

### Qwen4 GGUF names and layouts

Qwen4 (`Qwen/Qwen4-35B-A3B-1118`) is Qwen3.8-Flash-Next's network (SGLang serves it as `qwen4_exp`). A GGUF whose `general.architecture` is `qwen4` or `qwen4moe`, the names llama.cpp gives a Qwen release and its sparse MoE, opens as `qwen4exp`, its metadata read under its own name (`qwen4moe.block_count`, ...). The `qwen4exp` reader also takes the layout llama.cpp's converter writes from an unquantized checkpoint: `attn_qkv_gate` (a GDN layer's `attn_qkv` and `attn_gate`), `ssm_beta_alpha` (`ssm_beta`, `ssm_alpha`) and `hc_attn_down_inject` / `hc_ffn_down_inject` (a hyper-connection's `down` and `inject`), each read as views of its rows (`qwen35` reads `attn_qkv_gate`, `ssm_beta_alpha` and `ffn_gate_up` the same way). `ssm.output_gate_type` (`sigmoid` or `silu`, Transformers' `output_gate_type`) names the GDN output gate's activation; a file without the key has Flash-Next's sigmoid. YaRN rotary scaling (`rope.scaling.type` = `yarn`, with `factor`, `original_context_length`, and optional `yarn_beta_fast`, `yarn_beta_slow`, `yarn_ext_factor`, `attn_factor`/`yarn_attn_factor`, `yarn_log_multiplier`; ABI 77) applies across attention, QSA indexers, and MTP layers; other rotary scaling types are refused rather than read as plain rotary.

The dense Qwen4 sizes (4B, 27B) are the same network with a dense SwiGLU FFN in place of the routed experts: a file without `expert_count` (or with 0) reads `feed_forward_length` and `ffn_gate` / `ffn_up` / `ffn_down` (or `ffn_gate_up`, the two as one matrix of their rows), run between the hyper-connections as their body (`flyx_mlp_block::body_only`, ABI 61), its MTP layer's FFN too. A file without `output.weight` (Qwen4-4B's tied embeddings) reads the embedding's table for the head. Every part past the trunk is optional, as a file says: without `hyper_connection.count` (or with 1) the layers are a plain pre-norm residual on one stream (`attn_norm`, `post_attention_norm` or `ffn_norm`, `output_norm`; its MTP layer as Qwen3.5's, with `nextn.shared_head_norm`; PLE, which adds to the hyper-connection streams, is refused), without `attention.compress_ratios` there is no QSA (no indexer tensors are read), and without `full_attention_interval` every layer attends (no `ssm.*` keys). Routing follows Transformers' Qwen4Exp (a softmax over every expert, the top `expert_used_count` kept, their weights renormalized), with llama.cpp's `expert_weights_norm` (`norm_topk_prob`), `expert_gating_func` (1 softmax, 2 sigmoid) and `expert_weights_scale` read where a file has them; a shared expert's width is `expert_shared_feed_forward_length`, or its matrices' where the key is missing, and it needs its gate (`ffn_gate_inp_shexp`).

Qwen4 models with separate expert gate and up tensors support CUDA mapped, CPU and hybrid offload. See the [routed-expert arithmetic and placement rules](design/weight-offload.md#routed-experts) and the [measured Flash-Next QSA capacity](#measured-flash-next-qsa-capacity).

### A GGUF's files in other places (`--shard`)

`--shard` (also `--ple-file`; repeatable, comma-separated) takes more files of a GGUF model the way llama.cpp's `--shard` does (llama.cpp's `--ple` alias is `--ple-file` here, as flyx's `--ple` is the n-gram table's placement):

- A file named like one of the model's numbered split files (`model-00002-of-00003.gguf`) is that file, wherever it is. A split whose first file is not named so takes its other files from `--shard`, in order.
- Any other file is an extra shard: its tensors join the model's, its own split numbering ignored. A tensor the model already has is refused, except that an extra file of one tensor replaces the model's tensor of that name (a second extra file cannot replace the same tensor again).
- With such a one-tensor file given, a numbered split holding only that tensor is skipped, and may be absent: the split's `split.tensors.count` must then equal the tensors found plus the ones given beside them.

This lets one PLE table (llama.cpp's `convert_hf_to_gguf.py --ple-only`, `ple-*.gguf`) serve several quantizations of a model (`--no-ple`, `no-ple-*.gguf`), from another drive too:

```sh
flyx run model-Q4_K_M-no-ple.gguf --shard /fast/ple-model.gguf -p "Hello"
flyx serve model-Q4_K_M-00001-of-00003.gguf --shard /fast/ple-Q8_0.gguf   # its third split holds the table
```

Every n-gram table placement (`--ple auto|gpu|host|disk|hybrid`) reads a table from such a file as from the model's own. `flyx pack --shard` packs them into one `.flyx` file; the C API takes them as `flyx_load_options.shard_file` (one path a line) and the Python binding as `Engine(..., shard_file=...)`.

---

## 2. Hugging Face Hub Resolution

The CLI and server model loader accept a local path or a Hugging Face Hub specifier for targets and companion files. Sidecar discovery happens in the app loader. When opening files directly through the C or Python API, pass the companion paths explicitly.

```sh
flyx serve unsloth/Inkling-2-Mini-GGUF:UD-IQ3_XXS
flyx run unsloth/Qwen3.8-27B-GGUF:UD-IQ3_XXS --chat -p "Hello"
flyx serve unsloth/Qwen3.8-27B-GGUF:UD-IQ2_S --drafter-file z-lab/Qwen3.8-27B-DFlash2
```

| Rule | Behavior |
|---|---|
| `org/repo:QUANT` | Selects the GGUF carrying `QUANT` (falls back to `UD-<QUANT>` when unique). Passing `org/repo` without `:QUANT` lists available GGUFs and sizes. A repository of `.flyx` files and no GGUF model (`flyx pack`'s, one quantization a file at its top) is chosen from the same way; a quantization two of them carry is refused, and either is then named by its file name. Files in its directories are no quantizations: one is taken only for `org/repo` without `:QUANT`, when it is the repository's only `.flyx` file and none is at its top (several there are listed by path: no name loads one). Two files that are one name on a case-insensitive file system (Windows', macOS's: names that differ in case alone, or by Win32's trailing spaces and dots) load by no name and are not fetched, whatever their case is asked (the cache would hold one of them for both); the repository's other files load and fetch as ever, and a `flyx-tiers.json` that is one of two such files is read by none. flyx keeps such names from the Hub's listing beside the repository's snapshots (`flyx-aliased/<commit>`, kept before a fetch places a file), so the cache refuses them offline too, and a snapshot whose record of them cannot be read is not used offline (listing the repository online is refused where the record cannot be kept beside a snapshot of that commit, a read-only cache's, say); a snapshot no flyx has listed online since an older flyx fetched it is not checked. Online, a file already in the cache is served when its snapshot entry is its blob (a link to the blob of the id the Hub lists, or a hard link) or a file whose SHA-256 is the Hub's (a copy, where the file system makes no link: read through at each load, not copied again), never by its length alone: another entry is placed again from the blob where the blob's SHA-256 is the Hub's, else fetched. Names that only Unicode's folding makes one (a case-insensitive file system's own, past ASCII's case, trailing spaces and dots) are not told apart: such files can share one snapshot entry. Such a repository with a `flyx-tiers.json` picks its tier for `org/repo` by the card and the host's RAM ([choosing a tier](#choosing-a-tier-by-the-card-flyx-tiersjson)). |
| `org/repo:QUANT@REV` | Pins a branch or commit hash (also used to address older cached snapshots). |
| Auto MTP sidecar | If a GGUF lacks an embedded MTP layer and the repo contains `MTP/*.gguf` (e.g., `unsloth/Qwen3.8-27B-GGUF`), `flyx` fetches and attaches it automatically. |
| Auto DSpark sidecar | FLYX tries complete DSpark GGUFs in the model's Hub repository, or matching `dspark-<model name>*.gguf` files beside a local GGUF. It prefers the base quantization when several files share it, then the smaller download. For example, `dspark-Inkling-2-Mini-Q8_0.gguf` precedes `dspark-Inkling-2-Mini-Q8_0_Old.gguf`. It attaches the first candidate whose Markov header and model dimensions pass validation. Use `--drafter none` for no neural drafter. The modes `mtp` and `dflash2` also suppress DSpark, as does `--no-spec`. In auto mode, naming a drafter suppresses implicit DSpark. With `dspark` or `all`, a named drafter of another kind still allows discovery. |
| Auto `mmproj` vision projector | If a Hub GGUF repo contains a vision projector (`mmproj-BF16.gguf` preferred over F16/F32), `flyx` fetches and attaches it automatically unless `--no-vision` or an explicit `--mmproj` path is given, or the model has no supported vision encoder. The supported architectures are `qwen35`, `qwen4exp` and `inkling2_loop`. |
| Direct block-drafter loading | `z-lab/*-DFlash2`, `vllm-project/*-DFlash2` and `incoai/*-DFlash2` (DFlash2), `z-lab/*-DFlash-b16` (DFlash), `deepseek-ai/dspark_*` (DSpark), `tencent/*-DSpine-b16` (DSpine) and `EAGLE-Corp/*-EAGLE4` (EAGLE-4) safetensors repos as well as llama.cpp `general.architecture=dflash` GGUF drafters (e.g. `z-lab/Qwen3.8-27B-DFlash2-GGUF`, `ufrik/Inkling-2-Mini-Dflash2-GGUF`) load directly with no conversion step across supported target architectures (`qwen35`, `qwen4exp`, `qwen3`, `llama`, `inkling2_loop`). |
| Downloader & cache | 16 parallel range connections, SHA-256 verified against Hub metadata, resumable across restarts, multi-process coordinated via `.flyx-lock` files in standard HF cache (`HF_HOME`, `HF_HUB_CACHE`, `HF_TOKEN`, `HF_ENDPOINT`, `HF_HUB_OFFLINE=1`). Requires `libcurl` on Linux; native WinHTTP on Windows. |

---

## 3. Speculative Drafters

`flyx` supports eight drafter sources and can run multiple simultaneously; a per-round controller (`RoundChooser`) chooses the drafter and width dynamically from each round's cost at the context (timed at load, then learned from the rounds a session reads alone: a long context's K/V read over the bus or through a 2-bit copy makes wide rounds dearer; `FLYX_LEARN_COSTS=0` keeps the load's) and live acceptance rates.

| Drafter | Source | Notes |
|---|---|---|
| **MTP** (Multi-Token Prediction) | Embedded in GGUF/HF checkpoint, or sidecar `--drafter-file MTP/mtp-*.gguf` | Default when present. Shares target embedding/head. At long contexts (> 32K), uses 4096-token exact ring (with one prefill pass of headroom, copied with every checkpoint) + 2-bit StrataFlux copy (`mtp_window`, `mtp_copy`). |
| **DFlash2** (block diffusion) | HF safetensors repo (`--drafter-file z-lab/Qwen3.8-27B-DFlash2` or `incoai/Inkling-2-Mini-DFlash2`), `arch=dflash` GGUF (BF16 or quantized GGML blocks), or converted `.flyx` | For Qwen3.5 / Qwen3.8, Qwen4Exp, Qwen3, Llama, and Inkling-2 (`inkling2_loop`) targets (a drafter made for another model is refused; supports target embedding norm, unpadded vocab clamping, post-`output_norm` taps, and `before_correction` / `after_correction` selector softcapping). Under default `draft_weights=auto`, floating-point DFlash2 weights stream-quantize directly on GPU (32 MiB staging, no full BF16 upload spike) into target-matched precision when VRAM allows (BF16 beside BF16, Q8_0 beside GGUF, NVFP4 beside NVFP4; pre-quantized GGUF drafters stay packed) and drop automatically to NVFP4 (4-bit) when VRAM is tight; override via `--backend-opt draft_weights=auto\|nvfp4\|q8\|exact`. Beside `inkling2_loop`, adaptive rounds verify `{1, 2, 3, 5, 7}` by confidence and widen sustained high-acceptance runs to stretched width `15`. A GGUF drafter that is causal, samples from the anchor, or has a confidence head is refused. Strongest on code/structured text; `--drafter dflash2` selects it exclusively. |
| **DFlash** (DFlash2's predecessor) | HF repo (`--drafter-file z-lab/Qwen3-8B-DFlash-b16`) or converted `.flyx`; for Qwen3.5 / Qwen3.8, Qwen3, and Llama targets (a drafter made for another model is refused) | z-lab's `DFlashDraftModel`: DFlash2's block (the same context, attention both ways within the block) without the grouped convolutions or the candidate selector: each row's draft is the head's best (measured against walking the head's top 16 with the target's noise under sampling: Qwen3-8B, DeepSpec's 9 datasets at T 1, 4.14 against 3.93 tokens a round). Its projections are quantized as DFlash2's, but Q8_0 beside a BF16 target under `draft_weights=auto` (Qwen3-8B, DeepSpec's 9 datasets: 356.0 against 340.3 tok/s in BF16, the same tokens a round). `--drafter dflash` selects it exclusively. |
| **DSpark** (block drafter + Markov head) | DeepSpec's: HF repo (`--drafter-file deepseek-ai/dspark_qwen3_8b_block7`) or converted `.flyx`, beside a Qwen3 (or Qwen3.5 / Qwen4Exp) target of its width and vocabulary. llama.cpp's: sidecar GGUF (`--drafter-file dspark-Inkling-2-Mini-*.gguf`, `arch=dflash` with `has_markov_context=true`), attached by default from the model's repository or directory (Auto DSpark sidecar above) | One kind (`--drafter dspark`), its block by its file. DeepSpec's: DFlash2's block drafter without the convolutions: every row of its block drafts (block 7: 7 drafts), a Markov head (a low-rank bias from the previous token) re-ranks the head's top 1024 while walking the block (its acceptance within about 1% of DeepSpec's walk over the whole vocabulary), its projections NVFP4 beside an NVFP4 target and Q8_0 beside a bf16 one (`draft_weights=exact`: bf16). On a Qwen3 or Llama target it drafts trees by default beside its chains (`--no-draft-trees`), and sampling, its walk takes the target's own noise (the output unchanged): Qwen3-8B bf16 on an RTX PRO 6000 over DeepSpec's 9 datasets verified more tokens a round than DeepSpec's evaluator greedy on all 9, sampled at T 1 on 7 (below on math500 and aime25). Its confidence head is left out (the rounds do not use it). llama.cpp's: a companion 3-layer block-uniform SWA/Full drafter with autoregressive Markov refinement for `inkling2_loop` (its file beside any other model is refused); it can run alongside DFlash2 under `--drafter all` (one DSpark a model, of either source). Its layers' linears follow `draft_weights` as DFlash2's do (a Q8_0 file stays packed under `auto`). Uses bounded per-layer binary16 KV rings (`window = 1025` on SWA layers, `mtp_window` ring on the Full layer above 32K) to cap drafter KV at ~28 MiB at any context length. Its drafts are picked from 1-bit copies of the target's head and of its Markov head together and only the candidates scored exactly on both (`draft_head=full` reads both heads whole). On CUDA, adaptive rounds run the parallel backbone once and advance the sequential Markov head step-wise across checkpoints `{1, 2, 3, 5, 7}`, stopping early to skip remaining Markov head steps and choosing the optimal already-drafted verification prefix (`stop_decide_step`). |
| **DSpine** (adjacent causal injection) | HF repo (`--drafter-file tencent/Qwen3.8-27B-DSpine-b16`, `tencent/Qwen3-8B-DSpine-b16`) or converted `.flyx`; for Qwen3.5 / Qwen3.8, Qwen4Exp, Qwen3, and Llama targets (a drafter made for another model is refused) | A DFlash-style block drafter (the same context from target taps) whose layers attend causally within the block and pass a low-rank message from each row to the next (the code bridge); its drafts walk the head's top 16 with the last layer's message redone from the token actually drafted. A round of fewer drafts runs fewer rows. Chains only (no draft trees); sampling, its walk takes none of the target's noise (the output stays the sampler's; fewer drafts accepted than DFlash2's coupled walk would); its layer projections are quantized to NVFP4 beside BF16 or NVFP4 weights and to Q8_0 beside GGML block weights (its walk re-scores the head's candidates, so NVFP4 layers cost it at most 1% of its tokens a round), its bridge stays BF16. Under `draft_weights=auto` beside a BF16 target its layers are NVFP4 (DFlash2's stay BF16). `--drafter dspine` selects it exclusively; a model holds one of DFlash2's block (DFlash2, DFlash or DeepSpec's DSpark) or DSpine, and llama.cpp's DSpark beside it. |
| **EAGLE-4** (one layer over target taps) | HF repo (`--drafter-file EAGLE-Corp/Qwen3.8-27B-EAGLE4`, `LlamaForCausalLMEagle4`) or converted `.flyx`; for Qwen3.5 / Qwen3.8, Qwen4Exp, Qwen3, and Llama targets of its width and vocabulary (a drafter made for another model is refused) | A Llama decoder layer over the normed embedding and the normed hidden side by side, the hidden `fc` of the target's taps (each normed by its own `fc_norm`) for the first step and its own normed output after; its own head, scored exactly on the 128 candidates a rank-128 head picks from the whole vocabulary. It drafts step by step as MTP does (and takes MTP's place under `auto` / `all`: one hidden ring), chains and, by default (`--no-draft-trees`), EAGLE-2's best-first trees of 15 beside them: a beam of the best 4 nodes a step for 10 steps (`--backend-opt eagle4_tree=BEAMxSTEPS`), every candidate a step scored a node, the round's chain of 7 (kept in the beam) and the best 8 of the rest by their path's log-probability verified (CUDA backend; cpu_ref drafts chains). Its window (4096) is applied by position. Its linears follow `draft_weights`, NVFP4 beside a BF16 target under `auto` (about 1% fewer tokens a round than BF16, rounds 7% cheaper); the candidate head and its own head stay BF16. Several sessions' rounds in one batch draft their EAGLE-4 drafts a sequence at a time (MTP's run in lockstep, DFlash2's grouped); only their verify passes are batched. Under `--kv-method auto` its trees run only where the target's switch leaves the whole context exact, its chains alone otherwise. `--drafter eagle4` selects it exclusively. |
| **DV** (bifill-dv's canvas drafter) | A DV `.flyx` file: a Llama with bifill-dv's canvas and selector written in (`flyx_convert --dv`) | Only when named (`--drafter dv` or `all`). A canvas pass of the target's weights with its own adapter over 32 slots after the anchor, then a selector that grows a tree of the file's width (31) or of 15, verified exactly (rounds of up to 64 rows). Its warm-up, its trees of 15 and of 31, plain decoding and lookup rounds are chosen every round by tokens per ms at the context; `--width N` pins it. CUDA backend only; see [DV](design/dv.md). |
| **Prompt Lookup** | Built-in (enabled by default) | Verifies 15 drafts copied from matching 6-token n-grams in the current sequence with zero drafter forward pass. Big speedup on agent code edits/repeats; backs off for 32 tokens after poor rounds (`--no-lookup` disables). |

Verified drafters: `drafters.json` in the Hub's [`Enwove/flyx-drafters`](https://huggingface.co/Enwove/flyx-drafters) lists the drafters checked with flyx (every output plain decoding's, and faster), by the base model they were made for: `{"version": 1, "drafters": [{"base": "Qwen/Qwen3-8B", "repo": "deepseek-ai/dspark_qwen3_8b_block7", "kind": "dspark"}, ...]}` (`kind`: `--drafter`'s word). The server reads it once a process (from the Hugging Face cache when offline) and keeps the kinds the build runs. A drafter made for the model itself (the Hub repository it is, or a `.flyx` file's `source.repo`, which `flyx_convert --repo` writes) is offered as such; one made for a base model the model names (its model card's `base_model`, a GGUF's `general.source.repo_url` and `general.base_model.<i>.repo_url`, a `.flyx` file's `source.base_models`) is offered as inferred, with how the Hub says the model was made from it (`quantized`, `finetune`, ...). The dashboard lists them beside the default drafter, each the fastest on this machine's own runs first (every request that ran to its end drafting with it, by model: its output tokens over its decode time, kept in `<config>/flyx/drafter_speeds.json`, written every 30 seconds and at exit added to what the file has; N/A for one not run here yet, flyx gives no figures of its own), and a load notes them. A path's load and a listing of local files read the list's copy in the Hugging Face cache only; a Hub model's load and a repository's page ask the Hub for it (once a process; offline, the cache's copy). The list is `main` of that repository, which the enwove maintainers keep: a drafter goes in once checked with flyx. Today: DFlash2 for Qwen3.8-27B and Qwen3.5-4B, DSpark for Qwen3-8B, and DSpine for Qwen3-8B and Qwen3.8-27B.

Control flags:
- `--drafter mtp|dflash2|dflash|dspark|dspine|eagle4|dv|all|none`
- `--drafter-file PATH_OR_HF` (repeatable)
- `--width N` (pin model drafter width; lookup remains active unless `--no-lookup`)
- `--draft-trees` / `--no-draft-trees` (best-first dynamic trees beside chains: opt-in for DFlash2, on by default for EAGLE-4, on by default for DeepSpec's DSpark on a Qwen3 or Llama target; an `inkling2_loop` target verifies chains only: its relative-position attention and ShortConvs read a round's rows in order, so the CUDA backend refuses tree rounds there)
- `--no-spec` (plain decoding, disables all drafters and lookup)
- `--cycle I,J,...` (testing: a fixed cycle of round indices instead of the controller's choice; `-v` lists the rounds)
- **Elastic VRAM loading (`serve`, `run`, `chat`, `bench`):** Before uploading weights and on VRAM exhaustion, `flyx` steps down optional VRAM consumers in order, the first four keeping the target's output tokens: (1) moving GPU-resident vision weights to `disk` (no resident projector weights, multimodal preserved), (2) compacting drafter weights to `nvfp4`, (3) skipping heavy DFlash2 while keeping DSpark beside it (`--drafter all`) or keeping or falling back to MTP, (4) skipping remaining neural drafters (MTP, DSpark, DV) while keeping zero-VRAM Prompt Lookup, and (5) when the weights fit but a session does not, halving prefill passes of an automatic size down to 256 rows: slower prompts, whose rows keep their bits except in a last pass of 16 rows or fewer, which computes as a round ([numerics](design/numerics.md), K), so such a prompt's tokens may differ. Steps 3 and 4 apply only to drafters the load chose (`--drafter auto` or `all`): a drafter named with `--drafter mtp\|dflash2\|dspark\|dv` is never skipped, nor does step 5 run beside it (plain decoding, fitting with longer passes, could give a prompt other tokens), and a load that cannot keep it fails with the reason. Every adjustment and the active configuration are logged clearly to stderr and reported in `/v1/load`, `/v1/telemetry`, and the dashboard without overwriting saved settings in `serve.json`. `flyx bench` loads elastically by default so it benchmarks the same configuration `run` and `serve` load; any elastic adjustment is printed to `stderr` and listed in `--json`'s `load_adjustments` (empty when the load is as asked) beside the context it ran at, whether the per-request plans run (`plans_off`: null, or why not), and each prompt's plan changes (`plan_changes`: the residency and placement moves made at its boundary, which the prompts after a move run on). Pass `--strict` to `flyx bench` to disable elastic adjustments and fail load instead of changing the requested configuration.

---

Windowed DFlash2 layers keep FP16 context keys and values in a ring even beside an FP8 target. Use `--backend-opt dflash_ring=0` for the flat control. DSpark has independent per-layer rings. CUDA's `held_precision()` classifies the bound drafter linears by their actual storage. The dashboard and telemetry report the resulting precision even when packed companion weights already came from disk in Q8_0.

## 4. Making `.flyx` Files

GGUF files run directly without conversion. A GGUF can be packed with its drafters into one `.flyx` file ([below](#packing-a-gguf-with-its-drafters)). Convert HF Safetensors (BF16 or ModelOpt NVFP4) or standalone DFlash2 / DFlash / DSpark / DSpine checkpoints to `.flyx` using `python/convert`:

```sh
# Target + DFlash2 combined into one .flyx (BF16 or ModelOpt NVFP4)
hf download Qwen/Qwen3.5-4B --local-dir ~/models/Qwen3.5-4B
hf download vllm-project/Qwen3.5-4B-DFlash2 --local-dir ~/models/Qwen3.5-4B-DFlash2
PYTHONPATH=python/convert python -m flyx_convert \
    --model ~/models/Qwen3.5-4B --draft ~/models/Qwen3.5-4B-DFlash2 \
    --repo Qwen/Qwen3.5-4B -o ~/models/qwen35-4b.flyx

# ModelOpt NVFP4 checkpoint
hf download AxionML/Qwen3.5-4B-NVFP4 --local-dir ~/models/Qwen3.5-4B-NVFP4
PYTHONPATH=python/convert python -m flyx_convert \
    --model ~/models/Qwen3.5-4B-NVFP4 --draft ~/models/Qwen3.5-4B-DFlash2 \
    -o ~/models/qwen35-4b-nvfp4.flyx

# Standalone DFlash2 drafter file (reusable alongside any compatible GGUF)
hf download z-lab/Qwen3.8-27B-DFlash2 --local-dir ~/models/Qwen3.8-27B-DFlash2
PYTHONPATH=python/convert python -m flyx_convert \
    --draft ~/models/Qwen3.8-27B-DFlash2 -o ~/models/qwen38-27b-dflash2.flyx

# DFlash (z-lab's first block drafters): beside a Qwen3 model the same way
hf download z-lab/Qwen3-8B-DFlash-b16 --local-dir ~/models/Qwen3-8B-DFlash-b16
PYTHONPATH=python/convert python -m flyx_convert \
    --model ~/models/Qwen3-8B --draft ~/models/Qwen3-8B-DFlash-b16 -o ~/models/qwen3-8b-dflash.flyx

# DSpine: beside a Qwen3.5/3.8 or a Qwen3 model (in place of DFlash2), or as a drafter file of its own
hf download tencent/Qwen3-8B-DSpine-b16 --local-dir ~/models/Qwen3-8B-DSpine-b16
PYTHONPATH=python/convert python -m flyx_convert \
    --model ~/models/Qwen3-8B --draft ~/models/Qwen3-8B-DSpine-b16 -o ~/models/qwen3-8b-dspine.flyx
hf download tencent/Qwen3.8-27B-DSpine-b16 --local-dir ~/models/Qwen3.8-27B-DSpine-b16
PYTHONPATH=python/convert python -m flyx_convert \
    --draft ~/models/Qwen3.8-27B-DSpine-b16 -o ~/models/qwen38-27b-dspine.flyx
```

```sh
# MiniCPM5-1B (Llama without q/k norms), BF16
hf download openbmb/MiniCPM5-1B --local-dir ~/models/MiniCPM5-1B
PYTHONPATH=python/convert python -m flyx_convert --model ~/models/MiniCPM5-1B -o ~/models/minicpm5-1b.flyx

# MiniCPM5-1B with a DV drafter, and with its V-LoRA: bifill-dv's checkpoints on Hugging Face, panmz/bifill-dv,
# a private repository: without access to it these files cannot be made
hf download panmz/bifill-dv canvas/dva_res2.pt selector/sel_orig_w8.pt \
    canvas/dva_cd_b2h.pt selector/sel_b2h_w8.pt v_lora/lora_g_b2h.pt --local-dir ~/models/bifill-dv
B=~/models/bifill-dv
python -I python/convert/export_dv.py --canvas $B/canvas/dva_res2.pt --selector $B/selector/sel_orig_w8.pt \
    --tree beam:31:8:cov -o ~/models/dv-res2-export
PYTHONPATH=python/convert python -m flyx_convert --model ~/models/MiniCPM5-1B \
    --dv ~/models/dv-res2-export -o ~/models/minicpm5-1b-dv-res2.flyx
python -I python/convert/export_dv.py --canvas $B/canvas/dva_cd_b2h.pt --selector $B/selector/sel_b2h_w8.pt \
    --vlora $B/v_lora/lora_g_b2h.pt --tree beam:31:8:cov -o ~/models/dv-b2h-export
PYTHONPATH=python/convert python -m flyx_convert --model ~/models/MiniCPM5-1B \
    --dv ~/models/dv-b2h-export -o ~/models/minicpm5-1b-dv-b2h.flyx
```

A target's own adapters (a **V-LoRA**: LoRA beside the target's linears, e.g. bifill-dv's rank-64 `lora_g_b2h`) run unmerged on every pass, their sums in float32 on the kernels of the linears they sit beside (a bf16 merge loses about 70% of the delta). `export_dv.py --vlora` exports them with or without a DV; `flyx_convert --lora EXPORT` writes a V-LoRA alone. A file with adapters is `.flyx` format 2. Adapters on GGML block weights, on an attention with an output gate, or on an MTP layer are refused. Which checkpoints make which DV file, and what DV is held to: [DV](design/dv.md).

### Packing a GGUF with its drafters

`flyx pack` writes a GGUF model, the drafters the engine would take beside it and the settings measured best for it into one `.flyx` file, so that the file runs at its best with nothing beside it and no flag. It reads the GGUF with the engine's own reader and writes what it read: the GGML blocks byte for byte under their GGUF names, the GGUF's metadata, tokenizer and chat template, and each drafter (or a projector, when named) as a bundled file attached on open in place of a sidecar: no drafter is looked for beside a packed file, nor a projector when it bundles one. Reading the packed file gives the engine what reading the GGUF and its drafters gave it (`flyx_pack` and `gguf_cpu_ref` hold the two to each other, byte for byte and round for round).

```sh
# The model, its repository's MTP layer (unless --no-auto-drafters), and the drafters named (a DSpark drafter
# beside it only when none is named, as flyx run takes it); recommended.json, for example:
# {"drafter": ["dflash2", "mtp"]}
flyx pack unsloth/Qwen3.8-27B-GGUF:UD-IQ4_XS --drafter-file z-lab/Qwen3.8-27B-DFlash2 \
  --recommended recommended.json -o Qwen3.8-27B-UD-IQ4_XS.flyx
```

`--recommended FILE` puts a JSON object in the header's `"recommended"`: `"drafter"` (a `--drafter` word) is the drafter used when neither `--drafter`, `FLYX_DRAFTER` nor a `--drafter-file` names one. It can be a list of drafters the file has, fastest first, for the cards where the fastest costs context: the load drafts with the first unless memory cut its context short of the one asked (with `--ctx max` the model's own): the GPU's, or host memory's where `--kv-gpu` and `--kv-ram` do not both fix the K/V's two parts (a smaller drafter leaves the GPU more of the K/V; with both given, any drafter's would be cut alike); or unless the load reached that context only by streaming some of the target's layers from RAM ([weight offload](design/weight-offload.md); `--gpu-layers` is the caller's, the same for every drafter). Else it loads each next in turn and keeps the one with the longest context, of equal ones the one with the most target layers on the GPU (a token reads every streamed layer over the bus: Qwen3.8-27B UD-IQ4_XS on a headless 16 GB card at 256K, DSpine with 57 of its 64 layers on the GPU at 115 tok/s, MTP with all of them at 164), then the earlier; one set aside and kept is loaded again, and where that load fails (free memory moved meanwhile), the next best. One that does not open or load at all is passed over, as is one the backend refuses once another has loaded (a drafter it does not run), and when none loads the file decodes without a drafter (prompt lookup), as one recommending none would. A drafter other than the first is reported among the load's adjustments ("Drafter mtp for the longest context (262144 tokens; dflash2 91136)", "Drafter mtp for the longest context with the most target layers on the GPU (262144 tokens; dspine 262144 (57 layers on the GPU))"), and each drafter tried is a load of its own. Other keys (the measurements behind them) are kept for the reader, and backend options stay the command line's and the environment's. `flyx pack` opens the model with each drafter recommended before writing (a list names each drafter once, and no `""`, `all` or `none`) (a `--mmproj` file must give it vision, and a projector is no `--drafter-file`), and records every file it packed (each part of a split GGUF, as many as its header says, each file of a drafter directory) with its SHA-256 and where it came from (`"packed"`: a Hub name as given, a local file by its name alone). The file is `.flyx` format 2 requiring `"gguf"`: a build that does not read packed files refuses it. A file packed from a model already packed, a LoRA adapter (`--lora` stays a run's choice), a model not read from a GGUF and an output that is one of the files read (the model's, a drafter's, `--recommended`'s) are refused. It is written beside the output under a name of its own (`.flyx-pack-*.tmp`, created only where no file is) and renamed into place. A packed file's tensors and blobs each start at a 256-byte boundary, no two overlap, and its header is at most 64 MiB and 64 levels deep; a file that is otherwise is refused when opened.

### Choosing a tier by the card (`flyx-tiers.json`)

A Hub repository of packed tiers (`Enwove/Qwen3.8-27B-flyx`: one `.flyx` file a quantization at its top) can say which tier to run on which card in a `flyx-tiers.json` beside them, written by `bench/tiers` from runs on real cards. `flyx run`, `flyx chat`, `flyx bench` and `flyx serve` given the repository without a tier (`org/name`, no `:QUANT`) then take the tier it picks for this machine, and log why:

```
flyx: 16 GB card (16303 MiB, a display on it), 32 GB RAM: UD-IQ3_XXS, 262144 tokens with mtp (long context; --prefer quality: UD-IQ3_S, 54272 tokens)
```

```json
{
  "format": 1,
  "model": "Qwen3.8-27B",
  "measured": {"flyx": "<commits>", "date": "2026-11-30", "min_ctx": 32768, "vram_others_gib": 2.5,
               "gpus": {"16": "RTX 5070 Ti"}, "timing_gpu": "RTX 5090"},
  "rams": [16, 32, 48, 64],
  "smaller": "Enwove/Qwen3.5-9B-flyx",
  "cards": [
    {"vram_gb": 16, "card_mib": 16303, "headless": false,
     "quality":      {"file": "Qwen3.8-27B-UD-IQ3_S.flyx",   "drafter": "mtp", "tok_s": 193.2,
                      "tok_s_card": true, "ctx": {"16": 54272, "32": 54272, "48": 54272, "64": 54272}},
     "long_context": {"file": "Qwen3.8-27B-UD-IQ3_XXS.flyx", "drafter": "mtp", "tok_s": 185.2,
                      "tok_s_card": true, "ctx": {"16": 201728, "32": 262144, "48": 262144, "64": 262144}}}
  ]
}
```

| Field | Meaning |
|---|---|
| `format` | `1`. Any other number is refused: a newer manifest needs a newer flyx. |
| `model`, `measured` | What was measured, with which flyx commits (the timing GPU's and every real card's), when, and how (the context asked for at least, the GPU memory other programs held, the GPU each card size was timed on, `16h` a headless one, and the timing GPU). For the reader; not used to choose. |
| `rams` | The host RAM sizes measured, in GB (whole numbers). |
| `smaller` | Optional: a repository of a smaller model, named when no entry suits this card (it is smaller than every card measured, has a display where only headless cards were, or loads none with its RAM). |
| `cards[]` | One entry a card measured: `vram_gb` (its size class), `card_mib` (its whole memory as `nvidia-smi` reports `memory.total`), `headless` (no display was active on it), and up to two picks, `quality` and `long_context`. |
| pick | `file` (a `.flyx` tier at the repository's top), `drafter` (the `--drafter` word it ran with; `none`: it ran with `--no-spec`, no prompt lookup either), `tok_s` (its speed there; `tok_s_card` false: the timing GPU's, the card did not time it), `ctx` (the context it loads, by each of `rams` as a string key; `0`: it does not load with that RAM). `bench/tiers/` writes it (`run_tiers.sh manifest`). |

The choice: of the entries whose `card_mib` is at most the GPU's memory, the largest card (`vram_gb`). A card with a display, or one whose display flyx cannot read, takes only entries measured with a display; a headless card takes the headless ones first, else those with a display (of a card size, a headless entry before a display's that was measured with more MiB). The RAM column is the largest of `rams` the machine has (a machine reporting at least 90% of it has it: the firmware and the kernel keep a few percent), else the smallest. The pick is the entry's `long_context` one, or `quality` with `--prefer quality`; where that one is missing or does not load at that RAM, the other one; where neither does, the next smaller entry. Where the load drafts (no `--no-spec`) and names no drafter (`--drafter`, `FLYX_DRAFTER`, `--drafter-file`; for `flyx serve`, the load's `drafter` and `drafters`), it drafts with the pick's `drafter`, the one measured on that card, in place of the file's own list ("flyx: drafting with mtp, as flyx-tiers.json measured this tier on this card"; `none`: as `--no-spec`, prompt lookup off too, "decoding plainly (--no-spec), …"), `flyx run` and `flyx serve` alike: the list's first reaches the context asked on a smaller card too, by streaming layers from RAM, and then decodes slower than a drafter that streams none (Qwen3.8-27B UD-IQ4_XS on a headless 16 GB card: DSpine at 115 tok/s, MTP at 164). The GPU is the one the backend would run on (CUDA reads its memory and display from NVML, backend ABI 78); without NVML, or on a MIG slice (whose card's memory NVML would give) or where NVML cannot tell whether MIG is on, the runtime's total memory stands in, a little under `nvidia-smi`'s.

A card no entry suits is refused, naming `smaller` and listing the tiers to name one by: one smaller than every entry ("this card is smaller than the smallest this repository was measured for; try Enwove/Qwen3.5-9B-flyx"), one with a display where every entry it holds was measured headless ("…; try Enwove/Qwen3.5-9B-flyx, or move the display to another GPU"; a 12 GB card holds the 27B on a headless one alone), and one on which no entry loads with its RAM. flyx never runs the smaller model in its place: the name given is the model run. So is a manifest that is not format 1 throughout (a field of the wrong type, a `drafter` that is no `--drafter` word, a `ctx` key that is none of `rams`, a `file` the repository does not hold, arrays or objects nested past 64 levels). With no GPU (`cpu_ref`) nothing is picked and the manifest is not fetched: the repository asks for a tier to be named, as without a manifest; where no backend opens, the refusal says why before listing the tiers. A name with a tier (`org/name:UD-IQ3_S`) never reads the manifest. The manifest is fetched by its commit: the branch's ref in the cache (`refs/main`) moves to that commit once the tier picked is fetched, not for a manifest refused or a card nothing suits. The manifest picks wherever it is beside `.flyx` files, a repository of one tier too, or of files in directories alone, where its pick is refused ("…, which the repository does not hold at its top") rather than such a file run; a GGUF model or a checkpoint beside it is read as without one. Offline (`HF_HUB_OFFLINE`, or the Hub not reached), the cache lists only the files fetched: a cached `flyx-tiers.json` still picks, with one tier fetched or none, its `file` names are taken as they are (a name the Hub would list as a tier: at the repository's top, `.flyx` in any case, no space or `@`), and a pick not in the cache is refused ("…, which is not in the cache, and the Hub is not reached"), the cached tiers listed, rather than another file run.

> **WSL2 note:** Store models on the Linux filesystem (`~/models`), not `/mnt/c`.

---

## 5. Long-Context KV Tiering and 2-bit StrataFlux

`flyx` budgets device and host memory before allocating. `-v` prints the exact memory bill at startup.

### Memory Tier Hierarchy

| Tier | Controlled By | What Lives Here | Performance Characteristic |
|---|---|---|---|
| **Tier 1: GPU VRAM** | `--kv fp8\|16`, `--kv-gpu N` | Model weights, 3 GDN round slots, prefix of KV cache up to VRAM budget, hot StrataFlux refined-pair cache (`strata_hot=2048`), StrataFlux copies (as many layers as fit) | Full GPU speed; exact reads for all GPU-resident KV |
| **Tier 2: Pinned Host RAM** | `--kv-ram GB\|auto`, `--host-cache GB` | Overflow KV positions beyond `--kv-gpu`, overflow StrataFlux layer copies (`--kv-copy-gpu`), parked session checkpoints (`--host-cache`, restored in ~0.2 s) | Staged ahead over PCIe concurrently with preceding layers (`stage_dma=1`, `stage_ahead=1`) |
| **Tier 3: Local Disk** | `--kv-disk DIR[:GB]` | Incremental prompt-prefix snapshots as conversations grow + spilled parked checkpoints | Prevents full re-prefill when switching sessions or handling Claude Code title/permission requests |

### KV Read Methods (`--kv-method`)

| Mode | Behavior | Quality vs Speed Trade-off |
|---|---|---|
| `auto` *(default, 2-bit)* | Exact attention up to a switch (`strata_from`), then 2-bit StrataFlux attention. The load chooses one switch and every session of it reads from that position: plain, drafted, lookup, short, batched or restored. It places the session first (`plan::account`) at the switch the open was given, the estimate from the text target alone: the positions of its K/V, sliding windows counted, that fit beside its weights, a runtime of 5% of them (384 MiB to 1 GiB) and the reserve. A session that holds every position on the GPU and reads them exactly keeps that. Otherwise the backend is asked what it recommends for the session placed with the copy, with its real GPU part (drafters, the head's copies, fixed state, stagings and graphs counted). CUDA recommends the GPU part, so no position before the switch is read over the bus; at least the first 4,096 where the GPU part is shorter, read over the bus while a conversation is that short (about 5 ms a round on the 27B); and no later than the switch the estimate gave. Past ~128K, exact attention can be slower than the copy even with every position on the GPU: CUDA measures it once a load (backend option `strata_profile`), one layer of each attention shape exact against the copy at a few depths before the switch, and moves the switch earlier only: to the first depth where the copy makes the widest drafter's rounds more than 10% faster, where no round, plain decoding's included, is more than 10% slower there or deeper up to the old switch (a session wholly on the GPU then takes the copy, where it costs no position there and no second session). Pageable placements and untimed rounds keep the rule's switch; a complete measurement is kept for the next load. The recommended switch is placed again at that fixed position, and kept where it holds its placement (else the estimate's). Separate loads can therefore choose different switches. The log names the switch and why. `--kv-gpu N` or `--backend-opt strata_from=N` sets the switch instead. Every position is read exactly where strata's kernels do not take the model's attention (MiniCPM5-1B's 8 query heads per KV head). | Exact up to the switch, the copy past it (lossy: KL and top-1 against exact in `docs/design/numerics.md`); fast at long contexts without scanning full host KV every step. |
| `exact` | Reads every KV position exactly at every step (including host-resident KV over PCIe). | Zero approximation; decode latency scales linearly with host-resident KV length: Qwen3.8-27B's FP8 K/V is 33 MB per 1K positions, about 0.67 ms/step per 1K host tokens over PCIe 5 x16 and about 1.3 ms over x8 (an RTX 5060 Ti). |
| `strata[:2\|3\|4]` | Always scans a 2-, 3-, or 4-bit Walsh-Hadamard summary copy and refines the top attended key pairs (`strata_denom`, `strata_least=32`, `strata_most=256`) from exact FP8/FP16 KV (cached on GPU via `strata_hot=2048`). | 2-bit is default (smallest footprint, fastest 1-warp scan); `:3` or `:4` uses more memory for tighter approximation. |

### Measured Flash-Next QSA capacity

Qwen3.8-Flash-Next UD-IQ1_S ran a 343,680-token prompt and generated 64 greedy tokens at a configured context of **352,256 tokens**. The three GGUF shards were from [Unsloth revision `f5d175de`](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/f5d175de2cf7f720d45d6064019a81fcf056e986/UD-IQ1_S), using flyx `3a6e98a3` from [PR #143](https://github.com/enwove/flyx/pull/143). The run used greedy decoding with prompt lookup enabled and no neural drafter. It recorded one lookup round with 15 proposals and zero accepted. It used binary16 device K/V (`--kv 16`, the model default), `qsa_host=auto` with hosted layers, `qsa_host_store=auto` resolved to packed `q4_0`, FP8 group keys (`index_prec=fp8`) and a 2,048-position query-relative exact window. `--ple disk` kept PLE tables file-backed. Cold experts used pinned host memory.

The capacity series ran on Linux 6.8 with CUDA 13.0.1, an RTX 5070 Ti (16,303 MiB, driver 595.99.02, PCIe 5.0 x8) and a Core Ultra 7 270K Plus. A helper on the 62 GiB host pinned memory with `cuMemCreate(HOST)` to leave about **28.7 GiB** in `/proc/meminfo` `MemAvailable` at each start, approximating a low-load 32 GB host. The run kept the default `--ram-reserve`. The helper used 291 MiB of VRAM, so the test passed `--vram-reserve 0.1222` GB to preserve the ordinary Linux device budget after accounting for that helper. Peak GPU usage includes the helper. With the helper absent, use the normal automatic VRAM reserve.

| Configured context | Prompt tokens | Result | Host `MemAvailable` drop (least left) | Peak GPU usage |
|---:|---:|---|---:|---:|
| 4,096 | 4,000 | Completed | 25.42 GiB (3.26 GiB) | 15,664 MiB |
| 32,768 | 32,000 | Completed | 26.39 GiB (2.33 GiB) | 15,478 MiB |
| 131,072 | 128,000 | Completed on rerun | 26.75 GiB (1.97 GiB) | 15,598 MiB |
| 352,256 | 343,680 | Completed | 27.38 GiB (1.30 GiB) | 15,674 MiB |
| 524,288 | 512,000 | Host-memory refusal after loading weights, estimated maximum 369,664 | 24.35 GiB (4.29 GiB) | 15,350 MiB |
| 1,048,576 | 1,040,000 | Host-memory refusal after loading weights, estimated maximum 352,256 | 24.51 GiB (4.16 GiB) | 15,062 MiB |

At 352,256 tokens, flyx reported 14.39 GB of model weights on the GPU and 23.85 GB in host memory. One session took 0.96 GB on the GPU and 3.11 GB in host memory for its K/V and checkpoints. The 524,288-token request needed 4.30 GB of session host memory with 3.23 GB available. The 1,048,576-token request needed 7.93 GB with 3.11 GB available. Each attempted context had its own fitted weight split. The reachable context depends on available host memory, the driver's pin budget and free VRAM. The first 128K run saw host memory pressure and slowed sharply. On a Windows 11 desktop with the same GPU and 31.2 GiB of installed RAM, the 4,096-token attempt was refused because the WDDM pinned-memory budget could hold only 14.85 GB of the offloaded weights.

The measured command below uses token IDs from ordered PG-19 test books (`emozilla/pg19`, test split). The 343,680-token prompt was the prefix of the 1,040,000-token input. Each run started from the same cache snapshot after a separate 4,000-token warm-up from the final test book, which was outside the measured prompts.

```sh
flyx bench Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf \
  --prompts ids_343680.jsonl --ctx 352256 -n 64 --ignore-eos --ple disk -v \
  --vram-reserve 0.1222 --json ffpin-max-343680.json
```

For the other rows, substitute the listed context and the corresponding `ids_<prompt_tokens>.jsonl` file. This series measured capacity and execution. Separate [QSA KL and top-1 measurements](design/numerics.md#against-llamacpp) run through 256K.

### Recommended GPU Sizing Recipes (Qwen3.8-27B)

| GPU VRAM | Host RAM | Recommended Quantization & Flags | Typical Capability |
|---|---|---|---|
| **16 GB** (RTX 5070 Ti / 5080 / 4080S) | 32 GB | `unsloth/Qwen3.8-27B-GGUF:UD-IQ3_XXS` (10.9 GB) or `UD-IQ2_S` (8.4 GB); `--ctx max --sessions 1 --kv-disk ./flyx-cache:40` | The planner places excess KV in host RAM. Disk-backed snapshots allow inactive sessions to be swapped out |
| **24 GB** (RTX 3090 / 4090) | 32–64 GB | `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL` (17.7 GB) or `UD-IQ3_XXS`; `--ctx max` | Fast GPU-resident context + high-speed 2-bit StrataFlux overflow to host RAM |
| **32 GB** (RTX 5090) | 64+ GB | `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL` + `--drafter-file z-lab/Qwen3.8-27B-DFlash2 --ctx max` | The planner caps the request at the trained 262,144 tokens and the available memory budget |

> **8–10 GB GPUs (e.g., RTX 3080 10 GB, RTX 4060 / 5060 8 GB):** Cannot fit 27B weights alongside session recurrent state; use smaller models such as `Qwen/Qwen3.5-4B` (BF16/NVFP4/GGUF). On tight 8 GB desktop GPUs (where Windows WDDM reserves VRAM for desktop composition), `flyx` queries NVML free memory and automatically trims speed-only auxiliary copies (e.g., duplicate W12/FP8 head copies) when needed to fit prefill workspace and sessions, and the head's copies before any of the context's K/V would go to host memory where the whole context then fits on the GPU (an explicit `--kv-gpu` keeps them).
>
> **GPU tuning tables:** Pre-tuned dispatch tables ship under `backends/cuda/variants/` for RTX 3060, RTX 3080, RTX 3090, RTX 4060 Ti, RTX 4070 Ti SUPER, RTX 4080 SUPER, RTX 4090, L4, L40S, RTX 5060 Ti, RTX 5070, RTX 5070 Ti, RTX 5080, RTX 5090, A100 PCIe 40 GB, and H100 80GB HBM3 (other GPUs inherit their architecture table or defaults).
