# GGUF Support

`ModelFile` identifies `.flyx` and GGUF files by magic bytes regardless of filename extension.

## Layer Responsibilities

| Component | Owns | Does Not Own |
|---|---|---|
| `core/modelfile/gguf_format.cpp` | GGUF container: header, metadata, tokenizer tables, tensor offsets and validation | Model architecture semantics; tensor rewriting |
| `models/gguf.h`, `models/<arch>/` | `llama.cpp` metadata keys, tensor names, and architecture layout flags; an architecture's own drafter GGUF (Gemma 4's assistant, `general.architecture=gemma4-assistant`: `models/gemma4/assistant.cpp`) | Data movement or dequantization |
| `models/drafters/` | A drafter GGUF's keys and tensor names (`general.architecture=dflash`), mapped from the names `python/convert` gives the same drafter | A target architecture's keys or layout |
| `ops/dtype/ggml.h` | Exact float64 definition of element `i` in every supported GGML block type | GPU kernel layout |
| `third_party/ggml/ggml-common.h` | Upstream GGML block structs and codebooks (unchanged) | Local modifications |
| `backends/<name>/` | Device upload, packing, and kernel execution according to layout flags | GGUF container parsing |

---

## Container Reader (`core/modelfile/gguf_format.cpp`)

Produces the same internal representation exposed for `.flyx` files:
- `header["arch"]`: `general.architecture`.
- `header["gguf"]`: all metadata keys except tokenizer tables.
- `header["tokenizer"]` + blobs (`tokenizer.vocab`, `tokenizer.merges`, `tokenizer.added`): `gpt2` byte-level BPE tables (`qwen35` and `qwen2` pre-tokenizers, NFC or no normalization; `tekken`, Nemotron-H's, also named `pixtral` (Nemotron-3-Nano's files): no normalization, GPT-4o's split without the contractions and with each digit apart, a piece that is a token taken whole; a file's `add_bos_token`, Muse Glimmer's and some Nemotron-H's, puts the bos token before a raw prompt: `prefix_ids`, the post-processor's token a `.flyx` file has), or `gemma4`'s, SentencePiece's BPE as llama.cpp's converter writes Gemma 4's (pre-tokenizer `gemma4`, normalizer `none`: the `gemma4` pre-tokenizer itself writes each space of a text U+2581, SentencePiece's normalizer, before it cuts the text at its newlines): its tokens as text, each space written U+2581 (read back as a space), and its byte tokens `<0x00>`..`<0xFF>` as `byte_ids` (a vocabulary that names its byte tokens is the `gemma4` pipeline's alone: the tokenizer refuses either without the other); `add_bos_token` allowed (a raw prompt still takes no `<bos>`: the chat template writes it), and `<eos>`, a normal token in some of its GGUF files (unsloth's, whose eos id is `<turn|>`; a file converted from Google's own `tokenizer_config.json` names `<eos>` a control token and the eos id), read as the special token its `tokenizer.json` has.
- Optional `general.sampling.*` values are checked per field. Invalid or non-finite values produce a sampling warning and the field inherits. Known disabled settings (such as `min_p = 0`) stay quiet. Container bounds, tensor layout and required metadata retain their usual validation.
- `header["generation"]["eos_ids"]`: file EOS tokens plus `<|im_end|>`, `<|endoftext|>`, `<turn|>` and `<|tool_response>` when present in the vocabulary, `<eos>` in a `gemma4` one, and `</s>` in a `tekken` one.
- `chat_template.jinja`: embedded chat template.
- **Tensors:** exposed under GGUF names with row-major shapes (reversing GGUF's fastest-dimension-first order); a tensor written with four dimensions has ggml's rank, its outer dimensions of 1 dropped (llama.cpp's own writer, used by `llama-quantize` and `gguf-split`, pads every tensor to four since December 2026), while a converter's file states true ranks and keeps them; types mapped to `backend_abi.h`: `F32`, `F16`, `BF16`, `F64`, `Q2_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`–`Q6_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `MXFP4` (type 39), GGML `NVFP4` (type 40) and `F8_E4M3` (type 43). Every block tensor row must be a whole number of blocks. An `NVFP4` or `F8_E4M3` matrix's per-tensor scale, `NAME.scale` (float32 [1], as llama.cpp writes ModelOpt's `weight_scale_2`: about 1e-4 in the 27B's QAD files), is the weight's `scale2`; its values are read times it (`models/model.cpp`, `Tables::weight`). `NAME.input_scale` (W8A8's and W4A4's calibrated input scale) is not read: inputs are rounded from each row's own values.

Refused cleanly at open time: unsupported GGUF version/endianness, a split file with a part missing or its split metadata inconsistent, incomplete models, unsupported tensor types, quantization version ≠ 2, or any length/offset overflow, truncation, overlap, or duplicate name; a GGML NVFP4 or F8_E4M3 matrix whose `NAME.scale` is not a positive finite number; a `gemma4` vocabulary whose byte tokens are not `<0x00>`..`<0xFF>` once each, or with a raw space in a piece (SentencePiece writes a space U+2581), and, when the tokenizer loads, one with a piece that mixes a newline with other text (its pre-tokenizer cuts a text at its newlines, which such a piece would merge across). A model whose weights are in a Hadamard-rotated basis (PrismML's `prism.hadamard.*` keys: the Ternary-Bonsai files) is refused when it is opened, and so is an MTP or drafter file of that kind beside a plain model (`GgufMeta::rotated_basis`): its inputs would have to be rotated before every matrix, which no backend here does, and read as plain weights they give fluent nonsense.

---

## Architecture Mapping (`models/qwen35/`, `models/llama/`, `models/inkling2/`, `models/gpt_oss/`, `models/gemma4/`, `models/nemotron_h/`)

All architectures read standard `llama.cpp` keys (`<arch>.block_count`, `embedding_length`, `feed_forward_length`, `attention.head_count`, `attention.head_count_kv`, `attention.key_length`, `rope.dimension_count`, `rope.freq_base`, `attention.layer_norm_rms_epsilon`; for Qwen3.5 also `ssm.group_count`, `ssm.time_step_rank`, `ssm.state_size`, `ssm.inner_size`, `ssm.conv_kernel`, `full_attention_interval` or `attention.recurrent_layers`, and `nextn_predict_layers`; for Inkling-2 `inkling2_loop` also loop prelude/core/epilogue counts, AttnRes / loop-control metadata, ShortConv, relative-position-bias attention, sliding-window SWA layers, and sparse MoE expert routing / SiTU parameters; for gpt-oss `expert_count`, `expert_used_count`, `expert_feed_forward_length`, `attention.sliding_window` (every even layer slides: a GGUF naming `attention.sliding_window_pattern` is refused), YaRN's `rope.scaling.type` (`yarn`), `rope.scaling.factor`, `rope.scaling.original_context_length`, `rope.scaling.yarn_beta_fast` and `rope.scaling.yarn_beta_slow`, and its attention sinks, `attn_sinks.weight`). A missing `output.weight` ties the output head to `token_embd.weight`. Scaled RoPE is refused, gpt-oss's YaRN aside. A supported `qwen35` target reads its vision tower from a separate `qwen3vl_merger` projector GGUF. Inkling-2-Mini reads an `inkling2v` projector with `clip.vision.projector_type` and an optional separate DSpark drafter.

The app can discover a matching Markov DSpark beside the target. Use `--drafter-file` to select a companion explicitly: standalone MTP GGUFs (`MTP/mtp-*.gguf`; a Gemma 4 model's is its assistant, below, with a head of its own), DFlash2 checkpoints (HF directory, `.flyx`, or a drafter GGUF, below), or DSpark GGUFs (`dspark-*.gguf`), sharing the target GGUF's packed embedding and output head.

### DFlash2 Drafter GGUF (`models/drafters/`, `general.architecture=dflash`)

A file `llama.cpp` reads as a DFlash2 drafter (e.g. `z-lab/Qwen3.8-27B-DFlash2-GGUF`) is a drafter alone: opened as a model it is refused, beside a model of any supported architecture it is the model's DFlash2 drafter. The blocks are the ones a `.flyx` drafter file gives; only the names differ.

| Read | Keys / Tensors |
|---|---|
| Dimensions | `dflash.block_count`, `embedding_length` (the target's width), `feed_forward_length`, `attention.head_count`, `attention.head_count_kv`, `attention.key_length`, `rope.freq_base`, `attention.layer_norm_rms_epsilon` |
| Drafting | `dflash.block_size`, `conv_kernel_size`, `conv_group_size`, `selector_rank`, `selector_top_k`, `target_layers` (the target's hidden states the drafter reads: `1..layers-1` tap the residual stream after that layer, `layers` taps post-`output_norm`), optional `final_logit_softcapping` (the selector's soft cap on a candidate's logit) and `selector_softcap_mode` (`before_correction`, the default, or `after_correction`: before the pair's correction is added, or on their sum), `attention.sliding_window` with `attention.sliding_window_pattern`, and `tokenizer.ggml.mask_token_id` (or `dflash.mask_token_id`) |
| Top-level tensors | `fc.weight`, `enc.output_norm.weight`, `output_norm.weight`, `selector_hidden.weight`, `selector_predecessor.weight`, `selector_successor.weight` |
| Per layer (`blk.<i>.`) | The dense layer's names (`attn_norm`, `attn_q`/`k`/`v`/`output`, `attn_q_norm`, `attn_k_norm`, `ffn_norm`, `ffn_gate`/`up`/`down`) plus `attn_conv_base`, `attn_conv_proj.weight`, `ffn_conv_base`, `ffn_conv_proj.weight` |

Its matrices stay as stored: GGML block types packed (mixed types in one stacked projection run as one GEMM per run of a type), BF16 as BF16 (quantized at load beside a quantized target, as a `.flyx` drafter's are). The file's own tokenizer is not read. A file with `dflash.has_markov_context = true` is a DSpark drafter (`models/drafters/dspark.cpp`), never the plain block: it drafts beside a model whose programs tap for it (`inkling2_loop`) and is refused beside any other.

Refused, with the file named: a width or vocabulary other than the target's (whether or not the drafter is chosen); and, when it is chosen to draft, causal layers, a sliding-window pattern that is not uniform, `dflash.sample_from_anchor`, and `dflash.has_confidence_head`.

### Nemotron-H with experts (`models/nemotron_h/`, `general.architecture=nemotron_h_moe`)

The layout of `llama.cpp`'s converter (`NemotronHModel`). A layer is one mixer behind its own `attn_norm`, its kind read from the arrays `attention.head_count_kv` and `feed_forward_length`: both 0, Mamba-2; K/V heads, attention (no rotary embedding, no biases); a feed-forward width, experts. Mamba-2's tensors: `ssm_in` (x, z and the step of every head in one matrix: rows split into the block's x\|B\|C, its gate and its step), `ssm_conv1d` and its bias, `ssm_dt.bias`, `ssm_a` (written as -exp(A_log), `FLYX_GDN_DECAY_NEG_EXP`), `ssm_d`, `ssm_norm` (a norm a group) and `ssm_out`; its sizes `ssm.state_size`, `ssm.conv_kernel`, `ssm.group_count`, `ssm.inner_size` and, for its heads, `ssm.time_step_rank` (a step each). It is described as a gated delta net block of rule `FLYX_GDN_RULE_SSM` ([ABI 135](architecture.md#backend-abi-history)). Experts: `ffn_gate_inp` with the selection bias `exp_probs_b`, `ffn_up_exps` and `ffn_down_exps` with no gate (`FLYX_MOE_RELU2`), and the shared expert's `ffn_up_shexp` and `ffn_down_shexp`, added as it is. The model's widths (2,688, 1,856, 3,712) hold no whole K-quant blocks of 256, so a `Q4_K_M` file keeps most matrices in `Q5_0` and `Q8_0`. In GGML's `NVFP4` (NVIDIA's `Nemotron-3-Nano-30B-A3B-NVFP4` converted: experts, shared experts and most mixers; attention, embedding and head in `BF16`) a matrix's one `NAME.scale` is each part's that `ssm_in` is split into.

### Gemma 4 (`models/gemma4/`, `general.architecture=gemma4`)

The layout of `llama.cpp`'s converter (`Gemma4Model`), read once for the model and its assistant (`models/gemma4/layer.h`): per layer whether it slides (`attention.sliding_window_pattern`, a flag a layer), its K/V heads (`attention.head_count_kv`) and its MLP's width (`feed_forward_length`), each of those one value or one a layer; each kind's head width (`attention.key_length`, `attention.key_length_swa`, the value lengths the same) and rotary base (`rope.freq_base`, `rope.freq_base_swa`). A sliding layer turns its whole head, a global one the pairs `rope_freqs.weight` turns: proportional rotary as the converter writes it, 1 for a pair that turns and 1e30 for one that does not. A global layer without `attn_v` takes v from k's projection. A layer with a router (`ffn_gate_inp`: 26B-A4B, `expert_count`, `expert_used_count`, `expert_feed_forward_length`) runs its experts beside its MLP: the router's input scale `ffn_gate_inp.scale`, `ffn_gate_up_exps` (or `ffn_gate_exps` and `ffn_up_exps` apart, GGML `NVFP4` ones each over a `.scale` [E] of its own), `ffn_down_exps` and its `.scale` [E], where the converter puts the router's per-expert scale, and the norms `post_ffw_norm_1`, `pre_ffw_norm_2` and `post_ffw_norm_2`. E2B and E4B: an input of its own for every layer (`embedding_length_per_layer_input`; `per_layer_token_embd`, `per_layer_model_proj`, `per_layer_proj_norm`, and each layer's `inp_gate`, `proj` and `post_norm`), and the last `attention.shared_kv_layers` layers reading the K/V of the last layer of their kind before them. The head's logits are softcapped at `final_logit_softcapping`. What the file does not say, the architecture does: plain RMSNorm weights, v normed without one, q.k unscaled, GELU's tanh form, the embedding times sqrt(hidden) rounded to bf16.

Its assistant's GGUF (`general.architecture=gemma4-assistant`, the converter's `Gemma4AssistantModel`, e.g. unsloth's `MTP/mtp-*.gguf`) is a drafter file a Gemma 4 model claims (`models/gemma4/assistant.cpp`): its layers in the model's keys and names, every one of them reading its target's K/V (`attention.shared_kv_layers` equal to `block_count`), `nextn.pre_projection` and `nextn.post_projection`, its own head (`token_embd.weight`, `output_norm.weight`), and its target's width in `embedding_length_out`. The converter leaves out the E2B and E4B assistants' clusters (`masked_embedding`), so such a file's drafts score every token.

### Qwen3.5 Layout Flags (Zero Weight Rewriting in `models/`)

| GGUF Storage Convention | Description Flag | Backend Handling |
|---|---|---|
| Norm weights stored as `1 + w` (except GDN output norm) | `flyx_norm.offset = 0` | Adds configured offset directly |
| Interleaved per-head gated Q rows (head `q` followed by head `gate`) | `flyx_attn_block.gate = FLYX_GATE_PER_HEAD` | Uploads/indexes rows into kernel layout |
| Value heads tiled over key heads (`v % nk`) | `head_order = FLYX_GDN_HEADS_TILED` | Maps value heads to key heads identically across all per-v-head tensors |
| Decay stored as `ssm_a = -exp(A_log)` | `flyx_gdn_block.decay = FLYX_GDN_DECAY_NEG_EXP` | Consumes decay directly (CUDA takes log as `A_log`) |

---

## Packed Device Execution (`backends/cuda/`)

- **GGML block weights:** Kept packed on GPU as split payload + scale planes in kernel read order (`kernels/gemm_blocks*.cu`); `Q4_K` and `Q5_K` blocks as the file has them, their two scales read from the block's head. Kernels decode weights in registers (`d * s * q + min`) and multiply by **8-bit quantized activations** (scale per 32, matching `llama.cpp` precision): `dp4a` or integer tensor cores in 1..16-row rounds, and integer tensor cores with shape-fixed K runs in prefill. `--activations exact` switches to binary16 activations (`linear_a16h`); `--backend-opt blocks=bf16` dequantizes blocks to bf16 at load (comparison/debug only).
- **GGML NVFP4 (type 40):** Repacked at load (`ggml_nvfp4_planes`) into standard NVFP4 planes with its `NAME.scale` (1 without one) as every row's scale and executed via the NVFP4 path (bf16 activations in rounds; in prefill NVFP4 activations on `sm_120a` for each matrix whose `K % 128 == 0`, whatever `general.tensor_extra.prec_a4` says, bf16 ones at another `K`, on other GPUs, and with any `--activations` word but `nvfp4`).
- **F8_E4M3 (type 43):** Held as bf16, each value times its `NAME.scale` rounded once, and executed as bf16 weights; where a matrix is read as float32 (the vision stem, a vision linear quantized at load) its values times the scale are not rounded to bf16 first, and an expert stack keeps its codes exact in bf16 with its `[1]` or `[E]` scale applied after each product. Code 0x7F/0xFF is NaN (OCP E4M3FN), unlike GGML NVFP4's scale byte.
- **A stack of several formats:** Linears that share an input run as one GEMM of their stacked rows (a gated delta net's qkv, z, b and a). Where quantizers keep the two small gate projections (`ssm_beta`, `ssm_alpha`: one row a value head) in another format than the rest (ISTA-DASLab's GSQ-RCO files: BF16 beside IQ3 blocks; cdiamond's NVFP4 file: NVFP4 beside Q5_K; waseigo's and prithivMLmods': BF16 beside NVFP4), the stack takes the format of most of its weights and the others are quantized into it at load: `Q8_0` blocks beside GGML blocks, NVFP4 planes with their own row scales beside NVFP4 (`WeightLoader::lin_stack`). What that rounding costs: [numerics](numerics.md#against-llamacpp).
- **Host-resident embeddings:** When untied from the head, `embed_blocks` reads packed embedding rows directly from host memory over PCIe (`--backend-opt embed=gpu` uploads to VRAM).
- **Reference backend (`cpu_ref`):** Decodes block weights to float64 via `ops/dtype/ggml.h` and applies identical input rounding (`linear_a8` / `linear_a16h` / `linear_a4`), and reads what the device holds where it holds weights otherwise than the file: a stack's members quantized into its format, `F8_E4M3` rounded to bf16.

---

## Verification

`tests/core/modelfile/make_gguf.py` generates fixtures using the `gguf` Python package (tiny models + random blocks for every GGML block type + per-type tiny Qwen3).

| Test | Verifies |
|---|---|
| `ggml_blocks` | Every decoded value of random blocks for every block type vs Python `gguf` decoder |
| `gguf_reader` | Tokenizer tables, EOS IDs, chat template, tensor views, malformed-file refusal; a `gemma4` vocabulary's tables the same as python/convert's of its `tokenizer.json`, its malformed byte tokens and pieces refused |
| `gguf_models` | GGUF model description matches `.flyx` description weight-for-weight via layout flags (Gemma 4's dense, E2B / E4B and float32 expert files: their ABI 91 flags and programs too); a drafter GGUF matches its `.flyx` drafter file block-for-block |
| `dflash2_models` | Drafter GGUFs beside the tiny Qwen3 and Llama (block, taps, context nodes); drafter files refused for what they say or for the model they were made for |
| `gguf_qwen2_nfc`, `gguf_qwen2_none` | Qwen2 pre-tokenizer regex splits vs HuggingFace `tokenizers` |
| `gguf_gemma4_tok`, `flyx_gemma4_tok` | Gemma 4's SentencePiece BPE, from a `gemma4` GGUF vocabulary and from its `tokenizer.json` through python/convert, vs HuggingFace `tokenizers` |
| `gguf_nemotron_h_cpu_ref`, `gguf_nemotron_h_cuda` | The tiny Nemotron-H with experts, in the real files' block types, in float32 and in GGML's `NVFP4`, against `transformers`; lookup's rounds, two sessions at once, a continued and an edited prompt, and on CUDA `fusion=0` and the float64 backend |
| `gguf_cpu_ref`, `gguf_cuda_unfused`, `gguf_cuda_pdl`, `gguf_cuda_no_pdl` | End-to-end golden outputs, MTP/DFlash2 sidecars (drafter GGUFs in BF16, Q8_0 and mixed block types; beside Qwen3.5, Qwen3 and Llama), packed CUDA vs `cpu_ref` across all block types + GGML NVFP4; the 27B's GGUF quantizations other than unsloth's on the tiny model (`tier_mixes`: gate projections in another format than their stack, NVFP4 and F8_E4M3 matrices with their scales, read against the float32 model; PrismML's rotated basis refused) |
| `cuda_ops` (`test_blocks`) | Per-type bit-exact block decode, GEMMs vs float64, row-count bit invariance |
| `golden_*_qwen3_gguf` | Tiny Qwen3 GGUF against `transformers` |
