# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Build a tiny random Qwen3.5 + DFlash2 pair in HuggingFace layout, convert it,
and write golden outputs from the reference.  Used by the C++ tests.  Also a
tiny Qwen3 (a second architecture) with golden outputs
from transformers itself.

    python tests/e2e/make_tiny.py OUT_DIR [--group core]
    python tests/e2e/make_tiny.py --digest [--group core]

Outputs in OUT_DIR: hf_target/, hf_draft/, tiny.flyx, golden.json, peft_qwen35/ and golden_qwen35_lora.json (a LoRA
adapter for it as Hugging Face PEFT saves one: make_qwen35_peft), peft_qwen35_head/, peft_qwen35_head_zero/ and their
golden tokens (adapters on its head alone: make_qwen35_head_peft), tokenizer_cases.json, chat_cases.json, hf_qwen3/, tiny_qwen3.flyx,
golden_qwen3.json, peft_qwen3/ and golden_qwen3_lora.json (a LoRA adapter for it as Hugging Face PEFT
saves one, on some of its linears and layers: make_qwen3_peft), hf_llama/, tiny_llama.flyx, golden_llama.json (a Llama
without q/k norms, MiniCPM5's layers, with golden outputs from
transformers), tiny_llama_nvfp4.flyx and golden_llama_nvfp4.json (its linears in NVFP4: prompts alone, the file held to its own
plain decoding), tiny_llama_lora.flyx, golden_llama_lora.json, tiny_llama_nvfp4_lora.flyx and
golden_llama_nvfp4_lora.json (the tiny Llama with a V-LoRA of its own: make_llama_lora; vlora_tiny/ holds its
checkpoint and what export_vlora.py made of it),
tokenizer_cases_minicpm5.json (its tokenizer: MiniCPM5's
pre-tokenizer, and the <s> its post-processor puts before a text),
tiny_gdn128.flyx, golden_gdn128.json, tiny_w4a4.flyx
(NVFP4 inputs in long passes; checked against the float64 backend); the
drafter alone as z-lab publishes DFlash2 drafters (hf_draft_zlab/) converted
to a drafter file (tiny_draft.flyx), with blocks of 8 and 7 (tiny_block8.flyx and tiny_block7.flyx),
and with a sliding window of 8
(hf_draft_window/: tiny_window.flyx with the target, golden_window.json,
and alone, tiny_draft_window.flyx; cut to its first layer, hf_draft_1layer/ and
tiny_draft_1layer.flyx), and with that window and causal attention within its block, as RadixArk's Qwen4-35B-A3B
drafter's (hf_draft_causal/: tiny_causal.flyx with the target, golden_causal.json, and alone, tiny_draft_causal.flyx).
tiny_dspine.flyx and golden_dspine.json: the
tiny Qwen3.5 with a tiny DSpine drafter (hf_dspine/, as tencent publishes them) in place of DFlash2's;
tiny_dspine_window.flyx and golden_dspine_window.json the same with a sliding window of 8; tiny_draft_dspine.flyx the
DSpine drafter alone; tiny_qwen3_dspine.flyx the tiny Qwen3 with a DSpine drafter (its tokens golden_qwen3.json's);
tiny_dspine1.flyx, golden_dspine1.json and tiny_draft_dspine1.flyx (hf_dspine1/) with a DSpine drafter of one layer;
tiny_dspine_nvfp4.flyx and golden_dspine_nvfp4.json the DSpine drafter beside the NVFP4 copy; tiny_dspine8.flyx and
golden_dspine8.json one of a block of 8 (hf_dspine8/); golden_qwen3_dspine.json tiny_qwen3_dspine.flyx's rounds, its
drafter's drafts from transformers' own hidden states (write_hf_drafts).
tiny_dflash.flyx, golden_dflash.json, tiny_draft_dflash.flyx (hf_dflash/) and tiny_qwen3_dflash.flyx with a DFlash
drafter (z-lab's DFlashDraftModel, DFlash2's block without convolutions or selector) in place of DFlash2's;
tiny_dflash8.flyx and golden_dflash8.json one of a block of 8 (hf_dflash8/).
tiny_eagle4.flyx, golden_eagle4.json and tiny_draft_eagle4.flyx (hf_eagle4/) with an EAGLE-4 drafter (EAGLE-Corp's
LlamaForCausalLMEagle4) in place of DFlash2's, its rounds of 7 drafts; tiny_eagle4_window.flyx,
golden_eagle4_window.json and tiny_draft_eagle4_window.flyx (hf_eagle4_window/) one with a sliding window of 24;
tiny_eagle4_nvfp4.flyx and golden_eagle4_nvfp4.json the drafter
beside the NVFP4 copy; tiny_qwen3_eagle4.flyx the tiny Qwen3 with one of its own, its tokens golden_qwen3.json's,
golden_qwen3_eagle4.json its rounds from transformers' own hidden states (write_hf_drafts).

One group, core (its outputs OUTPUTS["core"], made by make_assets), with its digest and stamp: it is made again only
when what it is made from changed (its digest in OUT_DIR/.inputs-core): this script, the reference and the converter,
the chat cases and their templates, the versions of the packages that build them.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
STAMP = ".inputs-"  # + the group
GROUPS = ("core",)
OUTPUTS = {
    "core": ("tiny_dspark.flyx", "golden_dspark.json", "tiny_dspark_qwen3.flyx", "tiny.flyx", "tiny_nvfp4.flyx", "tiny_qwen3.flyx", "tiny_gdn128.flyx", "tiny_w4a4.flyx",
             "golden.json", "golden_nvfp4.json", "golden_qwen3.json", "golden_gdn128.json", "tokenizer_cases.json",
             "chat_cases.json", "tiny_draft.flyx", "tiny_block8.flyx", "tiny_block7.flyx",
             "tiny_window.flyx", "golden_window.json", "tiny_draft_window.flyx", "tiny_draft_1layer.flyx",
             "tiny_causal.flyx", "golden_causal.json", "tiny_draft_causal.flyx", "tiny_w4a4_a16.flyx", "tiny_w4a4_f32_table.flyx", "tiny_llama.flyx", "golden_llama.json", "tokenizer_cases_minicpm5.json",
             "tiny_llama_nvfp4.flyx", "golden_llama_nvfp4.json", "tiny_llama_lora.flyx", "golden_llama_lora.json",
             "tiny_llama_nvfp4_lora.flyx", "golden_llama_nvfp4_lora.json", "tiny_dspine.flyx", "golden_dspine.json",
             "tiny_dspine_window.flyx", "golden_dspine_window.json", "tiny_draft_dspine.flyx", "tiny_qwen3_dspine.flyx",
             "tiny_dspine1.flyx", "golden_dspine1.json", "tiny_draft_dspine1.flyx", "tiny_dspine_nvfp4.flyx",
             "golden_dspine_nvfp4.json", "tiny_dspine8.flyx", "golden_dspine8.json", "golden_qwen3_dspine.json",
             "peft_qwen3/adapter_config.json", "peft_qwen3/adapter_model.safetensors", "golden_qwen3_lora.json",
             "peft_qwen35/adapter_config.json", "peft_qwen35/adapter_model.safetensors", "golden_qwen35_lora.json",
             "peft_qwen35_head/adapter_config.json", "peft_qwen35_head/adapter_model.safetensors",
             "golden_qwen35_head_lora.json", "peft_qwen35_head_zero/adapter_config.json",
             "peft_qwen35_head_zero/adapter_model.safetensors", "golden_qwen35_head_zero_lora.json",
             "tiny_dflash.flyx", "golden_dflash.json", "tiny_draft_dflash.flyx", "tiny_qwen3_dflash.flyx",
             "tiny_dflash8.flyx", "golden_dflash8.json", "tiny_eagle4.flyx", "golden_eagle4.json",
             "tiny_draft_eagle4.flyx", "tiny_eagle4_window.flyx", "golden_eagle4_window.json",
             "tiny_draft_eagle4_window.flyx", "tiny_eagle4_nvfp4.flyx", "golden_eagle4_nvfp4.json",
             "tiny_qwen3_eagle4.flyx", "golden_qwen3_eagle4.json"),
}


def inputs_digest(group: str) -> str:
    """What a group's assets are made from (the module docstring)."""
    from importlib import metadata
    h = hashlib.sha256()
    files = [os.path.abspath(__file__), os.path.join(ROOT, "tests", "core", "render", "chat_cases.py")]
    for sub in (("python", "reference"), ("python", "convert"), ("tests", "core", "render", "templates")):
        for d, dirs, names in os.walk(os.path.join(ROOT, *sub)):
            dirs[:] = sorted(x for x in dirs if x != "__pycache__")
            files += [os.path.join(d, n) for n in sorted(names)]
    for f in files:
        h.update(os.path.relpath(f, ROOT).replace(os.sep, "/").encode() + b"\0")
        with open(f, "rb") as fh:
            h.update(fh.read())
    for pkg in ("torch", "transformers", "tokenizers", "safetensors", "jinja2"):
        h.update(f"{pkg} {metadata.version(pkg)}\0".encode())
    return h.hexdigest()


def up_to_date(out: str, group: str) -> bool:
    try:
        with open(os.path.join(out, STAMP + group), encoding="utf-8") as f:
            made_from = f.read().strip()
    except OSError:
        return False
    return made_from == inputs_digest(group) and all(os.path.exists(os.path.join(out, o)) for o in OUTPUTS[group])


def arguments(argv: list) -> tuple:
    """OUT_DIR (or --digest) and the groups --group names (all, the default: every group)."""
    group = "all"
    if "--group" in argv:
        i = argv.index("--group")
        group = argv[i + 1] if i + 1 < len(argv) else ""
        argv = argv[:i] + argv[i + 2:]
    if group not in GROUPS + ("all",) or len(argv) > 1:
        sys.exit(f"usage: make_tiny.py OUT_DIR|--digest [--group {'|'.join(GROUPS)}|all] (--group {group!r})")
    return (argv[0] if argv else "tiny_assets"), (GROUPS if group == "all" else (group,))


if __name__ == "__main__":
    ARG_OUT, ARG_GROUPS = arguments(sys.argv[1:])
    # --digest: what the assets are made from, for a cache of OUT_DIR to be kept under (.github/workflows/ci.yml): a
    # group's, or each group's joined by '-'.
    if ARG_OUT == "--digest":
        print("-".join(inputs_digest(g) for g in ARG_GROUPS))
        sys.exit(0)
    # Before the imports below (torch alone takes seconds): most test runs find the assets up to date.
    ARG_GROUPS = tuple(g for g in ARG_GROUPS if not up_to_date(ARG_OUT, g))
    if not ARG_GROUPS:
        print("assets up to date: nothing they are made from changed")
        sys.exit(0)

import torch  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "python", "reference"))
sys.path.insert(0, os.path.join(ROOT, "python", "convert"))

from flyx_convert import convert, convert_draft  # noqa: E402
from flyx_convert.fileformat import Reader  # noqa: E402
from flyx_convert.tokenizer_export import MINICPM5_NUMBERS, MINICPM5_SPLIT, QWEN35_SPLIT  # noqa: E402
from flyx_ref import greedy_plain, greedy_spec, greedy_spec_mtp  # noqa: E402
from flyx_ref.load import load, make_draft as reference_draft  # noqa: E402

SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|mask|>"]
ADDED = ["<think>", "</think>"]

CORPUS = [
    "The quick brown fox jumps over the lazy dog. It's 2026; we'll ship v0.1 soon!",
    "def add(a, b):\n    return a + b\n\nprint(add(3, 41))\n",
    "推理引擎需要又快又准。我们先把正确的路径写出来，再一步步变快。",
    "Numbers: 123456 0.75 -42 1e-6 and emoji 🚀✨ plus café naïve résumé",
    "  leading spaces\t\ttabs\r\nwindows lines\n\n\nblank lines   trailing   ",
    "I'm sure you've seen they'd done it; THEY'LL DO IT AGAIN, we're told.",
    "Combining marks: é ä ñ and Hangul 한국어 텍스트, Ελληνικά, русский текст.",
    "for (int i = 0; i < n; ++i) { sum += x[i] * w[i]; }  // dot product",
] * 20

CASES = [
    "Hello world", "hello  world", "  two leading", "trailing  ", "line1\nline2\r\n\r\nline3",
    "tabs\tand\tspaces \t mix", "I'm, you're, he'll, we'd, they've, it's, I'M", "123 4567 89",
    "价格是 3 元，好的。", "é vs é (NFC should merge)", "emoji 🚀🚀 and ✨",
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "x<|im_end|>y<think>z", "code: a[i]+=b[j]*2;", "    def f():\n        pass\n", "!!!???...",
    "mixed 中文English123混合", "", " ", "\n\n", "a" * 50, "Ελληνικά русский 한국어",
    # NUL is text: NFC goes on after it
    "a\u0000bcd", "12\u000034", "\u0000", "e\u0301\u0000e\u0301", "abc\u0000<|im_end|>xyz",
]
# MiniCPM5's pre-tokenizer cuts numbers into groups of three from the left, then splits each piece by itself: runs
# of digits, numbers of every script, numbers next to spaces, letters and punctuation.
NUMBERS = [
    "1234567890", "12 345 6789 0", "  12", "x 12", "a1b22c333d4444e55555", "3.14159265", "-42.5e-10",
    "Q3 2026: revenue 1,234,567.89 USD (+12.5%)", "①②③④⑤ ⅫⅩⅠ ½¾ x²³", "２０２６年１１月１７日", "٣٤٥٦ ۱۲۳۴",
    "A farm has 1250 hens; each lays 6 eggs a week. Eggs sell at $3.75 a dozen. How much in 52 weeks?",
    "x=12;y=345\n\n  678\t9", "007 0000 00000", "'12 '123'", "1\n22\r\n333  4444",
]


def make_tokenizer(out_dir: str, minicpm5: bool = False):
    """Qwen3.5's tokenizer pipeline (NFC, its split), or MiniCPM5's (no normalizer; numbers in groups of three, then
    Qwen2's split with runs of numbers; its post-processor's <s> before a text).  Each case: the text's ids alone,
    and with the special tokens the post-processor adds (prompt_ids: a raw prompt's tokens)."""
    from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers
    tok = Tokenizer(models.BPE())
    if minicpm5:
        splits = [MINICPM5_NUMBERS, MINICPM5_SPLIT]
    else:
        tok.normalizer = normalizers.NFC()
        splits = [QWEN35_SPLIT]
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Split(Regex(r), behavior="isolated", invert=False) for r in splits] +
        [pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=700, special_tokens=SPECIALS + (["<s>"] if minicpm5 else []),
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(CORPUS + (NUMBERS * 10 if minicpm5 else []), trainer)
    tok.add_tokens(ADDED)
    if minicpm5:
        tok.post_processor = processors.TemplateProcessing(
            single="<s> $A", pair="<s> $A <s>:1 $B:1", special_tokens=[("<s>", tok.token_to_id("<s>"))])
    path = os.path.join(out_dir, "tokenizer.json")
    tok.save(path)
    texts = CASES + (NUMBERS + ["<s>x <s>", "y<s>"] if minicpm5 else []) + CORPUS[:8]
    cases = [{"text": t, "ids": tok.encode(t, add_special_tokens=False).ids, "prompt_ids": tok.encode(t).ids}
             for t in texts]
    return tok, cases


def init_(model, gen):
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 2 and "embed" in name:
                p.copy_(torch.randn(p.shape, generator=gen))
            elif p.dim() >= 2:
                fan_in = p.shape[-1] if p.dim() == 2 else p.shape[-1] * p.shape[1]
                p.copy_(torch.randn(p.shape, generator=gen) / math.sqrt(fan_in) * (2.0 if "conv1d" in name else 1.0))
            elif name.endswith("A_log"):
                p.copy_(torch.log(torch.rand(p.shape, generator=gen) * 3 + 1))
            elif name.endswith("dt_bias"):
                p.copy_(torch.randn(p.shape, generator=gen) * 0.5)
            elif name.endswith("linear_attn.norm.weight"):
                p.copy_(1 + 0.2 * torch.randn(p.shape, generator=gen))
            else:  # zero-centred RMSNorm weights
                p.copy_(0.2 * torch.randn(p.shape, generator=gen))


def make_qwen3(out_dir: str, tok_dir: str, vocab: int, gen):
    """A tiny Qwen3 (dense: attention with q/k norms, plain RMSNorm weights, untied head)."""
    from transformers import Qwen3Config, Qwen3ForCausalLM
    os.makedirs(out_dir, exist_ok=True)
    cfg = Qwen3Config(
        vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32, rms_norm_eps=1e-6, tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 1000000.0}, max_position_embeddings=4096,
        eos_token_id=2)
    save_dense(Qwen3ForCausalLM(cfg).to(torch.float32), out_dir, tok_dir, gen)


def make_llama(out_dir: str, vocab: int, gen):
    """A tiny Llama shaped like MiniCPM5-1B's layers: no q/k norms, 16 query heads on 2 KV heads of
    128 (the whole head rotated, theta 5e6), plain RMSNorm weights, untied head.  Its tokenizer and template are
    already in out_dir."""
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(
        vocab_size=vocab, hidden_size=128, intermediate_size=256, num_hidden_layers=4,
        num_attention_heads=16, num_key_value_heads=2, head_dim=128, rms_norm_eps=1e-6, tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 5000000.0}, max_position_embeddings=4096,
        attention_bias=False, mlp_bias=False, eos_token_id=2)
    save_dense(LlamaForCausalLM(cfg).to(torch.float32), out_dir, None, gen)


def save_dense(model, out_dir: str, tok_dir: str | None, gen):
    """A tiny dense model's random weights, saved in bf16 with the tokenizer and template of tok_dir (None: there)."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 2 and ("embed" in name or "lm_head" in name):
                p.copy_(torch.randn(p.shape, generator=gen) * (1.0 if "embed" in name else 0.5))
            elif p.dim() == 2:
                p.copy_(torch.randn(p.shape, generator=gen) / math.sqrt(p.shape[1]))
            else:  # RMSNorm weights, used as they are (not zero-centred)
                p.copy_(1 + 0.2 * torch.randn(p.shape, generator=gen))
    model.to(torch.bfloat16).save_pretrained(out_dir, safe_serialization=True)
    json.dump({"eos_token_id": [2]}, open(os.path.join(out_dir, "generation_config.json"), "w", encoding="utf-8"))
    for f in ("tokenizer.json", "chat_template.jinja") if tok_dir else ():
        shutil.copy(os.path.join(tok_dir, f), os.path.join(out_dir, f))


# A layer's linears by the names adapters go by (L<i>.<name>.lora_a, .lora_b): Hugging Face's module and projection.
_HF_LINEARS = {"q": ("self_attn", "q_proj"), "k": ("self_attn", "k_proj"), "v": ("self_attn", "v_proj"),
               "o": ("self_attn", "o_proj"), "gate": ("mlp", "gate_proj"), "up": ("mlp", "up_proj"),
               "down": ("mlp", "down_proj"), "gdn.qkv": ("linear_attn", "in_proj_qkv"),
               "gdn.z": ("linear_attn", "in_proj_z"), "gdn.b": ("linear_attn", "in_proj_b"),
               "gdn.a": ("linear_attn", "in_proj_a"), "gdn.out": ("linear_attn", "out_proj")}


class _HFState:
    def __init__(self, ids):
        self.ids = ids

    @property
    def pos(self):
        return len(self.ids)

    def clone(self):
        return _HFState(list(self.ids))


class _HFTarget:
    """transformers' model (float64) as the reference's Target for greedy_spec: its logits, and its hidden states after
    the layers a drafter taps (hidden_states[t]: after t layers, the last after the final norm), recomputed over the
    whole sequence at every call (a tiny model)."""

    def __init__(self, model):
        self.m = model

    def new_state(self):
        return _HFState([])

    def forward(self, tokens, st, taps=()):
        n0 = len(st.ids)
        st.ids += [int(t) for t in tokens]
        with torch.no_grad():
            out = self.m(torch.tensor([st.ids]), output_hidden_states=True)
        return out.logits[0, n0:], {t: out.hidden_states[t][0, n0:] for t in taps}, None


def write_hf_drafts(hf_dir: str, flyx_path: str, golden_json: str, out_json: str):
    """A model file's block drafter on a target the reference has no model of (the tiny Qwen3): greedy rounds of its
    drafts (the reference's drafter) from transformers' own hidden states at its taps, on golden_json's prompts, whose
    tokens they must give."""
    from transformers import AutoModelForCausalLM
    target = _HFTarget(AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.float64).eval())
    with Reader(flyx_path) as r:
        draft = reference_draft(r.header["draft"], r.all_torch())
    golden = json.load(open(golden_json, encoding="utf-8"))
    cases = []
    for c in golden["cases"]:
        out, rounds = greedy_spec(target, draft, c["prompt"], len(c["tokens"]))
        assert out == c["tokens"], (out, c["tokens"])
        cases.append({"prompt": c["prompt"], "tokens": out,
                      "rounds": [{k: rd[k] for k in ("pos", "anchor", "drafts", "n")} for rd in rounds]})
    json.dump({"eos": golden["eos"], "cases": cases}, open(out_json, "w", encoding="utf-8"), indent=0)


def write_golden_hf(hf_dir: str, out_json: str, prompts, n=48, min_margin=0.02, lora=None):
    """Greedy tokens from transformers itself (float64 weights and activations), prompts with clear margins.  lora:
    (an export_vlora.py directory's tensors, or make_qwen3_peft's, and its scale): the target's own adapters merged into its weights in
    float64, W + scale B A (the same model as the engine's unmerged one, to float64's rounding)."""
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.float64).eval()
    if lora:
        tensors, scale = lora
        with torch.no_grad():
            if "head.lora_a" in tensors:
                # A tied embedding is still read unmodified on input.
                head = model.get_output_embeddings()
                delta = tensors["head.lora_b"].double() @ tensors["head.lora_a"].double()
                head.weight = torch.nn.Parameter(head.weight + scale * delta, requires_grad=False)
            for l, layer in enumerate(model.model.layers):
                for name, (blk, proj) in _HF_LINEARS.items():
                    if f"L{l}.{name}.lora_a" not in tensors:  # a PEFT adapter's linears: some of them
                        continue
                    w = getattr(getattr(layer, blk), proj).weight
                    w += scale * (tensors[f"L{l}.{name}.lora_b"].double() @ tensors[f"L{l}.{name}.lora_a"].double())
    golden = {"eos": [2], "plain_only": True, "cases": []}
    with torch.no_grad():
        for pr in prompts:
            ids, margins = list(pr), []
            for _ in range(n):
                logits = model(torch.tensor([ids])).logits[0, -1]
                top = torch.topk(logits, 2)
                margins.append(float(top.values[0] - top.values[1]))
                ids.append(int(top.indices[0]))
            if min(margins) >= min_margin:
                golden["cases"].append({"prompt": list(pr), "tokens": ids[len(pr):], "min_margin": min(margins)})
    assert golden["cases"], "no prompt with a clear enough margin"
    json.dump(golden, open(out_json, "w", encoding="utf-8"), indent=0)
    return len(golden["cases"])


def make_target(out_dir: str, vocab: int, gen, gdn_heads=(2, 4), gdn_dims=(16, 16), hidden=64, inter=128):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    cfg = Qwen3_5TextConfig(
        vocab_size=vocab, hidden_size=hidden, intermediate_size=inter, num_hidden_layers=8,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        linear_num_key_heads=gdn_heads[0], linear_num_value_heads=gdn_heads[1],
        linear_key_head_dim=gdn_dims[0], linear_value_head_dim=gdn_dims[1],
        linear_conv_kernel_dim=4, rms_norm_eps=1e-6, tie_word_embeddings=True,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [2, 1, 1], "mrope_interleaved": True},
        max_position_embeddings=4096, eos_token_id=2)
    model = Qwen3_5ForCausalLM(cfg).to(torch.float32)
    init_(model, gen)
    model = model.to(torch.bfloat16)
    model.save_pretrained(out_dir, safe_serialization=True)
    json.dump({"eos_token_id": [2]}, open(os.path.join(out_dir, "generation_config.json"), "w", encoding="utf-8"))
    make_mtp(out_dir, cfg, gen)
    return cfg


_E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)
_LINEAR = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "linear_attn.in_proj_qkv",
           "linear_attn.in_proj_z", "linear_attn.in_proj_b", "linear_attn.in_proj_a", "linear_attn.out_proj",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def quantize_nvfp4(w: torch.Tensor):
    """ModelOpt-style NVFP4: per-tensor scale2 = amax / (6 * 448); per 16 values an e4m3 scale; e2m1 values."""
    w = w.to(torch.float64)
    N, K = w.shape
    s2 = w.abs().max().clamp(min=1e-12) / (6.0 * 448.0)
    blocks = w.view(N, K // 16, 16)
    sb = (blocks.abs().amax(-1) / 6.0 / s2).clamp(max=448.0).to(torch.float8_e4m3fn)
    sbv = sb.to(torch.float64).clamp(min=2.0 ** -9)
    x = blocks / (sbv[..., None] * s2)
    idx = (x.abs()[..., None] - _E2M1).abs().argmin(-1)              # nearest magnitude
    code = (idx | ((x < 0) & (idx > 0)).to(torch.long) * 8).view(N, K)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).to(torch.uint8)
    return packed, sb, torch.tensor(float(s2), dtype=torch.float32)


def make_nvfp4_dir(src: str, dst: str):
    """A copy of a HuggingFace directory with the target's linears in ModelOpt's NVFP4 layout."""
    import shutil
    from safetensors.torch import load_file, save_file
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        if not f.endswith(".safetensors"):
            shutil.copy(os.path.join(src, f), os.path.join(dst, f))
    cfg = json.load(open(os.path.join(src, "config.json"), encoding="utf-8"))
    cfg["quantization_config"] = {"quant_method": "modelopt", "quant_algo": "NVFP4",
                                  "producer": {"name": "flyx make_tiny"}}
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w", encoding="utf-8"), indent=1)
    for f in os.listdir(src):
        if not f.endswith(".safetensors"):
            continue
        out = {}
        for k, v in load_file(os.path.join(src, f)).items():
            base = k[: -len(".weight")] if k.endswith(".weight") else None
            if base and not k.startswith("mtp.") and any(base.endswith(l) for l in _LINEAR):
                q, sc, s2 = quantize_nvfp4(v)
                out[k] = q
                out[base + ".weight_scale"] = sc
                out[base + ".weight_scale_2"] = s2
                out[base + ".input_scale"] = torch.tensor(1.0)
            else:
                out[k] = v
        save_file({k: t.contiguous() for k, t in out.items()}, os.path.join(dst, f))


def make_mtp(out_dir: str, cfg, gen):
    """A random multi-token-prediction layer in its own file (transformers does not save one)."""
    from safetensors.torch import save_file
    H, I, nh, nkv, hd = cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, cfg.num_key_value_heads, \
        cfg.head_dim
    r = lambda *sh, scale=1.0: torch.randn(*sh, generator=gen) * scale  # noqa: E731
    W = {"mtp.fc.weight": r(H, 2 * H, scale=(2 * H) ** -0.5),
         "mtp.pre_fc_norm_embedding.weight": 0.2 * r(H), "mtp.pre_fc_norm_hidden.weight": 0.2 * r(H),
         "mtp.norm.weight": 0.2 * r(H),
         "mtp.layers.0.input_layernorm.weight": 0.2 * r(H), "mtp.layers.0.post_attention_layernorm.weight": 0.2 * r(H),
         "mtp.layers.0.self_attn.q_proj.weight": r(2 * nh * hd, H, scale=H ** -0.5),
         "mtp.layers.0.self_attn.k_proj.weight": r(nkv * hd, H, scale=H ** -0.5),
         "mtp.layers.0.self_attn.v_proj.weight": r(nkv * hd, H, scale=H ** -0.5),
         "mtp.layers.0.self_attn.o_proj.weight": r(H, nh * hd, scale=(nh * hd) ** -0.5),
         "mtp.layers.0.self_attn.q_norm.weight": 0.2 * r(hd), "mtp.layers.0.self_attn.k_norm.weight": 0.2 * r(hd),
         "mtp.layers.0.mlp.gate_proj.weight": r(I, H, scale=H ** -0.5),
         "mtp.layers.0.mlp.up_proj.weight": r(I, H, scale=H ** -0.5),
         "mtp.layers.0.mlp.down_proj.weight": r(H, I, scale=I ** -0.5)}
    save_file({k: v.to(torch.bfloat16).contiguous() for k, v in W.items()}, os.path.join(out_dir, "mtp.safetensors"))


def _add_qwen3_layer(W: dict, j: int, r, H: int, heads: int, kv: int, hd: int, inter: int):
    p = f"layers.{j}."
    W.update({
        p + "input_layernorm.weight": 1 + 0.2 * r(H), p + "post_attention_layernorm.weight": 1 + 0.2 * r(H),
        p + "self_attn.q_proj.weight": r(heads * hd, H, scale=H ** -0.5),
        p + "self_attn.k_proj.weight": r(kv * hd, H, scale=H ** -0.5),
        p + "self_attn.v_proj.weight": r(kv * hd, H, scale=H ** -0.5),
        p + "self_attn.o_proj.weight": r(H, heads * hd, scale=(heads * hd) ** -0.5),
        p + "self_attn.q_norm.weight": 1 + 0.2 * r(hd), p + "self_attn.k_norm.weight": 1 + 0.2 * r(hd),
        p + "mlp.gate_proj.weight": r(inter, H, scale=H ** -0.5),
        p + "mlp.up_proj.weight": r(inter, H, scale=H ** -0.5),
        p + "mlp.down_proj.weight": r(H, inter, scale=inter ** -0.5)})


def _save_drafter_hf(out_dir: str, W: dict, cfg: dict):
    from safetensors.torch import save_file
    save_file({k: (v if v.dtype == torch.int64 else v.to(torch.bfloat16)).contiguous() for k, v in W.items()},
              os.path.join(out_dir, "model.safetensors"))
    json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8"), indent=1)


def _copy_tok_files(src: str, dst: str):
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        if f.endswith((".json", ".jinja", ".txt")) and not f.startswith(("config", "generation_config")):
            shutil.copy(os.path.join(src, f), dst)


def make_dspark(out_dir: str, vocab: int, mask_id: int, gen, target_layers: int, layer_ids, H=64, layers=2, heads=4,
                kv=2, hd=32, inter=128, block=7, rank=16):
    """A DSpark drafter as DeepSpec saves one (Qwen3DSparkModel): plain decoder layers over the target's tapped hidden
    states, a vanilla Markov head and a confidence head (left out by the converter and the engine); its embedding and
    head random here (the engine and the reference take the target's, as DeepSpec's frozen copies are)."""
    os.makedirs(out_dir, exist_ok=True)
    r = lambda *s, scale=1.0: (torch.randn(*s, generator=gen) * scale)  # noqa: E731
    n = len(layer_ids)
    W = {"fc.weight": r(H, n * H, scale=1 / math.sqrt(n * H)),
         "hidden_norm.weight": 1 + 0.2 * r(H), "norm.weight": 1 + 0.2 * r(H),
         "embed_tokens.weight": r(vocab, H), "lm_head.weight": r(vocab, H),
         "markov_head.markov_w1.weight": r(vocab, rank, scale=0.5),
         "markov_head.markov_w2.weight": r(vocab, rank, scale=0.5),
         "confidence_head.proj.weight": r(1, H + rank, scale=(H + rank) ** -0.5), "confidence_head.proj.bias": r(1)}
    for j in range(layers):
        _add_qwen3_layer(W, j, r, H, heads, kv, hd, inter)
    cfg = {"architectures": ["Qwen3DSparkModel"], "model_type": "qwen3", "vocab_size": vocab, "hidden_size": H,
           "intermediate_size": inter, "num_hidden_layers": layers, "num_attention_heads": heads,
           "num_key_value_heads": kv, "head_dim": hd, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
           "layer_types": ["full_attention"] * layers, "num_target_layers": target_layers, "block_size": block,
           "mask_token_id": mask_id, "target_layer_ids": list(layer_ids), "num_anchors": 512,
           "enable_confidence_head": True, "confidence_head_with_markov": True, "markov_rank": rank,
           "markov_head_type": "vanilla", "tie_word_embeddings": False}
    _save_drafter_hf(out_dir, W, cfg)


def write_golden_dspark(path, out_json, prompts, vocab):
    """The engine's DSpark drafts against the reference's: plain tokens, the drafts of every round, and oracle drafts
    (the true continuation, corrupted where pos % 5 == 2) for long accepted runs, rollback and commit."""
    target, draft, header, _ = load(path)
    golden = {"eos": header["generation"]["eos_ids"], "cases": []}
    for pr in prompts:
        plain, margins = greedy_plain(target, pr, 40, stop_ids=())
        spec, rounds = greedy_spec(target, draft, pr, 40, stop_ids=())
        assert plain == spec, (plain, spec)
        arr = list(pr) + plain
        arr = [t if (i < len(pr) or i % 5 != 2) else (t + 1) % vocab for i, t in enumerate(arr)]
        oracle = lambda pos, d, arr=arr: arr[pos] if pos < len(arr) else 0  # noqa: E731
        ospec, orounds = greedy_spec(target, draft, pr, 40, stop_ids=(), oracle=oracle)
        assert ospec == plain
        golden["cases"].append({"prompt": pr, "tokens": plain, "min_margin": min(margins),
                                "rounds": [{k: rd[k] for k in ("pos", "anchor", "drafts", "n")} for rd in rounds],
                                "oracle": arr, "oracle_n": [rd["n"] for rd in orounds]})
    json.dump(golden, open(out_json, "w", encoding="utf-8"), indent=0)


def make_draft(out_dir: str, vocab: int, mask_id: int, gen, H=64, layers=2, heads=4, kv=2, hd=32,
               inter=128, taps=(2, 5, 7), block=16, ktaps=2, group=16, rank=16, topk=16):
    G = H // group
    r = lambda *s, scale=1.0: (torch.randn(*s, generator=gen) * scale)  # noqa: E731
    W = {"fc.weight": r(H, len(taps) * H, scale=1 / math.sqrt(len(taps) * H)),
         "hidden_norm.weight": 1 + 0.2 * r(H), "norm.weight": 1 + 0.2 * r(H),
         "candidate_selector.predecessor_codebook": r(vocab, rank, scale=0.5),
         "candidate_selector.successor_codebook": r(vocab, rank, scale=0.5),
         "candidate_selector.hidden_projection.weight": r(rank, H, scale=1 / math.sqrt(H))}
    for j in range(layers):
        _add_qwen3_layer(W, j, r, H, heads, kv, hd, inter)
        p = f"layers.{j}."
        for c in ("attention_conv", "mlp_conv"):
            base = 0.3 * r(2, ktaps, H)
            base[:, 0] += 1.0
            W[p + c + ".base_kernel"] = base
            W[p + c + ".kernel_projection.weight"] = r(2 * ktaps * G, H, scale=0.3 * H ** -0.5)
    cfg = {"architectures": ["DFlash2DraftModel"], "speculators_model_type": "dflash2", "block_size": block,
           "mask_token_id": mask_id, "aux_hidden_state_layer_ids": list(taps), "draft_vocab_size": vocab,
           "conv_kernel_size": ktaps, "conv_group_size": group, "selector_rank": rank, "selector_top_k": topk,
           "sample_from_anchor": False, "sliding_window_non_causal": True, "target_hidden_size": None,
           "transformer_layer_config": {
               "model_type": "qwen3", "hidden_size": H, "num_hidden_layers": layers,
               "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": hd,
               "intermediate_size": inter, "rms_norm_eps": 1e-6, "vocab_size": vocab,
               "layer_types": ["full_attention"] * layers,
               "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}}}
    _save_drafter_hf(out_dir, W, cfg)


def make_dspine(out_dir: str, vocab: int, mask_id: int, target_layers: int, gen, H=64, layers=3, heads=4, kv=2,
                hd=32, inter=128, taps=(1, 4, 7), block=16, code=32, rank=16, topk=16, window=0):
    """A random DSpine drafter in its authors' layout (dflash_config with the code bridge; the bridge's tensors under
    selected_prefix_bridge., the layers' reads and writes stacked): what python/convert/flyx_convert/dspine.py
    reads.  Its own generator, so the assets made before it stay what they were."""
    os.makedirs(out_dir, exist_ok=True)
    r = lambda *s, scale=1.0: (torch.randn(*s, generator=gen) * scale)  # noqa: E731
    one = lambda: torch.ones((), dtype=torch.int64)  # noqa: E731  (a tensor of its own each)
    W = {"fc.weight": r(H, len(taps) * H, scale=1 / math.sqrt(len(taps) * H)),
         "hidden_norm.weight": 1 + 0.2 * r(H), "norm.weight": 1 + 0.2 * r(H),
         "draft_block_causal_version": one(), "last_write_refine_version": one()}
    b = "selected_prefix_bridge."
    W.update({b + "codebook": r(vocab, code), b + "read_weight": r(code, H, scale=H ** -0.5),
              b + "early_read_weights": r(layers - 1, code, H, scale=H ** -0.5),
              # messages of the size of the rows they join: they move drafts, as a trained bridge's do
              b + "feature_write_weights": r(layers, H, rank, scale=1.5 * rank ** -0.5),
              b + "gate.weight": r(rank, code, scale=code ** -0.5), b + "gate.bias": 0.5 * r(rank),
              b + "predecessor_gate.weight": r(rank, code, scale=code ** -0.5),
              b + "prev.weight": r(rank, code, scale=code ** -0.5), b + "out.weight": torch.zeros(code, rank),
              b + "independent_write_version": one(), b + "terminal_disabled_version": one()})
    for j in range(layers):
        _add_qwen3_layer(W, j, r, H, heads, kv, hd, inter)
    cfg = {"architectures": ["DSpineDraftModel"], "model_type": "qwen3", "attention_bias": False, "block_size": block,
           "hidden_act": "silu", "hidden_size": H, "intermediate_size": inter, "num_hidden_layers": layers,
           "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": hd, "rms_norm_eps": 1e-6,
           "vocab_size": vocab, "draft_vocab_size": vocab, "num_target_layers": target_layers,
           "max_position_embeddings": 4096, "tie_word_embeddings": False,
           "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0}, "rope_theta": 1000000.0,
           "layer_types": ["sliding_attention" if window else "full_attention"] * layers,
           "use_sliding_window": bool(window), "sliding_window": window or None, "max_window_layers": layers,
           "dflash_config": {
               "draft_block_causal": True, "mask_token_id": mask_id, "target_layer_ids": [t - 1 for t in taps],
               "selected_prefix_code_bridge": {"code_size": code, "eps": 1e-6, "kappa": 10.0, "rank": rank},
               "selected_prefix_decode_mode": "serial", "selected_prefix_feature_gt_training": True,
               "selected_prefix_feature_layers": list(range(1, layers + 1)),
               "selected_prefix_feature_write_mode": "independent", "selected_prefix_feature_writes": True,
               "selected_prefix_last_write_refine": {"head_topk": topk, "kind": "exact_sender", "version": 1,
                                                     "weight": 1.0},
               "selected_prefix_terminal": False}}
    if window:  # as the 27B's drafter says it (the second pass over the last write; the same width)
        cfg["code_bridge_second_pass"] = {"first_exact": layers - 1, "head_topk": topk, "mode": "serial_table"}
    _save_drafter_hf(out_dir, W, cfg)


def make_dflash(out_dir: str, vocab: int, mask_id: int, target_layers: int, gen, H=64, layers=2, heads=4, kv=2,
                hd=32, inter=128, taps=(2, 5, 7), block=16):
    """A random DFlash drafter as z-lab publishes them (DFlashDraftModel: Qwen3 layers, fc and its norm, no
    convolutions or selector; block_size beside dflash_config, target_layer_ids the target layers whose outputs it
    reads).  Its own generator, so the assets made before it stay what they were."""
    os.makedirs(out_dir, exist_ok=True)
    r = lambda *s, scale=1.0: (torch.randn(*s, generator=gen) * scale)  # noqa: E731
    W = {"fc.weight": r(H, len(taps) * H, scale=1 / math.sqrt(len(taps) * H)),
         "hidden_norm.weight": 1 + 0.2 * r(H), "norm.weight": 1 + 0.2 * r(H)}
    for j in range(layers):
        _add_qwen3_layer(W, j, r, H, heads, kv, hd, inter)
    cfg = {"architectures": ["DFlashDraftModel"], "model_type": "qwen3", "attention_bias": False, "block_size": block,
           "dflash_config": {"mask_token_id": mask_id, "target_layer_ids": [t - 1 for t in taps]},
           "hidden_act": "silu", "hidden_size": H, "intermediate_size": inter, "num_hidden_layers": layers,
           "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": hd, "rms_norm_eps": 1e-6,
           "vocab_size": vocab, "num_target_layers": target_layers, "max_position_embeddings": 4096,
           "layer_types": ["full_attention"] * layers, "rope_scaling": None, "rope_theta": 1000000,
           "sliding_window": None, "use_sliding_window": False, "tie_word_embeddings": False}
    _save_drafter_hf(out_dir, W, cfg)


def make_eagle4(out_dir: str, vocab: int, target_layers: int, gen, H=64, heads=4, kv=2, hd=32, inter=128,
                taps=(2, 4, 7), rank=8, cands=16, window=0):
    """A random EAGLE-4 drafter as EAGLE-Corp publishes them (LlamaForCausalLMEagle4: one layer over the normalised
    embedding and hidden side by side, per-tap fc norms, the low-rank candidate head beside its own head; its
    embed_tokens a copy the engine does not read).  Its own generator, so the assets made before it stay what they
    were."""
    os.makedirs(out_dir, exist_ok=True)
    r = lambda *s, scale=1.0: (torch.randn(*s, generator=gen) * scale)  # noqa: E731
    n = len(taps)
    layer = "layers.0."
    W = {"fc.weight": r(H, n * H, scale=1 / math.sqrt(n * H)),
         "norm.weight": 1 + 0.2 * r(H), "embed_tokens.weight": r(vocab, H),
         # a head of mostly rank `rank` (a trained head's best is mostly among its rank-r head's candidates: 98% of
         # the 27B's), with a full-rank rest that the candidates sometimes miss
         "lm_head.weight": r(vocab, rank, scale=2 * rank ** -0.5) @ r(rank, H, scale=H ** -0.5) * 2
                           + r(vocab, H, scale=2 * H ** -0.5),
         "efficient_lm_head_down_proj.weight": r(rank, H, scale=H ** -0.5),
         "efficient_lm_head.weight": r(vocab, rank, scale=rank ** -0.5),
         **{f"fc_norm.{i}.weight": 1 + 0.2 * r(H) for i in range(n)},
         layer + "input_layernorm.weight": 1 + 0.2 * r(H), layer + "hidden_norm.weight": 1 + 0.2 * r(H),
         layer + "post_attention_layernorm.weight": 1 + 0.2 * r(H),
         layer + "self_attn.q_proj.weight": r(heads * hd, 2 * H, scale=(2 * H) ** -0.5),
         layer + "self_attn.k_proj.weight": r(kv * hd, 2 * H, scale=(2 * H) ** -0.5),
         layer + "self_attn.v_proj.weight": r(kv * hd, 2 * H, scale=(2 * H) ** -0.5),
         layer + "self_attn.o_proj.weight": r(H, heads * hd, scale=(heads * hd) ** -0.5),
         layer + "mlp.gate_proj.weight": r(inter, H, scale=H ** -0.5),
         layer + "mlp.up_proj.weight": r(inter, H, scale=H ** -0.5),
         layer + "mlp.down_proj.weight": r(H, inter, scale=inter ** -0.5)}
    # the candidate head: the head's best rank-r part (its SVD's), and noise
    u, sv, vt = torch.linalg.svd(W["lm_head.weight"], full_matrices=False)
    W["efficient_lm_head_down_proj.weight"] = vt[:rank] * sv[:rank, None] ** 0.5 + \
        0.1 * W["efficient_lm_head_down_proj.weight"]
    W["efficient_lm_head.weight"] = u[:, :rank] * sv[None, :rank] ** 0.5 + 0.1 * W["efficient_lm_head.weight"]
    cfg = {"architectures": ["LlamaForCausalLMEagle4"], "model_type": "llama", "attention_bias": False,
           "attention_dropout": 0.0, "mlp_bias": False, "hidden_act": "silu", "hidden_size": H,
           "target_hidden_size": H, "intermediate_size": inter, "num_hidden_layers": 1, "num_attention_heads": heads,
           "num_key_value_heads": kv, "head_dim": hd, "rms_norm_eps": 1e-6, "vocab_size": vocab,
           "draft_vocab_size": vocab, "tie_word_embeddings": False, "pretraining_tp": 1, "dtype": "bfloat16",
           "max_position_embeddings": 4096, "bos_token_id": 0, "eos_token_id": 2, "pad_token_id": 0,
           "eagle_config": {"eagle_aux_hidden_state_layer_ids": [t - 1 for t in taps], "use_aux_hidden_state": True},
           "num_aux_hidden_states": n, "fc_norm": True, "norm_output": True,
           "efficient_lm_head_config": {"num_candidates": cands, "rank": rank, "type": "low_rank"},
           "rope_parameters": {"rope_theta": 10000000.0, "rope_type": "default"},
           "layer_types": ["sliding_attention" if window else "full_attention"],
           "use_sliding_window": bool(window), "sliding_window": window or None, "use_cache": True}
    _save_drafter_hf(out_dir, W, cfg)


def zlab_drafter(src: str, dst: str, target_layers: int, window: int = 0, block: int = 0, causal: bool = False):
    """The drafter in src (speculators' layout) as z-lab publishes DFlash2 drafters: the same tensors, its settings
    in dflash_config, target_layer_ids the layers whose outputs it reads (speculators' indices - 1), with a
    window every layer a non-causal sliding one, and with a block that block size (the 27B's drafter's is 8).
    causal: its block attends causally (RadixArk's Qwen4-35B-A3B drafter says is_causal)."""
    os.makedirs(dst, exist_ok=True)
    shutil.copy(os.path.join(src, "model.safetensors"), dst)
    sc = json.load(open(os.path.join(src, "config.json"), encoding="utf-8"))
    tl = sc["transformer_layer_config"]
    cfg = {"architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "is_causal": causal,
           "num_target_layers": target_layers, "use_sliding_window": bool(window),
           "sliding_window": window or None,
           "layer_types": ["sliding_attention" if window else "full_attention"] * tl["num_hidden_layers"],
           "dflash_config": {"block_size": block or sc["block_size"], "mask_token_id": sc["mask_token_id"],
                             "conv_kernel_size": sc["conv_kernel_size"], "conv_group_size": sc["conv_group_size"],
                             "selector_rank": sc["selector_rank"], "selector_top_k": sc["selector_top_k"],
                             "target_layer_ids": [t - 1 for t in sc["aux_hidden_state_layer_ids"]]}}
    cfg.update({k: v for k, v in tl.items() if k not in ("layer_types",)})
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w", encoding="utf-8"), indent=1)


def one_layer_drafter(src: str, dst: str):
    """The drafter in src (z-lab's layout) cut to its first layer: its context cache then has one layer, as the MTP
    layer's has, and a target whose caches are FP8 must still keep it in binary16 for DFlash2's kernels."""
    from safetensors.torch import load_file, save_file
    os.makedirs(dst, exist_ok=True)
    w = load_file(os.path.join(src, "model.safetensors"))
    save_file({k: v.contiguous() for k, v in w.items() if not k.startswith("layers.") or k.startswith("layers.0.")},
              os.path.join(dst, "model.safetensors"))
    cfg = json.load(open(os.path.join(src, "config.json"), encoding="utf-8"))
    cfg["num_hidden_layers"] = 1
    cfg["layer_types"] = cfg["layer_types"][:1]
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w", encoding="utf-8"), indent=1)


def same_drafter(model_path: str, drafter_path: str):
    """A drafter file holds what the model file holds of its drafter: the same config and tensors."""
    with Reader(model_path) as a, Reader(drafter_path) as b:
        assert a.header["draft"] == b.header["draft"], (a.header["draft"], b.header["draft"])
        names = sorted(n for n in a.header["tensors"] if n.startswith("draft."))
        assert names == sorted(b.header["tensors"]), "the drafter file's tensors differ from the model's drafter"
        for n in names:
            assert bytes(a.raw(a.header["tensors"][n])) == bytes(b.raw(b.header["tensors"][n])), n


# The golden files' prompts past the first four (golden.json's: write_golden keeps them all at its defaults).
MORE = ((7, 3, 99, 12), (1, 2, 3), (300, 301, 302, 303, 304), (42,), (11, 500, 7), (64, 65, 66, 67, 68, 69))


def main(out: str, groups: tuple):
    os.makedirs(out, exist_ok=True)
    # Each group's digest before anything is made: an input edited meanwhile makes them again next time.
    made_from = {g: inputs_digest(g) for g in groups}
    for g in groups:
        if os.path.exists(os.path.join(out, STAMP + g)):
            os.remove(os.path.join(out, STAMP + g))  # a run that fails leaves no stamp
    for g in groups:
        {"core": make_core}[g](out)
        with open(os.path.join(out, STAMP + g), "w", encoding="utf-8") as f:
            f.write(made_from[g] + "\n")


def make_core(out: str):
    """Every asset (OUTPUTS["core"])."""
    gen = torch.Generator().manual_seed(1234)
    tdir, ddir = os.path.join(out, "hf_target"), os.path.join(out, "hf_draft")
    os.makedirs(tdir, exist_ok=True); os.makedirs(ddir, exist_ok=True)
    tok, cases = make_tokenizer(tdir)
    with open(os.path.join(tdir, "chat_template.jinja"), "w", encoding="utf-8") as f:
        f.write("{# tiny #}<|im_start|>{{ messages }}<think>")
    vocab = 768
    assert tok.get_vocab_size() <= vocab
    make_target(tdir, vocab, gen)
    make_draft(ddir, vocab, tok.token_to_id("<|mask|>"), gen)
    path = os.path.join(out, "tiny.flyx")
    convert(tdir, path, ddir, log=lambda *_: None)
    with open(os.path.join(out, "tokenizer_cases.json"), "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=0)
    n_chat = write_chat_cases(tdir, os.path.join(out, "chat_cases.json"))

    prompts = [tok.encode(t).ids for t in ("The quick brown fox", "def add(a, b):\n", "推理引擎需要")]
    prompts.append([5, 17, 33, 9])
    # The reference's golden files (write_golden) are made at the end, each a process's own job (in_processes):
    # nothing below reads them.
    goldens = [(write_golden, (path, os.path.join(out, "golden.json"), prompts, vocab))]
    # The drafter as z-lab publishes DFlash2 drafters, converted alone: what tiny.flyx holds of
    # its drafter.  Then with a sliding window of 8, shorter than the prompts and their 48 tokens: with the target
    # (golden drafts from the reference's window) and alone.
    layers = json.load(open(os.path.join(tdir, "config.json"), encoding="utf-8"))
    layers = layers.get("text_config", layers)["num_hidden_layers"]
    zdir, wdir = os.path.join(out, "hf_draft_zlab"), os.path.join(out, "hf_draft_window")
    zlab_drafter(ddir, zdir, layers)
    convert_draft(zdir, os.path.join(out, "tiny_draft.flyx"), log=lambda *_: None)
    same_drafter(path, os.path.join(out, "tiny_draft.flyx"))
    zlab_drafter(ddir, wdir, layers, window=8)
    wpath = os.path.join(out, "tiny_window.flyx")
    convert(tdir, wpath, wdir, log=lambda *_: None)
    goldens.append((write_golden, (wpath, os.path.join(out, "golden_window.json"), prompts, vocab)))
    convert_draft(wdir, os.path.join(out, "tiny_draft_window.flyx"), log=lambda *_: None)
    odir = os.path.join(out, "hf_draft_1layer")  # no random draws: what is made after it stays as it was
    one_layer_drafter(wdir, odir)
    convert_draft(odir, os.path.join(out, "tiny_draft_1layer.flyx"), log=lambda *_: None)
    # The same window with causal attention within the block (RadixArk's Qwen4-35B-A3B drafter's): no random draws.
    cdir, cpath = os.path.join(out, "hf_draft_causal"), os.path.join(out, "tiny_causal.flyx")
    zlab_drafter(ddir, cdir, layers, window=8, causal=True)
    convert(tdir, cpath, cdir, log=lambda *_: None)
    goldens.append((write_golden, (cpath, os.path.join(out, "golden_causal.json"), prompts, vocab)))
    convert_draft(cdir, os.path.join(out, "tiny_draft_causal.flyx"), log=lambda *_: None)
    # Chains of 15 widen the 8-row block. With 7 native rows, two widened chains of 7 fit in one batch.
    for block in (8, 7):
        bdir = os.path.join(out, f"hf_draft_block{block}")
        zlab_drafter(ddir, bdir, layers, block=block)
        convert(tdir, os.path.join(out, f"tiny_block{block}.flyx"), bdir, log=lambda *_: None)
    # A DSpark drafter (DeepSpec's format, block 7, every row a draft) on the same target, and its golden drafts.  The
    # DSpark drafters draw from generators of their own: the models after them keep the weights they had without them.
    sdir = os.path.join(out, "hf_dspark")
    make_dspark(sdir, vocab, tok.token_to_id("<|mask|>"), torch.Generator().manual_seed(71), layers, (1, 4, 6))
    spath = os.path.join(out, "tiny_dspark.flyx")
    convert(tdir, spath, sdir, log=lambda *_: None)
    write_golden_dspark(spath, os.path.join(out, "golden_dspark.json"), prompts, vocab)
    # The same model with NVFP4 linears (as NVIDIA ModelOpt stores them).
    qdir = os.path.join(out, "hf_target_nvfp4")
    make_nvfp4_dir(tdir, qdir)
    qpath = os.path.join(out, "tiny_nvfp4.flyx")
    # Its layers are 64 wide, below the W4A4 kernels' tile of 128 values of K: it declares bf16 inputs, which the
    # golden outputs below take.
    convert(qdir, qpath, ddir, log=lambda *_: None, activations="bf16")
    # NVFP4 linears take bf16-rounded inputs (the engine's activation policy, which
    # the reference reproduces); float32 vs float64 activations can still round
    # differently, moving logits by ~1e-3, so these cases avoid near-ties.
    more = [list(p) for p in MORE]
    goldens.append((write_golden, (qpath, os.path.join(out, "golden_nvfp4.json"), prompts + more, vocab, 0.05, 4)))
    # A second architecture through models/ (Qwen3): no drafter, golden from transformers.
    q3dir = os.path.join(out, "hf_qwen3")
    make_qwen3(q3dir, tdir, vocab, gen)
    q3path = os.path.join(out, "tiny_qwen3.flyx")
    convert(q3dir, q3path, None, log=lambda *_: None)
    n3 = write_golden_hf(q3dir, os.path.join(out, "golden_qwen3.json"), prompts + more)
    n3l = make_qwen3_peft(out, q3dir, prompts + more)
    # A DSpark drafter file for it (its 4 layers' outputs after layers 0 and 2): drafting must not change its tokens.
    s3dir = os.path.join(out, "hf_dspark_qwen3")
    make_dspark(s3dir, vocab, tok.token_to_id("<|mask|>"), torch.Generator().manual_seed(72), 4, (0, 2))
    convert_draft(s3dir, os.path.join(out, "tiny_dspark_qwen3.flyx"), log=lambda *_: None)
    # GDN heads of 128 (Qwen3.5's): prefill takes the chunked recurrence on bf16
    # tensor cores, so these cases avoid near-ties as the NVFP4 ones do.
    gdir = os.path.join(out, "hf_gdn128")
    _copy_tok_files(tdir, gdir)
    make_target(gdir, vocab, gen, gdn_heads=(1, 2), gdn_dims=(128, 128))
    gpath = os.path.join(out, "tiny_gdn128.flyx")
    convert(gdir, gpath, ddir, log=lambda *_: None)
    goldens.append((write_golden, (gpath, os.path.join(out, "golden_gdn128.json"), prompts + more, vocab, 0.05, 4)))
    # NVFP4 linears that take NVFP4 inputs in passes of more than 16 rows (the W4A4 kernels): 128
    # wide, with a value head of 32 and an MLP of 256, so every linear's K is a whole number of the kernels' tiles
    # of 128.  No golden outputs: gguf_e2e_test holds the CUDA backend to the float64 one on this file.
    wdir, wq = os.path.join(out, "hf_w4a4"), os.path.join(out, "hf_w4a4_nvfp4")
    _copy_tok_files(tdir, wdir)
    make_target(wdir, vocab, gen, gdn_dims=(32, 32), hidden=128, inter=256)
    make_nvfp4_dir(wdir, wq)
    convert(wq, os.path.join(out, "tiny_w4a4.flyx"), None, log=lambda *_: None, activations="nvfp4")
    # The same weights in a file that says bf16 inputs: --activations nvfp4/bf16 gives it the first file's NVFP4 ones.
    convert(wq, os.path.join(out, "tiny_w4a4_a16.flyx"), None, log=lambda *_: None, activations="bf16")
    # Its token table stored in float32, of values bf16 does not hold: the engines hold it as bf16.
    from safetensors.torch import load_file, save_file
    wt = os.path.join(out, "hf_w4a4_f32_table")
    shutil.copytree(wq, wt, dirs_exist_ok=True)
    st = load_file(os.path.join(wq, "model.safetensors"))
    st = {k: v.float() * (1 + 2 ** -11) if k.endswith("embed_tokens.weight") else v for k, v in st.items()}
    save_file(st, os.path.join(wt, "model.safetensors"))
    convert(wt, os.path.join(out, "tiny_w4a4_f32_table.flyx"), None, log=lambda *_: None, activations="nvfp4")
    # Llama's attention without q/k norms (MiniCPM5's layers), with MiniCPM5's pre-tokenizer: no
    # drafter, golden from transformers.  Made last, so the random weights above stay what they were.
    ldir = os.path.join(out, "hf_llama")
    os.makedirs(ldir, exist_ok=True)
    _, lcases = make_tokenizer(ldir, minicpm5=True)
    shutil.copy(os.path.join(tdir, "chat_template.jinja"), ldir)
    with open(os.path.join(out, "tokenizer_cases_minicpm5.json"), "w", encoding="utf-8") as f:
        json.dump(lcases, f, ensure_ascii=False, indent=0)
    make_llama(ldir, vocab, gen)
    convert(ldir, os.path.join(out, "tiny_llama.flyx"), None, log=lambda *_: None)
    nl = write_golden_hf(ldir, os.path.join(out, "golden_llama.json"), prompts + more)
    nlora = make_llama_lora(out, ldir, prompts + more)
    # The tiny Qwen3.5 with a DSpine drafter in place of DFlash2's (its MTP layer kept), and with a sliding window of
    # 8; the drafter alone as a drafter file.  Its own generator: the files above stay what they were.
    sgen = torch.Generator().manual_seed(4321)
    sdir, swdir = os.path.join(out, "hf_dspine"), os.path.join(out, "hf_dspine_window")
    mask = tok.token_to_id("<|mask|>")
    make_dspine(sdir, vocab, mask, layers, sgen)
    spath = os.path.join(out, "tiny_dspine.flyx")
    convert(tdir, spath, sdir, log=lambda *_: None)
    write_golden(spath, os.path.join(out, "golden_dspine.json"), prompts + more, vocab, keep=4)
    make_dspine(swdir, vocab, mask, layers, sgen, window=8)
    swpath = os.path.join(out, "tiny_dspine_window.flyx")
    convert(tdir, swpath, swdir, log=lambda *_: None)
    write_golden(swpath, os.path.join(out, "golden_dspine_window.json"), prompts + more, vocab, keep=4)
    convert_draft(sdir, os.path.join(out, "tiny_draft_dspine.flyx"), log=lambda *_: None)
    same_drafter(spath, os.path.join(out, "tiny_draft_dspine.flyx"))
    # The tiny Qwen3 with a DSpine drafter of its own (taps after its layers 1, 2 and 3 of 4): held to transformers'
    # tokens (golden_qwen3.json) with it drafting, as a second architecture's block drafter.
    q3s = os.path.join(out, "hf_qwen3_dspine")
    make_dspine(q3s, vocab, mask, 4, sgen, taps=(1, 2, 3))
    convert(q3dir, os.path.join(out, "tiny_qwen3_dspine.flyx"), q3s, log=lambda *_: None)
    # A DSpine drafter of one layer: no stacked early reads (early_read_weights [0, code, hidden]), its one cache
    # binary16 beside fp8 target caches.
    s1dir, s1path = os.path.join(out, "hf_dspine1"), os.path.join(out, "tiny_dspine1.flyx")
    make_dspine(s1dir, vocab, mask, layers, sgen, layers=1)
    convert(tdir, s1path, s1dir, log=lambda *_: None)
    write_golden(s1path, os.path.join(out, "golden_dspine1.json"), prompts + more, vocab, keep=4)
    convert_draft(s1dir, os.path.join(out, "tiny_draft_dspine1.flyx"), log=lambda *_: None)
    # The DSpine drafter beside the tiny Qwen3.5's NVFP4 copy (its layers' copies made beside an NVFP4 target); one of
    # a block of 8; and the tiny Qwen3's DSpine rounds against transformers' own hidden states (its taps).
    snpath = os.path.join(out, "tiny_dspine_nvfp4.flyx")
    convert(qdir, snpath, sdir, log=lambda *_: None, activations="bf16")  # as tiny_nvfp4.flyx: bf16 inputs
    write_golden(snpath, os.path.join(out, "golden_dspine_nvfp4.json"), prompts + more, vocab, min_margin=0.05, keep=4)
    s8dir, s8path = os.path.join(out, "hf_dspine8"), os.path.join(out, "tiny_dspine8.flyx")
    make_dspine(s8dir, vocab, mask, layers, sgen, block=8)
    convert(tdir, s8path, s8dir, log=lambda *_: None)
    write_golden(s8path, os.path.join(out, "golden_dspine8.json"), prompts + more, vocab, keep=4)
    write_hf_drafts(q3dir, os.path.join(out, "tiny_qwen3_dspine.flyx"), os.path.join(out, "golden_qwen3.json"),
                    os.path.join(out, "golden_qwen3_dspine.json"))
    # The tiny Qwen3.5 with a DFlash drafter (z-lab's DFlashDraftModel, what DFlash2 grew from) in place of DFlash2's,
    # and alone as a drafter file; the tiny Qwen3 with one of its own (taps after its layers 1, 2 and 3 of 4), held
    # to transformers' tokens (golden_qwen3.json).  Its own generator: the files above stay what they were.
    fgen = torch.Generator().manual_seed(8765)
    fdir, fpath = os.path.join(out, "hf_dflash"), os.path.join(out, "tiny_dflash.flyx")
    make_dflash(fdir, vocab, mask, layers, fgen)
    convert(tdir, fpath, fdir, log=lambda *_: None)
    write_golden(fpath, os.path.join(out, "golden_dflash.json"), prompts + more, vocab, keep=4)
    convert_draft(fdir, os.path.join(out, "tiny_draft_dflash.flyx"), log=lambda *_: None)
    same_drafter(fpath, os.path.join(out, "tiny_draft_dflash.flyx"))
    q3f = os.path.join(out, "hf_qwen3_dflash")
    make_dflash(q3f, vocab, mask, 4, fgen, taps=(1, 2, 3))
    convert(q3dir, os.path.join(out, "tiny_qwen3_dflash.flyx"), q3f, log=lambda *_: None)
    # A DFlash of a block of 8: two fit in a round's 16 rows, but without convolutions it drafts a sequence at a time
    # (DFlashBlock::groups), its batched rounds each sequence's solo ones.
    f8dir, f8path = os.path.join(out, "hf_dflash8"), os.path.join(out, "tiny_dflash8.flyx")
    make_dflash(f8dir, vocab, mask, layers, torch.Generator().manual_seed(8766), block=8)
    convert(tdir, f8path, f8dir, log=lambda *_: None)
    write_golden(f8path, os.path.join(out, "golden_dflash8.json"), prompts + more, vocab, keep=4)
    # The tiny Qwen3.5 with an EAGLE-4 drafter in place of DFlash2's (its MTP layer kept), with a sliding window of 24
    # (shorter than the prompts and their 48 tokens), as a drafter file, beside the NVFP4 copy; the tiny Qwen3 with
    # one of its own (taps after its layers 1, 2 and 3 of 4), its rounds from transformers' own hidden states.  Its
    # own generator: the files above stay what they were.
    egen = torch.Generator().manual_seed(5150)
    edir, epath = os.path.join(out, "hf_eagle4"), os.path.join(out, "tiny_eagle4.flyx")
    make_eagle4(edir, vocab, layers, egen)
    convert(tdir, epath, edir, log=lambda *_: None)
    goldens.append((write_golden, (epath, os.path.join(out, "golden_eagle4.json"), prompts + more, vocab, 0.0, 4)))
    convert_draft(edir, os.path.join(out, "tiny_draft_eagle4.flyx"), log=lambda *_: None)
    same_drafter(epath, os.path.join(out, "tiny_draft_eagle4.flyx"))
    ewdir, ewpath = os.path.join(out, "hf_eagle4_window"), os.path.join(out, "tiny_eagle4_window.flyx")
    make_eagle4(ewdir, vocab, layers, egen, window=24)
    convert(tdir, ewpath, ewdir, log=lambda *_: None)
    goldens.append((write_golden, (ewpath, os.path.join(out, "golden_eagle4_window.json"), prompts + more, vocab, 0.0,
                                   4)))
    convert_draft(ewdir, os.path.join(out, "tiny_draft_eagle4_window.flyx"), log=lambda *_: None)
    enpath = os.path.join(out, "tiny_eagle4_nvfp4.flyx")
    convert(qdir, enpath, edir, log=lambda *_: None, activations="bf16")  # as tiny_nvfp4.flyx: bf16 inputs
    goldens.append((write_golden, (enpath, os.path.join(out, "golden_eagle4_nvfp4.json"), prompts + more, vocab, 0.05,
                                   4)))
    q3e = os.path.join(out, "hf_qwen3_eagle4")
    make_eagle4(q3e, vocab, 4, egen, taps=(1, 2, 3))
    convert(q3dir, os.path.join(out, "tiny_qwen3_eagle4.flyx"), q3e, log=lambda *_: None)
    write_hf_drafts(q3dir, os.path.join(out, "tiny_qwen3_eagle4.flyx"), os.path.join(out, "golden_qwen3.json"),
                    os.path.join(out, "golden_qwen3_eagle4.json"))
    # The tiny Llama's linears in NVFP4 (ModelOpt's layout, bf16 inputs): rounds of more than 16 rows on its NVFP4
    # GEMMs (gemm_fp4_rows).  The reference has no Llama of NVFP4 weights: golden_llama_nvfp4.json gives the prompts
    # alone, and golden_test holds the file to its own plain decoding.  No random numbers: the files above stay.
    lq = os.path.join(out, "hf_llama_nvfp4")
    make_nvfp4_dir(ldir, lq)
    convert(lq, os.path.join(out, "tiny_llama_nvfp4.flyx"), None, log=lambda *_: None, activations="bf16")
    # The same NVFP4 linears with tiny_llama_lora.flyx's V-LoRA (bf16 adapters beside NVFP4 weights), held to its own
    # plain decoding as the file without it is.
    convert(lq, os.path.join(out, "tiny_llama_nvfp4_lora.flyx"), None, log=lambda *_: None, activations="bf16",
            lora_dir=os.path.join(out, "vlora_tiny", "export_vlora"))
    with open(os.path.join(out, "golden_llama.json"), encoding="utf-8") as f:
        lprompts = [c["prompt"] for c in json.load(f)["cases"]]
    for name in ("golden_llama_nvfp4.json", "golden_llama_nvfp4_lora.json"):
        with open(os.path.join(out, name), "w", encoding="utf-8") as f:
            json.dump({"eos": [2], "plain_only": True, "cases": [{"prompt": p} for p in lprompts]}, f, indent=0)
    in_processes(goldens)
    # Held against golden.json (the adapter changes every case's tokens): after the goldens above.  Its own generator.
    n35 = make_qwen35_peft(out, tdir, prompts)
    n35h = make_qwen35_head_peft(out, tdir, prompts)
    print(f"wrote {out}: tiny.flyx, tiny_nvfp4.flyx, golden.json, golden_nvfp4.json ({len(prompts)} prompts), "
          f"tokenizer_cases.json ({len(cases)}), chat_cases.json ({n_chat}), tiny_qwen3.flyx, "
          f"peft_qwen35/, golden_qwen35_lora.json ({n35} prompts), "
          f"peft_qwen35_head/, golden_qwen35_head_lora.json ({n35h} prompts), "
          f"peft_qwen35_head_zero/, golden_qwen35_head_zero_lora.json, "
          f"golden_qwen3.json ({n3} prompts), peft_qwen3/, golden_qwen3_lora.json ({n3l} prompts), tiny_llama.flyx, golden_llama.json ({nl} prompts), "
          f"tokenizer_cases_minicpm5.json ({len(lcases)}), "
          f"tiny_gdn128.flyx, golden_gdn128.json, tiny_draft.flyx, tiny_block8.flyx, tiny_block7.flyx, "
          f"tiny_window.flyx, golden_window.json, "
          f"tiny_draft_window.flyx, tiny_draft_1layer.flyx, tiny_causal.flyx, golden_causal.json, "
          f"tiny_draft_causal.flyx, tiny_w4a4.flyx, tiny_w4a4_a16.flyx, tiny_w4a4_f32_table.flyx, "
          f"tiny_llama_nvfp4.flyx, golden_llama_nvfp4.json, tiny_llama_lora.flyx, golden_llama_lora.json "
          f"({nlora} prompts), tiny_llama_nvfp4_lora.flyx, golden_llama_nvfp4_lora.json, tiny_dspine.flyx, "
          f"golden_dspine.json, tiny_dspine_window.flyx, golden_dspine_window.json, tiny_draft_dspine.flyx, "
          f"tiny_qwen3_dspine.flyx, tiny_dspine1.flyx, golden_dspine1.json, tiny_draft_dspine1.flyx, "
          f"tiny_dspine_nvfp4.flyx, golden_dspine_nvfp4.json, tiny_dspine8.flyx, golden_dspine8.json, "
          f"golden_qwen3_dspine.json, tiny_dflash.flyx, golden_dflash.json, tiny_draft_dflash.flyx, "
          f"tiny_qwen3_dflash.flyx, tiny_dflash8.flyx, golden_dflash8.json, tiny_eagle4.flyx, golden_eagle4.json, "
          f"tiny_draft_eagle4.flyx, tiny_eagle4_window.flyx, golden_eagle4_window.json, tiny_draft_eagle4_window.flyx, "
          f"tiny_eagle4_nvfp4.flyx, golden_eagle4_nvfp4.json, tiny_qwen3_eagle4.flyx, golden_qwen3_eagle4.json")


VLORA_LINEARS = ("q", "k", "v", "o", "gate", "up", "down")  # a layer's adapters, in the checkpoint's order


def random_vlora(ldir: str, rank: int, seed: int) -> dict:
    """A V-LoRA for the tiny Llama (ldir, its Hugging Face directory) in the checkpoint format export_vlora.py reads
    ({'lora': per layer q, k, v, o, gate, up, down of {'A' [rank, in], 'B' [out, rank]} float32, 'cfg': {'r'}}), its
    product about half the linear's, so that it moves the tokens (a missing adapter, a wrong one or a wrong scale
    changes them)."""
    with open(os.path.join(ldir, "config.json"), encoding="utf-8") as f:
        c = json.load(f)
    hidden, inter, heads = c["hidden_size"], c["intermediate_size"], c["num_attention_heads"]
    head_dim = c.get("head_dim") or hidden // heads
    gen = torch.Generator().manual_seed(seed)
    q, kv = heads * head_dim, c["num_key_value_heads"] * head_dim
    dims = {"q": (q, hidden), "k": (kv, hidden), "v": (kv, hidden), "o": (hidden, q),
            "gate": (inter, hidden), "up": (inter, hidden), "down": (hidden, inter)}
    lora = []
    for _ in range(c["num_hidden_layers"]):
        for n in VLORA_LINEARS:
            out, inp = dims[n]
            lora.append({"A": torch.randn(rank, inp, generator=gen) / math.sqrt(inp),
                         "B": 0.5 * torch.randn(out, rank, generator=gen) / math.sqrt(rank)})
    return {"lora": lora, "cfg": {"r": rank, "name": f"tiny_r{rank}"}, "step": 0}


def vlora_golden(out: str, ldir: str, prompts, export: str, scale: float, golden: str) -> int:
    """golden: transformers' tokens in float64 with export's V-LoRA merged (write_golden_hf), which must change every
    case's tokens from the plain model's (golden_llama.json's).  Returns the prompts it kept."""
    from safetensors.torch import load_file
    base = [c["tokens"] for c in json.load(open(os.path.join(out, "golden_llama.json"), encoding="utf-8"))["cases"]]
    tensors = load_file(os.path.join(out, "vlora_tiny", export, "vlora.safetensors"))
    kept = write_golden_hf(ldir, os.path.join(out, golden), prompts, lora=(tensors, scale))
    tokens = [c["tokens"] for c in json.load(open(os.path.join(out, golden), encoding="utf-8"))["cases"]]
    if not set(map(tuple, tokens)).isdisjoint(set(map(tuple, base))):
        raise RuntimeError(f"{golden}: the V-LoRA leaves some case's tokens the plain model's")
    return kept


def make_llama_lora(out: str, ldir: str, prompts) -> int:
    """The tiny Llama with a V-LoRA (the target's own adapters, unmerged, on every linear of every pass: ABI 43)
    through the converter's whole path: a V-LoRA checkpoint (vlora_tiny/vlora16.pt; random_vlora),
    python/convert/export_vlora.py (vlora_tiny/export_vlora/: rank 16 with --vlora-scale 0.5, so that the scale's
    path is held too), flyx_convert --lora: tiny_llama_lora.flyx; and its golden tokens from transformers in float64
    with the adapters merged (golden_llama_lora.json; vlora_golden), which the V-LoRA changes.  Returns the prompts it
    kept.  Its own generator: nothing above changes."""
    import export_vlora
    ddir = os.path.join(out, "vlora_tiny")
    os.makedirs(ddir, exist_ok=True)
    torch.save(random_vlora(ldir, 16, 16), os.path.join(ddir, "vlora16.pt"))
    export_vlora.main(["--vlora", os.path.join(ddir, "vlora16.pt"), "--vlora-scale", "0.5",
                    "-o", os.path.join(ddir, "export_vlora")])
    convert(ldir, os.path.join(out, "tiny_llama_lora.flyx"), None, log=lambda *_: None,
            lora_dir=os.path.join(ddir, "export_vlora"))
    return vlora_golden(out, ldir, prompts, "export_vlora", 0.5, "golden_llama_lora.json")


def _save_and_check_peft(out: str, hf_dir: str, peft_name: str, saved: dict, tensors: dict, cfg: dict,
                         golden_name: str, base_golden_name: str, prompts, scale: float, min_margin: float = 0.02) -> int:
    from safetensors.torch import save_file
    pdir = os.path.join(out, peft_name)
    os.makedirs(pdir, exist_ok=True)
    save_file(saved, os.path.join(pdir, "adapter_model.safetensors"))
    json.dump(cfg, open(os.path.join(pdir, "adapter_config.json"), "w", encoding="utf-8"), indent=1)
    golden = os.path.join(out, golden_name)
    kept = write_golden_hf(hf_dir, golden, prompts, min_margin=min_margin, lora=(tensors, scale))
    base = {tuple(c["prompt"]): c["tokens"]
            for c in json.load(open(os.path.join(out, base_golden_name), encoding="utf-8"))["cases"]}
    for c in json.load(open(golden, encoding="utf-8"))["cases"]:
        plain = base.get(tuple(c["prompt"]))
        if plain is not None and plain[:len(c["tokens"])] == c["tokens"]:
            raise RuntimeError(f"{golden_name}: the adapter leaves {c['prompt']}'s tokens the plain model's")
    return kept


def make_qwen3_peft(out: str, q3dir: str, prompts) -> int:
    """A LoRA adapter for the tiny Qwen3 as Hugging Face PEFT saves one (peft_qwen3/: adapter_config.json and
    adapter_model.safetensors, the engine's --lora; core/modelfile/peft_dir.cpp): rank 6, lora_alpha 12 (scale 2: a rank
    that is not a multiple of 8, which the CUDA backend widens with zeros, as the Hub's ranks 1, 3 and 4), on
    q, v, o, gate and down of layers 0 to 2, none on k and up nor on layer 3 (a block's linears without one run as
    zeros beside those with one), float32 values that bf16 holds (the engines run adapters in bf16); and its golden
    tokens from transformers in float64 with it merged (golden_qwen3_lora.json; write_golden_hf).  The adapter changes
    every case's tokens.  Returns the prompts kept.  Its own generator: nothing above changes."""
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(q3dir)
    rank, alpha, layers = 6, 12, (0, 1, 2)
    q, kv, H, I = cfg.num_attention_heads * cfg.head_dim, cfg.num_key_value_heads * cfg.head_dim, \
        cfg.hidden_size, cfg.intermediate_size
    shapes = {"q": ("self_attn", H, q), "v": ("self_attn", H, kv), "o": ("self_attn", q, H),
              "gate": ("mlp", H, I), "down": ("mlp", I, H)}
    gen = torch.Generator().manual_seed(8)
    saved, tensors = {}, {}
    for l in layers:
        for name, (blk, inp, outp) in shapes.items():
            a = (torch.randn(rank, inp, generator=gen) / math.sqrt(inp)).to(torch.bfloat16).float()
            b = (torch.randn(outp, rank, generator=gen) * 0.3 / math.sqrt(rank)).to(torch.bfloat16).float()
            p = f"base_model.model.model.layers.{l}.{blk}.{name}_proj"
            saved[p + ".lora_A.weight"], saved[p + ".lora_B.weight"] = a, b
            tensors[f"L{l}.{name}.lora_a"], tensors[f"L{l}.{name}.lora_b"] = a, b
    peft_cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": "tiny_qwen3", "r": rank,
                "lora_alpha": alpha, "lora_dropout": 0.0, "bias": "none", "use_rslora": False, "use_dora": False,
                "fan_in_fan_out": False, "target_modules": [n + "_proj" for n in shapes],
                "layers_to_transform": list(layers)}
    return _save_and_check_peft(out, q3dir, "peft_qwen3", saved, tensors, peft_cfg,
                                "golden_qwen3_lora.json", "golden_qwen3.json", prompts, alpha / rank)


def make_qwen35_peft(out: str, tdir: str, prompts) -> int:
    """A LoRA adapter for the tiny Qwen3.5 as Hugging Face PEFT saves one (peft_qwen35/; the engine's --lora): rank 8,
    lora_alpha 16, on its attention layers' q (each head's q and gate rows, Hugging Face's layout), v and o, its GDN
    layers' qkv, z, a and out (none on b: zeros beside them), every MLP's gate and down and the output head, float32 values that bf16
    holds; tiny.flyx keeps a head's q rows before its gate rows and a key head's value heads together, tiny_gguf.gguf
    each head's gate after its q and the value heads tiled, so the backends' reordering of the adapter's rows to the
    weights' is held on both.  Its golden tokens from transformers in float64 with it merged (golden_qwen35_lora.json),
    which change every case's.  Returns the prompts kept.  Its own generator: nothing above changes."""
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(tdir)
    cfg = getattr(cfg, "text_config", cfg)
    H, I = cfg.hidden_size, cfg.intermediate_size
    q, kv = cfg.num_attention_heads * cfg.head_dim, cfg.num_key_value_heads * cfg.head_dim
    nk, nv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
    kd, vd = nk * cfg.linear_key_head_dim, nv * cfg.linear_value_head_dim
    attn = {"q": (2 * q, H), "v": (kv, H), "o": (H, q)}
    gdn = {"gdn.qkv": (2 * kd + vd, H), "gdn.z": (vd, H), "gdn.a": (nv, H), "gdn.out": (H, vd)}
    mlp = {"gate": (I, H), "down": (H, I)}
    rank, alpha = 8, 16
    gen = torch.Generator().manual_seed(35)
    saved, tensors = {}, {}
    for l, kind in enumerate(cfg.layer_types):
        for name, (outp, inp) in {**(attn if kind == "full_attention" else gdn), **mlp}.items():
            a = (torch.randn(rank, inp, generator=gen) / math.sqrt(inp)).to(torch.bfloat16).float()
            b = (torch.randn(outp, rank, generator=gen) * 0.3 / math.sqrt(rank)).to(torch.bfloat16).float()
            blk, proj = _HF_LINEARS[name]
            p = f"base_model.model.model.layers.{l}.{blk}.{proj}"
            saved[p + ".lora_A.weight"], saved[p + ".lora_B.weight"] = a, b
            tensors[f"L{l}.{name}.lora_a"], tensors[f"L{l}.{name}.lora_b"] = a, b
    a = (torch.randn(rank, H, generator=gen) / math.sqrt(H)).to(torch.bfloat16).float()
    b = (torch.randn(cfg.vocab_size, rank, generator=gen) * 0.3 / math.sqrt(rank)).to(torch.bfloat16).float()
    saved["base_model.model.lm_head.lora_A.weight"], saved["base_model.model.lm_head.lora_B.weight"] = a, b
    tensors["head.lora_a"], tensors["head.lora_b"] = a, b
    peft_cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": rank, "lora_alpha": alpha, "use_rslora": False,
                "bias": "none", "target_modules": ["q_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z",
                                                   "in_proj_a", "out_proj", "gate_proj", "down_proj", "lm_head"]}
    return _save_and_check_peft(out, tdir, "peft_qwen35", saved, tensors, peft_cfg,
                                "golden_qwen35_lora.json", "golden.json", prompts, alpha / rank, min_margin=0.05)


def make_qwen35_head_peft(out: str, tdir: str, prompts) -> int:
    """LoRA adapters on lm_head alone for the tiny Qwen3.5, whose head is its embedding table (tie_word_embeddings), as
    Hugging Face PEFT saves them.  peft_qwen35_head/: rank 1, its golden tokens from transformers in float64 with the
    delta on the logits alone, the embeddings as they were (golden_qwen35_head_lora.json); they change every case's.
    peft_qwen35_head_zero/: rank and alpha 1, both factors zero, which must leave the plain model's tokens
    (golden_qwen35_head_zero_lora.json).  Returns the prompts kept.  Its own generator: nothing above changes."""
    from safetensors.torch import save_file
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(tdir)
    cfg = getattr(cfg, "text_config", cfg)
    if not cfg.tie_word_embeddings:
        raise RuntimeError("the tiny Qwen3.5's head is not tied to its embeddings")
    H, V = cfg.hidden_size, cfg.vocab_size
    gen = torch.Generator().manual_seed(36)
    a = (torch.randn(1, H, generator=gen) / math.sqrt(H)).to(torch.bfloat16).float()
    b = torch.randn(V, 1, generator=gen).to(torch.bfloat16).float()
    name = "base_model.model.lm_head"

    def config(alpha):
        return {"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": 1, "lora_alpha": alpha, "use_rslora": False,
                "bias": "none", "target_modules": ["lm_head"]}
    kept = _save_and_check_peft(out, tdir, "peft_qwen35_head", {name + ".lora_A.weight": a, name + ".lora_B.weight": b},
                                {"head.lora_a": a, "head.lora_b": b}, config(2), "golden_qwen35_head_lora.json",
                                "golden.json", prompts, 2.0, min_margin=0.05)
    zero = os.path.join(out, "peft_qwen35_head_zero")
    os.makedirs(zero, exist_ok=True)
    save_file({name + ".lora_A.weight": torch.zeros_like(a), name + ".lora_B.weight": torch.zeros_like(b)},
              os.path.join(zero, "adapter_model.safetensors"))
    json.dump(config(1), open(os.path.join(zero, "adapter_config.json"), "w", encoding="utf-8"), indent=1)
    write_golden_hf(tdir, os.path.join(out, "golden_qwen35_head_zero_lora.json"), prompts, min_margin=0.05)
    return kept


def usable_cpus() -> int:
    """The processors this process may run on: its affinity, at most its cgroup's CPU quota (cgroup v2 cpu.max, v1
    cpu.cfs_quota_us).  A container sees the host's processors (os.cpu_count, the affinity too) but runs on its quota:
    a RunPod pod of an RTX 5090 saw 224 of a quota of 23.8, and a pool of 224 processes made the assets in over an hour
    instead of minutes."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    quota = None  # (quota, period) in microseconds; a quota of "max" or -1: none
    try:
        with open("/sys/fs/cgroup/cpu.max", encoding="ascii") as f:
            q, period = f.read().split()[:2]
        quota = (-1 if q == "max" else int(q), int(period))
    except (OSError, ValueError):
        try:
            with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", encoding="ascii") as f:
                q = int(f.read())
            with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", encoding="ascii") as f:
                quota = (q, int(f.read()))
        except (OSError, ValueError):
            pass
    if quota is not None and quota[0] > 0 and quota[1] > 0:
        n = min(n, max(1, quota[0] // quota[1]))
    return max(1, n)


def in_processes(calls: list) -> list:
    """calls: (a function of this script, its arguments), independent of each other: each a process's own job, as many
    at once as there are processors to run them (usable_cpus; one torch thread each), their results in calls'
    order."""
    workers = min(len(calls), usable_cpus())
    if workers <= 1:
        return [call(c) for c in calls]
    import multiprocessing
    # spawn everywhere: a fork of a process whose torch has started its threads may wait on them forever
    with multiprocessing.get_context("spawn").Pool(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        return pool.map(call, calls, chunksize=1)


def call(job: tuple):
    """job: (a function of this script, its arguments), for a process of in_processes' pool."""
    fn, args = job
    return fn(*args)


def write_chat_cases(tok_dir: str, out_json: str) -> int:
    """Every conversation of chat_cases.py through each template fixture, rendered by transformers."""
    from transformers import PreTrainedTokenizerFast
    sys.path.insert(0, os.path.join(ROOT, "tests", "core", "render"))
    import chat_cases
    tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(tok_dir, "tokenizer.json"))
    rows = []
    for name, fmt in chat_cases.TEMPLATES.items():
        src = open(os.path.join(chat_cases.HERE, "templates", name), encoding="utf-8").read()
        kwargs = chat_cases.KWARGS.get(name, {})  # the engine's too (chat_test: ChatOptions::kwargs)
        for case, msgs, tools in chat_cases.CASES:
            for thinking in (True, False):
                given = {**kwargs, **({} if thinking else chat_cases.NO_THINKING.get(name, {}))}
                rows.append({"template": name, "format": fmt, "case": case, "messages": msgs, "tools": tools,
                             "thinking": thinking, "kwargs": kwargs,
                             **chat_cases.expected(tok, src, msgs, tools, thinking, given)})
    json.dump(rows, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    return len(rows)


PENALTY = (1.5, 0.25)  # presence, frequency: the golden cases with penalties


def write_golden(path, out_json, prompts, vocab, min_margin=0.0, keep=None):
    target, draft, mtp, header, _ = load(path, with_mtp=True)
    golden = {"eos": header["generation"]["eos_ids"], "cases": []}
    if draft is not None:
        # the block drafter's drafts a round below (its block's rows but the anchor; EAGLE-4's: 7 a round)
        golden["width"] = draft.block_drafts
    for pr in prompts:
        if keep is not None and len(golden["cases"]) >= keep:
            break
        plain, margins = greedy_plain(target, pr, 48, stop_ids=())
        if min(margins) < min_margin:
            continue
        spec, rounds = greedy_spec(target, draft, pr, 48, stop_ids=())
        assert plain == spec, (plain, spec)
        # Oracle drafts: the true continuation, corrupted where pos % 7 == 3, so
        # rounds accept a mix of 0..15 drafts and exercise commit and rollback.
        arr = list(pr) + plain
        arr = [t if (i < len(pr) or i % 7 != 3) else (t + 1) % vocab for i, t in enumerate(arr)]
        oracle = lambda pos, d, arr=arr: arr[pos] if pos < len(arr) else 0  # noqa: E731
        ospec, orounds = greedy_spec(target, draft, pr, 48, stop_ids=(), oracle=oracle)
        assert ospec == plain
        mspec, mrounds = greedy_spec_mtp(target, mtp, pr, 48, width=3)
        assert mspec == plain
        mo, morounds = greedy_spec_mtp(target, mtp, pr, 48, width=3, oracle=oracle)
        assert mo == plain
        # The same prompt with penalties on the tokens the reply already has
        # (ops/sampling/sampling.h).  Null when a choice is too close for
        # float32 against float64: the engine is then only held to itself.
        pen, pen_margins = greedy_plain(target, pr, 48, presence=PENALTY[0], frequency=PENALTY[1])
        penalty = {"presence": PENALTY[0], "frequency": PENALTY[1], "tokens": pen, "min_margin": min(pen_margins),
                   "differs": pen != plain} if min(pen_margins) >= max(min_margin, 0.01) else None
        golden["cases"].append({"prompt": pr, "tokens": plain, "min_margin": min(margins), "penalty": penalty,
                                "rounds": [{k: rd[k] for k in ("pos", "anchor", "drafts", "n")} for rd in rounds],
                                "oracle": arr, "oracle_n": [rd["n"] for rd in orounds],
                                "mtp_rounds": [{k: rd[k] for k in ("pos", "anchor", "drafts", "n")} for rd in mrounds],
                                "mtp_oracle_n": [rd["n"] for rd in morounds]})
    assert golden["cases"], "no prompt with a clear enough margin"
    assert any(c["penalty"] and c["penalty"]["differs"] for c in golden["cases"]), "the penalties change no case"
    json.dump(golden, open(out_json, "w", encoding="utf-8"), indent=0)


if __name__ == "__main__":
    # torch's own threads too: as many as the host's processors by default, which a container's quota then throttles
    # (an RTX 5090 pod: 120 threads on a quota of 12, the assets not made in 35 minutes)
    torch.set_num_threads(usable_cpus())
    main(ARG_OUT, ARG_GROUPS)
