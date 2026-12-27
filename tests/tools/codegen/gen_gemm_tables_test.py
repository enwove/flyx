# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""tools/codegen/gen_gemm_tables.py: a GPU's table carries rules of its own for any family the defaults have, a
table that inherits another takes the families it lacks from it, and tables that break the rules are refused.

    python tests/tools/codegen/gen_gemm_tables_test.py SOURCE_DIR
"""
import contextlib
import glob
import importlib.util
import io
import os
import re
import sys
import tempfile
import tomllib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))
from check import check, finish  # noqa: E402

ROOT =os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "../../.."))
spec = importlib.util.spec_from_file_location("gen_gemm_tables", os.path.join(ROOT, "tools/codegen/gen_gemm_tables.py"))
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)
CANDIDATES = os.path.join(ROOT, "backends/cuda/variants/candidates.toml")
INF = 2**31 - 1
NO_FLAGS = ", ".join("false" for _ in gen.LAUNCH_FLAGS)  # a kSkus entry's launch flags, none set

# A GPU with rules of its own for rounds and for the runs of K, and a second GPU of the same chip that inherits them.
OWN = """
sku = "a"
devices = ["GPU A"]
[rules]
blocks_round = [
  { types = ["Q4_K"], rows = [7, 8], tensor_cores = "rows" },
  { rows = [1, 1], columns = 1, ahead = 2 },
  { rows = [2, 2], columns = 2, ahead = 0 },
  { rows = [3, 4], columns = 1, ahead = 0 },
  { rows = [5, 8], columns = 2, ahead = 0 },
  { rows = [9, 16], tensor_cores = "rows" },
]
blocks_q8_runs = [{ n_max = 5120, runs = 2 }, { runs = 1 }]
"""
INHERITS = """
sku = "b"
devices = ["GPU B"]
inherit = "a"
"""


def generate(tables, archs=None, extra=""):
    """The generated header for these tables (name -> TOML text), or the generator's refusal; archs: the build's
    (--archs, FLYX_CUDA_ARCHS); extra: TOML text after candidates.toml's."""
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for name, text in tables.items():
            paths.append(os.path.join(d, name + ".toml"))
            open(paths[-1], "w", encoding="utf-8").write(text)
        out, candidates = os.path.join(d, "gemm_tables.inc"), CANDIDATES
        if extra:
            candidates = os.path.join(d, "candidates.toml")
            with open(CANDIDATES, encoding="utf-8") as f, open(candidates, "w", encoding="utf-8") as g:
                g.write(f.read() + extra)
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                gen.main(["--candidates", candidates, "--out", out] + (["--archs", archs] if archs else []) + paths)
        except SystemExit as e:
            return None, str(e)
        return open(out, encoding="utf-8").read(), None


def entries(text, array):
    body = re.search(r"inline (?:const|constexpr) \w+ %s\[\] = \{(.*?)\};" % array, text, re.S).group(1)
    return [line.strip().rstrip(",") for line in body.strip().splitlines()]


text, err = generate({"a": OWN, "b": INHERITS})
check(text is not None, "a table with rules of its own generates", err)
if text:
    skus = entries(text, "kSkus")
    round_bit, runs_bit = 1 << list(gen.FAMILIES).index("blocks_round"), 1 << list(gen.FAMILIES).index("blocks_q8_runs")
    check(skus[0] == f'{{"a", kDevices0, 1, -1, {round_bit | runs_bit}u, {NO_FLAGS}, 0}}',
          "the GPU's table says which families it has", skus[0])
    check(skus[1] == f'{{"b", kDevices1, 1, 0, 0u, {NO_FLAGS}, 0}}',
          "the GPU that inherits has none of its own and names its parent", skus[1])
    rounds = entries(text, "kBlocksRound")
    own = [r for r in rounds if r.startswith("{0,")]
    check(own[:2] == [f"{{0, FLYX_DT_GGML_Q4_K, 7, 8, 0, {INF}, -1, 1, 0}}", f"{{0, -1, 1, 1, 0, {INF}, 0, 0, 0}}"],
          "the GPU's round rules, its type's exception first", own[:2])
    check(len(own) == 6 and not any(r.startswith("{1,") for r in rounds),
          "every rule of the GPU's own, none of another's")
    base, _ = generate({})
    check([r for r in rounds if r.startswith("{-1,")] == entries(base, "kBlocksRound"),
          "the defaults stay as they are, after the GPUs' rules")
    check(entries(text, "kBlocksQ8Runs")[:2] == [f"{{0, 5120, {INF}, 2}}", f"{{0, {INF}, {INF}, 1}}"],
          "the GPU's runs of K", entries(text, "kBlocksQ8Runs")[:2])
    check(all(r.startswith("{-1,") for r in entries(text, "kBlocksQ8") + entries(text, "kBlocks")),
          "the families it lacks come from the defaults alone")

override = '{ types = ["IQ3_S"], n_min = 5119, n_max = 5120, rows = [4, 4], columns = 1, ahead = 0 }'
text, err = generate({"a": f'sku = "a"\n[rules]\nblocks_round = [{override}, {{ defaults = true }}]\n'})
check(text is not None, "a measured round configuration can precede the default family", err)
if text:
    own = [r for r in entries(text, "kBlocksRound") if r.startswith("{0,")]
    defaults = [r.replace("{-1,", "{0,", 1) for r in entries(text, "kBlocksRound") if r.startswith("{-1,")]
    check(own[0].startswith("{0, FLYX_DT_GGML_IQ3_S, 4, 4, 5119, 5120,") and own[1:] == defaults,
          "the exact-width exception precedes all defaults in their original order")

# Keep the architecture fallback, including its own type exceptions, after an exact-shape override.
child = 'sku = "c"\ninherit = "b"\n[rules]\nblocks_round = [' + override + ', { inherit = true }]\n'
text, err = generate({"a": OWN, "b": INHERITS, "c": child})
check(text is not None, "an exact round override through an intermediate SKU", err)
if text:
    rows = entries(text, "kBlocksRound")
    parent = [r.replace("{0,", "{2,", 1) for r in rows if r.startswith("{0,")]
    own = [r for r in rows if r.startswith("{2,")]
    check(own[0].startswith("{2, FLYX_DT_GGML_IQ3_S, 4, 4, 5119, 5120,") and own[1:] == parent,
          "every other shape keeps the parent table in order")
for invalid in [child.replace('inherit = "b"', ''), child.replace("inherit = true", "inherit = false"),
                child.replace(override, '{ rows = [1, 1], columns = 1, ahead = 0 }'),
                child.replace('inherit = "b"', 'inherit = "c"')]:
    _, err = generate({"a": OWN, "b": INHERITS, "c": invalid})
    check(err is not None, "reject ambiguous or missing inherited round rules", invalid)

GDN_RULE = """
[gdn]
round_max_rows = 3
prep_group_from = 28
prep_group_step = 2
gated_norm_group_from = 12
gated_norm_group_step = 2
"""
text, err = generate({"a": OWN + GDN_RULE, "b": INHERITS})
check(text and entries(text, "kGdnRules") == ["{0, 3, 28, 2, 12, 2}"] and "kGdnRuleCount = 1;" in text,
      "[gdn] emits GPU-scoped thresholds and does not leak to inheriting SKUs", err)
for bad_gdn, says in (
    (GDN_RULE.replace("round_max_rows = 3", "round_max_rows = 9"), "within 1..8"),
    (GDN_RULE.replace("prep_group_step = 2", "prep_group_step = 3"), "prep_group_step"),
    (GDN_RULE.replace("gated_norm_group_step = 2", "gated_norm_group_step = 8"), "gated_norm_group_step"),
    ("[[gdn_round]]\nnv = 0\nround_max_rows = 8\n", "nv must be within 1..256"),
    ("[[gdn_round]]\nnv = 32\nround_max_rows = 9\n", "within 1..8"),
    ("[[gdn_round]]\nnv = 32\nround_max_rows = 8\n[[gdn_round]]\nnv = 32\nround_max_rows = 4\n", "duplicate gdn_round"),
):
    _, err = generate({"a": OWN + bad_gdn})
    check(err is not None and says in err, f"refused invalid gdn rule ({says})", err)

GDN_ROUND = """
[[gdn_round]]
nv = 32
round_max_rows = 8
"""
text, err = generate({"a": OWN + GDN_RULE + GDN_ROUND, "b": INHERITS})
check(text and entries(text, "kGdnRoundRules") == ["{0, 32, 8}"] and "kGdnRoundRuleCount = 1;" in text,
      "[[gdn_round]] emits per-nv round_max_rows override and does not leak to inheriting SKUs", err)

ATTENTION_ROWS = """
[[attention_rows]]
rows = [1, 4]
max_warps = 8
min_blocks = 1

[[attention_rows]]
rows = [5, 6]
max_warps = 6
min_blocks = 2

[[attention_rows]]
rows = [9, 12]
max_warps = 8
min_blocks = 2
"""
text, err = generate({"a": OWN + ATTENTION_ROWS, "b": INHERITS})
check(text and entries(text, "kAttentionRows") == ["{0, 1, 4, 8, 1, 2, 8, 1, 1, 0}",
                                                   "{0, 5, 6, 6, 2, 2, 6, 1, 1, 0}",
                                                   "{0, 9, 12, 8, 2, 2, 8, 1, 1, 0}"]
      and "kAttentionRowsCount = 3;" in text,
      "attention rows allow gaps, take two stages, min(8, max_warps) rows a block, kv=fp8, warps_a_row=1 and hd=0 "
      "where they do not say, and emit no rules for the inheriting SKU", err)
with open(os.path.join(ROOT, "backends/cuda/variants/attention_rows.h"), encoding="utf-8") as f:
    named = re.search(r"kAttentionRowsConfigs\[\] = \{(.*?)\};", f.read(), re.S)
compiled = tuple(tuple(int(v) for v in c.split(",")) for c in re.findall(r"\{([\d, ]+)\}", named.group(1))) if named else ()
check(compiled == gen.ATTENTION_ROWS_CONFIGS, "variants/attention_rows.h dispatches the configurations a table may name",
      (compiled, gen.ATTENTION_ROWS_CONFIGS))
text, err = generate({"a": 'sku = "a"\nattention_rows = []\n', "b": INHERITS})
check(text and entries(text, "kAttentionRows") == ["{-1, 0, 0, 0, 0, 0, 0, 0, 0, 0}"] and "kAttentionRowsCount = 0;" in text,
      "an empty attention table emits zero selectable rules", err)
ATTENTION_ROWS_NVFP4_G16 = """
[[attention_rows]]
kv = "nvfp4"
warps_a_row = 2
hd = 128
rows = [1, 4]
max_warps = 8
min_blocks = 0
stages = 3

[[attention_rows]]
kv = "nvfp4"
warps_a_row = 2
hd = 128
rows = [5, 16]
max_warps = 16
min_blocks = 0
stages = 2

[[attention_rows]]
kv = "fp8"
warps_a_row = 2
hd = 128
rows = [5, 16]
max_warps = 16
min_blocks = 1
stages = 3
"""
text, err = generate({"a": OWN + ATTENTION_ROWS + ATTENTION_ROWS_NVFP4_G16, "b": INHERITS})
check(text and entries(text, "kAttentionRows") == [
          "{0, 1, 4, 8, 1, 2, 8, 1, 1, 0}",
          "{0, 5, 6, 6, 2, 2, 6, 1, 1, 0}",
          "{0, 9, 12, 8, 2, 2, 8, 1, 1, 0}",
          "{0, 1, 4, 8, 0, 3, 8, 2, 2, 128}",
          "{0, 5, 16, 16, 0, 2, 8, 2, 2, 128}",
          "{0, 5, 16, 16, 1, 3, 8, 1, 2, 128}",
      ] and "kAttentionRowsCount = 6;" in text,
      "NVFP4 and FP8 WR=2 (G=16) hd=128 max_warps=16 rules coexist with FP8 WR=1 rules without overlap and default "
      "rows_a_block to 8", err)
for before, after, error in [
    ("[9, 12]", "[6, 12]", "overlapping attention_rows range"),
    ("[9, 12]", "[9, 17]", "row range within 1..16"),
    ("[9, 12]", "[true, 12]", "row range within 1..16"),
    ("max_warps = 6", "max_warps = 4", "is not compiled"),
    ("min_blocks = 1", "min_blocks = true", "is not compiled"),
    ("min_blocks = 1", "min_blocks = 1\nstages = 5", "is not compiled"),
    ("min_blocks = 1", "min_blocks = 1\nrows_a_block = 7", "is not compiled"),
    ("min_blocks = 1", "min_blocks = 1\nwarps = 8", "may take stages, rows_a_block, kv, warps_a_row and hd"),
    ("min_blocks = 1", 'min_blocks = 1\nkv = "binary16"', 'kv takes "fp8" or "nvfp4"'),
    ("min_blocks = 1", "min_blocks = 1\nwarps_a_row = 3", "warps_a_row takes 1 or 2"),
    ("min_blocks = 1", "min_blocks = 1\nwarps_a_row = true", "warps_a_row takes 1 or 2"),
    ("min_blocks = 1", "min_blocks = 1\nhd = 512", "hd takes 32, 64, 128 or 256"),
    ("min_blocks = 1", "min_blocks = 1\nhd = 0", "hd takes 32, 64, 128 or 256"),
    ("min_blocks = 1", "min_blocks = 1\n[[attention_rows]]\nrows = [2, 3]\nmax_warps = 8\nmin_blocks = 1\nhd = 128",
     "overlapping attention_rows range"),
]:
    _, err = generate({"a": OWN + ATTENTION_ROWS.replace(before, after)})
    check(err is not None and error in err, f"refused attention rows rule with {after!r}", err)
for bad_wide, error in [
    ('kv = "nvfp4"\nwarps_a_row = 2\nrows = [5, 16]\nmax_warps = 16\nmin_blocks = 0\n',
     "max_warps > 8 requires hd = 32, 64 or 128"),
    ('kv = "nvfp4"\nwarps_a_row = 2\nhd = 256\nrows = [5, 16]\nmax_warps = 16\nmin_blocks = 0\n',
     "max_warps > 8 requires hd = 32, 64 or 128"),
    ('kv = "nvfp4"\nwarps_a_row = 2\nhd = 128\nrows = [5, 16]\nmax_warps = 16\nmin_blocks = 2\n',
     "is not compiled"),
]:
    _, err = generate({"a": OWN + "\n[[attention_rows]]\n" + bad_wide})
    check(err is not None and error in err, f"refused invalid max_warps=16 rule ({error})", err)

PREFILL_SHAPES = """
[[rel_flash_heads]]
nh = 24
nkv = 8
hd = 128
kv = "fp8"
d_rel = 16
rel_extent = 1024
window = 1024
rows = [17, 1048576]

[[rel_flash_heads]]
nh = 24
nkv = 8
hd = 128
kv = "fp8"
d_rel = 16
rel_extent = 1024
window = 0
rows = [17, 128]

[[route_pass]]
experts = 128
k = 2304
weights = "bf16"
rows = [561, 1120]
rows_a_block = 16

[[prefill_tc]]
n = 64
k = 4608
rows = [257, 4096]
cfg = 6

[[q8_0_tiles]]
n = 6528
k = 2304
rows = [384, 1048576]

[[q5_0_pass]]
n = 10304
k = 2688
rows = [128, 1048576]

[[q4_0_pass]]
n = 15360
k = 3840
rows = [192, 1048576]

[[iq4_nl_pass]]
n = 10304
k = 2688
rows = [96, 1048576]
"""
text, err = generate({"a": OWN + PREFILL_SHAPES, "b": INHERITS})
check(text and entries(text, "kRelFlashHeads") == ["{0, 24, 8, 128, 1, 16, 1024, 1024, 17, 1048576}",
                                              "{0, 24, 8, 128, 1, 16, 1024, 0, 17, 128}"]
      and entries(text, "kRoutePass") == ["{0, 128, 2304, 1, 561, 1120, 16}"]
      and entries(text, "kPrefillTc") == ["{0, 64, 4608, 257, 4096, 6}"]
      and entries(text, "kQ8_0Tiles") == ["{0, 6528, 2304, 384, 1048576}"]
      and entries(text, "kQ5_0Pass") == ["{0, 10304, 2688, 128, 1048576}"]
      and entries(text, "kQ4_0Pass") == ["{0, 15360, 3840, 192, 1048576}"]
      and entries(text, "kIq4NlPass") == ["{0, 10304, 2688, 96, 1048576}"],
      "a table's prompt-pass shapes, its own alone (none for the table that inherits it)", err)
text, err = generate({"a": 'sku = "a"\n', "b": INHERITS})
check(text and all(f"k{n}Count = 0;" in text for n in ("RelFlashHeads", "RoutePass", "PrefillTc", "Q8_0Tiles",
                                                          "Q5_0Pass", "Q4_0Pass", "Iq4NlPass")),
      "no table's prompt-pass shapes: no rule", err)
text, err = generate({"a": OWN + PREFILL_SHAPES.replace("cfg = 6", "cfg = 8", 1)})
check(text and entries(text, "kPrefillTc") == ["{0, 64, 4608, 257, 4096, 8}"],
      "a prefill_tc rule names the TMA configuration (kTcTma) as any other", err)
for before, after, error in [
    ("window = 0", "window = 1024", "overlapping rel_flash_heads range"),
    ('kv = "fp8"', 'kv = "half"', 'takes kv = "binary16" or "fp8"'),
    ('weights = "bf16"', 'weights = "fp16"', 'takes weights = "float32" or "bf16"'),
    ("d_rel = 16", "d_rel = 65", "d_rel within 1..64"),
    ("window = 1024", "window = -1", "takes integers"),
    ("rel_extent = 1024", "rel_extent = 0", "rel_extent >= 1"),
    ("rel_extent = 1024\n", "", "rel_flash_heads takes nh, nkv, hd, kv, d_rel, rel_extent, window, rows"),
    ("hd = 128", "hd = 256", "the grouped kernel's shapes"),
    ('kv = "fp8"\n', "", "rel_flash_heads takes nh, nkv, hd, kv, d_rel, rel_extent, window, rows"),
    ('weights = "bf16"\n', "", "route_pass takes experts, k, weights, rows, rows_a_block"),
    ("rows = [561, 1120]", "rows = [256, 1120]", "within 257.."),
    ("rows_a_block = 16", "rows_a_block = 12", "rows_a_block 8, 16 or 24"),
    ("experts = 128", "experts = 256", "33..128 experts"),
    ("cfg = 6", "cfg = 9", "cfg below 9"),
    ("rows = [257, 4096]", "rows = [16, 4096]", "within 17.."),
    ("n = 6528", "n = 512", "n >= 1024"),
    ("k = 2304\nrows = [384", "k = 2300\nrows = [384", "k % 64 == 0"),
    ("n = 10304", "n = 1000", "q5_0_pass takes n >= 1024"),
    ("n = 15360", "n = 1000", "q4_0_pass takes n >= 1024"),
    ("k = 3840", "k = 3872", "q4_0_pass takes n >= 1024 and k % 64 == 0"),
    ("rows = [96, 1048576]", "rows = [16, 1048576]", "within 17.."),
    ("k = 2688", "k = 2752", "k % 128 == 0"),
    ("rows = [128, 1048576]", "rows = [16, 1048576]", "within 17.."),
    ("cfg = 6", "config = 6", "prefill_tc takes n, k, rows, cfg"),
]:
    _, err = generate({"a": OWN + PREFILL_SHAPES.replace(before, after, 1)})
    check(err is not None and error in err, f"refused prompt-pass shape rule with {after!r}", err)

FLASH_SPLIT = """
[[flash_gqa_split]]
nh = 24
nkv = 4
hd = 256
prefix_min = 8192
rows = [17, 728]
splits = 7

[[flash_gqa_split]]
nh = 24
nkv = 4
hd = 256
prefix_min = 8192
rows = [729, 1048576]
splits = 2
"""
text, err = generate({"a": OWN + FLASH_SPLIT, "b": INHERITS})
check(text and entries(text, "kFlashGqaSplit") == [
          "{0, 24, 4, 256, 8192, 17, 728, 7}",
          "{0, 24, 4, 256, 8192, 729, 1048576, 2}",
      ], "grouped split-KV attention emits non-overlapping row bands per SKU and shape", err)
ROUND_SPLITS = """
[[round_splits]]
nh = 24
nkv = 4
hd = 256
splits = 85

[[round_splits]]
nh = 16
nkv = 2
hd = 256
splits = 64
"""
text, err = generate({"a": OWN + ROUND_SPLITS, "b": INHERITS})
check(text and entries(text, "kRoundSplitsRules") == ["{0, 24, 4, 256, 85}", "{0, 16, 2, 256, 64}"]
      and "kRoundSplitsRuleCount = 2;" in text,
      "a round's key splits name one SKU and one head shape (none for the table that inherits it)", err)
text, err = generate({"a": OWN, "b": INHERITS})
check(text and entries(text, "kRoundSplitsRules") == ["{-1, 0, 0, 0, 0}"] and "kRoundSplitsRuleCount = 0;" in text,
      "no round_splits rule: none to select", err)
text, err = generate({"a": OWN + ROUND_SPLITS.replace("hd = 256\nsplits = 64", "hd = 512\nsplits = 36", 1)})
check(text and entries(text, "kRoundSplitsRules") == ["{0, 24, 4, 256, 85}", "{0, 16, 2, 512, 36}"],
      "fewer than 64 key splits at head dim 512, where no strata or EAGLE-4 partials go into a round's", err)
for before, after, error in [
    ("splits = 64", "splits = 64\n[[round_splits]]\nnh = 16\nnkv = 2\nhd = 256\nsplits = 96",
     "duplicate round_splits rule"),
    ("splits = 85", "splits = 129", "2 to 128 splits"),
    ("splits = 85", "splits = 1", "2 to 128 splits"),
    ("splits = 85", "splits = 63", "64 splits or more at head dims up to 256"),
    ("hd = 256\nsplits = 85", "hd = 128\nsplits = 48", "64 splits or more at head dims up to 256"),
    ("hd = 256\nsplits = 85", "hd = 96\nsplits = 85", "a head dim the rows kernel takes"),
    ("nh = 24", "nh = 26", "whole groups of query heads"),
    ("splits = 85", "splits = true", "integers nh, nkv, hd and splits"),
    ("splits = 85", "splits = 85\nrows = [1, 16]", "integers nh, nkv, hd and splits"),
]:
    _, err = generate({"a": OWN + ROUND_SPLITS.replace(before, after, 1)})
    check(err is not None and error in err, f"refused round_splits rule with {after!r}", err)
REL_FLASH_BLOCK = """
[[rel_flash_block]]
nh = 24
nkv = 8
hd = 128
kv = "binary16"
attn_gqa_block = 0
"""
REL_FLASH_BLOCK_FP8 = REL_FLASH_BLOCK.replace('"binary16"', '"fp8"').replace("attn_gqa_block = 0", "attn_gqa_block = 1")
text, err = generate({"a": OWN + REL_FLASH_BLOCK + REL_FLASH_BLOCK_FP8, "b": INHERITS})
check(text and entries(text, "kRelFlashBlock") == ["{0, 24, 8, 128, 0, 0}", "{0, 24, 8, 128, 1, 1}"]
      and "kRelFlashBlockCount = 2;" in text,
      "a relative attention block names one SKU, one head shape and one cache dtype (none for the table that "
      "inherits it)", err)
text, err = generate({"a": OWN, "b": INHERITS})
check(text and "kRelFlashBlockCount = 0;" in text, "tables without such a rule leave none", err)
# One table may name a head shape and cache in [[rel_flash_heads]] (PREFILL_SHAPES: the FP8 cache) and in
# [[rel_flash_block]]: a pass the first names takes its head a block, any other the second's block (prefill_shapes.h).
text, err = generate({"a": OWN + PREFILL_SHAPES + REL_FLASH_BLOCK_FP8})
check(text and len(entries(text, "kRelFlashHeads")) == 2
      and entries(text, "kRelFlashBlock") == ["{0, 24, 8, 128, 1, 1}"],
      "a table's two sections of relative attention's blocks may name one head shape and cache", err)

PLACEMENT = """
[[strata_placement]]
copies = 16
host = 12
bits = 2
nkv = 4
hd = 256
min_capacity = 311296
edge_host = 2
"""
text, err = generate({"a": OWN + PLACEMENT, "b": INHERITS})
check(text and entries(text, "kStrataPlacement") == ["{0, 16, 12, 2, 4, 256, 311296, 2}"],
      "a host-copy placement names exactly the measured SKU and layout", err)

# A configuration with the rows staged in shared memory (and its warps) is named like any other.
STAGED = """
sku = "a"
[rules]
blocks_round = [
  { rows = [1, 1], columns = 1, ahead = 2 },
  { rows = [2, 2], columns = 4, ahead = 0, warps = 16, staged = 1 },
  { rows = [3, 4], columns = 1, ahead = 0 },
  { rows = [5, 8], columns = 2, ahead = 0 },
  { rows = [9, 16], tensor_cores = "rows" },
]
"""
text, err = generate({"a": STAGED})
check(text is not None, "a table naming a staged configuration generates", err)
if text:
    compiled = re.search(r"X\((\d+), 2, 4, 0, 16, 1, 1\)", text)
    rule = [r for r in entries(text, "kBlocksRound") if r.startswith("{0, -1, 2, 2,")]
    check(bool(compiled and rule and rule[0].endswith(f", {compiled.group(1)}, 0, 0}}")),
          "its rule runs that configuration", rule)

# The tensor cores with the streams split among blocks: kernel 3, no dp4a configuration.
text, err = generate({"a": STAGED.replace('rows = [9, 16], tensor_cores = "rows"', 'rows = [9, 16], tensor_cores = "split"')})
check(text is not None, "a table naming the split kernel generates", err)
if text:
    rule = [r for r in entries(text, "kBlocksRound") if r.startswith("{0, -1, 9, 16,")]
    check(bool(rule and rule[0].endswith(", -1, 3, 0}")), "its rule runs kernel 3", rule)

# How kernels launch by GPU (programmatic dependent launch, the 1..16-row GEMM's carveout, a bf16 experts' pass's
# k-tiles), each flag on its own: a table's own, else the one it inherits, else off.
def launch_flags(text):
    """Each sku's launch flags, in gen.LAUNCH_FLAGS order, from its kSkus entry (they end it, but for the
    nvfp4_planes_kib after them)."""
    n = len(gen.LAUNCH_FLAGS)
    return [tuple(s.rstrip("}").split(", ")[-n - 1:-1]) for s in entries(text, "kSkus")]


text, err = generate({"a": 'sku = "a"\npdl = true\n', "b": 'sku = "b"\ninherit = "a"\n',
                      "c": 'sku = "c"\ninherit = "a"\npdl = false\n', "d": 'sku = "d"\n'})
check(text is not None, "tables that say pdl generate", err)
if text:
    pdl = [f[gen.LAUNCH_FLAGS.index("pdl")] for f in launch_flags(text)]
    check(pdl == ["true", "true", "false", "false"],
          "pdl: the table's own, the inherited one, an inheriting table's own, none", pdl)
text, err = generate({"a": 'sku = "a"\nskinny_l1 = true\n', "b": 'sku = "b"\ninherit = "a"\npdl = true\n',
                      "c": 'sku = "c"\ninherit = "b"\nskinny_l1 = false\n', "d": 'sku = "d"\npdl = true\n'})
check(text is not None, "tables that say skinny_l1 generate", err)
if text:
    got = [(f[gen.LAUNCH_FLAGS.index("pdl")], f[gen.LAUNCH_FLAGS.index("skinny_l1")]) for f in launch_flags(text)]
    check(got == [("false", "true"), ("true", "true"), ("true", "false"), ("true", "false")],
          "skinny_l1 apart from pdl: the table's own, the inherited one, an inheriting table's own, none", got)
# A bf16 experts' pass in k-tiles of 64 by GPU, apart from the other flags.
text, err = generate({"a": 'sku = "a"\nmoe_bf16_k64 = true\n', "b": 'sku = "b"\ninherit = "a"\nskinny_l1 = true\n',
                      "c": 'sku = "c"\ninherit = "b"\nmoe_bf16_k64 = false\n', "d": 'sku = "d"\nskinny_l1 = true\n'})
check(text is not None, "tables that say moe_bf16_k64 generate", err)
if text:
    got = [(f[gen.LAUNCH_FLAGS.index("skinny_l1")], f[gen.LAUNCH_FLAGS.index("moe_bf16_k64")])
           for f in launch_flags(text)]
    check(got == [("false", "true"), ("true", "true"), ("true", "false"), ("true", "false")],
          "moe_bf16_k64 apart from skinny_l1: the table's own, the inherited one, an inheriting table's own, none", got)

# One block an SM for Q8_0 and Q5_0 experts' passes, apart from the other flags.
text, err = generate({"a": 'sku = "a"\nmoe_q8_l1 = true\n', "b": 'sku = "b"\ninherit = "a"\nmoe_bf16_k64 = true\n',
                      "c": 'sku = "c"\ninherit = "b"\nmoe_q8_l1 = false\n', "d": 'sku = "d"\nmoe_bf16_k64 = true\n'})
check(text is not None, "tables that say moe_q8_l1 generate", err)
if text:
    got = [(f[gen.LAUNCH_FLAGS.index("moe_bf16_k64")], f[gen.LAUNCH_FLAGS.index("moe_q8_l1")])
           for f in launch_flags(text)]
    check(got == [("false", "true"), ("true", "true"), ("true", "false"), ("true", "false")],
          "moe_q8_l1 apart from moe_bf16_k64: the table's own, the inherited one, an inheriting table's own, none", got)

# Where an NVFP4 stack's round set has its planes, by GPU: a table's own, else the one it inherits, else none (0).
text, err = generate({"a": 'sku = "a"\nnvfp4_planes_kib = 16\n', "b": 'sku = "b"\ninherit = "a"\n',
                      "c": 'sku = "c"\ninherit = "a"\nnvfp4_planes_kib = 0\n', "d": 'sku = "d"\n'})
check(text is not None, "tables that say nvfp4_planes_kib generate", err)
if text:
    kib = [s.rsplit(", ", 1)[1].rstrip("}") for s in entries(text, "kSkus")]
    check(kib == ["16", "16", "0", "0"],
          "nvfp4_planes_kib: the table's own, the inherited one, an inheriting table's own, none", kib)

# Where the dense W4A4 GEMM takes its TMA pipeline, by GPU: a table's own rows alone (not inherited), else -1.
text, err = generate({"a": 'sku = "a"\nw4a4_tma_rows = 385\n', "b": 'sku = "b"\ninherit = "a"\n', "c": 'sku = "c"\n'})
check(text is not None, "tables that say w4a4_tma_rows generate", err)
if text:
    m = re.search(r"kW4a4TmaRows\[\] = \{([^}]*)\}", text)
    got = m.group(1).split(", ") if m else None
    check(got == ["385", "-1", "-1"], "w4a4_tma_rows: the table's own, not inherited, none", got)

# Where a Q8_0 pass takes the per-row INT8 GEMM, by GPU: a table's own [[i8_row_tma]] rules alone, the rest rows -1.
text, err = generate({"a": 'sku = "a"\n[[i8_row_tma]]\nrows = 768\nn_min = 1024\nk_min = 4096\n'
                           '[[i8_row_tma]]\nrows = 1024\nn_min = 2048\nk_min = 1024\n',
                      "b": 'sku = "b"\ninherit = "a"\n'})
check(text is not None, "tables that say i8_row_tma generate", err)
if text:
    m = re.search(r"kI8RowRules\[\]\[kI8RowRuleCount\] = \{(.*)\};", text)
    got = m.group(1) if m else None
    none = "{-1, 0, 0}"
    check(got == "{{768, 1024, 4096}, {1024, 2048, 1024}, %s, %s}, {%s, %s, %s, %s}" % ((none,) * 6),
          "i8_row_tma: the table's own rules in order, not inherited", got)

# The guessed experts a round prefetches, by GPU: a table's own alone (a table that inherits takes none), else none (0).
text, err = generate({"a": 'sku = "a"\nprefetch_experts = 8\nguess_experts = 6\n', "b": 'sku = "b"\ninherit = "a"\n',
                      "c": 'sku = "c"\ninherit = "b"\nprefetch_experts = 6\n', "d": 'sku = "d"\n'})
check(text is not None, "tables that say prefetch_experts and guess_experts generate", err)
if text:
    experts = entries(text, "kPrefetchExperts")[0].split(", ")
    check(experts == ["8", "0", "6", "0"],
          "prefetch_experts: the table's own, none inherited, an inheriting table's own, none", experts)
    experts = entries(text, "kGuessExperts")[0].split(", ")
    check(experts == ["6", "0", "0", "0"], "guess_experts: the table's own, none inherited by a child or its child, none",
          experts)

# From how many blocks a launch's weights are asked of L2 ahead of it, by GPU: a table's own count, else none (0):
# no table inherits one.
text, err = generate({"a": 'sku = "a"\nahead_blocks = 11\n', "b": 'sku = "b"\ninherit = "a"\n',
                      "c": 'sku = "c"\ninherit = "b"\nahead_blocks = 6\n', "d": 'sku = "d"\n',
                      "e": 'sku = "e"\ninherit = "a"\nahead_blocks = 0\n'})
check(text is not None, "tables that say ahead_blocks generate", err)
if text:
    blocks = entries(text, "kAheadBlocks")[0].split(", ")
    check(blocks == ["11", "0", "6", "0", "0"],
          "ahead_blocks: the table's own, none inherited, an inheriting table's own, none, a table's 0", blocks)

# From how many blocks a gated delta net's output projection is asked of L2 ahead of it, by GPU: a table's own count,
# apart from its relative attention groups' (ahead_blocks), else none (0): no table inherits one, and a table that
# names ahead_blocks alone names none.
text, err = generate({"a": 'sku = "a"\nahead_blocks = 8\ngdn_ahead_blocks = 8\n', "b": 'sku = "b"\ninherit = "a"\n',
                      "c": 'sku = "c"\ninherit = "a"\nahead_blocks = 8\n', "d": 'sku = "d"\ngdn_ahead_blocks = 4\n'})
check(text is not None, "tables that say gdn_ahead_blocks generate", err)
if text:
    gdn = entries(text, "kGdnAheadBlocks")[0].split(", ")
    attn = entries(text, "kAheadBlocks")[0].split(", ")
    check(gdn == ["8", "0", "0", "4"] and attn == ["8", "0", "8", "0"],
          "gdn_ahead_blocks: the table's own, none inherited, none beside ahead_blocks alone, a table's own alone",
          (gdn, attn))

# From how many blocks a gated delta net or attention block's input projection is asked of L2 ahead of it, by GPU: a
# table's own count, apart from the other two (gdn_ahead_blocks, ahead_blocks), else none (0): no table inherits one,
# and a table that names gdn_ahead_blocks alone names none.
text, err = generate({"a": 'sku = "a"\ngdn_ahead_blocks = 8\nmixer_ahead_blocks = 8\n',
                      "b": 'sku = "b"\ninherit = "a"\n', "c": 'sku = "c"\ninherit = "a"\ngdn_ahead_blocks = 8\n',
                      "d": 'sku = "d"\nmixer_ahead_blocks = 4\n'})
check(text is not None, "tables that say mixer_ahead_blocks generate", err)
if text:
    mixer = entries(text, "kMixerAheadBlocks")[0].split(", ")
    gdn = entries(text, "kGdnAheadBlocks")[0].split(", ")
    check(mixer == ["8", "0", "0", "4"] and gdn == ["8", "0", "8", "0"],
          "mixer_ahead_blocks: the table's own, none inherited, none beside gdn_ahead_blocks alone, a table's own "
          "alone", (mixer, gdn))

# The rows of a wide round a launch of a packed GEMM in 8 bits takes, by GPU: a table's own, else none (0: 16 rows a
# launch): no table inherits them; the split kernel that takes them (bit 12 of a type's tensor-core kernels) is
# compiled for a bucket of architectures where a table that the bucket's cubin runs says so (bucket_accepts).
def wide_split(text):
    """Whether each row of kReachRoundTc (a bucket's: the tables that its cubin runs, bucket_accepts) has bit 12 for
    every type."""
    body = re.search(r"kReachRoundTc\[\d+\]\[\d+\] = \{(.*?)\};", text, re.S).group(1)
    return [all(int(v, 16) & (1 << gen.ROUND_WIDE_TC_BIT) for v in re.findall(r"0x[0-9a-f]+", row))
            for row in body.strip().splitlines()]


ROUND_WIDE = {"a": 'sku = "a"\narchitectures = ["12.0"]\nblocks_round_wide = true\n',
              "b": 'sku = "b"\ninherit = "a"\n', "c": 'sku = "c"\narchitectures = ["8.9"]\n',
              "d": 'sku = "d"\ninherit = "b"\narchitectures = ["9.0"]\nblocks_round_wide = true\n'}
text, err = generate(ROUND_WIDE)
check(text is not None, "tables that say blocks_round_wide generate", err)
if text:
    wide = entries(text, "kBlocksRoundWide")[0].split(", ")
    check(wide == ["32", "0", "0", "32"],
          "blocks_round_wide: the table's own, none inherited, none, an inheriting table's own", wide)
    by_arch = dict(zip(gen.ARCH_BUCKETS, wide_split(text)))
    others = any(by_arch[cc] for cc in (80, 86, 89, 100))
    check(by_arch[120] and by_arch[90] and by_arch[0] and not others,
          "blocks_round_wide, no architectures given: the buckets of the tables that say so, the any bucket too",
          by_arch)
# With the build's architectures given, the any bucket has the kernel where a table that a built cubin runs says so,
# and in a build with an architecture that has no bucket of its own where any table says so (the any bucket: every
# table's).
for archs, in_any in (("80-real", False), ("120-real", True), ("87-real", True)):
    text, err = generate(ROUND_WIDE, archs)
    check(text is not None, f"tables that say blocks_round_wide generate for a build of {archs}", err)
    if text:
        by_arch = dict(zip(gen.ARCH_BUCKETS, wide_split(text)))
        others = any(by_arch[cc] for cc in (80, 86, 89, 100))
        check(by_arch[120] and by_arch[90] and by_arch[0] == in_any and not others,
              f"blocks_round_wide, a build of {archs}: the buckets of the tables that say so, the any bucket "
              f"{'too' if in_any else 'not'}", by_arch)
text, err = generate({"a": 'sku = "a"\n'})
if text:
    check(not any(wide_split(text)), "blocks_round_wide: no wide split kernel where no table says so")

# The least blocks a wide round's relative attention launch gives a row and KV head: a table's own, else none (0: the
# rule of 16 rows or fewer): no table inherits it.
text, err = generate({"a": 'sku = "a"\nrel_round_wide_least = 4\n',
                      "b": 'sku = "b"\ninherit = "a"\n', "c": 'sku = "c"\ninherit = "a"\nrel_round_wide_least = 2\n'})
check(text is not None, "tables that say rel_round_wide_least generate", err)
if text:
    least = entries(text, "kRelRoundWideLeast")[0].split(", ")
    check(least == ["4", "0", "2"], "rel_round_wide_least: the table's own, none inherited, an inheriting table's own",
          least)

# The widest 8-bit row of which a one-row round's sandwich norm is one launch: a table's own, else none (0: a prompt
# pass's width): no table inherits it.
text, err = generate({"a": 'sku = "a"\nround_sandwich_q8 = 2816\n',
                      "b": 'sku = "b"\ninherit = "a"\n', "c": 'sku = "c"\ninherit = "a"\nround_sandwich_q8 = 4096\n'})
check(text is not None, "tables that say round_sandwich_q8 generate", err)
if text:
    widest = entries(text, "kRoundSandwichQ8")[0].split(", ")
    check(widest == ["2816", "0", "4096"],
          "round_sandwich_q8: the table's own, none inherited, an inheriting table's own", widest)

# The rows from which a round's Hyper-Connection down projection takes its K in slices, and up to which its up
# projection takes 4 rows a block: a table's own, else none (0): no table inherits them.
text, err = generate({"a": 'sku = "a"\nhc_down_slices = 2\nhc_up_rows4 = 8\n',
                      "b": 'sku = "b"\ninherit = "a"\n', "c": 'sku = "c"\ninherit = "a"\nhc_up_rows4 = 6\n'})
check(text is not None, "tables that say hc_down_slices and hc_up_rows4 generate", err)
if text:
    slices = entries(text, "kHcDownSlices")[0].split(", ")
    rows4 = entries(text, "kHcUpRows4")[0].split(", ")
    check(slices == ["2", "0", "0"] and rows4 == ["8", "0", "6"],
          "hc_down_slices and hc_up_rows4: the table's own, none inherited, an inheriting table's own", (slices, rows4))

# Whether a round's side stream goes ahead of the stream it forks from, by GPU: a table's own switch, else off (0): no
# table inherits it (a schedule timed on one GPU stays that GPU's).
text, err = generate({"a": 'sku = "a"\narchitectures = ["12.0"]\nside_ahead = true\n', "b": 'sku = "b"\ninherit = "a"\n',
                      "c": 'sku = "c"\ninherit = "a"\nside_ahead = true\n', "d": 'sku = "d"\nside_ahead = false\n',
                      "e": 'sku = "e"\n'})
check(text is not None, "tables that say side_ahead generate", err)
if text:
    ahead = entries(text, "kSideAhead")[0].split(", ")
    check(ahead == ["1", "0", "1", "0", "0"],
          "side_ahead: the table's own, none inherited, an inheriting table's own, a table's false, none", ahead)

# Whether a DFlash2 session holds its selector walk's table of scores, by GPU: a table's own switch, else none (0:
# the walk a step at a time): no table inherits it.
text, err = generate({"a": 'sku = "a"\nselector_pairs = true\n', "b": 'sku = "b"\ninherit = "a"\n',
                      "c": 'sku = "c"\ninherit = "a"\nselector_pairs = true\n',
                      "d": 'sku = "d"\nselector_pairs = false\n'})
check(text is not None, "tables that say selector_pairs generate", err)
if text:
    pairs = entries(text, "kSelectorPairs")[0].split(", ")
    check(pairs == ["1", "0", "1", "0"],
          "selector_pairs: the table's own, none inherited, an inheriting table's own, a table's false", pairs)

# Whether the partitioned draft selector reads a scanner's row over 4 threads, each with up to 16 loads in flight, by
# GPU: a table's own switch, else one thread of 2 (0): no table inherits it, not even one of the architecture the
# table serves.
text, err = generate({"a": 'sku = "a"\narchitectures = ["12.0"]\nselect_loads16 = true\n',
                      "b": 'sku = "b"\ninherit = "a"\n', "c": 'sku = "c"\ninherit = "a"\nselect_loads16 = true\n',
                      "d": 'sku = "d"\nselect_loads16 = false\n', "e": 'sku = "e"\n'})
check(text is not None, "tables that say select_loads16 generate", err)
if text:
    loads = entries(text, "kSelectLoads16")[0].split(", ")
    check(loads == ["1", "0", "1", "0", "0"],
          "select_loads16: the table's own, none inherited, an inheriting table's own, a table's false, none", loads)

# Whether a target's Q8_0 head is held as planes, by GPU: a table's own switch, else the file's layout (0): no table
# inherits it, and a table's false is the file's layout too.
text, err = generate({"a": 'sku = "a"\nhead_screen = true\n', "b": 'sku = "b"\ninherit = "a"\n',
                      "c": 'sku = "c"\ninherit = "a"\nhead_screen = false\n',
                      "d": 'sku = "d"\ninherit = "b"\nhead_screen = true\n', "e": 'sku = "e"\n'})
check(text is not None, "tables that say head_screen generate", err)
if text:
    screen = entries(text, "kHeadScreen")[0].split(", ")
    check(screen == ["1", "0", "0", "1", "0"],
          "head_screen: the table's own, none inherited, an inheriting table's false, its own, none", screen)

# Whether the 8-bit rounds' NVFP4 gate|up of 2 to 16 rows keeps two units a lane in flight, by GPU: a table's own
# switch, else one unit a lane (0): no table inherits it.
text, err = generate({"a": 'sku = "a"\nmoe_gu_units2 = true\n', "b": 'sku = "b"\ninherit = "a"\n',
                      "c": 'sku = "c"\nmoe_gu_units2 = false\n'})
check(text is not None, "tables that say moe_gu_units2 generate", err)
if text:
    units2 = entries(text, "kMoeGuUnits2")[0].split(", ")
    check(units2 == ["1", "0", "0"], "moe_gu_units2: the table's own, none inherited, a table's false", units2)

# Whether a MoE round's Hyper-Connection scatter reads its inputs but the routed experts' rows before it waits for
# their down projection, by GPU: a table's own switch, else after the wait (0): no table inherits it (a schedule timed
# on one GPU stays that GPU's), and a table's false is after the wait too.
text, err = generate({"a": 'sku = "a"\narchitectures = ["12.0"]\nscatter_ahead = true\n',
                      "b": 'sku = "b"\ninherit = "a"\n', "c": 'sku = "c"\ninherit = "a"\nscatter_ahead = true\n',
                      "d": 'sku = "d"\nscatter_ahead = false\n', "e": 'sku = "e"\n'})
check(text is not None, "tables that say scatter_ahead generate", err)
if text:
    scatter = entries(text, "kScatterAhead")[0].split(", ")
    check(scatter == ["1", "0", "1", "0", "0"],
          "scatter_ahead: the table's own, none inherited, an inheriting table's own, a table's false, none", scatter)

# Whether a drafted round's context step runs beside its drafting, by GPU: a table's own switch, else ahead of it (0):
# no table inherits it.
text, err = generate({"a": 'sku = "a"\narchitectures = ["12.0"]\ncontext_beside = true\n',
                      "b": 'sku = "b"\ninherit = "a"\n', "c": 'sku = "c"\ninherit = "a"\ncontext_beside = true\n',
                      "d": 'sku = "d"\ncontext_beside = false\n', "e": 'sku = "e"\n'})
check(text is not None, "tables that say context_beside generate", err)
if text:
    beside = entries(text, "kContextBeside")[0].split(", ")
    check(beside == ["1", "0", "1", "0", "0"],
          "context_beside: the table's own, none inherited, an inheriting table's own, a table's false, none", beside)

# The rows times controllers from which a block of loop_control's gate kernel takes two outputs and four, by GPU: a
# table's own counts, else none (0): no table inherits them.
text, err = generate({"a": 'sku = "a"\nloop_gate_two = 5\nloop_gate_four = 25\n', "b": 'sku = "b"\ninherit = "a"\n',
                      "c": 'sku = "c"\ninherit = "a"\nloop_gate_four = 12\n', "d": 'sku = "d"\n'})
check(text is not None, "tables that say loop_gate_two and loop_gate_four generate", err)
if text:
    two = entries(text, "kLoopGateTwo")[0].split(", ")
    four = entries(text, "kLoopGateFour")[0].split(", ")
    check(two == ["5", "0", "0", "0"] and four == ["25", "0", "12", "0"],
          "loop_gate_two, loop_gate_four: the table's own, none inherited, an inheriting table's own, none", (two, four))

# The far key tiles of relative-position attention, by GPU: the tiles from which a round's row takes them on tensor
# cores (of the two counts the one that changes bits) and the rows times far keys from which a prompt pass takes them
# on a kernel of their own: a table's own counts, else none (0, never): no table inherits them, a table that serves an
# architecture's other GPUs included.
text, err = generate({"a": 'sku = "a"\narchitectures = ["12.0"]\nattn_round_far = 128\nattn_far_pairs = 1048576\n',
                      "b": 'sku = "b"\ninherit = "a"\n', "c": 'sku = "c"\ninherit = "a"\nattn_far_pairs = 4096\n',
                      "d": 'sku = "d"\n', "e": 'sku = "e"\ninherit = "a"\nattn_round_far = 0\n'})
check(text is not None, "tables that say attn_round_far and attn_far_pairs generate", err)
if text:
    tiles = entries(text, "kAttnRoundFar")[0].split(", ")
    pairs = entries(text, "kAttnFarPairs")[0].split(", ")
    check(tiles == ["128", "0", "0", "0", "0"] and pairs == ["1048576", "0", "4096", "0", "0"],
          "attn_round_far, attn_far_pairs: the table's own, none inherited, an inheriting table's own, none, a "
          "table's 0", (tiles, pairs))
base, _ = generate({"d": 'sku = "d"\n'})
check(base and entries(base, "kAttnRoundFar") == ["0"] and entries(base, "kAttnFarPairs") == ["0"],
      "attn_round_far, attn_far_pairs: 0 where no table says")

# The 1..16-row bf16 GEMM's carveout by rule: a bf16 rule, of a shape or of the rules for shapes no table lists, says
# skinny_l1 itself (1, 0) or leaves it to the table of the GPU that runs it (-1); a rule of the family may serve a box
# of shapes alone, before the rule for every shape at its rows, in a configuration of its own too.
CARVEOUT = """
sku = "a"
skinny_l1 = true
[[gemm]]
format = "bf16"
n = 4096
k = 17408
rules = [
  { rows = [1, 4], nt = 1, warps = 16, unroll = 8 },
  { rows = [5, 8], nt = 1, warps = 16, unroll = 4, skinny_l1 = false },
  { rows = [9, 16], nt = 2, warps = 16, unroll = 4, skinny_l1 = true },
]
[rules]
bf16 = [
  { rows = [1, 4], nt = 1, warps = 16, unroll = 8 },
  { rows = [5, 8], n_min = 4095, k_min = 8191, nt = 1, warps = 16, unroll = 4, skinny_l1 = false },
  { rows = [5, 8], k_max = 2048, nt = 4, warps = 16, unroll = 4 },
  { rows = [5, 8], nt = 1, warps = 16, unroll = 4 },
  { rows = [9, 16], nt = 2, warps = 16, unroll = 4 },
]
"""
NO_BOX_CFG = "  { rows = [5, 8], k_max = 2048, nt = 4, warps = 16, unroll = 4 },\n"
text, err = generate({"a": CARVEOUT})
plain_t, _ = generate({"a": CARVEOUT.replace(NO_BOX_CFG, "")})
check(text is not None and plain_t is not None, "a table whose bf16 rules say their carveout generates", err)
if text and plain_t:
    listed = text.split("#define FLYX_BF16_SKINNY(X)")[1].split("#define FLYX_BF16_SKINNY_COUNT")[0]
    bf16 = {tuple(int(v) for v in m.groups()[1:]): int(m.group(1))
            for m in re.finditer(r"X\((\d+), (\d+), (\d+), (\d+)\) \\", listed)}
    rules = entries(text, "kRules")
    check(rules == [f"{{0, 0, 4096, 17408, 1, 4, {bf16[(1, 16, 8)]}, -1}}",
                    f"{{0, 0, 4096, 17408, 5, 8, {bf16[(1, 16, 4)]}, 0}}",
                    f"{{0, 0, 4096, 17408, 9, 16, {bf16[(2, 16, 4)]}, 1}}"],
          "a shape's rules: the table's carveout, the driver's, the least", rules)
    family = [r for r in entries(text, "kBf16Rows") if r.startswith("{0,")]
    check(family == [f"{{0, 1, 4, 0, {INF}, 0, {INF}, {bf16[(1, 16, 8)]}, -1}}",
                     f"{{0, 5, 8, 4095, {INF}, 8191, {INF}, {bf16[(1, 16, 4)]}, 0}}",
                     f"{{0, 5, 8, 0, {INF}, 0, 2048, {bf16[(4, 16, 4)]}, -1}}",
                     f"{{0, 5, 8, 0, {INF}, 0, {INF}, {bf16[(1, 16, 4)]}, -1}}",
                     f"{{0, 9, 16, 0, {INF}, 0, {INF}, {bf16[(2, 16, 4)]}, -1}}"],
          "the rules for shapes no table lists: their boxes in order, before the rule for every shape", family)

    def bf16_reach(t):  # kReachBf16Skinny: per architecture bucket, the configurations of 1..8 rows and of 9..16
        pairs = re.search(r"kReachBf16Skinny\[7\]\[2\] = \{(.*?)\};", t).group(1)
        return [tuple(int(v.rstrip("u"), 16) for v in p.split(", ")) for p in re.findall(r"\{([^{}]*)\}", pairs)]
    box_bit = 1 << bf16[(4, 16, 4)]
    check(all(lo & box_bit for lo, _ in bf16_reach(text)) and not any(lo & box_bit for lo, _ in bf16_reach(plain_t)),
          "a release build compiles a box's configuration at its rows", [hex(lo) for lo, _ in bf16_reach(text)])

# A table that also serves the GPUs of its architectures without one of their own.
text, err = generate({"a": 'sku = "a"\narchitectures = ["8.6", "8.0"]\n', "b": 'sku = "b"\narchitectures = ["12.0"]\n',
                      "c": 'sku = "c"\n'})
check(text is not None, "tables that serve architectures generate", err)
if text:
    check(entries(text, "kArchTables") == ["{86, 0}", "{80, 0}", "{120, 1}"],
          "each compute capability names its table", entries(text, "kArchTables"))
    base, _ = generate({"c": 'sku = "c"\n'})
    check(entries(base, "kArchTables") == ["{-1, -1}"] and "kArchTableCount = 0" in base, "none: an empty list")

# A pruned release build compiles the kernels its tables reach (kReach*, by architecture): a rule of 17..64 rows names
# a bf16_mt configuration (k_gemm_skinny_mt, kReachBf16Mt), never a 1..16-row kernel's.
MT_SHAPE = ('[[gemm]]\nformat = "bf16_rows"\nn = 1536\nk = 4608\n'
            'rules = [{ rows = [17, 64], nt = 4, chunks = 16, unroll = 2, parts = 3 }]\n')
plain_t, _ = generate({"a": 'sku = "a"\narchitectures = ["12.0"]\n'})
mt_t, err = generate({"a": 'sku = "a"\narchitectures = ["12.0"]\n' + MT_SHAPE})
check(mt_t is not None, "a table with a rule of 17..64 rows generates", err)
if plain_t and mt_t:
    reach = lambda t: [l for l in t.split("\n")
                       if re.match(r"inline constexpr unsigned (long long )?kReach", l) and "Bf16Mt" not in l]
    check(reach(mt_t) == reach(plain_t), "its rule reaches no 1..16-row kernel",
          [a for a, b in zip(reach(mt_t), reach(plain_t)) if a != b])
    mt_reach = lambda t: [int(v.rstrip("u"), 16) for v in
                          re.search(r"kReachBf16Mt\[7\] = \{(.*?)\};", t).group(1).split(", ")]
    cfg = int(re.search(r"X\((\d+), 4, 16, 2, 3\)", mt_t).group(1))
    defaults = mt_reach(plain_t)
    check(mt_reach(mt_t) == [d | (1 << cfg if b >= 5 else 0) for b, d in enumerate(defaults)],
          "its bf16_mt configuration is reached on its architecture (sm_120) and in a build for any",
          [hex(v) for v in mt_reach(mt_t)])
    check(len(set(defaults[:6])) == 1 and defaults[0] != 0 and defaults[6] == defaults[0],
          "every architecture reaches the defaults' bf16_mt configurations", [hex(v) for v in defaults])

# The NVFP4 configurations' mask holds 64 bits (kReachFp4Skinny, unsigned long long: REACH_BITS): a rule naming a
# configuration past bit 31 reaches it on its architecture (sm_120) and in a build for any, and nothing else moves.
with open(CANDIDATES, "rb") as f:
    FP4 = [gen.fp4_key(c) for c in gen.tomllib.load(f)["nvfp4_skinny"]]


def fp4_reach(t):  # kReachFp4Skinny: per architecture bucket, the configurations of 1..8 rows and of 9..16
    pairs = re.search(r"inline constexpr unsigned long long kReachFp4Skinny\[7\]\[2\] = \{(.*?)\};", t).group(1)
    return [tuple(int(v.rstrip("ul"), 16) for v in p.split(", ")) for p in re.findall(r"\{([^{}]*)\}", pairs)]


MORE = [(128, 4, 1, 4, 16 * i) for i in range(1, 34 - len(FP4) + 1)]  # candidates past the list's, 34 in all
far = len(FP4) + len(MORE) - 1
check(far == 33 and all(c + (0,) * 5 not in FP4 for c in MORE), "configurations of its own past bit 31", len(FP4))
if plain_t and far == 33:
    keys = lambda c, sep: sep.join(f"{k} = {v}" for k, v in zip(gen.FP4_KEYS, c))
    far_t, err = generate({"a": 'sku = "a"\narchitectures = ["12.0"]\n[[gemm]]\nformat = "nvfp4"\nn = 4096\nk = 4096\n'
                                f"rules = [{{ rows = [1, 16], {keys(MORE[-1], ', ')} }}]\n"},
                          extra="".join("\n[[nvfp4_skinny]]\n" + keys(c, "\n") + "\n" for c in MORE))
    check(far_t is not None, "a table naming an NVFP4 configuration past bit 31 generates", err)
    if far_t:
        bit, base = 1 << far, fp4_reach(plain_t)
        want = [(lo | bit, hi | bit) if b >= 5 else (lo, hi) for b, (lo, hi) in enumerate(base)]
        check(fp4_reach(far_t) == want and not any((lo | hi) & bit for lo, hi in base),
              "its bit (past 31) is reached on its architecture (sm_120) and in a build for any, alone",
              [(hex(lo), hex(hi)) for lo, hi in fp4_reach(far_t)])

# Every wide-tile TMA instance FP4_TMA accepts is one gemm_decode_nvfp4_tma.cu compiles (FLYX_FP4_TMA_INSTANCES) and the
# other way round; candidates.toml names each at least once.
with open(os.path.join(ROOT, "backends/cuda/kernels/gemm_decode_nvfp4_tma.cu"), encoding="utf-8") as f:
    instances = re.search(r"#define FLYX_FP4_TMA_INSTANCES\(X\)([^\n]*)", f.read()).group(1)
compiled_tma = {tuple(map(int, m)) for m in re.findall(r"X\((\d+), (\d+), (\d+)\)", instances)}
check(compiled_tma | {(0, 0, 0)} == gen.FP4_TMA and len(compiled_tma) == len(gen.FP4_TMA) - 1,
      "FP4_TMA lists the instances FLYX_FP4_TMA_INSTANCES compiles", (sorted(compiled_tma), sorted(gen.FP4_TMA)))
check({c[5:8] for c in FP4 if c[5]} == compiled_tma, "candidates.toml names every TMA instance",
      sorted({c[5:8] for c in FP4 if c[5]}))
check(all(bn == 16 * cw for bn, cw, _ in compiled_tma),
      "a TMA instance's consumer warp takes one tile of 16 weight rows", sorted(compiled_tma))

# Each split configuration has the same keys as a whole-tile one but split.
check(all(c[:8] + (0,) + c[9:] in FP4 for c in FP4 if c[8]),
      "every split configuration has the whole-tile one of the same keys",
      [c for c in FP4 if c[8] and c[:8] + (0,) + c[9:] not in FP4])
empty_t, err = generate({})
check(empty_t is not None, "no tables generate", err)
if empty_t:
    split_bits = sum(1 << i for i, c in enumerate(FP4) if c[8])
    empty_reach = fp4_reach(empty_t)
    check(len(empty_reach) == len(gen.ARCH_BUCKETS) and all(lo and hi for lo, hi in empty_reach) and
          not any((lo | hi) & split_bits for lo, hi in empty_reach),
          "the defaults name no split configuration and no architecture reaches one",
          [(hex(lo), hex(hi)) for lo, hi in empty_reach])


def launcher_header(family):
    with open(os.path.join(ROOT, "backends/cuda/kernels/launchers", family + ".cuh"), encoding="utf-8") as f:
        return f.read()


# The split schedule's partial sums an NVFP4 round set holds by GPU (kNvfp4SplitFloats, ScratchRoom::fp4_parts): the
# most a shape rule the table runs keeps (nvfp4_split_floats: chunks x tiles x bn x 8 for 1..8 rows, 16 past them;
# launchers/gemm.cuh's gemm_fp4_tma_split_floats), its own shapes' and, where it lists a shape not itself, the nearest
# inherited table's (shape_rule's walk); none for a shape whose K the TMA kernel does not take (K % 256), and none
# where no rule names one.
m = re.search(r"constexpr size_t kRoundCounts = (\d+);", launcher_header("scratch"))
check(m is not None and int(m.group(1)) == gen.ROUND_COUNTS, "ROUND_COUNTS is launchers/scratch.cuh's kRoundCounts",
      m and m.group(1))
check(re.search(r"tiles \* size_t\(c\.cw\) <= kRoundCounts \? size_t\(c\.chunks\) \* tiles \* size_t\(c\.bn\) \* "
                r"\(rows > 8 \? 16 : 8\) : 0;", launcher_header("gemm")) is not None,
      "gemm_fp4_tma_split_floats is nvfp4_split_floats' rule (chunks x tiles x bn x 8 or 16, within the counters)")


def split_floats(t):  # kNvfp4SplitFloats: a table's floats each
    m = re.search(r"inline constexpr unsigned long long kNvfp4SplitFloats\[\] = \{([^}]*)\};", t)
    return [int(v.strip().rstrip("ul")) for v in m.group(1).split(",")] if m and m.group(1).strip() else []


DOWN_SPLIT = ('[[gemm]]\nformat = "nvfp4"\nn = 6656\nk = 19968\nrules = [\n'
              '  { rows = [1, 8], span = 128, chunks = 16, nt = 1, warps = 16, unroll = 2, bn = 128, cw = 8, stages = 3, '
              'split = 1 },\n'
              '  { rows = [9, 16], span = 128, chunks = 16, nt = 1, warps = 16, unroll = 2, bn = 64, cw = 4, stages = 4, '
              'split = 1 },\n]\n')
DOWN_WHOLE = ('[[gemm]]\nformat = "nvfp4"\nn = 6656\nk = 19968\nrules = [\n'
              '  { rows = [1, 16], span = 128, chunks = 16, nt = 1, warps = 16, unroll = 2, bn = 64, cw = 4, stages = 4 },'
              '\n]\n')
QKV_SPLIT = ('[[gemm]]\nformat = "nvfp4"\nn = 8704\nk = 6656\nrules = [\n'
             '  { rows = [1, 16], span = 128, chunks = 4, nt = 1, warps = 4, unroll = 4, bn = 64, cw = 4, stages = 4, '
             'split = 1 },\n]\n')
NO_TMA_K = ('[[gemm]]\nformat = "nvfp4"\nn = 4096\nk = 4224\nrules = [\n'
            '  { rows = [1, 16], span = 128, chunks = 4, nt = 1, warps = 4, unroll = 4, bn = 64, cw = 4, stages = 4, '
            'split = 1 },\n]\n')
down_floats = max(16 * 52 * 128 * 8, 16 * 104 * 64 * 16)  # 1..8 rows on tiles of 128, 9..16 on tiles of 64
qkv_floats = 4 * 136 * 64 * 16
check([gen.nvfp4_split_floats(6656, 8, FP4[i]) for i in range(len(FP4)) if FP4[i] == (128, 16, 1, 16, 2, 128, 8, 3, 1, 0)]
      == [16 * 52 * 128 * 8] and gen.nvfp4_split_floats(6656, 16, (128, 16, 1, 16, 2, 64, 4, 4, 1, 0)) == 1703936 and
      gen.nvfp4_split_floats(6656, 16, (128, 16, 1, 16, 2, 64, 4, 4, 0, 0)) == 0 and
      gen.nvfp4_split_floats(202048, 16, (128, 4, 1, 4, 4, 64, 4, 4, 1, 0)) == 0,
      "nvfp4_split_floats: chunks x tiles x bn x 8 or 16; none whole or past the counters")
split_t, err = generate({"a": 'sku = "a"\narchitectures = ["12.0"]\n' + DOWN_SPLIT + QKV_SPLIT,
                         "b": 'sku = "b"\ninherit = "a"\n', "c": 'sku = "c"\ninherit = "a"\n' + DOWN_WHOLE,
                         "d": 'sku = "d"\n', "e": 'sku = "e"\n' + NO_TMA_K})
check(split_t is not None, "tables naming split configurations generate", err)
if split_t:
    got = split_floats(split_t)
    check(len(got) == 5 and got == [down_floats, down_floats, qkv_floats, 0, 0],
          "kNvfp4SplitFloats: the table's most, inherited, its own shape whole over the inherited split one (the "
          "other shape's still), none, none for a K the TMA kernel does not take", got)
    check(split_floats(empty_t or "") == [0], "no tables: one entry, none", split_floats(empty_t or ""))

# bf16_mt only compiles three-part configurations (16 chunks).
with open(CANDIDATES, encoding="utf-8") as f:
    one_part = f.read().replace("[[nvfp4_skinny]]", "[[bf16_mt]]\nnt = 1\nchunks = 8\nunroll = 4\nparts = 1\n\n"
                                                    "[[nvfp4_skinny]]", 1)
with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "candidates.toml")
    open(path, "w", encoding="utf-8").write(one_part)
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            gen.main(["--candidates", path, "--out", os.path.join(d, "out.inc")])
        err = None
    except SystemExit as e:
        err = str(e)
check(err is not None and "parts 3 with chunks 16" in err,
      "refused: a one-part bf16_mt configuration", err)

# NVFP4's weights-as-A kernel (wa = 1, k_gemm_skinny_fp4_wa): candidates.toml compiles it for configurations of an even
# nt and no TMA keys, X(..., wa) the X-macro's last field; the defaults name none and reach none; a GPU's table names
# one by its keys, reaching it for 1..8 rows on its architecture alone.
base, _ = generate({})
if base:
    listed = base.split("#define FLYX_FP4_SKINNY(X)")[1].split("#define FLYX_FP4_SKINNY_COUNT")[0]
    fp4 = [tuple(int(v) for v in m.split(", ")) for m in re.findall(r"X\(([\d, ]+)\)", listed)]
    wa_cfgs = [f[0] for f in fp4 if len(f) == 11 and f[10]]
    check(len(fp4) == len(gen.Compiled(gen._load_toml(CANDIDATES), CANDIDATES).fp4) and all(len(f) == 11 for f in fp4)
          and wa_cfgs and all(fp4[i][3] % 2 == 0 and fp4[i][6:10] == (0, 0, 0, 0) for i in wa_cfgs),
          "the candidates' weights-as-A configurations: wa last, an even nt, no TMA keys", [fp4[i] for i in wa_cfgs])
    defaults = [int(v) for v in entries(base, "kNvfp4Rules")[-1].strip("{}").split(", ")]
    # fp4_reach above parses the 64-bit masks (ull); a bucket of each architecture, every one reaching the defaults'
    # configurations, so a parse that finds nothing fails here rather than passing every check below on empty lists.
    base_reach = fp4_reach(base)
    check(len(base_reach) == len(gen.ARCH_BUCKETS) and all(lo and hi for lo, hi in base_reach),
          "kReachFp4Skinny parses: a non-zero (1..8 rows, 9..16 rows) pair for each architecture bucket",
          [(hex(lo), hex(hi)) for lo, hi in base_reach])
    wa_bits = sum(1 << i for i in wa_cfgs)
    check(defaults[0] == -1 and not set(defaults[1:]) & set(wa_cfgs) and
          not any((lo | hi) & wa_bits for lo, hi in base_reach),
          "the defaults name no weights-as-A configuration and no architecture reaches one",
          (defaults, [(hex(lo), hex(hi)) for lo, hi in base_reach]))
    WA_SHAPE = ('[[gemm]]\nformat = "nvfp4"\nn = 4096\nk = 5120\nrules = [\n'
                '  { rows = [1, 8], span = 128, chunks = 8, nt = 2, warps = 8, unroll = 4, wa = 1 },\n'
                '  { rows = [9, 16], span = 128, chunks = 8, nt = 2, warps = 8, unroll = 4 },\n]\n')
    wa_t, err = generate({"a": 'sku = "a"\narchitectures = ["12.0"]\n' + WA_SHAPE})
    check(wa_t is not None, "a table with a weights-as-A rule generates", err)
    if wa_t:
        wa_cfg = [f[0] for f in fp4 if f[1:] == (128, 8, 2, 8, 4, 0, 0, 0, 0, 1)][0]
        plain_cfg = [f[0] for f in fp4 if f[1:] == (128, 8, 2, 8, 4, 0, 0, 0, 0, 0)][0]
        check([r for r in entries(wa_t, "kRules") if r.startswith("{0,")] ==
              [f"{{0, 1, 4096, 5120, 1, 8, {wa_cfg}, -1}}", f"{{0, 1, 4096, 5120, 9, 16, {plain_cfg}, -1}}"],
              "the rule names its weights-as-A configuration for 1..8 rows", entries(wa_t, "kRules")[:2])
        sm120, any_arch = gen.ARCH_BUCKETS.index(120), gen.ARCH_BUCKETS.index(0)
        want = [(lo | (1 << wa_cfg) | (1 << plain_cfg), hi | (1 << plain_cfg)) if b in (sm120, any_arch) else (lo, hi)
                for b, (lo, hi) in enumerate(base_reach)]
        got = fp4_reach(wa_t)
        check(len(got) == len(gen.ARCH_BUCKETS) and got == want and got[sm120][0] & (1 << wa_cfg) and
              not got[sm120][1] & (1 << wa_cfg),
              "it reaches the weights-as-A configuration for 1..8 rows on sm_120 (and any)",
              [(hex(lo), hex(hi)) for lo, hi in got])


def candidates_refusal(extra):
    """The generator's refusal of candidates.toml with an nvfp4 configuration added first, or None."""
    with open(CANDIDATES, encoding="utf-8") as f:
        text = f.read().replace("[[nvfp4_skinny]]", extra + "[[nvfp4_skinny]]", 1)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "candidates.toml")
        open(path, "w", encoding="utf-8").write(text)
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                gen.main(["--candidates", path, "--out", os.path.join(d, "out.inc")])
        except SystemExit as e:
            return str(e)
    return None


WA_BASE = "[[nvfp4_skinny]]\nspan = 128\nchunks = 4\nunroll = 4\n"
for what, extra in (("an odd nt", "nt = 1\nwarps = 4\nwa = 1\n"),
                    ("TMA keys", "nt = 2\nwarps = 4\nwa = 1\nbn = 128\ncw = 8\nstages = 3\n"),
                    ("wa 2", "nt = 2\nwarps = 2\nwa = 2\n")):
    err = candidates_refusal(WA_BASE + extra + "\n")
    check(err is not None and "weights-as-A kernel takes" in err,
          "refused: a weights-as-A configuration with " + what, err)
err = candidates_refusal(WA_BASE + "nt = 2\nwarps = 2\nwa = 1\n\n")
check(err is None, "a new weights-as-A configuration of an even nt and no TMA keys is accepted", err)

# MoE layers' fused gate|up GEMMs (moe_gate_up): a GPU's own rules by type and rows, the original tiles for every other
# type; a release build compiles what they reach for that type, and the original tiles for every type everywhere.
MOE = """
sku = "a"
[rules]
moe_gate_up = [
  { types = ["IQ2_S"], rows = [1, 3], columns = 4, units = 2 },
  { types = ["IQ2_S"], columns = 1, units = 2 },
  { columns = 0, units = 0 },
]
"""
text, err = generate({"a": MOE})
base, _ = generate({})
check(text is not None, "a table with MoE gate|up rules of its own generates", err)
if text and base:
    listed = text.split("#define FLYX_MOE_DP4A(X)")[1].split("#define FLYX_MOE_DP4A_COUNT")[0]
    moe = {(int(c), int(u)): int(i) for i, c, u in re.findall(r"X\((\d+), (\d+), (\d+)\)", listed)}
    original = moe.get((0, 0))
    check(original is not None and f"kMoeDp4aOriginal = {original};" in text,
          "the original tiles are a configuration, named as such", sorted(moe))
    own = [r for r in entries(text, "kMoeGateUp") if r.startswith("{0,")]
    check(own == [f"{{0, FLYX_DT_GGML_IQ2_S, 1, 3, {moe[(4, 2)]}}}",
                  f"{{0, FLYX_DT_GGML_IQ2_S, 1, {INF}, {moe[(1, 2)]}}}", f"{{0, -1, 1, {INF}, {original}}}"],
          "the GPU's MoE rules: its type's in order, then the original tiles for every type", own)
    moe_bit = 1 << list(gen.FAMILIES).index("moe_gate_up")
    check(entries(text, "kSkus")[0] == f'{{"a", kDevices0, 0, -1, {moe_bit}u, {NO_FLAGS}, 0}}',
          "the GPU's table says it has the family", entries(text, "kSkus")[0])
    check(entries(base, "kMoeGateUp")[-1] == f"{{-1, -1, 1, {INF}, {original}}}",
          "the defaults end with the original tiles for every type", entries(base, "kMoeGateUp")[-1])

    def moe_reach(t):
        body = re.search(rf"kReachMoeDp4a\[7\]\[2\]\[{len(gen.GGML_TYPES)}\] = \{{(.*?)\n\}};", t, re.S).group(1)
        rows = [[int(v.rstrip("u"), 16) for v in m.split(", ")] for m in re.findall(r"\{([0-9a-fxu, ]+)\}", body)]
        assert len(rows) == 14
        return [[rows[2 * i], rows[2 * i + 1]] for i in range(7)]
    r, b = moe_reach(text), moe_reach(base)
    s = gen.GGML_TYPES.index("IQ2_S")
    # rows = [1, 3] hits both rows == 1 (band 0) and rows >= 2 (band 1); the fallback (1x2) is shadowed at rows == 1.
    add_r1 = 1 << moe[(4, 2)]
    add_r2 = (1 << moe[(4, 2)]) | (1 << moe[(1, 2)])
    check(all(r[i][0][s] == (b[i][0][s] | add_r1) and r[i][1][s] == (b[i][1][s] | add_r2) for i in range(7)),
          "a release build compiles the table's configurations per row band for its type on every architecture",
          [(hex(row[0][s]), hex(row[1][s])) for row in r])
    check(all(r[i][band][d] == b[i][band][d] for i in range(7) for band in (0, 1)
              for d in range(len(gen.GGML_TYPES)) if d != s),
          "... and nothing more for the other types")
    check(all(v & (1 << original) for row in b for band in row for v in band),
          "every type reaches the original tiles in both row bands in every build")
    allowed = sum(1 << i for i in moe.values())
    check(all(b[i][band][d] == 1 << original for i in range(7) for band in (0, 1)
              for d, t in enumerate(gen.GGML_TYPES) if t not in gen.MOE_DP4A_TYPES)
          and all(v & ~allowed == 0 for row in b for band in row for v in band),
          "the types without configurations of their own reach the original tiles alone")
    arch_t, arch_err = generate({"a": 'architectures = ["12.0"]\n' + MOE})
    check(arch_t is not None, "an architecture-scoped MoE gate|up table generates", arch_err)
    if arch_t:
        ar = moe_reach(arch_t)
        check(all(ar[i][0][s] == (b[i][0][s] | (add_r1 if i >= 5 else 0)) and
                  ar[i][1][s] == (b[i][1][s] | (add_r2 if i >= 5 else 0)) for i in range(7)),
              "architecture-scoped MoE rules add reachability only on sm_120 (bucket 5) and any (bucket 6)",
              [(hex(row[0][s]), hex(row[1][s])) for row in ar])

    MOE_DOWN = """
sku = "a"
architectures = ["12.0"]
[rules]
moe_down = [
  { types = ["Q8_0"], rows = [1, 1], columns = 2, units = 2 },
  { types = ["Q8_0"], columns = 4, units = 1 },
  { columns = 0, units = 0 },
]
"""
    dn_t, dn_err = generate({"a": MOE_DOWN})
    check(dn_t is not None, "a table with MoE down rules generates (including Q8_0)", dn_err)
    if dn_t:
        own_dn = [r for r in entries(dn_t, "kMoeDown") if r.startswith("{0,")]
        check(own_dn == [f"{{0, FLYX_DT_GGML_Q8_0, 1, 1, {INF}, {moe[(2, 2)]}, 0}}",
                         f"{{0, FLYX_DT_GGML_Q8_0, 1, {INF}, {INF}, {moe[(4, 1)]}, 0}}",
                         f"{{0, -1, 1, {INF}, {INF}, {original}, 0}}"],
              "kMoeDown emits the GPU's down rules in order", own_dn)
        dn_body = re.search(rf"kReachMoeDownDp4a\[7\]\[2\]\[{len(gen.GGML_TYPES)}\] = \{{(.*?)\n\}};", dn_t, re.S).group(1)
        dn_rows = [[int(v.rstrip("u"), 16) for v in m.split(", ")] for m in re.findall(r"\{([0-9a-fxu, ]+)\}", dn_body)]
        dn_reach = [[dn_rows[2 * i], dn_rows[2 * i + 1]] for i in range(7)]
        q8_i = gen.GGML_TYPES.index("Q8_0")
        check(all((dn_reach[i][0][q8_i] == ((1 << original) | ((1 << moe[(2, 2)]) if i >= 5 else 0))) and
                  (dn_reach[i][1][q8_i] == ((1 << original) | ((1 << moe[(4, 1)]) if i >= 5 else 0))) for i in range(7)),
              "kReachMoeDownDp4a records architecture-scoped down configs separately from gate|up")

    # MOE_DP4A_TYPES, MOE_DP4A_HALF_DEFAULT_TYPES, and MOE_DP4A_HALF_TYPES parity with C++ headers.
    with open(os.path.join(ROOT, "backends/cuda/kernels/launchers/moe.cuh"), encoding="utf-8") as f:
        moe_cuh = f.read()
    with open(os.path.join(ROOT, "backends/cuda/variants/moe_down.h"), encoding="utf-8") as f:
        moe_down_h = f.read()
    m_arr = re.search(r"kMoeDp4aTypes\[\]\s*=\s*\{(.*?)\};", moe_cuh, re.S)
    arr_types = frozenset(re.findall(r"FLYX_DT_GGML_([A-Z0-9_]+)", m_arr.group(1))) if m_arr else frozenset()
    m_fn = re.search(r"has_moe_dp4a_variants\(int dtype\)\s*\{(.*?)\}", moe_cuh, re.S)
    fn_types = frozenset(re.findall(r"FLYX_DT_GGML_([A-Z0-9_]+)", m_fn.group(1))) if m_fn else frozenset()
    check(gen.MOE_DP4A_TYPES == arr_types and gen.MOE_DP4A_TYPES == fn_types,
          "MOE_DP4A_TYPES matches launchers/moe.cuh kMoeDp4aTypes and has_moe_dp4a_variants",
          (sorted(gen.MOE_DP4A_TYPES), sorted(arr_types), sorted(fn_types)))
    m_half_arr = re.search(r"kMoeDp4aHalfTypes\[\]\s*=\s*\{(.*?)\};", moe_cuh, re.S)
    half_arr_types = frozenset(re.findall(r"FLYX_DT_GGML_([A-Z0-9_]+)", m_half_arr.group(1))) if m_half_arr else frozenset()
    m_half_def = re.search(r"is_moe_dp4a_half_default_type\(int dtype\)\s*\{(.*?)\}", moe_down_h, re.S)
    half_def_types = frozenset(re.findall(r"FLYX_DT_GGML_([A-Z0-9_]+)", m_half_def.group(1))) if m_half_def else frozenset()
    check(gen.MOE_DP4A_HALF_TYPES == half_arr_types,
          "MOE_DP4A_HALF_TYPES matches launchers/moe.cuh kMoeDp4aHalfTypes",
          (sorted(gen.MOE_DP4A_HALF_TYPES), sorted(half_arr_types)))
    check(gen.MOE_DP4A_HALF_DEFAULT_TYPES == half_def_types,
          "MOE_DP4A_HALF_DEFAULT_TYPES matches variants/moe_down.h is_moe_dp4a_half_default_type",
          (sorted(gen.MOE_DP4A_HALF_DEFAULT_TYPES), sorted(half_def_types)))

    MOE_IQ3_S = """
sku = "a"
architectures = ["12.0"]
[rules]
moe_gate_up = [
  { types = ["IQ3_S"], rows = [1, 1], columns = 1, units = 1 },
  { types = ["IQ3_S"], columns = 2, units = 1 },
  { columns = 0, units = 0 },
]
moe_down = [
  { types = ["IQ3_S"], rows = [1, 1], columns = 1, units = 2 },
  { types = ["IQ3_S"], columns = 4, units = 1 },
  { columns = 0, units = 0 },
]
"""
    iq3s_t, iq3s_err = generate({"a": MOE_IQ3_S, "b": 'sku = "b"\narchitectures = ["8.9"]\n'})
    check(iq3s_t is not None, "a table with IQ3_S moe_gate_up and moe_down rules generates", iq3s_err)
    if iq3s_t:
        own_gu = [r for r in entries(iq3s_t, "kMoeGateUp") if r.startswith("{0,")]
        own_dn = [r for r in entries(iq3s_t, "kMoeDown") if r.startswith("{0,")]
        check(own_gu == [f"{{0, FLYX_DT_GGML_IQ3_S, 1, 1, {moe[(1, 1)]}}}",
                         f"{{0, FLYX_DT_GGML_IQ3_S, 1, {INF}, {moe[(2, 1)]}}}",
                         f"{{0, -1, 1, {INF}, {original}}}"],
              "kMoeGateUp emits IQ3_S rules in order followed by original fallback", own_gu)
        check(own_dn == [f"{{0, FLYX_DT_GGML_IQ3_S, 1, 1, {INF}, {moe[(1, 2)]}, 0}}",
                         f"{{0, FLYX_DT_GGML_IQ3_S, 1, {INF}, {INF}, {moe[(4, 1)]}, 0}}",
                         f"{{0, -1, 1, {INF}, {INF}, {original}, 0}}"],
              "kMoeDown emits IQ3_S rules in order followed by original fallback", own_dn)
        gu_reach = moe_reach(iq3s_t)
        dn_body = re.search(rf"kReachMoeDownDp4a\[7\]\[2\]\[{len(gen.GGML_TYPES)}\] = \{{(.*?)\n\}};", iq3s_t, re.S).group(1)
        dn_rows = [[int(v.rstrip("u"), 16) for v in m.split(", ")] for m in re.findall(r"\{([0-9a-fxu, ]+)\}", dn_body)]
        dn_reach = [[dn_rows[2 * i], dn_rows[2 * i + 1]] for i in range(7)]
        iq3s_i = gen.GGML_TYPES.index("IQ3_S")
        check(all((gu_reach[i][0][iq3s_i] == ((1 << original) | ((1 << moe[(1, 1)]) if i >= 5 else 0))) and
                  (gu_reach[i][1][iq3s_i] == ((1 << original) | ((1 << moe[(2, 1)]) if i >= 5 else 0)))
                  for i in range(7)),
              "IQ3_S kReachMoeDp4a adds sm_120/any reachability while preserving 0x1 fallback on other GPUs")
        check(all((dn_reach[i][0][iq3s_i] == ((1 << original) | ((1 << moe[(1, 2)]) if i >= 5 else 0))) and
                  (dn_reach[i][1][iq3s_i] == ((1 << original) | ((1 << moe[(4, 1)]) if i >= 5 else 0)))
                  for i in range(7)),
              "IQ3_S kReachMoeDownDp4a adds sm_120/any reachability while preserving 0x1 fallback on other GPUs")
        # Default / unconfigured SKU lookup for IQ3_S resolves to original tiles (0x0 / kMoeDp4aOriginal).
        def moe_lookup(arr, sku_id, dt_tok, rows, k=INF):
            for e in entries(iq3s_t, arr):
                parts = [p.strip() for p in e.strip("{}").split(",")]
                if int(parts[0]) == sku_id and (parts[1] == dt_tok or parts[1] == "-1") and int(parts[2]) <= rows <= int(parts[3]):
                    if arr == "kMoeDown":
                        if k > int(parts[4]):
                            continue
                        return int(parts[5])
                    return int(parts[4])
            return -1
        check(moe_lookup("kMoeGateUp", 0, "FLYX_DT_GGML_IQ3_S", 1) == moe[(1, 1)] and
              moe_lookup("kMoeGateUp", 0, "FLYX_DT_GGML_IQ3_S", 8) == moe[(2, 1)] and
              moe_lookup("kMoeDown", 0, "FLYX_DT_GGML_IQ3_S", 1) == moe[(1, 2)] and
              moe_lookup("kMoeDown", 0, "FLYX_DT_GGML_IQ3_S", 8) == moe[(4, 1)] and
              moe_lookup("kMoeGateUp", -1, "FLYX_DT_GGML_IQ3_S", 1) == original and
              moe_lookup("kMoeDown", -1, "FLYX_DT_GGML_IQ3_S", 8) == original,
              "IQ3_S lookup selects SKU rules for configured GPU and original fallback for unconfigured GPUs")

    # MoE down half-warp rules (half = 1 | 2 | 4, optional k_max <= 512) and kReachMoeDownHalf reachability.
    def moe_down_half_reach(t):
        body = re.search(rf"kReachMoeDownHalf\[7\]\[2\]\[{len(gen.GGML_TYPES)}\] = \{{(.*?)\n\}};", t, re.S).group(1)
        rows = [[int(v.rstrip("u"), 16) for v in m.split(", ")] for m in re.findall(r"\{([0-9a-fxu, ]+)\}", body)]
        assert len(rows) == 14
        return [[rows[2 * i], rows[2 * i + 1]] for i in range(7)]

    def moe_down_reach(t):
        body = re.search(rf"kReachMoeDownDp4a\[7\]\[2\]\[{len(gen.GGML_TYPES)}\] = \{{(.*?)\n\}};", t, re.S).group(1)
        rows = [[int(v.rstrip("u"), 16) for v in m.split(", ")] for m in re.findall(r"\{([0-9a-fxu, ]+)\}", body)]
        assert len(rows) == 14
        return [[rows[2 * i], rows[2 * i + 1]] for i in range(7)]

    check(f"kMoeDownHalfMaxK = {gen.MOE_HALF_MAX_K};" in base, "kMoeDownHalfMaxK = 512 is emitted")
    base_half = moe_down_half_reach(base)
    check(all(base_half[bi][band][di] == ((1 << 2) if dt in gen.MOE_DP4A_HALF_DEFAULT_TYPES else 0)
              for bi in range(7) for band in (0, 1) for di, dt in enumerate(gen.GGML_TYPES)),
          "defaults kReachMoeDownHalf keeps only C = 2 on MOE_DP4A_HALF_DEFAULT_TYPES and 0 elsewhere")

    MOE_DOWN_HALF = """
sku = "a"
architectures = ["12.0"]
[rules]
moe_down = [
  { types = ["IQ3_XXS"], rows = [1, 1], half = 2 },
  { types = ["IQ3_XXS"], half = 4 },
  { types = ["IQ3_XXS"], rows = [1, 1], columns = 2, units = 2 },
  { types = ["IQ3_XXS"], columns = 4, units = 1 },
  { types = ["Q4_K"], k_max = 256, half = 1 },
  { types = ["Q4_K"], k_max = 512, half = 4 },
  { types = ["Q4_K"], k_max = 512, columns = 1, units = 1 },
  { types = ["Q4_K"], columns = 4, units = 1 },
  { types = ["Q4_0"], rows = [2, 16], half = 4 },
  { types = ["Q4_0"], columns = 0, units = 0 },
  { types = ["NVFP4"], rows = [1, 1], columns = 2, units = 2 },
  { types = ["NVFP4"], k_max = 512, half = 4 },
  { types = ["NVFP4"], columns = 0, units = 0 },
  { columns = 0, units = 0 },
]
"""
    half_t, half_err = generate({"a": MOE_DOWN_HALF, "b": 'sku = "b"\narchitectures = ["8.9"]\n',
                                 "c": 'sku = "c"\ninherit = "a"\narchitectures = ["9.0"]\n'})
    check(half_t is not None, "a table with moe_down half-warp and k_max rules generates", half_err)
    if half_t:
        own_h = [r for r in entries(half_t, "kMoeDown") if r.startswith("{0,")]
        check(own_h == [
            "{0, FLYX_DT_GGML_IQ3_XXS, 1, 1, 512, -1, 2}",
            f"{{0, FLYX_DT_GGML_IQ3_XXS, 1, {INF}, 512, -1, 4}}",
            f"{{0, FLYX_DT_GGML_IQ3_XXS, 1, 1, {INF}, {moe[(2, 2)]}, 0}}",
            f"{{0, FLYX_DT_GGML_IQ3_XXS, 1, {INF}, {INF}, {moe[(4, 1)]}, 0}}",
            f"{{0, FLYX_DT_GGML_Q4_K, 1, {INF}, 256, -1, 1}}",
            f"{{0, FLYX_DT_GGML_Q4_K, 1, {INF}, 512, -1, 4}}",
            f"{{0, FLYX_DT_GGML_Q4_K, 1, {INF}, 512, {moe[(1, 1)]}, 0}}",
            f"{{0, FLYX_DT_GGML_Q4_K, 1, {INF}, {INF}, {moe[(4, 1)]}, 0}}",
            "{0, FLYX_DT_GGML_Q4_0, 2, 16, 512, -1, 4}",
            f"{{0, FLYX_DT_GGML_Q4_0, 1, {INF}, {INF}, {original}, 0}}",
            f"{{0, FLYX_DT_GGML_NVFP4, 1, 1, {INF}, {moe[(2, 2)]}, 0}}",
            f"{{0, FLYX_DT_GGML_NVFP4, 1, {INF}, 512, -1, 4}}",
            f"{{0, FLYX_DT_GGML_NVFP4, 1, {INF}, {INF}, {original}, 0}}",
            f"{{0, -1, 1, {INF}, {INF}, {original}, 0}}",
        ], "kMoeDown emits half-warp rules (implicit/explicit k_max, cfg -1) and full-warp fallbacks", own_h)
        hr = moe_down_half_reach(half_t)
        dr = moe_down_reach(half_t)
        # sm_90 (bucket 3, inherited by c), sm_120 (bucket 5, a), and any (bucket 6) reach a's rules; sm_80/86/89/100 do not.
        reached_buckets = {3, 5, 6}
        iq3_i = gen.GGML_TYPES.index("IQ3_XXS")
        q4k_i = gen.GGML_TYPES.index("Q4_K")
        q40_i = gen.GGML_TYPES.index("Q4_0")
        nv_i = gen.GGML_TYPES.index("NVFP4")
        for bi in range(7):
            on = bi in reached_buckets
            check(hr[bi][0][iq3_i] == ((1 << 2) if on else 0) and hr[bi][1][iq3_i] == ((1 << 4) if on else 0),
                  f"bucket {bi}: IQ3_XXS kReachMoeDownHalf splits r=1 (C=2) and r>=2 (C=4)", (hr[bi][0][iq3_i], hr[bi][1][iq3_i]))
            check(hr[bi][0][q4k_i] == (((1 << 1) | (1 << 4)) if on else 0) and
                  hr[bi][1][q4k_i] == (((1 << 1) | (1 << 4)) if on else 0),
                  f"bucket {bi}: Q4_K kReachMoeDownHalf reaches both k_max=256 (C=1) and k_max=512 (C=4)")
            check(hr[bi][0][q40_i] == (1 << 2) and hr[bi][1][q40_i] == ((1 << 2) | ((1 << 4) if on else 0)),
                  f"bucket {bi}: Q4_0 keeps default C=2 at r=1 and adds C=4 at r>=2")
            check(hr[bi][0][nv_i] == (1 << 2) and hr[bi][1][nv_i] == ((1 << 2) | ((1 << 4) if on else 0)),
                  f"bucket {bi}: NVFP4 r=1 full-warp 2x2 shadows half=4 (keeps default C=2 only); r>=2 adds C=4")
            # Full-warp reachability includes both K > 512 fallbacks and moe_down_half=off fallbacks (Q4_K 1x1 at K<=512).
            want_iq3_r1 = (1 << original) | ((1 << moe[(2, 2)]) if on else 0)
            want_iq3_r2 = (1 << original) | ((1 << moe[(4, 1)]) if on else 0)
            want_q4k_dn = (1 << original) | (((1 << moe[(1, 1)]) | (1 << moe[(4, 1)])) if on else 0)
            check(dr[bi][0][iq3_i] == want_iq3_r1 and dr[bi][1][iq3_i] == want_iq3_r2 and
                  dr[bi][0][q4k_i] == want_q4k_dn and dr[bi][1][q4k_i] == want_q4k_dn,
                  f"bucket {bi}: kReachMoeDownDp4a keeps K>512 and moe_down_half=off full-warp fallbacks compiled")
        # Built-archs pruning: building only sm_89 keeps sm_120-only half-warp rules out of the any bucket (bucket 6).
        ada_only, ada_err = generate({"a": MOE_DOWN_HALF, "b": 'sku = "b"\narchitectures = ["8.9"]\n'}, "89-real")
        check(ada_only is not None, "moe_down half-warp table generates with --archs 89-real", ada_err)
        if ada_only:
            ahr = moe_down_half_reach(ada_only)
            check(ahr[6][0][iq3_i] == 0 and ahr[6][1][iq3_i] == 0 and ahr[6][0][q4k_i] == 0 and ahr[6][1][q4k_i] == 0 and
                  ahr[5][1][iq3_i] == (1 << 4),
                  "89-real build keeps sm_120-only half-warp rules out of kArchBucketAny (bucket 6)")
# The bf16 MXFP4 expert passes' tasks (mxfp4_bf16_pass): the first rule whose pass rows and rows an expert averages hold
# a pass; tasks of 32, 64 or 128 rows, 0 the two classes; the defaults have rules (two classes from 896 rows up to 240
# rows an expert, one size by 112 / 160); a table's list can end with the defaults' rules ({ defaults = true }); a table
# that inherits takes its parent's.
BF16_PASS = """
sku = "a"
[rules]
mxfp4_bf16_pass = [
  { rows = [1024, 4096], expert_rows_max = 200, tasks = [32, 128] },
  { expert_rows_max = 80, tasks = 32 },
  { tasks = 64 },
]
"""
text, err = generate({"a": BF16_PASS, "b": INHERITS})
check(text is not None, "a table with mxfp4_bf16_pass rules generates", err)
if text and base:
    bf16_bit = 1 << list(gen.FAMILIES).index("mxfp4_bf16_pass")
    own = [e for e in entries(text, "kMxfp4Bf16Pass") if e.startswith("{0,")]
    check(own == ["{0, 1024, 4096, 200, 0}", f"{{0, 0, {INF}, 80, 32}}", f"{{0, 0, {INF}, {INF}, 64}}"],
          "the GPU's rules: its passes' rows (any: 0 to INF), the rows an expert averages at most, the tasks (0: the two "
          "classes)", own)
    check(entries(text, "kSkus")[0] == f'{{"a", kDevices0, 0, -1, {bf16_bit}u, {NO_FLAGS}, 0}}' and
          entries(text, "kSkus")[1] == f'{{"b", kDevices1, 1, 0, 0u, {NO_FLAGS}, 0}}',
          "the table says it has the family; the one that inherits has none of its own and names its parent",
          entries(text, "kSkus")[:2])
    defaults = ["{-1, 896, %d, 240, 0}" % INF, f"{{-1, 0, {INF}, 112, 32}}", f"{{-1, 0, {INF}, 160, 64}}",
                f"{{-1, 0, {INF}, {INF}, 128}}"]
    check(entries(base, "kMxfp4Bf16Pass") == defaults and "kMxfp4Bf16PassCount = 4;" in base,
          "the defaults: two classes from 896 rows where the experts average up to 240, else one size by 112 / 160",
          entries(base, "kMxfp4Bf16Pass"))
text, err = generate({"a": 'sku = "a"\n[rules]\nmxfp4_bf16_pass = [{ expert_rows_max = 64, tasks = 32 }, '
                           '{ defaults = true }]\n'})
check(text is not None and [e for e in entries(text, "kMxfp4Bf16Pass") if e.startswith("{0,")] ==
      [f"{{0, 0, {INF}, 64, 32}}"] + [e.replace("{-1,", "{0,", 1) for e in entries(base, "kMxfp4Bf16Pass")],
      "a table's own rule before the defaults' ({ defaults = true })", err)
text, err = generate({"a": 'sku = "a"\n[rules]\nmxfp4_bf16_pass = [{ defaults = true }]\n'})
check(text is not None and [e for e in entries(text, "kMxfp4Bf16Pass") if e.startswith("{0,")] ==
      [e.replace("{-1,", "{0,", 1) for e in entries(base, "kMxfp4Bf16Pass")],
      "{ defaults = true } alone: the defaults' rules as the table's own (where the table it inherits has others)", err)
bf16_refusals = {
    "tasks of 16 rows": ("{ tasks = 16 }", "tasks are 32, 64 or 128"),
    "two classes of other sizes": ("{ tasks = [32, 64] }", "tasks are 32, 64 or 128"),
    "tasks as true": ("{ tasks = true }", "tasks are 32, 64 or 128"),
    "a rule without tasks": ("{ expert_rows_max = 80 }, { tasks = 64 }", "names tasks"),
    "a rule with a key it does not take": ("{ tasks = 64, n_max = 64 }", "names tasks"),
    "a round's rows": ("{ rows = [16, 4096], tasks = [32, 128] }, { tasks = 64 }", "17 <= lo <= hi"),
    "rows backwards": ("{ rows = [4096, 1024], tasks = [32, 128] }, { tasks = 64 }", "17 <= lo <= hi"),
    "rows of one number": ("{ rows = [1024], tasks = [32, 128] }, { tasks = 64 }", "17 <= lo <= hi"),
    "no rows an expert": ("{ expert_rows_max = 0, tasks = 32 }, { tasks = 64 }", "1 or more"),
    "rows an expert as a fraction": ("{ expert_rows_max = 80.5, tasks = 32 }, { tasks = 64 }", "1 or more"),
    "no rule for every pass": ("{ expert_rows_max = 80, tasks = 32 }", "end with a rule for every pass"),
    "the defaults before a rule of its own": ("{ defaults = true }, { tasks = 64 }", "ends a GPU's"),
    "a false defaults marker": ("{ defaults = false }", "ends a GPU's"),
    "no rules": ("", "takes a list of rules"),
}
for what, (rules, says) in bf16_refusals.items():
    _, err = generate({"a": f'sku = "a"\n[rules]\nmxfp4_bf16_pass = [{rules}]\n'})
    check(err is not None and says in err, "refused: " + what, err)


def defaults_refused(edit):
    """The generator's refusal of candidates.toml with its text edited (None: generated)."""
    with open(CANDIDATES, encoding="utf-8") as f:
        text = edit(f.read())
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "candidates.toml")
        open(path, "w", encoding="utf-8").write(text)
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                gen.main(["--candidates", path, "--out", os.path.join(d, "out.inc")])
        except SystemExit as e:
            return str(e)
    return None


def bf16_defaults(text, rules):  # candidates.toml with its mxfp4_bf16_pass list replaced
    start = text.index("mxfp4_bf16_pass = [")
    end = text.index("\n]\n", start) + 3
    return text[:start] + rules + text[end:]


err = defaults_refused(lambda t: bf16_defaults(t, ""))
check(err is not None and "the mxfp4_bf16_pass rules take mxfp4_bf16_pass" in err,
      "refused: the defaults without mxfp4_bf16_pass rules", err)
err = defaults_refused(lambda t: bf16_defaults(t, "mxfp4_bf16_pass = [{ defaults = true }]\n"))
check(err is not None and "ends a GPU's" in err, "refused: { defaults = true } in the defaults", err)
# Q8_0 linears' prompt passes on gemm_q8_0_pass's tiles from a table's rows (q8_0_pass): the defaults' 256, a table's
# own, inherited as a family; rows a prompt pass's (17 to 16384), the one key.
text, err = generate({"a": 'sku = "a"\n[rules]\nq8_0_pass = { rows = 288 }\n', "b": INHERITS})
check(text is not None, "a table with a q8_0_pass rule generates", err)
if text and base:
    q8_bit = 1 << list(gen.FAMILIES).index("q8_0_pass")
    check(entries(text, "kQ8_0Pass") == ["{0, 288}", "{-1, 256}"] and "kQ8_0PassCount = 2;" in text,
          "the GPU's rows, then the defaults' 256", entries(text, "kQ8_0Pass"))
    check(entries(text, "kSkus")[0] == f'{{"a", kDevices0, 0, -1, {q8_bit}u, {NO_FLAGS}, 0}}' and
          entries(text, "kSkus")[1] == f'{{"b", kDevices1, 1, 0, 0u, {NO_FLAGS}, 0}}',
          "the table says it has the family; the one that inherits has none of its own", entries(text, "kSkus")[:2])
    check(entries(base, "kQ8_0Pass") == ["{-1, 256}"], "the defaults: passes from 256 rows", entries(base, "kQ8_0Pass"))
q8_0_refusals = {
    "a round's rows": ("{ rows = 16 }", "17 to 16384"),
    "more rows than a pass has": ("{ rows = 16385 }", "17 to 16384"),
    "rows as a fraction": ("{ rows = 256.5 }", "17 to 16384"),
    "rows as true": ("{ rows = true }", "17 to 16384"),
    "no rows": ("{}", "takes { rows = R }"),
    "a key it does not take": ("{ rows = 256, columns = 1024 }", "takes { rows = R }"),
    "a list of rules": ("[{ rows = 256 }]", "takes { rows = R }"),
}
for what, (rule, says) in q8_0_refusals.items():
    _, err = generate({"a": f'sku = "a"\n[rules]\nq8_0_pass = {rule}\n'})
    check(err is not None and says in err, "refused: q8_0_pass " + what, err)
err = defaults_refused(lambda t: t.replace("q8_0_pass = { rows = 256 }\n", ""))
check(err is not None and "the q8_0_pass rules take q8_0_pass" in err, "refused: the defaults without q8_0_pass", err)
with open(CANDIDATES, encoding="utf-8") as f:
    no_original = f.read().replace("[[moe_dp4a]]\ncolumns = 0\nunits = 0\n", "", 1)
with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "candidates.toml")
    open(path, "w", encoding="utf-8").write(no_original)
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            gen.main(["--candidates", path, "--out", os.path.join(d, "out.inc")])
        err = None
    except SystemExit as e:
        err = str(e)
check(err is not None and "the original tiles" in err, "refused: MoE configurations without the original tiles", err)

# blocks_q8_of: a GPU's blocks_q8 list another table's, with lists of types of its own each in place of that table's
# list of the same types, and one naming types that table names in no list before its rules for every other type: the
# tables generate what they generate with the whole list written out.
Q8_BASE = """
sku = "base"
devices = ["GPU Base"]
[rules]
blocks_q8 = [
  { types = ["Q4_1"], rows = [17, 128], bn = 64, qk = 128, bm = 64 },
  { types = ["Q4_1"], bn = 128, qk = 64, bm = 128 },
  { types = ["Q8_0"], rows = [17, 128], bn = 64, qk = 128, bm = 64 },
  { types = ["Q8_0"], bn = 128, qk = 64, bm = 128 },
  { rows = [17, 128], bn = 128, qk = 256, bm = 64 },
  { bn = 128, qk = 64, bm = 128 },
]
"""
Q8_OWN = """
  { types = ["Q8_0"], bn = 128, qk = 256, bm = 64 },
  { types = ["IQ4_XS"], rows = [17, 64], bn = 64, qk = 128, bm = 64 },
  { types = ["IQ4_XS"], bn = 128, qk = 64, bm = 128 },
"""
Q8_WHOLE = """
  { types = ["Q4_1"], rows = [17, 128], bn = 64, qk = 128, bm = 64 },
  { types = ["Q4_1"], bn = 128, qk = 64, bm = 128 },
  { types = ["Q8_0"], bn = 128, qk = 256, bm = 64 },
  { types = ["IQ4_XS"], rows = [17, 64], bn = 64, qk = 128, bm = 64 },
  { types = ["IQ4_XS"], bn = 128, qk = 64, bm = 128 },
  { rows = [17, 128], bn = 128, qk = 256, bm = 64 },
  { bn = 128, qk = 64, bm = 128 },
"""


def q8_of(sku, of, rules, inherit=""):
    return (f'sku = "{sku}"\ndevices = ["GPU {sku}"]\n' + (f'inherit = "{inherit}"\n' if inherit else "") +
            "[rules]\n" + (f'blocks_q8_of = "{of}"\n' if of else "") + f"blocks_q8 = [{rules}]\n")


composed, err = generate({"base": Q8_BASE, "gpu": q8_of("gpu", "base", Q8_OWN)})
check(composed is not None, "a table whose blocks_q8 is another table's with lists of its own generates", err)
whole, err = generate({"base": Q8_BASE, "gpu": q8_of("gpu", "", Q8_WHOLE)})
check(composed is not None and composed == whole,
      "blocks_q8_of: the other table's lists, this table's in their place and before the rules for every other type",
      composed and whole and [e for e in entries(composed, "kBlocksQ8") if e not in entries(whole, "kBlocksQ8")])
# ... of a table that inherits its list, through it to the table it inherits, and through another blocks_q8_of
inherits = 'sku = "mid"\ndevices = ["GPU Mid"]\ninherit = "base"\n'
composed, err = generate({"base": Q8_BASE, "mid": inherits, "gpu": q8_of("gpu", "mid", Q8_OWN)})
whole, _ = generate({"base": Q8_BASE, "mid": inherits, "gpu": q8_of("gpu", "", Q8_WHOLE)})
check(composed is not None and composed == whole, "blocks_q8_of a table that inherits its blocks_q8", err)
twice = q8_of("mid", "base", '{ types = ["Q4_1"], bn = 128, qk = 256, bm = 64 },')
composed, err = generate({"base": Q8_BASE, "mid": twice, "gpu": q8_of("gpu", "mid", Q8_OWN)})
whole, _ = generate({"base": Q8_BASE, "mid": twice, "gpu": q8_of("gpu", "", Q8_WHOLE.replace(
    '{ types = ["Q4_1"], rows = [17, 128], bn = 64, qk = 128, bm = 64 },\n  { types = ["Q4_1"], bn = 128, qk = 64, bm = 128 },',
    '{ types = ["Q4_1"], bn = 128, qk = 256, bm = 64 },'))})
check(composed is not None and composed == whole, "blocks_q8_of a table whose own list is another's composed", err)
for what, tables, says in (
        ("blocks_q8_of an unknown table", {"gpu": q8_of("gpu", "nowhere", Q8_OWN)}, "another table's sku"),
        ("blocks_q8_of its own table", {"gpu": q8_of("gpu", "gpu", Q8_OWN)}, "another table's sku"),
        ("blocks_q8_of without rules of its own", {"base": Q8_BASE,
                                                   "gpu": 'sku = "gpu"\n[rules]\nblocks_q8_of = "base"\n'},
         "takes blocks_q8 rules of this table's own"),
        ("tables whose blocks_q8_of go round", {"one": q8_of("one", "two", Q8_OWN), "two": q8_of("two", "one", Q8_OWN)},
         "goes round"),
        ("a list of types given twice", {"base": Q8_BASE, "gpu": q8_of("gpu", "base", Q8_OWN + Q8_OWN)},
         "each list of types once"),
        ("a list naming a type another list of the other table's names",
         {"base": Q8_BASE, "gpu": q8_of("gpu", "base", '{ types = ["Q8_0", "Q4_1"], bn = 128, qk = 256, bm = 64 },')},
         "a type is named once")):
    _, err = generate(tables)
    check(err is not None and says in err, "refused: " + what, err)

MOE_REST = "{ columns = 0, units = 0 }"
refusals = {
    "a MoE rule for every type in a configuration the other types do not compile": (
        "[rules]\nmoe_gate_up = [{ columns = 2, units = 1 }]\n", "beside the original tiles"),
    "a MoE configuration for a type that compiles the original tiles alone": (
        f'[rules]\nmoe_gate_up = [{{ types = ["Q4_0"], columns = 2, units = 1 }}, {MOE_REST}]\n',
        "beside the original tiles"),
    "a MoE configuration that is not compiled": (
        f'[rules]\nmoe_gate_up = [{{ types = ["IQ2_S"], columns = 8, units = 1 }}, {MOE_REST}]\n',
        "compiled moe_dp4a configuration"),
    "MoE rules of a type that leave it rows to another list": (
        f'[rules]\nmoe_gate_up = [{{ types = ["IQ2_S"], rows = [1, 4], columns = 2, units = 1 }}, {MOE_REST}]\n',
        "end with a rule for the rest"),
    "MoE rules without the rule for every type": (
        '[rules]\nmoe_gate_up = [{ types = ["IQ2_S"], columns = 2, units = 1 }]\n', "end with a rule for the rest"),
    "a MoE rule naming a type after the rules for every type": (
        f'[rules]\nmoe_gate_up = [{MOE_REST}, {{ types = ["IQ2_S"], columns = 2, units = 1 }}]\n',
        "come before the others"),
    "a type in two lists of MoE rules": (
        f'[rules]\nmoe_gate_up = [{{ types = ["IQ2_S"], columns = 2, units = 1 }}, '
        f'{{ types = ["IQ2_S", "IQ2_XS"], columns = 1, units = 1 }}, {MOE_REST}]\n', "a type is named once"),
    "a MoE rule with a key it does not take": (
        "[rules]\nmoe_gate_up = [{ columns = 0, units = 0, n_max = 64 }]\n", "maybe rows, and columns and units"),
    "half in moe_gate_up": (
        f'[rules]\nmoe_gate_up = [{{ types = ["IQ3_XXS"], half = 4 }}, {MOE_REST}]\n', "only valid in moe_down"),
    "k_max in moe_gate_up": (
        f'[rules]\nmoe_gate_up = [{{ types = ["IQ3_XXS"], k_max = 512, columns = 1, units = 1 }}, {MOE_REST}]\n',
        "maybe rows, and columns and units"),
    "moe_down half on unsupported Q2_K": (
        f'[rules]\nmoe_down = [{{ types = ["Q2_K"], half = 2 }}, {{ types = ["Q2_K"], columns = 0, units = 0 }}, {MOE_REST}]\n',
        "support k_moe_blocks_q8_dp4a_half"),
    "moe_down half on unsupported Q3_K": (
        f'[rules]\nmoe_down = [{{ types = ["Q3_K"], half = 4 }}, {{ types = ["Q3_K"], columns = 0, units = 0 }}, {MOE_REST}]\n',
        "support k_moe_blocks_q8_dp4a_half"),
    "moe_down half on unsupported Q5_K": (
        f'[rules]\nmoe_down = [{{ types = ["Q5_K"], half = 1 }}, {{ types = ["Q5_K"], columns = 0, units = 0 }}, {MOE_REST}]\n',
        "support k_moe_blocks_q8_dp4a_half"),
    "moe_down half on unsupported Q6_K": (
        f'[rules]\nmoe_down = [{{ types = ["Q6_K"], half = 2 }}, {{ types = ["Q6_K"], columns = 0, units = 0 }}, {MOE_REST}]\n',
        "support k_moe_blocks_q8_dp4a_half"),
    "moe_down half on unsupported Q4_1": (
        f'[rules]\nmoe_down = [{{ types = ["Q4_1"], half = 2 }}, {{ types = ["Q4_1"], columns = 0, units = 0 }}, {MOE_REST}]\n',
        "support k_moe_blocks_q8_dp4a_half"),
    "moe_down half on unsupported Q5_1": (
        f'[rules]\nmoe_down = [{{ types = ["Q5_1"], half = 2 }}, {{ types = ["Q5_1"], columns = 0, units = 0 }}, {MOE_REST}]\n',
        "support k_moe_blocks_q8_dp4a_half"),
    "moe_down half on unsupported IQ4_XS": (
        f'[rules]\nmoe_down = [{{ types = ["IQ4_XS"], half = 4 }}, {{ types = ["IQ4_XS"], columns = 0, units = 0 }}, {MOE_REST}]\n',
        "support k_moe_blocks_q8_dp4a_half"),
    "moe_down half on untyped rule": (
        f"[rules]\nmoe_down = [{{ half = 2 }}, {MOE_REST}]\n", "support k_moe_blocks_q8_dp4a_half"),
    "moe_down half combined with columns and units": (
        f'[rules]\nmoe_down = [{{ types = ["IQ3_XXS"], half = 4, columns = 4, units = 1 }}, '
        f'{{ types = ["IQ3_XXS"], columns = 4, units = 1 }}, {MOE_REST}]\n', "not both"),
    "moe_down half with invalid value 3": (
        f'[rules]\nmoe_down = [{{ types = ["IQ3_XXS"], half = 3 }}, {{ types = ["IQ3_XXS"], columns = 0, units = 0 }}, {MOE_REST}]\n',
        "takes 1, 2 or 4"),
    "moe_down half with invalid value 0": (
        f'[rules]\nmoe_down = [{{ types = ["IQ3_XXS"], half = 0 }}, {{ types = ["IQ3_XXS"], columns = 0, units = 0 }}, {MOE_REST}]\n',
        "takes 1, 2 or 4"),
    "moe_down half with boolean true": (
        f'[rules]\nmoe_down = [{{ types = ["IQ3_XXS"], half = true }}, {{ types = ["IQ3_XXS"], columns = 0, units = 0 }}, {MOE_REST}]\n',
        "takes 1, 2 or 4"),
    "moe_down half with k_max above 512": (
        f'[rules]\nmoe_down = [{{ types = ["IQ3_XXS"], k_max = 513, half = 4 }}, '
        f'{{ types = ["IQ3_XXS"], columns = 0, units = 0 }}, {MOE_REST}]\n', "require k_max within 1..512"),
    "moe_down half with k_max 0": (
        f'[rules]\nmoe_down = [{{ types = ["IQ3_XXS"], k_max = 0, half = 4 }}, '
        f'{{ types = ["IQ3_XXS"], columns = 0, units = 0 }}, {MOE_REST}]\n', "require k_max within 1..512"),
    "moe_down full-warp with k_max 0": (
        f'[rules]\nmoe_down = [{{ types = ["IQ3_XXS"], k_max = 0, columns = 4, units = 1 }}, '
        f'{{ types = ["IQ3_XXS"], columns = 0, units = 0 }}, {MOE_REST}]\n', "k_max must be an integer"),
    "moe_down group ending with half rule (no full-warp catch-all)": (
        f'[rules]\nmoe_down = [{{ types = ["IQ3_XXS"], half = 4 }}, {MOE_REST}]\n', "end with a rule for the rest"),
    "moe_down group ending with k_max-bounded full-warp rule": (
        f'[rules]\nmoe_down = [{{ types = ["IQ3_XXS"], k_max = 512, columns = 4, units = 1 }}, {MOE_REST}]\n',
        "end with a rule for the rest"),
    "moe_down Q4_0 non-original full-warp fallback after half": (
        f'[rules]\nmoe_down = [{{ types = ["Q4_0"], half = 4 }}, {{ types = ["Q4_0"], columns = 4, units = 1 }}, {MOE_REST}]\n',
        "beside the original tiles"),
    "moe_down rule missing both half and columns/units": (
        f'[rules]\nmoe_down = [{{ types = ["IQ3_XXS"], k_max = 512 }}, {{ types = ["IQ3_XXS"], columns = 0, units = 0 }}, {MOE_REST}]\n',
        "names columns and units, or half"),
    "host-copy edges wider than the host copies": (PLACEMENT.replace("edge_host = 2", "edge_host = 7"), "invalid strata_placement"),
    "two placements for one strata layout": (PLACEMENT + PLACEMENT, "duplicate strata_placement"),
    "a placement key it does not take": (PLACEMENT + "scan_halves = true\n", "strata_placement takes"),
    "round defaults before an exception": (f"[rules]\nblocks_round = [{{ defaults = true }}, {override}]\n", "must end"),
    "a false default marker": ("[rules]\nblocks_round = [{ defaults = false }]\n", "must end"),
    "split-KV configuration with too many partitions": (FLASH_SPLIT.replace("splits = 7", "splits = 9"), "not compiled"),
    "split-KV configuration with overlapping shape": (FLASH_SPLIT + FLASH_SPLIT, "overlapping flash_gqa_split"),
    "a relative attention block the option does not name": (
        REL_FLASH_BLOCK.replace("attn_gqa_block = 0", "attn_gqa_block = 2"), "attn_gqa_block 0 or 1"),
    "a relative attention block with a band of rows": (
        REL_FLASH_BLOCK + "rows = [17, 2147483647]\n", "rel_flash_block takes nh, nkv, hd, kv, attn_gqa_block"),
    "a relative attention block for a head shape without its kernels": (
        REL_FLASH_BLOCK.replace("nkv = 8", "nkv = 6"), "rel_flash_block takes the grouped kernel's shapes"),
    "two relative attention blocks for one shape and cache dtype": (
        REL_FLASH_BLOCK + REL_FLASH_BLOCK.replace("attn_gqa_block = 0", "attn_gqa_block = 1"),
        "duplicate rel_flash_block"),
    "a relative attention block without its cache dtype": (
        REL_FLASH_BLOCK.replace('kv = "binary16"\n', ""),
        "rel_flash_block takes nh, nkv, hd, kv, attn_gqa_block"),
    "pdl that is not true or false": ('pdl = "yes"\n', "pdl takes true or false"),
    "skinny_l1 that is not true or false": ("skinny_l1 = 1\n", "skinny_l1 takes true or false"),
    "moe_bf16_k64 that is not true or false": ('moe_bf16_k64 = "yes"\n', "moe_bf16_k64 takes true or false"),
    "moe_q8_l1 that is not true or false": ("moe_q8_l1 = 1\n", "moe_q8_l1 takes true or false"),
    "a bf16 rule's skinny_l1 that is not true or false": (
        "[rules]\nbf16 = [{ rows = [1, 16], nt = 1, warps = 16, unroll = 8, skinny_l1 = 1 }]\n",
        "skinny_l1 takes true or false"),
    "skinny_l1 on an NVFP4 rule": (
        '[[gemm]]\nformat = "nvfp4"\nn = 1024\nk = 1024\n'
        "rules = [{ rows = [1, 16], span = 128, chunks = 4, nt = 1, warps = 4, unroll = 4, skinny_l1 = true }]\n",
        "is a bf16 rule's"),
    "a bf16 rule with a key it does not take": (
        "[rules]\nbf16 = [{ rows = [1, 16], nt = 1, warps = 16, unroll = 8, n_mx = 4096 }]\n",
        "a bf16 rule takes rows"),
    "a bf16 rule's box of no shapes": (
        "[rules]\nbf16 = [{ rows = [1, 16], n_min = 4096, n_max = 4096, nt = 1, warps = 16, unroll = 8 }, "
        "{ rows = [1, 16], nt = 1, warps = 16, unroll = 8 }]\n", "n_min < n_max"),
    "a bf16 rule's box after the rule for every shape at its rows": (
        "[rules]\nbf16 = [{ rows = [1, 16], nt = 1, warps = 16, unroll = 8 }, "
        "{ rows = [5, 8], k_min = 8192, nt = 1, warps = 16, unroll = 4 }]\n", "comes before the rule for every shape"),
    "bf16 rules that leave rows to boxes alone": (
        "[rules]\nbf16 = [{ rows = [1, 16], k_max = 8192, nt = 1, warps = 16, unroll = 8 }]\n",
        "without a box of shapes cover rows 1..16 once"),
    "nvfp4_planes_kib that is not KiB": ('nvfp4_planes_kib = true\n', "nvfp4_planes_kib takes KiB"),
    "nvfp4_planes_kib past a page's half": ('nvfp4_planes_kib = 1025\n', "nvfp4_planes_kib takes KiB"),
    "w4a4_tma_rows within a round's rows": ('w4a4_tma_rows = 16\n', "w4a4_tma_rows takes a prompt pass's rows"),
    "w4a4_tma_rows that is not rows": ('w4a4_tma_rows = true\n', "w4a4_tma_rows takes a prompt pass's rows"),
    "i8_row_tma without its columns": ('[[i8_row_tma]]\nrows = 1024\nk_min = 512\n', "[[i8_row_tma]] takes"),
    "i8_row_tma within a round's rows": ('[[i8_row_tma]]\nrows = 8\nn_min = 0\nk_min = 0\n', "[[i8_row_tma]] takes"),
    "i8_row_tma as one table": ('[i8_row_tma]\nrows = 1024\nn_min = 0\nk_min = 0\n', "[[i8_row_tma]] takes"),
    "i8_row_tma past four rules": ("[[i8_row_tma]]\nrows = 1024\nn_min = 0\nk_min = 0\n" * 5, "[[i8_row_tma]] takes"),
    "prefetch_experts that is no count": ('prefetch_experts = "all"\n', "prefetch_experts takes a count"),
    "prefetch_experts past every bank": ('prefetch_experts = 257\n', "prefetch_experts takes a count"),
    "ahead_blocks that is no count": ('ahead_blocks = 1.5\n', "ahead_blocks takes a count"),
    "ahead_blocks past the blocks a launch asks from": ('ahead_blocks = 65\n', "ahead_blocks takes a count"),
    "gdn_ahead_blocks that is no count": ('gdn_ahead_blocks = true\n', "gdn_ahead_blocks takes a count"),
    "gdn_ahead_blocks past the blocks a launch asks from": ('gdn_ahead_blocks = 65\n',
                                                            "gdn_ahead_blocks takes a count"),
    "mixer_ahead_blocks that is no count": ('mixer_ahead_blocks = true\n', "mixer_ahead_blocks takes a count"),
    "mixer_ahead_blocks past the blocks a launch asks from": ('mixer_ahead_blocks = 65\n',
                                                              "mixer_ahead_blocks takes a count"),
    "loop_gate_two that is no count": ('loop_gate_two = "rows"\n', "loop_gate_two takes a count"),
    "loop_gate_four past the rows of three controllers": ('loop_gate_four = 193\n', "loop_gate_four takes a count"),
    "loop_gate_four under loop_gate_two": ('loop_gate_two = 12\nloop_gate_four = 8\n',
                                           "loop_gate_four takes no less than loop_gate_two"),
    "guess_experts that is no count": ('guess_experts = true\n', "guess_experts takes a count"),
    "attn_round_far that is no count": ('attn_round_far = true\n', "attn_round_far takes a count"),
    "attn_round_far below none": ('attn_round_far = -1\n', "attn_round_far takes a count"),
    "attn_round_far past any context's tiles": (f'attn_round_far = {(1 << 20) + 1}\n', "attn_round_far takes a count"),
    "attn_far_pairs that is no count": ('attn_far_pairs = "2^20"\n', "attn_far_pairs takes a count"),
    "attn_far_pairs past a pass's pairs": (f'attn_far_pairs = {(1 << 30) + 1}\n', "attn_far_pairs takes a count"),
    "blocks_round_wide that is a count": ('blocks_round_wide = 32\n', "blocks_round_wide takes true or false"),
    "selector_pairs that is a count": ('selector_pairs = 1\n', "selector_pairs takes true or false"),
    "select_loads16 that is a count": ('select_loads16 = 16\n', "select_loads16 takes true or false"),
    "head_screen that is a count": ('head_screen = 1\n', "head_screen takes true or false"),
    "scatter_ahead that is a count": ('scatter_ahead = 1\n', "scatter_ahead takes true or false"),
    "rel_round_wide_least past a row's blocks": ('rel_round_wide_least = 65\n', "rel_round_wide_least takes a count"),
    "round_sandwich_q8 that is no count": ('round_sandwich_q8 = true\n', "round_sandwich_q8 takes a count"),
    "round_sandwich_q8 past a row's values": ('round_sandwich_q8 = 8193\n', "round_sandwich_q8 takes a count"),
    "hc_down_slices that is no count": ('hc_down_slices = true\n', "hc_down_slices takes a count"),
    "hc_up_rows4 past a round's rows": ('hc_up_rows4 = 17\n', "hc_up_rows4 takes a count"),
    "side_ahead that is a count": ('side_ahead = 1\n', "side_ahead takes true or false"),
    "context_beside that is a count": ('context_beside = 1\n', "context_beside takes true or false"),
    "bf16_rows rules that leave rows uncovered": (
        "[rules]\nbf16_rows = [{ rows = [17, 48], nt = 2, chunks = 16, unroll = 4, parts = 3 }]\n",
        "cover rows 17..64 once"),
    "an architecture that is no compute capability": ('architectures = ["sm_89"]\n', "compute capabilities like"),
    "a family that leaves rows uncovered": ("[rules]\nblocks_round = [{ rows = [1, 1], columns = 1, ahead = 2 }]\n",
                                            "takes 2 rows"),
    "a staged configuration that is not compiled": (
        "[rules]\nblocks_round = [{ rows = [2, 2], columns = 1, ahead = 0, staged = 1 }]\n", "is not compiled"),
    "half of a family": ("[rules]\nnvfp4_k128 = { span = 128, chunks = 4, nt = 1, warps = 4, unroll = 4 }\n",
                         "take nvfp4_k128, nvfp4_k64"),
    "an NVFP4 family rule naming a split configuration": (
        "[rules]\nnvfp4_k128 = { span = 128, chunks = 4, nt = 1, warps = 4, unroll = 4, bn = 64, cw = 4, stages = 4, "
        "split = 1 }\nnvfp4_k64 = { span = 64, chunks = 4, nt = 1, warps = 4, unroll = 4 }\n",
        "names no split configuration"),
    "a split rule past the scratch's counters": (
        '[[gemm]]\nformat = "nvfp4"\nn = 202048\nk = 6656\nrules = [\n  { rows = [1, 16], span = 128, chunks = 4, nt = 1, '
        "warps = 4, unroll = 4, bn = 64, cw = 4, stages = 4, split = 1 },\n]\n",
        "a split configuration takes at most 4608"),
    "a family that does not exist": ("[rules]\nblocks_rounds = []\n", "unknown rules"),
    "a configuration that is not compiled": ("[rules]\nblocks = [{ rows = [1, 16], nt = 3, nw = 1, kw = 1 }]\n",
                                             "compiled configuration"),
    "a K partition per shape broken": ("[rules]\nblocks_q8_runs = [{ runs = 1 }, { n_max = 5120, runs = 2 }]\n",
                                       "rising n_max"),
    "blocks_decode_once with an unsupported type": (
        '[[blocks_decode_once]]\ntypes = ["Q2_K"]\nn = 5120\nk = 17408\nmin_rows = 512\n', "non-empty subset"),
    "blocks_decode_once with min_rows below 17": (
        '[[blocks_decode_once]]\ntypes = ["IQ3_XXS"]\nmin_rows = 16\n', "min_rows must be an int"),
    "blocks_decode_once with k not divisible by 256": (
        '[[blocks_decode_once]]\ntypes = ["IQ3_XXS"]\nk = 320\nmin_rows = 512\n', "multiple of 256"),
    "blocks_decode_once duplicate rule": (
        '[[blocks_decode_once]]\ntypes = ["IQ3_XXS"]\nn = 5120\nk = 17408\nmin_rows = 512\n'
        '[[blocks_decode_once]]\ntypes = ["IQ3_XXS"]\nn = 5120\nk = 17408\nmin_rows = 640\n',
        "duplicate blocks_decode_once"),
}
for what, (rules, says) in refusals.items():
    _, err = generate({"a": 'sku = "a"\n' + rules})
    check(err is not None and says in err, "refused: " + what, err)

# Per-GPU [[blocks_decode_once]] crossovers emit cleanly and default to empty for other GPUs.
DO_TABLE = """
sku = "a"
[[blocks_decode_once]]
types = ["IQ3_XXS", "IQ3_S"]
n = 34816
k = 5120
min_rows = 512
[[blocks_decode_once]]
types = ["IQ2_S"]
min_rows = 640
"""
do_text, do_err = generate({"a": DO_TABLE})
check(do_text is not None, "a table with blocks_decode_once rules generates", do_err)
if do_text:
    check(entries(do_text, "kBlocksDecodeOnce") == [
              "{0, FLYX_DT_GGML_IQ3_XXS, 34816, 5120, 512}",
              "{0, FLYX_DT_GGML_IQ3_S, 34816, 5120, 512}",
              "{0, FLYX_DT_GGML_IQ2_S, 0, 0, 640}",
          ], "blocks_decode_once emits per-type exact/wildcard shape rules", entries(do_text, "kBlocksDecodeOnce"))
    check("kBlocksDecodeOnceCount = 3;" in do_text, "blocks_decode_once count matches")
empty_do, _ = generate({"a": 'sku = "a"\n'})
check(empty_do is not None and "kBlocksDecodeOnceCount = 0;" in empty_do,
      "table without blocks_decode_once emits 0 rules")
_, err = generate({"a": 'sku = "a"\ninherit = "b"\n', "b": 'sku = "b"\ninherit = "a"\n'})
check(err is not None and "goes round" in err, "refused: tables that inherit each other", err)
_, err = generate({"a": 'sku = "a"\n', "b": 'sku = "a"\n'})
check(err is not None and "two tables" in err, "refused: two tables of one sku", err)
_, err = generate({"a": 'sku = "a"\narchitectures = ["8.9"]\n', "b": 'sku = "b"\narchitectures = ["8.9"]\n'})
check(err is not None and "already serves" in err, "refused: two tables of one architecture", err)
_, err = generate({"a": 'sku = "a"\ndevices = ["GPU A"]\n', "b": 'sku = "b"\ndevices = ["GPU B", "GPU A"]\n'})
check(err is not None and "already named" in err, "refused: two tables of one device name", err)

# The committed tables: they generate, each is variants/sm<cc>/tables/<sku>.toml, and each CUDA device name it gives
# picks it (kSkus, in the generator's order of the paths) and no other table.
committed = sorted(glob.glob(os.path.join(ROOT, "backends/cuda/variants/*/tables/*.toml")))
with tempfile.TemporaryDirectory() as d:
    out = os.path.join(d, "gemm_tables.inc")
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            gen.main(["--candidates", CANDIDATES, "--out", out] + committed)
        text, err = open(out, encoding="utf-8").read(), None
    except SystemExit as e:
        text, err = None, str(e)
check(text is not None, f"the {len(committed)} committed tables generate", err)
if text is not None:
    floats = split_floats(text)
    skus = [re.match(r'\{"([^"]+)", kDevices(\d+), (\d+),', e) for e in entries(text, "kSkus")]
    raw_tables = {}
    for p in committed:
        with open(p, "rb") as f:
            t = tomllib.load(f)
        raw_tables[t["sku"]] = t
    expected_floats = []
    for match in skus:
        assert match is not None
        seen, most, cur = set(), 0, match.group(1)
        while cur:
            tbl = raw_tables[cur]
            for g in tbl.get("gemm", ()):
                if g.get("format") != "nvfp4":
                    continue
                shape = (g["n"], g["k"])
                if shape in seen:
                    continue
                if shape[1] % 256 == 0:
                    for r in g["rules"]:
                        if r.get("split", 0):
                            most = max(most, gen.nvfp4_split_floats(shape[0], r["rows"][1], gen.fp4_key(r)))
                seen.add(shape)
            cur = tbl.get("inherit")
        expected_floats.append(most)
    check(len(floats) == len(committed) and floats == expected_floats,
          "kNvfp4SplitFloats matches each committed table's max split rule (chunks x ceil(N/bn) x bn x 8|16)",
          (floats, expected_floats))
    sid = next(i for i, match in enumerate(skus) if match and match.group(1) == "rtx5070ti")
    check([r for r in entries(text, "kAttentionRows") if r.startswith(f"{{{sid},")] == [
              f"{{{sid}, 1, 4, 8, 1, 2, 8, 1, 1, 0}}", f"{{{sid}, 5, 6, 6, 2, 2, 6, 1, 1, 0}}",
              f"{{{sid}, 7, 8, 8, 2, 2, 8, 1, 1, 0}}", f"{{{sid}, 9, 12, 6, 2, 2, 6, 1, 1, 0}}",
              f"{{{sid}, 13, 16, 8, 2, 2, 8, 1, 1, 0}}",
              f"{{{sid}, 1, 4, 8, 1, 2, 8, 2, 1, 256}}", f"{{{sid}, 5, 6, 6, 2, 2, 6, 2, 1, 256}}",
              f"{{{sid}, 7, 8, 8, 2, 2, 8, 2, 1, 256}}", f"{{{sid}, 9, 12, 6, 2, 2, 6, 2, 1, 256}}",
              f"{{{sid}, 13, 16, 8, 2, 2, 8, 2, 1, 256}}",
              f"{{{sid}, 5, 6, 6, 2, 2, 6, 1, 2, 128}}",
              f"{{{sid}, 5, 6, 6, 2, 2, 6, 2, 2, 128}}", f"{{{sid}, 7, 16, 8, 2, 2, 8, 2, 2, 128}}",
          ] and [r for r in entries(text, "kRoundSplitsRules") if r.startswith(f"{{{sid},")] == [
              f"{{{sid}, 32, 2, 128, 70}}", f"{{{sid}, 16, 2, 256, 70}}",
          ], "RTX 5070 Ti emits its measured FP8/NVFP4 WR=1/WR=2 decode ranges and 70-split Muse/Qwen4 rules")
    check(entries(text, "kBlocksRoundWide")[0].split(", ")[sid] == "32" and
          entries(text, "kGdnAheadBlocks")[0].split(", ")[sid] == "8" and
          entries(text, "kMixerAheadBlocks")[0].split(", ")[sid] == "4" and
          entries(text, "kHeadScreen")[0].split(", ")[sid] == "1" and
          entries(text, "kScatterAhead")[0].split(", ")[sid] == "1" and
          entries(text, "kSideAhead")[0].split(", ")[sid] == "1" and
          entries(text, "kContextBeside")[0].split(", ")[sid] == "1" and
          entries(text, "kHcDownSlices")[0].split(", ")[sid] == "0" and
          entries(text, "kHcUpRows4")[0].split(", ")[sid] == "0" and
          entries(text, "kMoeGuUnits2")[0].split(", ")[sid] == "0" and
          entries(text, "kSelectLoads16")[0].split(", ")[sid] == "0",
          "RTX 5070 Ti emits its measured GPU-only decode switches and leaves omitted switches off")
    committed_half = moe_down_half_reach(text)
    sm120_b, any_b = gen.ARCH_BUCKETS.index(120), gen.ARCH_BUCKETS.index(0)
    for dt, want_r1, want_r2 in (("Q4_K", 1 << 1, (1 << 2) | (1 << 4)),
                                 ("IQ3_XXS", 1 << 1, (1 << 2) | (1 << 4)),
                                 ("IQ3_S", 1 << 1, (1 << 2) | (1 << 4)),
                                 ("IQ2_XXS", 1 << 2, 1 << 4),
                                 ("IQ2_XS", 1 << 2, 1 << 4),
                                 ("IQ2_S", 1 << 2, 1 << 4)):
        di = gen.GGML_TYPES.index(dt)
        check(committed_half[sm120_b][0][di] == want_r1 and committed_half[sm120_b][1][di] == want_r2 and
              committed_half[any_b][0][di] == want_r1 and committed_half[any_b][1][di] == want_r2 and
              all(committed_half[bi][0][di] == 0 and committed_half[bi][1][di] == 0
                  for bi in range(len(gen.ARCH_BUCKETS)) if bi not in (sm120_b, any_b)),
              f"RTX 5070 Ti moe_down half reachability for {dt} stays scoped to sm_120 and any buckets")
    s90 = next(i for i, match in enumerate(skus) if match and match.group(1) == "rtx5090")
    check([r for r in entries(text, "kAttentionRows") if r.startswith(f"{{{s90},")] == [
              f"{{{s90}, 1, 4, 8, 0, 3, 8, 1, 1, 0}}", f"{{{s90}, 5, 8, 6, 2, 2, 8, 1, 1, 0}}",
              f"{{{s90}, 9, 12, 6, 2, 2, 6, 1, 1, 0}}", f"{{{s90}, 13, 16, 6, 2, 2, 8, 1, 1, 0}}",
          ] and [r for r in entries(text, "kRoundSplitsRules") if r.startswith(f"{{{s90},")] == [
              f"{{{s90}, 24, 4, 256, 85}}",
          ], "RTX 5090 emits its measured FP8 round launches and Qwen3.8's 85 key splits")
    # The prompt-pass rules name the shapes they were measured on whole (prefill_shapes.h compares every field): the
    # lookups below are the header's, on the committed table's rows.
    def rel_flash_heads(sku, nh, nkv, hd, fp8, d_rel, rel_extent, window, rows):
        return any(r[:8] == [sku, nh, nkv, hd, int(fp8), d_rel, rel_extent, window] and r[8] <= rows <= r[9]
                   for r in (list(map(int, e.strip("{}").split(","))) for e in entries(text, "kRelFlashHeads")))

    def route_pass_rows_a_block(sku, experts, k, bf16, rows):
        for e in entries(text, "kRoutePass"):
            r = list(map(int, e.strip("{}").split(",")))
            if r[:4] == [sku, experts, k, int(bf16)] and r[4] <= rows <= r[5]:
                return r[6]
        return 0

    for window, rows in ((1024, 17), (1024, 561), (1024, 1 << 20), (0, 17), (0, 128), (0, 257), (0, 1 << 20)):
        check(rel_flash_heads(sid, 24, 8, 128, True, 16, 1024, window, rows),
              f"RTX 5070 Ti: FP8 cache, d_rel 16, rel_extent 1024, window {window}, {rows} rows takes a block a head")
    for what, shape in (("a binary16 cache", (False, 16, 1024, 1024)), ("d_rel 32", (True, 32, 1024, 1024)),
                        ("d_rel 8", (True, 8, 1024, 0)), ("window 512", (True, 16, 1024, 512)),
                        ("window 2048", (True, 16, 1024, 2048)), ("window 1023", (True, 16, 1024, 1023)),
                        ("a binary16 full context", (False, 16, 1024, 0)),
                        ("rel_extent 4096, window 1024", (True, 16, 4096, 1024)),
                        ("rel_extent 4096, full context", (True, 16, 4096, 0)),
                        ("rel_extent 512, window 1024", (True, 16, 512, 1024)),
                        ("rel_extent 512, full context", (True, 16, 512, 0)),
                        ("rel_extent 0", (True, 16, 0, 0))):
        check(not rel_flash_heads(sid, 24, 8, 128, *shape, 1024), f"RTX 5070 Ti: {what} keeps the grouped kernel")
    check(not rel_flash_heads(sid, 24, 8, 128, True, 16, 1024, 0, 200)
          and not rel_flash_heads(sid, 24, 8, 128, True, 16, 1024, 0, 129)
          and not rel_flash_heads(sid, 24, 8, 128, True, 16, 1024, 0, 256),
          "RTX 5070 Ti: full-context passes of 129-256 rows keep the grouped kernel")
    check(not rel_flash_heads(sid - 1 if sid else sid + 1, 24, 8, 128, True, 16, 1024, 1024, 1024),
          "another GPU's table: no relative attention rule")
    check([route_pass_rows_a_block(sid, 128, 2304, True, n) for n in (561, 1120, 1121, 1680, 1681, 2240, 2241, 1 << 20)]
          == [16, 16, 24, 24, 16, 16, 24, 24], "RTX 5070 Ti: the bf16 router's measured rows a block")
    check(all(route_pass_rows_a_block(sid, 128, 2304, False, n) == 0 for n in (561, 1121, 1681, 2241, 16384)),
          "RTX 5070 Ti: float32 router weights keep the kernel's own cuts")
    check(route_pass_rows_a_block(sid, 128, 2048, True, 1024) == 0 and route_pass_rows_a_block(sid, 64, 2304, True, 1024) == 0,
          "RTX 5070 Ti: another router shape keeps the kernel's own cuts")
    check([r for r in entries(text, "kFlashGqaSplit") if r.startswith(f"{{{sid},")] == [
              f"{{{sid}, 24, 4, 256, 6144, 17, 736, 7}}",
              f"{{{sid}, 24, 4, 256, 6144, 737, 1048576, 2}}",
          ], "RTX 5070 Ti emits the two measured FP8 split-KV prefill bands")
    check([r for r in entries(text, "kGdnRules") if r.startswith(f"{{{sid},")] == [
              f"{{{sid}, 3, 28, 2, 12, 2}}",
          ], "RTX 5070 Ti emits its measured GPU-scoped [gdn] thresholds")
    check([r for r in entries(text, "kGdnRoundRules") if r.startswith(f"{{{sid},")] == [
              f"{{{sid}, 32, 8}}",
          ], "RTX 5070 Ti emits its measured nv=32 [[gdn_round]] override")
    sid_5090 = next(i for i, match in enumerate(skus) if match and match.group(1) == "rtx5090")
    check([r for r in entries(text, "kGdnRules") if r.startswith(f"{{{sid_5090},")] == [],
          "non-target SKU (RTX 5090) emits zero [gdn] override rules")
    check([r for r in entries(text, "kGdnRoundRules") if r.startswith(f"{{{sid_5090},")] == [],
          "non-target SKU (RTX 5090) emits zero [[gdn_round]] override rules")
    do_all = entries(text, "kBlocksDecodeOnce")
    do_5070 = [r for r in do_all if r.startswith(f"{{{sid},")]
    check(len(do_5070) == 93, "RTX 5070 Ti emits its 93 measured decode-once shape rules", len(do_5070))
    do_owners = sorted({int(r[1:r.index(",")]) for r in do_all})
    do_measured = [i for i, match in enumerate(skus) if raw_tables[match.group(1)].get("blocks_decode_once")]
    check(do_owners == do_measured, "decode-once rules come only from the GPUs whose own table measured some",
          (do_owners, do_measured))
    check(not any(r.startswith((f"{{{sid}, FLYX_DT_GGML_IQ2_XS, 34816, 5120,", f"{{{sid}, FLYX_DT_GGML_IQ1_M, 34816, 5120,"))
                  for r in do_5070),
          "RTX 5070 Ti has no decode-once rule for IQ2_XS or IQ1_M at 34816 x 5120 (not measured)")
    check(f"{{{sid}, FLYX_DT_GGML_IQ3_XXS, 34816, 5120, 385}}" in do_5070 and
          f"{{{sid}, FLYX_DT_GGML_IQ3_XXS, 5120, 17408, 513}}" in do_5070 and
          f"{{{sid}, FLYX_DT_GGML_IQ3_S, 39936, 6656, 512}}" in do_5070 and
          f"{{{sid}, FLYX_DT_GGML_IQ3_XXS, 4608, 6656, 384}}" in do_5070 and
          f"{{{sid}, FLYX_DT_GGML_IQ3_S, 4608, 6656, 384}}" in do_5070 and
          f"{{{sid}, FLYX_DT_GGML_IQ2_S, 4608, 6656, 768}}" in do_5070 and
          f"{{{sid}, FLYX_DT_GGML_Q4_K, 4608, 6656, 1536}}" in do_5070 and
          f"{{{sid}, FLYX_DT_GGML_Q5_K, 4608, 6656, 1536}}" in do_5070 and
          f"{{{sid}, FLYX_DT_GGML_IQ4_XS, 12288, 2048, 257}}" in do_5070,
          "RTX 5070 Ti keeps distinct crossovers across 27B, Muse, and Qwen4 shapes", do_5070[:6])
    names = {}
    for path in committed:
        t = gen._load_toml(path)
        stem = os.path.splitext(os.path.basename(path))[0]
        arch_dir = os.path.basename(os.path.dirname(os.path.dirname(path)))
        check(t["sku"] == stem, f"{arch_dir}/tables/{stem}.toml: its sku is its name", t["sku"])
        check(re.fullmatch(r"sm\d+", arch_dir) is not None, f"{stem}: under an sm<cc> directory", arch_dir)
        check(bool(t.get("devices")) and all(n.startswith("NVIDIA ") for n in t["devices"]),
              f"{stem}: names a CUDA device", t.get("devices"))
        for n in t.get("devices", []):
            names.setdefault(n, []).append(t["sku"])
    for n, owners in sorted(names.items()):
        i = next((m for m in skus if m and m.group(1) == owners[0]), None)
        listed = i is not None and re.search(r"kDevices%s\[\] = \{[^}]*\"%s\"" % (i.group(2), re.escape(n)), text)
        check(len(owners) == 1 and bool(listed), f"{n!r} picks {owners[0]} alone", owners)

# A release build compiles each cubin only the configurations of the tables it runs (bucket_accepts): sm_80's takes
# sm_89's tables only where the build has no sm_89 cubin, and the configurations every cubin's host code instantiates
# (the any bucket) are the built cubins' together.
def reach_mat(t, name):  # a kReach*[7][types] matrix, a row of type masks per architecture bucket
    body = re.search(r"inline constexpr unsigned %s\[7\]\[\d+\] = \{(.*?)\n\};" % name, t, re.S).group(1)
    return [[int(v.rstrip("u"), 16) for v in row.split(", ")] for row in re.findall(r"\{([^{}]*)\}", body)]


def mt_bits(t):
    return [int(v.rstrip("u"), 16) for v in re.search(r"kReachBf16Mt\[7\] = \{(.*?)\};", t).group(1).split(", ")]


ADA = {"a": 'sku = "a"\narchitectures = ["8.9"]\n' + MT_SHAPE}
every_t, err = generate(ADA)
built_t, err2 = generate(ADA, "80-real;89-real;120-real")
blackwell_t, err3 = generate(ADA, "120-real")
check(every_t is not None and built_t is not None and blackwell_t is not None, "tables generate for a build's archs",
      (err, err2, err3))
if every_t and built_t and blackwell_t:
    bit = 1 << int(re.search(r"X\((\d+), 4, 16, 2, 3\)", every_t).group(1))
    has = lambda t: [b for b, v in enumerate(mt_bits(t)) if v & bit]
    check(has(every_t) == [0, 2, 6], "architectures unknown: sm_89's configuration on sm_80's cubin too", has(every_t))
    check(has(built_t) == [2, 6], "with an sm_89 cubin built, sm_80's cubin compiles none of sm_89's tables' own",
          has(built_t))
    check(has(blackwell_t) == [0, 2], "a build for sm_120 alone instantiates none of sm_89's tables' own",
          has(blackwell_t))
    check("case 0: return cc == 0 || cc == 80 || cc == 86;" in built_t and
          "case 6: return cc == 0 || cc == 80 || cc == 86 || cc == 89 || cc == 120;" in built_t and
          "case 0: return cc == 0 || cc == 80 || cc == 86 || cc == 89;" in every_t and "case 6: return true;" in every_t,
          "bucket_runs says which tables each cubin runs")
    check(gen.parse_built_archs("80-real;89-real;120a-real;120-virtual") == {80, 89, 120} and
          gen.parse_built_archs("all-major") is None and gen.parse_built_archs("") is None,
          "FLYX_CUDA_ARCHS parses to compute capabilities, or unknown")

# A stack's runs after the first share a launch only in rounds of at most kRoundStackRows rows: the configurations of
# wider rounds are compiled alone, not with a stack's runs.
STACK_ROWS = """
sku = "a"
architectures = ["12.0"]
[rules]
blocks_round = [
  { rows = [1, 1], columns = 1, ahead = 2 },
  { rows = [2, 2], columns = 1, ahead = 0 },
  { rows = [3, 4], columns = 2, ahead = 0 },
  { rows = [5, 8], columns = 2, ahead = 2 },
  { rows = [9, 16], tensor_cores = "rows" },
]
"""
stack_t, err = generate({"a": STACK_ROWS})
check(stack_t is not None, "a table of round rules generates", err)
if stack_t:
    cfg = lambda r, c, u: 1 << int(re.search(r"X\((\d+), %d, %d, %d, 8, 0, 1\)" % (r, c, u), stack_t).group(1))
    narrow, wide = cfg(1, 1, 2) | cfg(2, 1, 0), cfg(4, 2, 0) | cfg(8, 2, 2)
    dp4a, stack = reach_mat(stack_t, "kReachRoundDp4a")[5], reach_mat(stack_t, "kReachRoundStack")[5]
    check(f"kRoundStackRows = {gen.ROUND_STACK_ROWS};" in stack_t and gen.ROUND_STACK_ROWS == 2,
          "the stacks' most rows are emitted")
    check(all(m & (narrow | wide) == narrow | wide for m in dp4a), "every configuration is compiled for rounds", dp4a)
    check(all(m & narrow == narrow and not m & wide for m in stack), "only the 1..2-row ones with a stack's runs",
          stack)

# WarpsType<F> parity and IQ2_S/IQ2_XS/IQ3_XXS/IQ3_S warps/warps8 rules (PR #515), plus 9-12 / 13-16 / 9-16 dp4a
# rules emitted by `cuda_bench tune blocks_round`.
with open(os.path.join(ROOT, "backends/cuda/kernels/gemm_blocks_round_impl.cuh"), encoding="utf-8") as f:
    impl_warps_types = frozenset(re.findall(r"struct WarpsType<F([A-Z0-9_]+)>", f.read()))
check(gen.WARPS_TYPES == impl_warps_types, "WARPS_TYPES matches WarpsType<F> specializations in CUDA header",
      (sorted(gen.WARPS_TYPES), sorted(impl_warps_types)))
check(gen.WARPS8_TYPES == impl_warps_types - {"Q6_K"}, "WARPS8_TYPES matches WarpsType<F> excluding Q6_K",
      (sorted(gen.WARPS8_TYPES), sorted(impl_warps_types - {"Q6_K"})))

IQ_WARPS_AND_DP4A = """
sku = "a"
architectures = ["12.0"]
[rules]
blocks_round = [
  { types = ["IQ2_S"], rows = [5, 6], n_max = 5120, tensor_cores = "warps" },
  { types = ["IQ2_S"], rows = [9, 12], n_max = 5120, tensor_cores = "warps8" },
  { types = ["IQ2_XS"], rows = [7, 8], n_max = 5120, tensor_cores = "warps8" },
  { types = ["IQ2_XS"], rows = [13, 16], n_max = 5120, tensor_cores = "warps" },
  { types = ["IQ3_XXS"], rows = [5, 6], n_min = 2048, n_max = 5120, tensor_cores = "warps8" },
  { types = ["IQ3_XXS"], rows = [9, 16], n_min = 2048, n_max = 5120, tensor_cores = "warps" },
  { types = ["IQ3_S"], rows = [7, 8], n_min = 6144, n_max = 12288, tensor_cores = "warps" },
  { types = ["IQ3_S"], rows = [9, 16], n_min = 6144, n_max = 12288, tensor_cores = "warps8" },
  { types = ["Q6_K"], rows = [7, 8], n_max = 5120, tensor_cores = "warps" },
  { types = ["Q8_0"], rows = [9, 12], n_max = 5120, kernel = 16, columns = 1, ahead = 0, warps = 16, staged = 1 },
  { types = ["Q8_0"], rows = [13, 16], n_max = 5120, columns = 1, ahead = 0, warps = 16, staged = 1 },
  { types = ["IQ2_S"], rows = [9, 12], n_min = 5120, columns = 4, ahead = 0, warps = 16, staged = 1 },
  { types = ["Q5_1"], rows = [9, 16], n_max = 5120, columns = 1, ahead = 0, warps = 16, staged = 1 },
  { defaults = true },
]
"""
iq_t, iq_err = generate({"a": IQ_WARPS_AND_DP4A})
check(iq_t is not None, "IQ2_S/IQ2_XS/IQ3_XXS/IQ3_S warps/warps8 and 9-12/13-16/9-16 dp4a rules generate", iq_err)
if iq_t:
    own_r = [r for r in entries(iq_t, "kBlocksRound") if r.startswith("{0,")]
    cfg16_c1 = int(re.search(r"X\((\d+), 16, 1, 0, 16, 1, 1\)", iq_t).group(1))
    cfg12_c4 = int(re.search(r"X\((\d+), 12, 4, 0, 16, 1, 1\)", iq_t).group(1))
    expected_head = [
        "{0, FLYX_DT_GGML_IQ2_S, 5, 6, 0, 5120, -1, 5, 0}",
        "{0, FLYX_DT_GGML_IQ2_S, 9, 12, 0, 5120, -1, 7, 0}",
        "{0, FLYX_DT_GGML_IQ2_XS, 7, 8, 0, 5120, -1, 7, 0}",
        "{0, FLYX_DT_GGML_IQ2_XS, 13, 16, 0, 5120, -1, 5, 0}",
        "{0, FLYX_DT_GGML_IQ3_XXS, 5, 6, 2048, 5120, -1, 7, 0}",
        "{0, FLYX_DT_GGML_IQ3_XXS, 9, 16, 2048, 5120, -1, 5, 0}",
        "{0, FLYX_DT_GGML_IQ3_S, 7, 8, 6144, 12288, -1, 5, 0}",
        "{0, FLYX_DT_GGML_IQ3_S, 9, 16, 6144, 12288, -1, 7, 0}",
        "{0, FLYX_DT_GGML_Q6_K, 7, 8, 0, 5120, -1, 5, 0}",
        f"{{0, FLYX_DT_GGML_Q8_0, 9, 12, 0, 5120, {cfg16_c1}, 0, 0}}",
        f"{{0, FLYX_DT_GGML_Q8_0, 13, 16, 0, 5120, {cfg16_c1}, 0, 0}}",
        f"{{0, FLYX_DT_GGML_IQ2_S, 9, 12, 5120, {INF}, {cfg12_c4}, 0, 0}}",
        f"{{0, FLYX_DT_GGML_Q5_1, 9, 16, 0, 5120, {cfg16_c1}, 0, 0}}",
    ]
    check(own_r[:len(expected_head)] == expected_head,
          "emitted kBlocksRound tuples match kernel IDs (5 warps, 7 warps8) and 12/16-row dp4a configs",
          own_r[:len(expected_head)])
    tc_mat = reach_mat(iq_t, "kReachRoundTc")
    dp4a_mat = reach_mat(iq_t, "kReachRoundDp4a")
    for dt, want_bits in (("IQ2_S", (1 << 6) | (1 << 11)), ("IQ2_XS", (1 << 10) | (1 << 7)),
                          ("IQ3_XXS", (1 << 10) | (1 << 7)), ("IQ3_S", (1 << 6) | (1 << 11))):
        di = gen.GGML_TYPES.index(dt)
        check((tc_mat[5][di] & want_bits) == want_bits and (tc_mat[6][di] & want_bits) == want_bits,
              f"{dt}: sm_120 and any buckets reach its warps/warps8 kernels", (hex(tc_mat[5][di]), hex(want_bits)))
        check((tc_mat[0][di] & want_bits) == 0,
              f"{dt}: unrelated sm_80 bucket does not reach sm_120-only warps/warps8 kernels", hex(tc_mat[0][di]))
    check((dp4a_mat[5][gen.GGML_TYPES.index("Q8_0")] & (1 << cfg16_c1)) != 0 and
          (dp4a_mat[5][gen.GGML_TYPES.index("IQ2_S")] & (1 << cfg12_c4)) != 0,
          "kReachRoundDp4a marks both 12-row and kernel=16 9-12 dp4a configs reachable on sm_120")

round_refusals = {
    "Q6_K with warps8": (
        '{ types = ["Q6_K"], rows = [5, 8], tensor_cores = "warps8" }', '"warps8"'),
    "mixed IQ3_S and Q6_K with warps8": (
        '{ types = ["IQ3_S", "Q6_K"], rows = [5, 8], tensor_cores = "warps8" }', '"warps8"'),
    "unsupported IQ2_XXS with warps": (
        '{ types = ["IQ2_XXS"], rows = [5, 8], tensor_cores = "warps" }', '"warps"'),
    "unsupported Q8_0 with warps8": (
        '{ types = ["Q8_0"], rows = [5, 8], tensor_cores = "warps8" }', '"warps8"'),
    "untyped rule with warps": (
        '{ rows = [5, 8], tensor_cores = "warps" }', '"warps"'),
    "untyped rule with warps8": (
        '{ rows = [5, 8], tensor_cores = "warps8" }', '"warps8"'),
    "9-12 dp4a rule missing kernel = 16 for 16-row-only config": (
        '{ types = ["Q8_0"], rows = [9, 12], n_max = 5120, columns = 1, ahead = 0, warps = 16, staged = 1 }',
        "configuration (12, 1, 0, 16, 1, 1) is not compiled"),
    "9-16 dp4a rule with kernel = 12 smaller than hi": (
        '{ types = ["Q8_0"], rows = [9, 16], kernel = 12, columns = 2, ahead = 0, warps = 16, staged = 1 }',
        "a kernel that holds them"),
    "10-16 dp4a rule straddling 12/16 without kernel = 16": (
        '{ types = ["Q8_0"], rows = [10, 16], columns = 1, ahead = 0, warps = 16, staged = 1 }',
        "rows within one kernel's"),
}
for what, (rule, says) in round_refusals.items():
    _, err = generate({"a": f'sku = "a"\n[rules]\nblocks_round = [{rule}, {{ defaults = true }}]\n'})
    check(err is not None and says in err, "refused: " + what, err)

# A type's round rule a table marks as its GPU's own (own = true): emitted with own 1 (round_rule takes it only where
# the table is the GPU's own), the rules after it serving the GPUs that take the list otherwise (a table that inherits
# it, a GPU that runs it as its architecture's), so a release build compiles both configurations; a table that takes
# the list with { inherit = true } leaves the parent's own rule out.
cand_cfgs = [gen.round_key(c) for c in gen._load_toml(CANDIDATES)["blocks_round"]]
two = cand_cfgs.index(gen.round_key({"rows": 8, "columns": 2, "ahead": 0, "warps": 16, "staged": 1, "parts": 2}))
unit = cand_cfgs.index(gen.round_key({"rows": 8, "columns": 0, "ahead": 0, "warps": 16, "staged": 1, "parts": 2}))
OWN_RULE = ('{ types = ["Q8_0"], rows = [5, 8], n_max = 2048, columns = 2, ahead = 0, warps = 16, staged = 1, '
            'parts = 2, own = true }')
NEXT_RULE = ('{ types = ["Q8_0"], rows = [5, 8], n_max = 2048, columns = 0, ahead = 0, warps = 16, staged = 1, '
             'parts = 2 }')
OWN_ROUNDS = (f'sku = "a"\ndevices = ["GPU A"]\n[rules]\n'
              f'blocks_round = [{OWN_RULE}, {NEXT_RULE}, {{ defaults = true }}]\n')
own_t, err = generate({"a": OWN_ROUNDS, "b": INHERITS})
check(own_t is not None, "a table with a round rule of its GPU's own generates", err)
if own_t:
    rounds = entries(own_t, "kBlocksRound")
    check(rounds[:2] == [f"{{0, FLYX_DT_GGML_Q8_0, 5, 8, 0, 2048, {two}, 0, 1}}",
                         f"{{0, FLYX_DT_GGML_Q8_0, 5, 8, 0, 2048, {unit}, 0, 0}}"] and
          [r for r in rounds if r.endswith(", 1}")] == rounds[:1],
          "the own rule is emitted with own 1, every other rule with 0", rounds[:2])
    dp4a_q8 = reach_mat(own_t, "kReachRoundDp4a")[gen.ARCH_BUCKETS.index(120)][gen.GGML_TYPES.index("Q8_0")]
    check(bool(dp4a_q8 & (1 << two)) and bool(dp4a_q8 & (1 << unit)),
          "a release build compiles the own rule's configuration and the one after it", hex(dp4a_q8))
own_child = 'sku = "c"\ninherit = "a"\n[rules]\nblocks_round = [' + override + ', { inherit = true }]\n'
child_t, err = generate({"a": OWN_ROUNDS, "c": own_child})
check(child_t is not None, "a table that takes a list with an own rule by { inherit = true } generates", err)
if child_t:
    rounds = entries(child_t, "kBlocksRound")
    a_rules, c_rules = [r for r in rounds if r.startswith("{0,")], [r for r in rounds if r.startswith("{1,")]
    check(c_rules[0].startswith("{1, FLYX_DT_GGML_IQ3_S, 4, 4, 5119, 5120,") and
          c_rules[1:] == [r.replace("{0,", "{1,", 1) for r in a_rules[1:]],
          "it leaves the parent's own rule out and keeps every other in order", c_rules[:3])
for what, rule in (("own on a rule for every type", '{ rows = [5, 8], columns = 2, ahead = 0, own = true }'),
                   ("own that is not true or false", OWN_RULE.replace("own = true", 'own = "yes"'))):
    _, err = generate({"a": f'sku = "a"\n[rules]\nblocks_round = [{rule}, {{ defaults = true }}]\n'})
    check(err is not None and "own takes true or false" in err, "refused: " + what, err)
err = defaults_refused(lambda t: t.replace('{ types = ["Q8_0"], rows = [7, 8], n_max = 6144, tensor_cores = "rows" }',
                                          '{ types = ["Q8_0"], rows = [7, 8], n_max = 6144, tensor_cores = "rows", '
                                          'own = true }', 1))
check(err is not None and "own takes true or false" in err, "refused: an own round rule in the defaults", err)

# Exhaustive mirror of bench/microbench/tune.cu's kRoundClasses + round_candidates + print_round_rule: every rule
# cuda_bench tune blocks_round can emit for any row class and candidate must be accepted by gen_gemm_tables.py.
cand_rounds = [gen.round_key(c) for c in gen._load_toml(CANDIDATES)["blocks_round"]]
tune_held = lambda rows: 1 if rows <= 1 else 2 if rows <= 2 else 4 if rows <= 4 else 8 if rows <= 8 else 12 if rows <= 12 else 16  # noqa: E731
tune_classes = ((1, 1, 1), (2, 2, 2), (3, 4, 4), (5, 6, 6), (7, 8, 8), (9, 12, 12), (13, 16, 16))
with open(os.path.join(ROOT, "bench/microbench/tune.cu"), encoding="utf-8") as f:
    tune_src = f.read()
m_classes = re.search(r"kRoundClasses\[\]\s*=\s*\{(.*?)\};", tune_src)
parsed_classes = tuple(tuple(int(x) for x in m) for m in re.findall(r"\{(\d+),\s*(\d+),\s*(\d+)\}", m_classes.group(1))) if m_classes else ()
check(parsed_classes == tune_classes, "tune.cu kRoundClasses matches tested 7 row classes (splitting 9-12 and 13-16)",
      parsed_classes)
emitted_rules = []
for lo, hi, rows in tune_classes:
    h = tune_held(rows)
    for r, col, ahead, warps, staged, parts in cand_rounds:
        if r == h or (rows == 1 and r == 2) or (h == 12 and r == 16):
            fields = [f'types = ["Q8_0"]', f"rows = [{lo}, {hi}]"]
            if r != tune_held(hi) or tune_held(lo) != tune_held(hi):
                fields.append(f"kernel = {r}")
            fields += [f"columns = {col}", f"ahead = {ahead}"]
            if warps != 8:
                fields.append(f"warps = {warps}")
            if staged:
                fields.append(f"staged = {staged}")
            if parts != 1:
                fields.append(f"parts = {parts}")
            emitted_rules.append("  { " + ", ".join(fields) + " },")
    for eng in ("rows", "split", "split1") + (("columns", "split_columns") if rows <= 8 else ()):
        emitted_rules.append(f'  {{ types = ["Q8_0"], rows = [{lo}, {hi}], tensor_cores = "{eng}" }},')
    emitted_rules.append(
        f'  {{ types = [{", ".join(chr(34) + t + chr(34) for t in sorted(gen.WARPS_TYPES))}], '
        f'rows = [{lo}, {hi}], tensor_cores = "warps" }},')
    emitted_rules.append(
        f'  {{ types = [{", ".join(chr(34) + t + chr(34) for t in sorted(gen.WARPS8_TYPES))}], '
        f'rows = [{lo}, {hi}], tensor_cores = "warps8" }},')
emitted_rules.append("  { defaults = true },")
all_tune_t, all_tune_err = generate({"a": 'sku = "a"\n[rules]\nblocks_round = [\n' + "\n".join(emitted_rules) + "\n]\n"})
check(all_tune_t is not None,
      f"all {len(emitted_rules) - 1} candidate rules emitted by tune.cu pass gen_gemm_tables.py cleanly", all_tune_err)

sys.exit(finish("gen_gemm_tables_test"))
