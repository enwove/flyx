# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Tuning tables -> C++ (run by the build; the output is not committed).

    python tools/codegen/gen_gemm_tables.py --candidates backends/cuda/variants/candidates.toml \\
        --out build/generated/flyx/gemm_tables.inc backends/cuda/variants/*/tables/*.toml

Input: the compiled kernel configurations (candidates.toml) with the rules every
GPU without a table of its own takes (its [defaults]), and one table per GPU
model.  A table names the GPU (``sku``, ``devices``: CUDA device names), may
``inherit`` another sku's table (a GPU with the same chip), lists per GEMM shape
which configuration serves which row counts:

    sku = "rtx5070ti"
    devices = ["NVIDIA GeForce RTX 5070 Ti"]
    [[gemm]]
    format = "nvfp4"          # or "bf16", or "w12" (bf16 weights in W12: the bf16 configurations)
    n = 18432
    k = 2560
    rules = [{ rows = [1, 8], span = 128, chunks = 4, nt = 1, warps = 4, unroll = 4 }, ...]

and may carry, in its [rules], the GPU's own rules of any family the defaults
have (FAMILIES: written as the defaults write them, checked the same way).  A
lookup takes the rules of a family from the GPU's table, else from the nearest
table it inherits that has them, else the defaults: a family's rules come whole
from one place. A GPU's blocks_round list can end with `{ defaults = true }`
to append the default round rules after its measured type-specific exceptions.
A GPU's blocks_q8 list can be another table's with rules of its own for some
block types: ``blocks_q8_of = "rtx5090"`` beside it takes that table's list (its
own, else as it inherits it, else the defaults') with each list of types the GPU
gives (consecutive rules naming the same types) in place of that table's list of
those types; a list of types that table's has none of goes before its rules for
every other type.  The result is checked as any table's.
A table's optional [[flash_gqa]] entries select heads per block
for FP8 attention by the exact head shape, row count and staged key-window length.
[[attention_rows]] entries select launch bounds by row range for FP8 attention
with one warp per row and no split-window state. Only the named SKU uses them.
Its optional [[rel_flash]] entries say what a block of the relative-position
attention's prompt-pass kernel takes at a head shape (nh, nkv, hd) over binary16
caches (fp8 = false) or FP8 ones: heads = 1 (a head, 64 rows), or a KV head's
whole group with rows = 32 or 64 of each head; a shape no entry of the GPU's
own table names (an entry is not inherited, and a GPU that runs the table as
its architecture's takes none: it is a measurement of the GPUs the table
names) takes the group with 32 rows.  Every one gives the same bits.  A table
names a head shape and cache in [[rel_flash]] or in [[rel_flash_heads]] (below),
not in both.
[[rel_flash_heads]], [[route_pass]], [[prefill_tc]] and [[q8_0_tiles]] name,
for one shape and a band of a prompt pass's rows, which of two kernels or shapes
with the same bits the named SKU takes: relative attention one head a block
instead of the grouped three-head kernel (for one cache dtype kv = "fp8" or
"binary16", d_rel, the bias table's rel_extent and the exact window, 0 for the full context); the rows a block
of the router's one-launch pass (for one weight dtype, weights = "bf16" or
"float32": the kernels' stagings differ); a bf16 GEMM's tensor-core configuration
(kTcConfigs); a wide Q8_0 projection on gemm_q8_0_pass's tiles instead of the
TMA kernel.  Only the named SKU uses them, and only for a shape it names whole:
a dtype, d_rel or window it does not name keeps the kernel's own choice.
[[strata_placement]] entries spread the resident low-bit copies across the
interior layers of a measured host-to-device transfer layout.

The rules for bf16 shapes no table lists (the family ``bf16``) go by the rows
and, where a rule names a box of shapes (``n_min``, ``n_max``, ``k_min``,
``k_max``: more than n_min and at most n_max columns, K more than k_min and at
most k_max), by the shape too: the first rule that takes a GEMM serves it, and
at every row count one rule without a box, after that row count's boxes, takes
the rest.

A table may also serve the GPUs of an architecture that have no table of their
own: ``architectures = ["8.9"]``, compute capabilities, each in one table at most
. A GPU's own table, matched by its name, comes first.

A table may also say how kernels launch on its GPU, each unless the backend's
options say otherwise (a table that inherits takes its parent's unless it
says): ``pdl = true``, programmatic dependent launch; ``skinny_l1 = true``, the
1..16-row bf16 GEMM's blocks keep of an SM's shared memory only what the
blocks the SM holds need, the rest of it is L1 (a launch's preferred carveout).
That one is the default of the GPU's bf16 rules: a bf16 rule, of a shape or of
the family ``bf16``, may say ``skinny_l1 = true`` or ``false`` itself, which
then holds on every GPU that takes the rule.  ``moe_bf16_k64 = true``, bf16
experts' prefill passes (moe_bf16_pass) on 64 x 128 tiles in k-tiles of 64 (in
4 stages of 32 where K % 64 != 0) rather than in 2 stages of 32, where
KernelOptions::moe_tc does not name a configuration.  None changes the bits: a
kernel reads what the one before wrote only after waiting for it, the carveout
changes no instruction, and every experts' configuration makes the same sums.
And where the 1..16-row GEMMs' input planes start in a session's round set when
every projection is NVFP4 (those GEMMs read the high plane alone):
``nvfp4_planes_kib = 16``, KiB into the round set's scratch, inherited the same
way, else 0 (lay_out in kernels/common/launch.cu); it changes no bit either.
And how many guessed experts a round asks L2 for before a sparse MoE
(regions/layers.cpp: rel_attn_layer), a
one-row round ``guess_experts = 5`` and a round of more rows ``prefetch_experts
= 6``; and from how many blocks at once a launch's weights are asked of L2 ahead
of it (blocks_ahead in kernels/gemm_blocks_round.cu: a block's requests reach L2
one after another, so the blocks set the rate the bytes are asked at),
``ahead_blocks = 8``: each the table's own alone (a count is one GPU's
measurement: a table that inherits takes none, and no GPU that runs the table
as its architecture's takes one), else 0 (the options' defaults of the experts;
no blocks ahead).  And the rows from which a staged packed expert dp4a GEMM
takes whole experts as its tasks (kernels/moe.cu: moe_expert_tasks), by block
type, ``moe_expert_tasks = { NVFP4 = 2, Q8_0 = 17 }``: a table's own rules,
which no table inherits (they are one GPU's measurements); a type the table
does not name, or a GPU whose table names none, 0 (never: the dp4a tile's tasks
of four pairs); and the pairs from which such a task can take its task slots in
parts (kernels/moe.cu: moe_expert_spread), ``moe_expert_spread = { NVFP4 = 2
}``, a table's own the same way, else 0 (one slot a task).  The kernels read
both by the table a GPU runs, so a table that also serves an architecture's
other GPUs (``architectures``) names neither: those GPUs would take one GPU's
measurement.  And the rows of a
wide round (17 and more) one launch of a GEMM on packed weights with 8-bit
inputs takes, ``blocks_round_wide = 32`` (the split kernel's launch, a slice of
16 rows an MMA: kernels/gemm_blocks_round.cu): a table's own, which no table
inherits (a GPU whose table says none, or that runs the table as its
architecture's, takes 16 rows a launch).  And how many blocks of threads a wide
round's relative attention gives a row and KV head (rel_round_ctas in
kernels/inkling2.cu), ``rel_round_wide_waves = 3``: as many as that many waves
of the blocks the GPU runs at once hold, and ``rel_round_wide_least = 4``, that
many at least; a table's own as well (a GPU whose table names no waves, or that
runs the table as its architecture's, takes the rule of a round of 16 rows or
fewer).
And the outputs a block of loop_control's gate kernel takes (kernels/inkling2.cu:
loop_gate_outs), by a launch's rows times its controllers: the products from
which a block takes two outputs and four, ``loop_gate_two = 6`` and
``loop_gate_four = 18``, a table's own counts, which no table inherits and no
GPU that runs the table as its architecture's takes (a GPU without them keeps
the kernel's rule).  And the rows a round of several sequences takes in all on
a model whose shared rounds take a wide round's rows (flyx_bmodel::batch_rows,
the ABI's batch_rows), ``batch_rows = 32``: the limit the GPU's served rounds
were timed with, a table's own count as well, which no table inherits and no
GPU that runs the table as its architecture's takes (16 rows then).  None of
them changes a bit.  And the far key tiles of
relative-position attention on a layer without a sliding window (the tiles of
32 keys that lie wholly beyond the bias extent of their rows; kernels/
inkling2.cu): the tiles from which a round's row takes them on binary16
tensor cores, ``attn_round_far = 128`` (k_rel_round_far; a row's own position
decides, so its bits are the same in a round of any rows), and the rows times
far keys from which a prompt pass takes them on a kernel of their own,
``attn_far_pairs = 1048576`` (k_rel_flash_prefill_far: rel_far_pass); each a
table's own count, which no table inherits and no GPU that runs the table as
its architecture's takes, else 0 (never).  attn_far_pairs changes no bit.
attn_round_far is the one key of a table that does (the float32 kernel's bits
without it): a table names it for the GPUs it was timed on, with the count
its accuracy was held with (docs/design/numerics.md), and every other GPU
keeps 0.

Checked here: every rule names a compiled configuration; the rules of a shape
cover rows 1..16 once; an NVFP4 shape uses one K partition (span, chunks) for
all its rules, because the partition decides the bits and plain decoding must
match verification exactly.

bf16 GEMMs of 17..64 rows run on k_gemm_skinny_mt (``bf16_mt``: tile, chunks,
unroll, input parts), with rules of their own by the rows and, per shape, as
the formats ``bf16_rows`` (a round's: three parts and 16 chunks, each row the
bits the 1..16-row kernel gives it, so every such configuration gives the same
bits) and ``bf16_draft`` (a drafting pass's: one part, bf16 inputs); each
covers rows 17..64 once.  A drafting pass's chunks change its sums, so they are
not a table's to choose: K alone fixes them (``draft_chunks``, the same in every
table and at every row count), so the weights one launch takes on the same rows
(one K) each get the sums of a launch of their own, and a bf16_draft rule names
only the tile and the unroll (``nt``, ``unroll``).

The 1..16-row kernel of GGML block weights (``blocks_skinny``: tiles a warp,
warps that share a window, runs of K at once) has its configurations here and
rules by a layer's columns; every one of them gives the same bits.  So has
their kernel for passes of more rows with inputs in 8 bits (``blocks_q8``:
columns a block of threads, values of K a tile of rows); its runs of K
(``blocks_q8_runs``) are a K partition, one per shape by the layer's columns and K.
Rounds with inputs in 8 bits on dp4a (``blocks_round``: the rows the kernel
holds, columns a warp takes at once, groups a lane loads ahead, warps a block,
and whether a block copies the round's rows to shared memory first) have rules by
block type, the round's rows and the layer's columns, which may name one of the
three tensor-core kernels instead (``tensor_cores``); every one gives the same
bits too.

MoE layers' packed expert GEMMs on dp4a (``moe_dp4a``: output columns a warp,
units a lane has in flight; 0 and 0, the original tiles) have rules for their
fused gate|up GEMM (``moe_gate_up``) by block type and the pass's rows; the
original tiles are the one configuration every block type compiles, the others
are compiled for MOE_DP4A_TYPES alone, so only the rules naming those types may
pick another.  Every one gives the same bits.

Prefill passes of an automatic size wider than the engine's own
(``wide_prefill``, flyx_load_estimate::wide_prefill_rows): for a model whose
MoE layers' experts take the MXFP4 expert pass kernels (backend.h:
mxfp4_pass_model), passes of ``rows`` rows where an expert gets ``expert_rows``
= [lo, hi] rows of such a pass on average (rows * top_k / n_experts), from
``free_gb`` GB (10^9 bytes) of device memory the weights leave: a point
measured on the GPU, the rules' ranges apart.  The defaults have none.  Any
pass length gives the same bits.

The bf16 MXFP4 expert passes' tasks (``mxfp4_bf16_pass``,
moe_mxfp4_bf16_pass_plan: gpt-oss's experts with bf16 inputs): the first rule
whose ``rows`` = [lo, hi] (a pass's rows; none: any) and ``expert_rows_max``
(the rows its experts average, pairs / experts, at most; none: any) hold the
pass gives ``tasks``: 32, 64 or 128 rows a task for every expert, or
[32, 128], two classes by the rows each expert has (up to 112 in tasks of 32,
the others in tasks of 128, a launch each).  The list ends with a rule for
every pass; a GPU's list can end with ``{ defaults = true }``, the defaults'
rules after its own (alone: the defaults' where the table it inherits has
others).  Every task size gives the same bits.

Q8_0 linears' prompt passes with inputs in 8 bits on gemm_q8_0_pass's tiles
(``q8_0_pass = { rows = R }``, gemm_q8_0_pass_takes): passes of R rows or
more (17 to 16384) on weights of 1,024 columns or more and K a multiple of
64; fewer rows take the blocks_q8 rules' tiles.  Either gives every row the
same bits.

Output: X-macros listing the configurations (template instances), the sku
list with parents and the families each table has, and the rules.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import tomllib

INF = 2**31 - 1
BF16_KEYS = ("nt", "warps", "unroll")
# A bf16 family rule's box of shapes, with what a bound left out says: more than n_min and at most n_max columns, K
# more than k_min and at most k_max.
BF16_BOX = {"n_min": 0, "n_max": INF, "k_min": 0, "k_max": INF}
MT_KEYS = ("nt", "chunks", "unroll", "parts")
FP4_KEYS = ("span", "chunks", "nt", "warps", "unroll")
BLOCKS_KEYS = ("nt", "nw", "kw")
Q8_KEYS = ("bn", "qk", "bm")
ROUND_KEYS = ("rows", "columns", "ahead", "warps", "staged", "parts")
ROUND_DEFAULTS = {"warps": 8, "staged": 0, "parts": 1}  # a block of 8 warps; the rows read from global memory
# The types k_round_blocks_warps takes (gemm_blocks_round_impl.cuh: WarpsType).
WARPS_TYPES = frozenset({"IQ4_XS", "Q4_K", "Q5_K", "Q6_K"})
WARPS8_TYPES = frozenset({"IQ4_XS", "Q4_K", "Q5_K"})
ROUND_ROWS = (1, 2, 4, 8, 12, 16)  # the rows a dp4a round kernel holds; a round runs the fewest that take its rows


def round_key(d: dict) -> tuple:
    """A dp4a round configuration: (rows held, columns a warp, groups ahead, warps a block, rows staged in shared
    memory: 0 or 1, warps that share a column set, each its part of the rows)."""
    return key({**ROUND_DEFAULTS, **d}, ROUND_KEYS)
# GGML block types by name: FLYX_DT_GGML_<name> in include/flyx/backend_abi.h
GGML_TYPES = ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ2_XXS", "IQ2_XS",
              "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "IQ4_NL", "IQ4_XS", "MXFP4", "Q2_0", "NVFP4")
# The families of rules: bit i of a sku's `families` is FAMILIES[i]; the keys each takes in [defaults] or [rules].
FAMILIES = {"bf16": ("bf16",), "nvfp4": ("nvfp4_k128", "nvfp4_k64"), "blocks": ("blocks",),
            "blocks_q8": ("blocks_q8",), "blocks_q8_runs": ("blocks_q8_runs",), "blocks_round": ("blocks_round",),
            "bf16_rows": ("bf16_rows",), "bf16_draft": ("bf16_draft",), "moe_gate_up": ("moe_gate_up",),
            "wide_prefill": ("wide_prefill",), "mxfp4_bf16_pass": ("mxfp4_bf16_pass",), "q8_0_pass": ("q8_0_pass",)}
# A table's counts, each an array by sku: its key, the array it fills, the most it takes, what it counts.  A count is
# its GPU's measurement: a table's own, 0 where it says none (no table takes an inherited table's).  The guessed
# experts a round prefetches before a sparse MoE; the blocks a launch's weights are asked of L2 from ahead of it; the
# rows of a wide round one launch of a packed GEMM in 8 bits takes (0: 16 rows a launch); the waves of blocks a wide
# round's relative attention launch takes and the least blocks it gives a row and KV head (0 waves: the rule of a
# round of 16 rows or fewer); the rows times controllers of a loop_control launch (up to 64 rows of three) from which
# a block of its gate kernel takes two outputs, and four (0: the table names none); the far key tiles of relative
# attention from which a round's row takes them on binary16 tensor cores (0: never; the one count that changes bits)
# and the rows times far keys from which a prompt pass takes them on a kernel of their own (0: never); the rows a
# round of several sequences takes in all (0: the 16 of FLYX_MAX_ROWS).
SKU_COUNTS = (("guess_experts", "kGuessExperts", 256, "experts"),
              ("prefetch_experts", "kPrefetchExperts", 256, "experts"),
              ("ahead_blocks", "kAheadBlocks", 64, "blocks"),
              ("blocks_round_wide", "kBlocksRoundWide", 32, "rows"),
              ("rel_round_wide_waves", "kRelRoundWideWaves", 16, "waves"),
              ("rel_round_wide_least", "kRelRoundWideLeast", 64, "blocks"),
              ("loop_gate_two", "kLoopGateTwo", 192, "rows times controllers"),
              ("loop_gate_four", "kLoopGateFour", 192, "rows times controllers"),
              ("attn_round_far", "kAttnRoundFar", 1 << 20, "far key tiles"),
              ("attn_far_pairs", "kAttnFarPairs", 1 << 30, "rows times far keys"),
              ("batch_rows", "kBatchRows", 64, "rows"))
# The rows blocks_round_wide takes: those a launch of the split kernel holds, 16 a slice (kernels.cuh:
# kRoundWideRows).
ROUND_WIDE_ROWS = (32,)
# The bit of kReachRoundTc that compiles the split kernel of a wide round's rows (kernels.cuh: kRoundWideTcBit).
ROUND_WIDE_TC_BIT = 12
# The rows batch_rows takes: more than a round's 16 (FLYX_MAX_ROWS), up to a wide round's 64 (FLYX_MAX_WIDE_ROWS).
BATCH_ROWS = (17, 64)
# A table's rules of the whole-expert tasks of staged packed expert dp4a GEMMs, by block type: the rows from which a
# GEMM takes them, and the pairs from which such a task can take its task slots in parts; a table's own, which no
# table inherits.  Each: its key, the array it fills, the least and the most it takes (or 0: FLYX_MAX_WIDE_ROWS, and
# kernels/moe_blocks_ops.h's kMoeExpertRows), what it counts; and the types the kernel is compiled for
# (moe_blocks_ops.h: moe_expert_tasks_type).  tests/backends/cuda/op_test_inkling2.cu holds every generated rule to
# those ranges and types.
EXPERT_TASKS = ("moe_expert_tasks", "kMoeExpertTasks", 2, 64, "the rows from which")
EXPERT_SPREAD = ("moe_expert_spread", "kMoeExpertSpread", 2, 32, "the pairs from which")
EXPERT_BY_TYPE = (EXPERT_TASKS, EXPERT_SPREAD)
MOE_EXPERT_TYPES = frozenset({"NVFP4", "Q8_0"})
# MoE layers' packed expert dp4a GEMMs (moe_dp4a): output columns a warp, units a lane has in flight.
MOE_KEYS = ("columns", "units")
MOE_ORIGINAL = (0, 0)  # the original tiles, which every block type compiles
# The types every moe_dp4a configuration is compiled for, the others the original tiles alone (kernels.cuh:
# kMoeDp4aTypes).
MOE_DP4A_TYPES = frozenset({"IQ3_XXS", "IQ2_S", "IQ2_XXS", "IQ2_XS", "IQ4_NL", "Q4_K", "NVFP4"})
# bf16 GEMMs of 17..64 rows on k_gemm_skinny_mt (bf16_mt): a round's in three parts, a drafting pass's in one.
MT_PARTS = {"bf16_rows": 3, "bf16_draft": 1}
MT_ROWS = (17, 64)
DRAFT_KEYS = ("nt", "unroll")  # a bf16_draft rule's: its chunks are K's, its parts 1
# How kernels launch on a table's GPU: true or false, a table's own, else the nearest inherited table's that says, else
# off.  pdl and skinny_l1, the KernelOptions of these names (skinny_l1 where the bf16 rule that serves a GEMM does not
# say: skinny_l1_of); moe_bf16_k64, a bf16 experts' pass's configuration where KernelOptions::moe_tc does not say.
LAUNCH_FLAGS = ("pdl", "skinny_l1", "moe_bf16_k64")
# A drafting pass's K partition: 8 chunks, 16 from K = 4096, so that a warp has 8 spans of 32 or more where K has them
# (at 32 rows MiniCPM5-1B's down GEMM, K = 4608, takes 27% longer in 8 chunks, its GEMMs over K = 1536
# and 2048 3 to 10% longer in 16).
DRAFT_LONG_K = 4096
DRAFT_CHUNKS = (8, 16)  # below DRAFT_LONG_K, from it
WIDE_PREFILL_KEYS = ("expert_rows", "rows", "free_gb")
MAX_PREFILL_ROWS = 16384  # a pass's rows at most (the CUDA backend's kMaxPrefillRows)
BF16_PASS_KEYS = ("rows", "expert_rows_max", "tasks")
BF16_PASS_TASKS = {32: 32, 64: 64, 128: 128, (32, 128): 0}  # a rule's tasks -> the generated code: 0 the two classes
MIN_PASS_ROWS = 17  # a prompt pass's rows at least (16 or fewer: a round's kernels)
# GGML block types supported by the decode-once + exact block-scaled int8 GEMM path (MINS=0, kValues=256).
DECODE_ONCE_TYPES = frozenset({"IQ3_XXS", "IQ3_S", "IQ4_XS", "IQ2_XXS", "IQ1_S", "IQ2_S", "IQ2_XS", "Q3_K", "IQ1_M"})


def draft_chunks(k: int) -> int:
    """The chunks of a drafting pass's GEMM over K (bf16_draft): by K alone, in every table."""
    return DRAFT_CHUNKS[k >= DRAFT_LONG_K]


def key(d: dict, keys) -> tuple:
    return tuple(int(d[k]) for k in keys)


class Compiled:
    """The configurations candidates.toml compiles, checked."""

    def __init__(self, cand: dict, where: str):
        self.bf16 = [key(c, BF16_KEYS) for c in cand["bf16_skinny"]]
        self.fp4 = [key(c, FP4_KEYS) for c in cand["nvfp4_skinny"]]
        for c in self.fp4:
            span, chunks, nt, warps, _ = c
            if span not in (64, 128) or chunks % warps:
                raise SystemExit(f"{where}: bad nvfp4 configuration {c}")
        for c in self.bf16:
            if 16 % c[1]:
                raise SystemExit(f"{where}: bf16 warps must divide 16: {c}")
        self.mt = [key(c, MT_KEYS) for c in cand["bf16_mt"]]
        for nt, chunks, unroll, parts in self.mt:
            if (nt not in (1, 2, 4) or parts not in (1, 3) or unroll < 1 or (parts == 3 and chunks != 16)
                    or (parts == 1 and chunks not in DRAFT_CHUNKS)):
                raise SystemExit(f"{where}: bf16_mt takes nt 1, 2 or 4, parts 3 with chunks 16 (the 1..16-row "
                                 f"kernel's) or parts 1 with chunks {' or '.join(map(str, DRAFT_CHUNKS))} (a drafting "
                                 f"pass's partitions): {(nt, chunks, unroll, parts)}")
        if len(set(self.mt)) != len(self.mt):
            raise SystemExit(f"{where}: a bf16_mt configuration listed twice")
        if len(self.mt) > 32:
            raise SystemExit(f"{where}: at most 32 bf16_mt configurations (kReachBf16Mt holds one bit each)")
        self.blocks = [key(c, BLOCKS_KEYS) for c in cand["blocks_skinny"]]
        for nt, nw, kw in self.blocks:
            if nt not in (1, 2, 4) or kw not in (1, 2, 4) or not 1 <= nw * kw <= 32:
                raise SystemExit(f"{where}: bad blocks configuration {(nt, nw, kw)}")
        self.q8 = [key({"bm": 128, **c}, Q8_KEYS) for c in cand["blocks_q8"]]
        # bm rows a tile, qk values of K: its pieces of 16 values shared evenly by the block's 4 x bn threads
        if any(bn not in (64, 128) or qk not in (64, 128, 256) or bm not in (64, 128) or bm * (qk // 16) % (4 * bn)
               for bn, qk, bm in self.q8):
            raise SystemExit(f"{where}: blocks_q8 takes bn 64 or 128, qk 64, 128 or 256 and bm 64 or 128, a "
                             f"tile of rows the threads share evenly; got {self.q8}")
        self.rounds = [round_key(c) for c in cand["blocks_round"]]
        if (len(set(self.rounds)) != len(self.rounds)
                or any(r not in ROUND_ROWS or c not in (0, 1, 2, 4) or u not in (0, 1, 2, 4) or w not in (8, 16)
                       or s not in (0, 1, 2) or p not in (1, 2, 4) or r % p or w % p
                       for r, c, u, w, s, p in self.rounds)):
            raise SystemExit(f"{where}: blocks_round takes rows 1, 2, 4, 8 or 16, columns 0, 1, 2 or 4, ahead "
                             f"0, 1, 2 or 4, warps 8 or 16, staged 0, 1 or 2 (windows) and parts 1, 2 or 4 dividing rows and "
                             f"warps, each configuration once; got {self.rounds}")
        self.moe = [key(c, MOE_KEYS) for c in cand["moe_dp4a"]]
        if (len(set(self.moe)) != len(self.moe) or MOE_ORIGINAL not in self.moe
                or any(m != MOE_ORIGINAL and (m[0] not in (1, 2, 4) or m[1] not in (1, 2)) for m in self.moe)):
            raise SystemExit(f"{where}: moe_dp4a takes the original tiles (columns 0, units 0) and columns 1, 2 or 4 "
                             f"with units 1 or 2, each configuration once; got {self.moe}")
        for fam, items in (("bf16", self.bf16), ("fp4", self.fp4), ("blocks", self.blocks),
                           ("blocks_q8", self.q8), ("rounds", self.rounds), ("moe_dp4a", self.moe)):
            if len(items) >= 32:
                raise SystemExit(f"{where}: {fam}: {len(items)} candidates exceeds 32-bit reachability mask")


def skinny_l1_of(r: dict, where: str) -> int:
    """A bf16 rule's carveout: 1 the least shared memory that keeps its occupancy, 0 the driver's, -1 (it does not
    say) the table's default, the GPU's that runs it."""
    if "skinny_l1" not in r:
        return -1
    if not isinstance(r["skinny_l1"], bool):
        raise SystemExit(f"{where}: skinny_l1 takes true or false, not {r['skinny_l1']!r}: {r}")
    return int(r["skinny_l1"])


def bf16_rules(rules, where, c: Compiled):
    """The rules for bf16 (and W12) shapes no table lists: by the rows, and where a rule names a box of shapes
    (BF16_BOX) by the shape too, the first rule that matches; at every row count of 1..16 one rule without a box, after
    that row count's boxes.  (lo, hi, n_min, n_max, k_min, k_max, cfg, l1)."""
    out, every = [], [0] * 17  # every[i]: the rules without a box that take i rows
    for r in rules:
        if set(r) - {"rows", *BF16_KEYS, "skinny_l1", *BF16_BOX}:
            raise SystemExit(f"{where}: a bf16 rule takes rows, nt, warps, unroll, maybe skinny_l1 and a box of "
                             f"shapes ({', '.join(BF16_BOX)}): {r}")
        lo, hi = r["rows"]
        k = key(r, BF16_KEYS)
        if not 1 <= lo <= hi <= 16 or k not in c.bf16:
            raise SystemExit(f"{where}: a bf16 rule takes rows within 1..16 and a compiled configuration: {r}")
        n_min, n_max, k_min, k_max = box = tuple(r.get(b, v) for b, v in BF16_BOX.items())
        if any(type(v) is not int for v in box) or not (0 <= n_min < n_max <= INF and 0 <= k_min < k_max <= INF):
            raise SystemExit(f"{where}: a bf16 rule's box takes whole numbers, n_min < n_max and k_min < k_max: {r}")
        boxed = box != tuple(BF16_BOX.values())
        for i in range(lo, hi + 1):
            if boxed and every[i]:
                raise SystemExit(f"{where}: a bf16 rule with a box of shapes comes before the rule for every shape at "
                                 f"its rows: {r}")
            every[i] += not boxed
        out.append((lo, hi, *box, c.bf16.index(k), skinny_l1_of(r, where)))
    if every[1:] != [1] * 16:
        raise SystemExit(f"{where}: the bf16 rules without a box of shapes cover rows 1..16 once")
    return out


def mt_rules(rules, where, c: Compiled, family: str, k_shape: int | None = None):
    """bf16 GEMMs of 17..64 rows, rows 17..64 once.  bf16_rows (a round's, three parts): (lo, hi, cfg) of bf16_mt
    configurations of three parts.  bf16_draft (a drafting pass's, one part): nt and unroll, the chunks K's
    (draft_chunks): (lo, hi, cfg) for a shape's K, k_shape; for shapes no table lists, (lo, hi, cfg, cfg_long), the
    configurations of both partitions."""
    lo_all, hi_all = MT_ROWS
    out, covered = [], [0] * (hi_all + 1)
    for r in rules:
        lo, hi = r["rows"]
        if not lo_all <= lo <= hi <= hi_all:
            raise SystemExit(f"{where}: a {family} rule takes rows within {lo_all}..{hi_all}: {r}")
        if family == "bf16_draft":
            if set(r) != {"rows", *DRAFT_KEYS}:
                raise SystemExit(f"{where}: a bf16_draft rule names rows, nt and unroll alone (a drafting pass's "
                                 f"chunks are K's, draft_chunks; its parts 1): {r}")
            nt, unroll = key(r, DRAFT_KEYS)
            chunks = DRAFT_CHUNKS if k_shape is None else (draft_chunks(k_shape),)
            configs = [(nt, ch, unroll, 1) for ch in chunks]
            if any(m not in c.mt for m in configs):
                raise SystemExit(f"{where}: no compiled bf16_mt configuration (nt, chunks, unroll, parts) "
                                 f"{' and '.join(map(str, configs))} for the bf16_draft rule {r}"
                                 + (" (shapes no table lists: both partitions)" if k_shape is None else ""))
            cfg = tuple(c.mt.index(m) for m in configs)
        else:
            k = key(r, MT_KEYS)
            if k not in c.mt or k[3] != MT_PARTS[family]:
                raise SystemExit(f"{where}: a {family} rule takes a compiled bf16_mt configuration of "
                                 f"{MT_PARTS[family]} parts: {r}")
            cfg = (c.mt.index(k),)
        for i in range(lo, hi + 1):
            covered[i] += 1
        out.append((lo, hi, *cfg))
    if covered[lo_all:] != [1] * (hi_all - lo_all + 1):
        raise SystemExit(f"{where}: the {family} rules cover rows {lo_all}..{hi_all} once")
    return out


def nvfp4_rules(d, where, c: Compiled):
    """The configuration of NVFP4 shapes no table lists: (K % 128 == 0, otherwise), one each, so one partition."""
    out = []
    for name, k_mult in (("nvfp4_k128", 128), ("nvfp4_k64", 64)):
        k = key(d[name], FP4_KEYS)
        if k not in c.fp4 or k_mult % k[0]:
            raise SystemExit(f"{where}: {name} is a compiled configuration whose span divides {k_mult}: {d[name]}")
        out.append(c.fp4.index(k))
    return tuple(out)


def blocks_rules(rules, where, c: Compiled):
    """The 1..16-row kernel of block weights by the layer's columns: (n_max, lo, hi, cfg)."""
    out, covered = [], {}
    for r in rules:
        n_max, (lo, hi) = int(r.get("n_max", INF)), r["rows"]
        k = key(r, BLOCKS_KEYS)
        if k not in c.blocks or not 1 <= lo <= hi <= 16:
            raise SystemExit(f"{where}: a blocks rule takes rows within 1..16 and a compiled configuration: {r}")
        out.append((n_max, lo, hi, c.blocks.index(k)))
        seen = covered.setdefault(n_max, [0] * 17)
        for i in range(lo, hi + 1):
            seen[i] += 1
    widths = [n for n, _, _, _ in out]
    if widths != sorted(widths) or widths[-1] != INF or any(v[1:] != [1] * 16 for v in covered.values()):
        raise SystemExit(f"{where}: the blocks rules go by rising n_max, end with rules for the rest, and cover rows "
                         "1..16 once per width")
    return out


def q8_rules(rules, where, c: Compiled):
    """Passes of more than 16 rows with inputs in 8 bits: the first rule that matches the block types it names (none:
    every other type), the pass's rows (17 and more) and the layer's columns.  Rules naming types come first, and
    each list of types, like the rules for every other type, ends with a rule for the rest, so a type is served by
    its own rules alone.  (types, lo, hi, n_max, cfg)."""
    out, groups, generic = [], [], False
    for r in rules:
        types = tuple(r.get("types", ()))
        if any(t not in GGML_TYPES for t in types):
            raise SystemExit(f"{where}: blocks_q8 rules name unknown block types {types}")
        lo, hi = r.get("rows", [17, INF])
        n_max = int(r.get("n_max", INF))
        k = key({"bm": 128, **r}, Q8_KEYS)
        if not 17 <= lo <= hi or k not in c.q8:
            raise SystemExit(f"{where}: a blocks_q8 rule takes passes of 17 rows and more and a compiled "
                             f"configuration: {r}")
        if types and generic:
            raise SystemExit(f"{where}: blocks_q8 rules that name types come before the others")
        generic = generic or not types
        if not groups or groups[-1][0] != types:
            groups.append((types, []))
        groups[-1][1].append((lo, hi, n_max))
        out.append((types, lo, hi, n_max, c.q8.index(k)))
    named = [t for types, _ in groups for t in types]
    if (not generic or len(named) != len(set(named)) or len(groups) != len({types for types, _ in groups})
            or any(rs[-1] != (17, INF, INF) for _, rs in groups)):
        raise SystemExit(f"{where}: each list of types in the blocks_q8 rules, and the rules for every other type, "
                         "are consecutive and end with a rule for the rest; a type is named once")
    return out


def q8_runs_rules(rules, where):
    """The runs of K a pass in 8 bits adds a layer up in: a K partition, so one per shape (its columns and K):
    (n_max, k_max, runs)."""
    out = [(int(r.get("n_max", INF)), int(r.get("k_max", INF)), int(r["runs"])) for r in rules]
    shapes = [(n, k) for n, k, _ in out]
    ends = {n: k for n, k in shapes}  # the last k_max of each n_max
    if (not out or shapes != sorted(set(shapes)) or shapes[-1] != (INF, INF) or any(k != INF for k in ends.values())
            or any(not 1 <= r <= 64 for _, _, r in out)):
        raise SystemExit(f"{where}: the blocks_q8_runs rules go by rising n_max, then k_max, end each n_max and the "
                         "list with a rule for the rest, and take 1..64 runs")
    return out


def round_rules(rules, where, c: Compiled, default_rounds=None):
    """Rounds of 1..16 rows with inputs in 8 bits: the first rule that matches the type, the round's rows and the
    layer's columns (more than n_min, at most n_max).  Rules naming types come first and are exceptions: where none
    of a type's matches, the rules for every type serve it, and those cover rows 1..16 at every width.  A rule's
    kernel: dp4a in a configuration (the rows the kernel holds, columns a warp takes at once, groups a lane loads
    ahead per column, 0: by the type's unit), whose rows are the fewest that take the rule's or `kernel` (more: the
    same bits); or the integer tensor cores (`tensor_cores`: "rows", the rows in the MMA's first operand,
    k_round_blocks_mma; "columns", the columns there, k_round_blocks_cols; "split", the rows there and the sums'
    streams split among blocks of threads, k_round_blocks_split; "split_columns", the same with the columns in the
    MMA's first operand, rounds of up to 8 rows; "warps", the columns there and the streams split among a block's
    warps, k_round_blocks_warps, for the types it takes: WARPS_TYPES).
    (types, lo, hi, n_min, n_max, cfg or -1, kernel: 0 dp4a, 1 rows, 2 columns, 3 split, 4 split columns, 5 warps)."""
    held = lambda rows: next(r for r in ROUND_ROWS if r >= rows)  # noqa: E731
    engines = {None: 0, "rows": 1, "columns": 2, "split": 3, "split_columns": 4, "warps": 5, "split1": 6, "warps8": 7}
    out, generic = [], False
    for i, r in enumerate(rules):
        if "defaults" in r:
            if (set(r) != {"defaults"} or r["defaults"] is not True or default_rounds is None or
                    i != len(rules) - 1 or generic):
                raise SystemExit(f"{where}: {{ defaults = true }} must end a GPU's type-specific blocks_round rules")
            # The default family has already passed the same coverage and configuration checks.
            out.extend(default_rounds)
            break
        types = tuple(r.get("types", ()))
        lo, hi = r["rows"]
        n_min, n_max = int(r.get("n_min", 0)), int(r.get("n_max", INF))
        engine = r.get("tensor_cores")
        kernel = int(r.get("kernel", held(hi)))
        if (any(t not in GGML_TYPES for t in types) or not 1 <= lo <= hi <= 16
                or not (held(lo) == held(hi) or (lo >= 9 and hi <= 16 and (engine is not None or "kernel" in r or (lo == 9 and hi == 16))))
                or kernel not in ROUND_ROWS or kernel < hi or not 0 <= n_min < n_max or engine not in engines
                or (engine == "split_columns" and hi > 8)
                or (engine == "warps" and (not types or any(t not in WARPS_TYPES for t in types)))
                or (engine == "warps8" and (not types or any(t not in WARPS8_TYPES for t in types)))
                or (engine is not None and any(k in r for k in ("kernel", "columns", "ahead", "warps", "staged", "parts")))):
            raise SystemExit(f"{where}: a blocks_round rule names known types, rows within one kernel's (1, 2, 3-4, "
                             f"5-8, 9-12, 13-16), a kernel that holds them and n_min < n_max, and either a dp4a "
                             f"configuration or tensor_cores = \"rows\", \"columns\", \"split\", \"split1\", "
                             f"\"split_columns\" (at most 8 rows), \"warps\" (types {sorted(WARPS_TYPES)}) or \"warps8\" (types {sorted(WARPS8_TYPES)}): {r}")
        cfg = -1
        if engine is None:
            k = round_key({**r, "rows": kernel})
            if k not in c.rounds:
                raise SystemExit(f"{where}: blocks_round rule {r}: configuration {k} is not compiled")
            cfg = c.rounds.index(k)
        if types and generic:
            raise SystemExit(f"{where}: blocks_round rules that name types come before the others")
        generic = generic or not types
        out.append((types, lo, hi, n_min, n_max, cfg, engines[engine]))
    # The rules for every type: each round's rows and every width reach one (the first that matches).
    rest = [(lo, hi, n_min, n_max) for types, lo, hi, n_min, n_max, _, _ in out if not types]
    for rows in range(1, 17):
        # a gap between the rules' widths starts at 1 or just past some rule's n_max
        for n in sorted({1, INF} | {v for *_, n_min, n_max in rest for v in (n_min + 1, n_max, n_max + 1) if v <= INF}):
            if not any(lo <= rows <= hi and n_min < n <= n_max for lo, hi, n_min, n_max in rest):
                raise SystemExit(f"{where}: no blocks_round rule for every type takes {rows} rows on a layer of {n} "
                                 "columns")
    return out


def moe_rules(rules, where, c: Compiled):
    """MoE layers' fused gate|up GEMMs on dp4a: the first rule that matches the block types it names (none: every
    other type) and the pass's rows (1 and more).  Rules naming types come first, and each list of types, like the
    rules for every other type, ends with a rule for the rest, so a type is served by its own rules alone.  A rule
    that serves a type outside MOE_DP4A_TYPES (each rule for every other type among them) takes the original tiles,
    the one configuration those types compile.  (types, lo, hi, cfg)."""
    out, groups, generic = [], [], False
    for r in rules:
        types = tuple(r.get("types", ()))
        if (any(t not in GGML_TYPES for t in types) or not set(MOE_KEYS) <= set(r)
                or set(r) - {"types", "rows", *MOE_KEYS}):
            raise SystemExit(f"{where}: a moe_gate_up rule names known block types, maybe rows, and columns and units: "
                             f"{r}")
        lo, hi = r.get("rows", [1, INF])
        k = key(r, MOE_KEYS)
        if not 1 <= lo <= hi or k not in c.moe:
            raise SystemExit(f"{where}: a moe_gate_up rule takes rows from 1 on and a compiled moe_dp4a "
                             f"configuration: {r}")
        if k != MOE_ORIGINAL and (not types or any(t not in MOE_DP4A_TYPES for t in types)):
            raise SystemExit(f"{where}: moe_gate_up rule {r}: only {', '.join(sorted(MOE_DP4A_TYPES))} compile "
                             "configurations beside the original tiles (columns 0, units 0)")
        if types and generic:
            raise SystemExit(f"{where}: moe_gate_up rules that name types come before the others")
        generic = generic or not types
        if not groups or groups[-1][0] != types:
            groups.append((types, []))
        groups[-1][1].append((lo, hi))
        out.append((types, lo, hi, c.moe.index(k)))
    named = [t for types, _ in groups for t in types]
    if (not generic or len(named) != len(set(named)) or len(groups) != len({types for types, _ in groups})
            or any(rs[-1] != (1, INF) for _, rs in groups)):
        raise SystemExit(f"{where}: each list of types in the moe_gate_up rules, and the rules for every other type, "
                         "are consecutive and end with a rule for the rest (no rows); a type is named once")
    return out


def wide_prefill_rules(rules, where):
    """Prefill passes of an automatic size wider than the engine's own, for a model of MXFP4 pass experts: (lo, hi,
    rows, free bytes), the passes' rows where an expert gets lo..hi rows of such a pass on average (rows * top_k /
    n_experts) and the weights leave the device free bytes or more; ranges apart, so a model takes one rule at most."""
    out = []
    for r in rules:
        if not isinstance(r, dict) or set(r) != set(WIDE_PREFILL_KEYS):
            raise SystemExit(f"{where}: a wide_prefill rule names expert_rows, rows and free_gb: {r}")
        span, rows, free = r["expert_rows"], r["rows"], r["free_gb"]
        if (not isinstance(span, list) or len(span) != 2 or any(type(v) is not int for v in span)
                or not 1 <= span[0] <= span[1] or type(rows) is not int or not 256 <= rows <= MAX_PREFILL_ROWS
                or rows % 256 or isinstance(free, bool) or not isinstance(free, (int, float)) or not 0 < free < 1e6):
            raise SystemExit(f"{where}: a wide_prefill rule takes expert_rows [lo, hi] (1 <= lo <= hi), rows a "
                             f"multiple of 256 up to {MAX_PREFILL_ROWS} and free_gb above 0: {r}")
        lo, hi = span
        if any(lo <= h and l <= hi for l, h, _, _ in out):
            raise SystemExit(f"{where}: the wide_prefill rules' expert_rows overlap: {r}")
        out.append((lo, hi, rows, int(round(free * 1e9))))
    return out


def mxfp4_bf16_pass_rules(rules, where, default_rules=None):
    """The bf16 MXFP4 expert passes' tasks: the first rule whose rows (lo..hi; none: any) and expert_rows_max (the rows
    the pass's experts average at most; none: any) hold the pass.  (lo, hi, e_max, tasks): lo 0 and hi, e_max INF where
    the rule names none, tasks 0 for the two classes.  `{ defaults = true }` ending a GPU's list: the defaults' rules
    (default_rules) after its own.  The list ends with a rule for every pass."""
    if not isinstance(rules, list) or not rules:
        raise SystemExit(f"{where}: mxfp4_bf16_pass takes a list of rules")
    out = []
    for i, r in enumerate(rules):
        if isinstance(r, dict) and "defaults" in r:
            if set(r) != {"defaults"} or r["defaults"] is not True or default_rules is None or i != len(rules) - 1:
                raise SystemExit(f"{where}: {{ defaults = true }} ends a GPU's mxfp4_bf16_pass rules: {r}")
            out.extend(default_rules)
            break
        if not isinstance(r, dict) or "tasks" not in r or set(r) - set(BF16_PASS_KEYS):
            raise SystemExit(f"{where}: an mxfp4_bf16_pass rule names tasks, maybe rows and expert_rows_max: {r}")
        tasks = tuple(r["tasks"]) if isinstance(r["tasks"], list) else r["tasks"]
        if isinstance(tasks, bool) or tasks not in BF16_PASS_TASKS:
            raise SystemExit(f"{where}: an mxfp4_bf16_pass rule's tasks are 32, 64 or 128 rows, or [32, 128] (two "
                             f"classes): {r}")
        lo, hi = 0, INF
        if "rows" in r:
            span = r["rows"]
            if (not isinstance(span, list) or len(span) != 2 or any(type(v) is not int for v in span)
                    or not 17 <= span[0] <= span[1]):
                raise SystemExit(f"{where}: an mxfp4_bf16_pass rule's rows are a pass's, [lo, hi] with 17 <= lo <= "
                                 f"hi: {r}")
            lo, hi = span
        e_max = r.get("expert_rows_max", INF)
        if type(e_max) is not int or not 1 <= e_max <= INF:
            raise SystemExit(f"{where}: an mxfp4_bf16_pass rule's expert_rows_max is a count of rows, 1 or more: {r}")
        out.append((lo, hi, e_max, BF16_PASS_TASKS[tasks]))
    if out[-1][:3] != (0, INF, INF):
        raise SystemExit(f"{where}: the mxfp4_bf16_pass rules end with a rule for every pass (no rows, no "
                         f"expert_rows_max)")
    return out


def q8_0_pass_rules(rule, where):
    """Q8_0 linears' prompt passes on gemm_q8_0_pass's tiles from `rows` rows: [(rows,)]."""
    if not isinstance(rule, dict) or set(rule) != {"rows"}:
        raise SystemExit(f"{where}: q8_0_pass takes {{ rows = R }}, the passes' rows from which gemm_q8_0_pass runs "
                         f"them: {rule}")
    rows = rule["rows"]
    if type(rows) is not int or not MIN_PASS_ROWS <= rows <= MAX_PREFILL_ROWS:
        raise SystemExit(f"{where}: q8_0_pass's rows are a prompt pass's, {MIN_PASS_ROWS} to {MAX_PREFILL_ROWS}: "
                         f"{rule}")
    return [(rows,)]


def q8_groups(rules) -> list:
    """A blocks_q8 list's lists of types: (types, its consecutive rules naming them), in order; () every other type."""
    groups = []
    for r in rules:
        types = tuple(r.get("types", ()))
        if not groups or groups[-1][0] != types:
            groups.append((types, []))
        groups[-1][1].append(r)
    return groups


def q8_compose(base: list, own: list, where: str) -> list:
    """blocks_q8_of: the list `base` with each of `own`'s lists of types in place of base's for the same types, and one
    naming types base names in no list before base's rules for every other type (q8_rules checks the result)."""
    mine = q8_groups(own)
    if not mine or len({types for types, _ in mine}) != len(mine):
        raise SystemExit(f"{where}: blocks_q8_of takes blocks_q8 rules of this table's own, each list of types once")
    theirs = q8_groups(base)
    have = {types for types, _ in theirs}
    swap = dict(mine)
    out = []
    for types, rules in theirs:
        if not types:  # the rules for every other type: the lists of types base has none of go before them
            out += [r for t, rs in mine if t not in have for r in rs]
        out += swap.get(types, rules)
    return out


def family_rules(d: dict, where: str, c: Compiled, every: bool, defaults=None) -> dict:
    """The families of rules in `d` (candidates.toml's [defaults]: every one; a table's [rules]: any), checked;
    defaults: the defaults' families, which a table's blocks_round and mxfp4_bf16_pass rules can end with."""
    known = {k for keys in FAMILIES.values() for k in keys}
    if set(d) - known:
        raise SystemExit(f"{where}: unknown rules {sorted(set(d) - known)}; the families are {sorted(known)}")
    out = {}
    for family, keys in FAMILIES.items():
        present = [k in d for k in keys]
        if not any(present) and not every:
            continue
        if not all(present):
            raise SystemExit(f"{where}: the {family} rules take {', '.join(keys)}")
        if family == "bf16":
            out[family] = bf16_rules(d["bf16"], where, c)
        elif family == "nvfp4":
            out[family] = nvfp4_rules(d, where, c)
        elif family == "blocks":
            out[family] = blocks_rules(d["blocks"], where, c)
        elif family == "blocks_q8":
            out[family] = q8_rules(d["blocks_q8"], where, c)
        elif family == "blocks_q8_runs":
            out[family] = q8_runs_rules(d["blocks_q8_runs"], where)
        elif family in MT_PARTS:
            out[family] = mt_rules(d[family], where, c, family)
        elif family == "moe_gate_up":
            out[family] = moe_rules(d["moe_gate_up"], where, c)
        elif family == "wide_prefill":
            out[family] = wide_prefill_rules(d["wide_prefill"], where)
        elif family == "mxfp4_bf16_pass":
            out[family] = mxfp4_bf16_pass_rules(d["mxfp4_bf16_pass"], where,
                                                defaults["mxfp4_bf16_pass"] if defaults else None)
        elif family == "q8_0_pass":
            out[family] = q8_0_pass_rules(d["q8_0_pass"], where)
        else:
            out[family] = round_rules(d["blocks_round"], where, c, defaults["blocks_round"] if defaults else None)
    return out


def shape_rules(path, t, sid, c: Compiled):
    """A table's rules per GEMM shape: (sku, fmt, n, k, lo, hi, cfg, l1), l1 a bf16 rule's carveout (skinny_l1_of;
    -1 in the other formats); the formats bf16_rows and bf16_draft (fmt 3 and 4: 17..64 rows, bf16_mt configurations)
    as their families' rules have them."""
    rules = []
    for g in t.get("gemm", []):
        fmt = {"bf16": 0, "nvfp4": 1, "w12": 2, "bf16_rows": 3, "bf16_draft": 4}[g["format"]]
        where = f"{path}: {g['format']} {g['n']}x{g['k']}"
        if fmt >= 3:
            rules += [(sid, fmt, g["n"], g["k"], lo, hi, cfg, -1)
                      for lo, hi, cfg in mt_rules(g["rules"], where, c, g["format"], g["k"] if fmt == 4 else None)]
            continue
        covered = [0] * 17
        parts = set()
        for r in g["rules"]:
            lo, hi = r["rows"]
            if not 1 <= lo <= hi <= 16:
                raise SystemExit(f"{path}: rows {r['rows']} outside 1..16")
            if "skinny_l1" in r and fmt != 0:  # W12 heads and NVFP4 weights launch their own kernels
                raise SystemExit(f"{where}: skinny_l1 is a bf16 rule's (k_gemm_skinny's carveout): {r}")
            for i in range(lo, hi + 1):
                covered[i] += 1
            if fmt != 1:
                cfg = c.bf16.index(key(r, BF16_KEYS)) if key(r, BF16_KEYS) in c.bf16 else -1
            else:
                k = key(r, FP4_KEYS)
                cfg = c.fp4.index(k) if k in c.fp4 else -1
                parts.add(k[:2])
                if g["k"] % k[0]:
                    raise SystemExit(f"{path}: span {k[0]} does not divide K={g['k']}")
            if cfg < 0:
                raise SystemExit(f"{path}: {g['format']} {g['n']}x{g['k']} rows {r['rows']}: configuration "
                                 f"{ {k: r[k] for k in (FP4_KEYS if fmt == 1 else BF16_KEYS)} } is not in candidates")
            rules.append((sid, fmt, g["n"], g["k"], lo, hi, cfg, skinny_l1_of(r, where)))
        if covered[1:] != [1] * 16:
            raise SystemExit(f"{path}: {g['format']} {g['n']}x{g['k']}: rules must cover rows 1..16 exactly once")
        if len(parts) > 1:
            raise SystemExit(f"{path}: nvfp4 {g['n']}x{g['k']}: one K partition per shape, got {sorted(parts)}")
    return rules


def flash_gqa_rules(path, table, sid):
    rules = []
    fields = ("nh", "nkv", "hd", "keys", "hb")
    required = {"fp8", "rows", *fields}
    allowed = required | {"partial_history"}
    for rule in table.get("flash_gqa", []):
        if not required.issubset(rule) or not set(rule).issubset(allowed) or rule["fp8"] is not True:
            raise SystemExit(f"{path}: flash_gqa takes fp8 = true, rows, {', '.join(fields)}, and optional partial_history")
        if any(type(rule[f]) is not int or not 0 < rule[f] <= INF for f in fields):
            raise SystemExit(f"{path}: flash_gqa dimensions and hb must be positive integers")
        partial_history = rule.get("partial_history", False)
        if type(partial_history) is not bool:
            raise SystemExit(f"{path}: flash_gqa partial_history takes true or false, not {partial_history!r}")
        nh, nkv, hd, keys, hb = (rule[f] for f in fields)
        raw_rows = rule["rows"]
        if type(raw_rows) is int and 0 < raw_rows <= INF:
            exact_rows = raw_rows
            row_min, row_max = (1, 511) if raw_rows < 512 else (512, INF)
        elif (isinstance(raw_rows, list) and len(raw_rows) == 2
              and all(type(v) is int and 0 < v <= INF for v in raw_rows) and raw_rows[0] <= raw_rows[1]):
            row_min, row_max = raw_rows
            exact_rows = row_min if row_min == row_max else 0
        else:
            raise SystemExit(f"{path}: flash_gqa rows must be a positive int or [lo, hi]")
        if (nh, nkv, hd) != (24, 4, 256) or hb not in (2, 3, 6):
            raise SystemExit(f"{path}: flash_gqa configuration is not compiled")
        if any(r[0] == sid and r[1] == nh and r[2] == nkv and r[3] == hd and r[5] == keys
               and r[7] <= row_max and row_min <= r[8] for r in rules):
            raise SystemExit(f"{path}: duplicate flash_gqa rule for {(nh, nkv, hd, raw_rows, keys)}")
        rules.append((sid, nh, nkv, hd, exact_rows, keys, hb, row_min, row_max, int(partial_history)))
    return rules


def gdn_rules(path, table, sid):
    entry = table.get("gdn")
    if entry is None:
        return []
    fields = ("round_max_rows", "prep_group_from", "prep_group_step", "gated_norm_group_from", "gated_norm_group_step")
    if not isinstance(entry, dict) or set(entry) != set(fields):
        raise SystemExit(f"{path}: [gdn] takes {', '.join(fields)}")
    if any(type(entry[f]) is not int for f in fields):
        raise SystemExit(f"{path}: [gdn] fields must be integers")
    rmax, p_from, p_step, gn_from, gn_step = (entry[f] for f in fields)
    if not 1 <= rmax <= 8:
        raise SystemExit(f"{path}: [gdn] round_max_rows must be within 1..8")
    if not 1 <= p_from <= INF or p_step not in (1, 2, 4):
        raise SystemExit(f"{path}: [gdn] prep_group_from >= 1 and prep_group_step in (1, 2, 4)")
    if not 1 <= gn_from <= INF or gn_step not in (1, 2, 4):
        raise SystemExit(f"{path}: [gdn] gated_norm_group_from >= 1 and gated_norm_group_step in (1, 2, 4)")
    return [(sid, rmax, p_from, p_step, gn_from, gn_step)]


def attention_rows_rules(path, table, sid):
    entries = table.get("attention_rows", [])
    if not isinstance(entries, list):
        raise SystemExit(f"{path}: attention_rows takes an array of tables")
    rules = []
    for rule in entries:
        if not isinstance(rule, dict) or set(rule) != {"rows", "max_warps", "min_blocks"}:
            raise SystemExit(f"{path}: attention_rows takes rows, max_warps and min_blocks")
        rows = rule["rows"]
        if (not isinstance(rows, list) or len(rows) != 2 or any(type(r) is not int for r in rows)
                or not 1 <= rows[0] <= rows[1] <= 16):
            raise SystemExit(f"{path}: attention_rows takes a row range within 1..16")
        lo, hi = rows
        config = (rule["max_warps"], rule["min_blocks"])
        if any(type(v) is not int for v in config) or config not in ((8, 1), (6, 2), (8, 2)):
            raise SystemExit(f"{path}: attention_rows configuration {config} is not compiled")
        if any(r[1] <= hi and lo <= r[2] for r in rules):
            raise SystemExit(f"{path}: overlapping attention_rows range {rows}")
        rules.append((sid, lo, hi, *config))
    return rules


def flash_gqa_split_rules(path, table, sid):
    rules = []
    int_fields = ("nh", "nkv", "hd", "prefix_min", "hb", "splits")
    all_fields = set(int_fields) | {"rows"}
    for rule in table.get("flash_gqa_split", []):
        if set(rule) != all_fields or any(type(rule[f]) is not int or not 0 < rule[f] <= INF for f in int_fields):
            raise SystemExit(f"{path}: flash_gqa_split takes positive integers for {', '.join(int_fields)} and rows = [lo, hi]")
        rows = rule["rows"]
        if (not isinstance(rows, list) or len(rows) != 2 or any(type(r) is not int for r in rows)
                or not 17 <= rows[0] <= rows[1] <= INF):
            raise SystemExit(f"{path}: flash_gqa_split takes a row range within 17..{INF}")
        row_min, row_max = rows
        nh, nkv, hd, prefix_min, hb, splits = (rule[f] for f in int_fields)
        if hd != 256 or nh % nkv or hb not in (2, 3, 6) or not 2 <= splits <= 8:
            raise SystemExit(f"{path}: flash_gqa_split configuration is not compiled")
        if prefix_min < 128 * splits:
            raise SystemExit(f"{path}: flash_gqa_split needs a long prefix")
        shape = sid, nh, nkv, hd
        if any(r[:len(shape)] == shape and r[5] <= row_max and row_min <= r[6] for r in rules):
            raise SystemExit(f"{path}: overlapping flash_gqa_split row range {rows} for {shape[1:]}")
        rules.append((*shape, prefix_min, row_min, row_max, hb, splits))
    return rules


REL_FLASH_BLOCKS = ((1, 64), (3, 32), (3, 64))  # (query heads, rows of each) a block: the kernels compiled


def rel_flash_rules(path, table, sid):
    """What a block of the relative-position attention's prompt-pass kernel takes at a head shape and cache type: a
    head (64 rows), or the KV head's whole group with 32 rows of each head (rows left out) or 64 (the kernels
    compiled: head dim 128, three query heads a KV head).  (sku, fp8, nh, nkv, hd, heads, rows)."""
    rules = []
    fields = ("nh", "nkv", "hd", "heads")
    for rule in table.get("rel_flash", []):
        ints = fields + (("rows",) if "rows" in rule else ())
        if (set(rule) - {"rows"} != {"fp8", *fields} or type(rule["fp8"]) is not bool
                or any(type(rule[f]) is not int or not 0 < rule[f] <= INF for f in ints)):
            raise SystemExit(f"{path}: rel_flash takes fp8 = true or false and positive integers for "
                             f"{', '.join(fields)} and maybe rows")
        nh, nkv, hd, heads = (rule[f] for f in fields)
        rows = rule.get("rows", 64 if heads == 1 else 32)
        if hd != 128 or nh != 3 * nkv or (heads, rows) not in REL_FLASH_BLOCKS:
            raise SystemExit(f"{path}: rel_flash configuration is not compiled (head dim 128, three query heads a KV "
                             "head; heads 1 with 64 rows, or heads 3 with 32 or 64)")
        shape = (sid, int(rule["fp8"]), nh, nkv, hd)
        if any(r[:5] == shape for r in rules):
            raise SystemExit(f"{path}: duplicate rel_flash rule for {shape[1:]}")
        rules.append((*shape, heads, rows))
    return rules


def blocks_decode_once_rules(path, table, sid):
    """Per-GPU measured equal-work row crossover for decode-once + int8 GEMM.

    Each [[blocks_decode_once]] entry names `types` (subset of DECODE_ONCE_TYPES), `min_rows` (>= 17),
    and optional exact shape `n` and/or `k` (0 = wildcard; `k` must be a multiple of 256 when given).
    GPUs without entries keep the existing blocks_q8 path and allocate 0 staging bytes.
    """
    entries = table.get("blocks_decode_once", [])
    if not isinstance(entries, list):
        raise SystemExit(f"{path}: blocks_decode_once takes an array of tables")
    rules = []
    seen = set()
    for rule in entries:
        if not isinstance(rule, dict) or not {"types", "min_rows"} <= set(rule) or set(rule) - {"types", "n", "k", "min_rows"}:
            raise SystemExit(f"{path}: blocks_decode_once takes types, min_rows, and optional n and k: {rule}")
        types = rule["types"]
        if not isinstance(types, list) or not types or any(not isinstance(t, str) or t not in DECODE_ONCE_TYPES for t in types):
            raise SystemExit(f"{path}: blocks_decode_once types must be a non-empty subset of {sorted(DECODE_ONCE_TYPES)}: {rule}")
        if len(types) != len(set(types)):
            raise SystemExit(f"{path}: duplicate type in blocks_decode_once rule: {rule}")
        min_rows = rule["min_rows"]
        if type(min_rows) is not int or not MIN_PASS_ROWS <= min_rows <= INF:
            raise SystemExit(f"{path}: blocks_decode_once min_rows must be an int in {MIN_PASS_ROWS}..{INF}: {rule}")
        n = rule.get("n", 0)
        k = rule.get("k", 0)
        if type(n) is not int or not 0 <= n <= INF or ("n" in rule and n == 0):
            raise SystemExit(f"{path}: blocks_decode_once n must be a positive int when given: {rule}")
        if type(k) is not int or not 0 <= k <= INF or ("k" in rule and (k == 0 or k % 256 != 0)):
            raise SystemExit(f"{path}: blocks_decode_once k must be a positive multiple of 256 when given: {rule}")
        for t in types:
            key_entry = (sid, t, n, k)
            if key_entry in seen:
                raise SystemExit(f"{path}: duplicate blocks_decode_once rule for {(t, n, k)}")
            seen.add(key_entry)
            rules.append((sid, t, n, k, min_rows))
    return rules


# section -> (shape keys, value keys, the least rows a band may start at)
PREFILL_SHAPE_SECTIONS = {
    "rel_flash_heads": (("nh", "nkv", "hd", "kv", "d_rel", "rel_extent", "window"), (), MIN_PASS_ROWS),
    "route_pass": (("experts", "k", "weights"), ("rows_a_block",), 257),  # fewer rows: linear_f32_pass and moe_route
    "prefill_tc": (("n", "k"), ("cfg",), MIN_PASS_ROWS),
    "q8_0_tiles": (("n", "k"), (), MIN_PASS_ROWS),
}
TC_CONFIGS = 8  # gemm_prefill.cu kTcTiles
# the keys naming a dtype: their values, in the order of the 0 / 1 the tables emit (prefill_shapes.h's bool)
PREFILL_SHAPE_DTYPES = {"kv": ("binary16", "fp8"), "weights": ("float32", "bf16")}


def prefill_shape_rules(path, table, sid, section):
    """A table's [[section]] entries as rows (sid, *shape, lo, hi, *values): shapes and row bands a GPU's own."""
    shape_keys, value_keys, rows_from = PREFILL_SHAPE_SECTIONS[section]
    entries = table.get(section, [])
    if not isinstance(entries, list):
        raise SystemExit(f"{path}: {section} takes an array of tables")
    fields = (*shape_keys, "rows", *value_keys)
    rules = []
    for rule in entries:
        if not isinstance(rule, dict) or set(rule) != set(fields):
            raise SystemExit(f"{path}: {section} takes {', '.join(fields)}")
        rows = rule["rows"]
        if (not isinstance(rows, list) or len(rows) != 2 or any(type(r) is not int for r in rows)
                or not rows_from <= rows[0] <= rows[1] <= INF):
            raise SystemExit(f"{path}: {section} takes rows = [lo, hi] within {rows_from}..{INF}")
        for f in shape_keys:
            if f in PREFILL_SHAPE_DTYPES and rule[f] not in PREFILL_SHAPE_DTYPES[f]:
                names = " or ".join(f'"{v}"' for v in PREFILL_SHAPE_DTYPES[f])
                raise SystemExit(f"{path}: {section} takes {f} = {names}")
        if any(type(rule[f]) is not int or not 0 <= rule[f] <= INF for f in (*shape_keys, *value_keys)
               if f not in PREFILL_SHAPE_DTYPES):
            raise SystemExit(f"{path}: {section} takes integers")
        if section == "rel_flash_heads":
            if rule["hd"] != 128 or rule["nkv"] < 1 or rule["nh"] != 3 * rule["nkv"]:
                raise SystemExit(f"{path}: rel_flash_heads takes the grouped kernel's shapes (nh = 3 nkv, hd 128)")
            if rule["rel_extent"] < 1:
                raise SystemExit(f"{path}: rel_flash_heads takes rel_extent >= 1")
            if not 1 <= rule["d_rel"] <= 64:
                raise SystemExit(f"{path}: rel_flash_heads takes d_rel within 1..64 (launch_rel_flash)")
        shape = tuple(PREFILL_SHAPE_DTYPES[f].index(rule[f]) if f in PREFILL_SHAPE_DTYPES else rule[f]
                      for f in shape_keys)
        if section == "route_pass" and (not 33 <= rule["experts"] <= 128 or rule["k"] < 8 or rule["k"] % 8
                                        or rule["rows_a_block"] not in (8, 16, 24)):
            raise SystemExit(f"{path}: route_pass takes 33..128 experts, k % 8 == 0 and rows_a_block 8, 16 or 24")
        if section == "prefill_tc" and (rule["n"] < 1 or rule["k"] < 32 or rule["k"] % 32 or rule["cfg"] >= TC_CONFIGS):
            raise SystemExit(f"{path}: prefill_tc takes n, k % 32 == 0 and cfg below {TC_CONFIGS}")
        if section == "q8_0_tiles" and (rule["n"] < 1024 or rule["k"] < 64 or rule["k"] % 64):
            raise SystemExit(f"{path}: q8_0_tiles takes n >= 1024 and k % 64 == 0 (gemm_q8_0_pass_takes)")
        lo, hi = rows
        head = (sid, *shape)
        if any(r[:len(head)] == head and r[len(head)] <= hi and lo <= r[len(head) + 1] for r in rules):
            raise SystemExit(f"{path}: overlapping {section} range {rows}")
        rules.append((*head, lo, hi, *(rule[f] for f in value_keys)))
    return rules


def strata_placement_rules(path, table, sid):
    fields = ("copies", "host", "bits", "nkv", "hd", "min_capacity", "edge_host")
    rules = []
    for rule in table.get("strata_placement", []):
        if set(rule) != set(fields) or any(type(rule[f]) is not int or not 0 < rule[f] <= INF for f in fields):
            raise SystemExit(f"{path}: strata_placement takes positive integers for {', '.join(fields)}")
        copies, host, bits, nkv, hd, capacity, edge = (rule[f] for f in fields)
        if host >= copies or 2 * edge > host or bits not in (2, 3, 4):
            raise SystemExit(f"{path}: invalid strata_placement host count, edges or bit width")
        shape = sid, copies, host, bits, nkv, hd
        if any(r[:len(shape)] == shape for r in rules):
            raise SystemExit(f"{path}: duplicate strata_placement for {shape[1:]}")
        rules.append((*shape, capacity, edge))
    return rules


def parse_arch(arch) -> int | None:
    """Parse a compute capability string like '8.9' into major * 10 + minor (89), or None if invalid."""
    major, dot, minor = str(arch).partition(".")
    if dot and major.isdigit() and minor.isdigit() and len(minor) == 1:
        return int(major) * 10 + int(minor)
    return None


def table_arch(path: str, table: dict) -> int:
    """Compute capability (80, 86, 89, 90, 100, 120) a table belongs to from its path or architectures, else 0."""
    archs = [cc for arch in table.get("architectures", []) if (cc := parse_arch(arch)) is not None]
    if len(set(archs)) == 1:
        return archs[0]
    m = re.search(r"(?:^|[\\/])sm(\d+)(?:[\\/]|$)", path)
    return int(m.group(1)) if m else 0


ARCH_BUCKETS = (80, 86, 89, 90, 100, 120, 0)  # 0: union of all tables + defaults


def compute_reachability(c: Compiled, skus, sku_archs, rules, families, sku_counts=None):
    """Exact first-match reachable kernel bitmasks per compute-capability bucket (for pruned release builds).

    Bucket 80 includes sm_80, sm_86 and sm_89 tables because an sm_80 cubin serves all three via CUDA minor-version
    binary compatibility. Every bucket includes the defaults (-1) so tuning=defaults never hits an uncompiled kernel.
    """
    fam_by_sku = {sku: fam for sku, fam in families}
    defaults = fam_by_sku[-1]

    def resolve(sid, family):
        s = sid
        while s >= 0:
            if s in fam_by_sku and family in fam_by_sku[s]:
                return fam_by_sku[s][family]
            s = skus[s][2]
        return defaults[family]

    def skus_for_bucket(bucket):
        if bucket == 0:
            return list(range(len(skus))) + [-1]
        accept = {80, 86, 89, 0} if bucket == 80 else {bucket, 0}
        return [sid for sid, cc in enumerate(sku_archs) if cc in accept] + [-1]

    dt_idx = {dt: i for i, dt in enumerate(GGML_TYPES)}
    n_b, n_dt = len(ARCH_BUCKETS), len(GGML_TYPES)
    round_dp4a = [[0] * n_dt for _ in range(n_b)]
    round_stack = [[0] * n_dt for _ in range(n_b)]
    round_glu = [[0] * n_dt for _ in range(n_b)]
    round_tc = [[0] * n_dt for _ in range(n_b)]
    blocks_q8 = [[0] * n_dt for _ in range(n_b)]
    blocks_skinny = [0] * n_b
    bf16_mask = [[0, 0] for _ in range(n_b)]
    w12_mask = [[0, 0] for _ in range(n_b)]
    fp4_mask = [[0, 0] for _ in range(n_b)]
    mt_mask = [0] * n_b  # bf16_mt configurations (k_gemm_skinny_mt, 17..64 rows)
    # moe_dp4a configurations for fused gate|up by rows band (0: rows == 1, 1: rows >= 2);
    # the original tiles stay compiled for every type in both bands (and for down / unfused projections).
    orig_bit = 1 << c.moe.index(MOE_ORIGINAL)
    moe = [[[orig_bit] * n_dt for _ in range(2)] for _ in range(n_b)]

    # Per-SKU shape rules; bf16_rows and bf16_draft (fmt 3, 4) name bf16_mt configurations, not a 1..16-row kernel's
    rules_by_sku = {}
    for sid, fmt, n, k, lo, hi, cfg, _ in rules:
        rules_by_sku.setdefault(sid, []).append((fmt, lo, hi, cfg))

    for bi, bucket in enumerate(ARCH_BUCKETS):
        bskus = skus_for_bucket(bucket)
        # bf16 / w12 / fp4 (a bf16 rule with a box of shapes: its configuration too, whatever the shapes)
        for sid in bskus:
            for lo, hi, *_, cfg, _ in resolve(sid, "bf16"):
                if lo <= 8:
                    bf16_mask[bi][0] |= 1 << cfg
                    w12_mask[bi][0] |= 1 << cfg
                if hi > 8:
                    bf16_mask[bi][1] |= 1 << cfg
                    w12_mask[bi][1] |= 1 << cfg
            for cfg in resolve(sid, "nvfp4"):
                fp4_mask[bi][0] |= 1 << cfg
                fp4_mask[bi][1] |= 1 << cfg
            for _, _, _, cfg in resolve(sid, "blocks"):
                blocks_skinny[bi] |= 1 << cfg
            # 17..64 rows: a round's rules, a drafting pass's in both K partitions
            for family in ("bf16_rows", "bf16_draft"):
                for _, _, *cfgs in resolve(sid, family):
                    for cfg in cfgs:
                        mt_mask[bi] |= 1 << cfg
            if sid >= 0:
                # Include inherited shape rules too
                s = sid
                while s >= 0:
                    for fmt, lo, hi, cfg in rules_by_sku.get(s, ()):
                        if fmt >= 3:
                            mt_mask[bi] |= 1 << cfg
                            continue
                        target = bf16_mask if fmt == 0 else fp4_mask if fmt == 1 else w12_mask
                        if lo <= 8:
                            target[bi][0] |= 1 << cfg
                        if hi > 8:
                            target[bi][1] |= 1 << cfg
                            if fmt == 1:
                                # gemm_fp4_rows chunks >16 rows into 16-row slices; the last slice may be 1..8 rows.
                                target[bi][0] |= 1 << cfg
                    s = skus[s][2]
        # blocks_q8 (exact first-match)
        for sid in bskus:
            q8r = resolve(sid, "blocks_q8")
            q8_rows = sorted({17, INF} | {v for _, lo, hi, _, _ in q8r for v in (lo, hi)})
            q8_ns = sorted({1, INF} | {v for _, _, _, nmax, _ in q8r for v in (nmax, nmax + 1) if v <= INF})
            for dt in GGML_TYPES:
                di = dt_idx[dt]
                for rows in q8_rows:
                    for n in q8_ns:
                        for types, lo, hi, nmax, cfg in q8r:
                            if (not types or dt in types) and lo <= rows <= hi and n <= nmax:
                                blocks_q8[bi][di] |= 1 << cfg
                                break
        # blocks_round (exact first-match, plus GLU at rows == 1 & N >= 128 and stack at 2048 < N <= 65536 with S != 2)
        for sid in bskus:
            rr = resolve(sid, "blocks_round")
            ns = sorted({1, 128, 2049, 65536, INF} | {v for _, _, _, nmin, nmax, _, _ in rr for v in (nmin + 1, nmax, nmax + 1) if v <= INF})
            for dt in GGML_TYPES:
                di = dt_idx[dt]
                for rows in range(1, 17):
                    for n in ns:
                        for types, lo, hi, nmin, nmax, cfg, eng in rr:
                            if (not types or dt in types) and lo <= rows <= hi and nmin < n <= nmax:
                                if eng == 0:
                                    round_dp4a[bi][di] |= 1 << cfg
                                    r_cfg, _, _, _, s_cfg, p_cfg = c.rounds[cfg]
                                    if 2048 < n <= 65536 and s_cfg != 2:
                                        round_stack[bi][di] |= 1 << cfg
                                    if rows == 1 and n >= 128 and s_cfg != 2 and p_cfg == 1 and r_cfg <= 4:
                                        round_glu[bi][di] |= 1 << cfg
                                elif eng == 1:
                                    round_tc[bi][di] |= 1 << (0 if rows <= 8 else 1)
                                elif eng == 2:
                                    round_tc[bi][di] |= 1 << (2 if rows <= 8 else 1)
                                elif eng == 3:
                                    # split falls back to mma if scratch/smem does not fit
                                    round_tc[bi][di] |= (1 << (3 if rows <= 8 else 4)) | (1 << (0 if rows <= 8 else 1))
                                elif eng == 4:
                                    # split_columns falls back to split8 then mma8
                                    round_tc[bi][di] |= (1 << 5) | (1 << 3) | (1 << 0)
                                elif eng == 5:
                                    round_tc[bi][di] |= 1 << (6 if rows <= 8 else 7)
                                elif eng == 6:
                                    round_tc[bi][di] |= (1 << (8 if rows <= 8 else 9)) | (1 << (0 if rows <= 8 else 1))
                                elif eng == 7:
                                    round_tc[bi][di] |= 1 << (10 if rows <= 8 else 11)
                                break
        # blocks_round_wide: the split kernel's launch of a wide round's rows, every type (bit 12, kernels.cuh's
        # kRoundWideTcBit: bits 0 to 11 are the kernels of rounds of 16 rows or fewer)
        wide = (sku_counts or {}).get("blocks_round_wide") or [0] * len(skus)
        if any(sid >= 0 and wide[sid] > 16 for sid in bskus):
            for di in range(n_dt):
                round_tc[bi][di] |= 1 << ROUND_WIDE_TC_BIT
        # moe_gate_up (exact first-match by type and rows; band 0: rows == 1, band 1: rows >= 2)
        for sid in bskus:
            mr = resolve(sid, "moe_gate_up")
            probes = sorted({1, 2, INF} | {v for _, lo, hi, _ in mr for v in (lo, hi, hi + 1) if v <= INF})
            for dt in GGML_TYPES:
                di = dt_idx[dt]
                for rows in probes:
                    for types, lo, hi, cfg in mr:
                        if (not types or dt in types) and lo <= rows <= hi:
                            moe[bi][0 if rows == 1 else 1][di] |= 1 << cfg
                            break
    return {
        "round_dp4a": round_dp4a, "round_stack": round_stack, "round_glu": round_glu,
        "round_tc": round_tc, "blocks_q8": blocks_q8, "blocks_skinny": blocks_skinny,
        "bf16": bf16_mask, "w12": w12_mask, "fp4": fp4_mask, "mt": mt_mask, "moe": moe,
    }


def emit(c: Compiled, skus, rules, families, archs=(), flash_gqa=(), strata_placement=(), sku_archs=None,
         expert_prefill=(), attention_rows=(), flash_gqa_split=(), gdn=(), rel_flash=(), sku_counts=None,
         expert_by_type=None, blocks_decode_once=(), prefill_shapes=None) -> str:
    """families: (sku, {family: rules}), the skus' first, the defaults (sku -1) last; archs: (cc, sku)."""
    out = ["// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0",
           "// Generated by tools/codegen/gen_gemm_tables.py from backends/cuda/variants: do not edit.", "#pragma once", "",
           '#include "flyx/backend_abi.h"', ""]

    def emit_xmacro(macro: str, comment: str, items):
        out.append(f"// {comment}")
        out.append(f"#define {macro}(X) \\")
        out.extend(f"  X({i}, {', '.join(str(x) for x in v)}) \\" for i, v in enumerate(items))
        out.append("")
        out.append(f"#define {macro}_COUNT {len(items)}")

    emit_xmacro("FLYX_BF16_SKINNY", "X(index, nt, warps, unroll)", c.bf16)
    emit_xmacro("FLYX_BF16_MT", "X(index, nt, chunks, unroll, parts)", c.mt)
    emit_xmacro("FLYX_FP4_SKINNY", "X(index, span, chunks, nt, warps, unroll)", c.fp4)
    emit_xmacro("FLYX_BLOCKS_SKINNY", "X(index, nt, nw, kw)", c.blocks)
    emit_xmacro("FLYX_BLOCKS_Q8", "X(index, bn, qk, bm)", c.q8)
    emit_xmacro("FLYX_BLOCKS_ROUND", "X(index, rows, columns, ahead, warps, staged, parts)", c.rounds)
    emit_xmacro("FLYX_MOE_DP4A", "X(index, columns, units): 0 and 0, the original tiles", c.moe)
    out.append("")
    out.append("namespace flyx::cuda::tables {")
    out.append("// The families of rules a table may have beside its shapes (bit i: the i-th), as the defaults have them.")
    out.append("enum : unsigned {")
    out += [f"  kFamily{''.join(w.capitalize() for w in f.split('_'))} = {1 << i}u," for i, f in enumerate(FAMILIES)]
    out.append("};")
    out.append("// How kernels launch on this GPU unless the options say otherwise: pdl, as programmatic dependents;")
    out.append("// skinny_l1, the 1..16-row bf16 GEMM with the least shared memory carveout that keeps its occupancy")
    out.append("// where the rule that serves it does not say (Rule::l1, Bf16Rule::l1); moe_bf16_k64, a bf16 experts'")
    out.append("// prefill pass in k-tiles of 64 (moe_bf16_pass);")
    out.append("// nvfp4_planes_kib: an NVFP4 stack's round set has its planes that far into its scratch (lay_out)")
    out.append("struct Sku { const char* name; const char* const* devices; int n_devices; int parent; unsigned families; "
               + " ".join(f"bool {f};" for f in LAUNCH_FLAGS) + " int nvfp4_planes_kib; };")
    for i, (n, devs, _, _, _) in enumerate(skus):
        lst = ", ".join('"' + x.replace('"', '\\"') + '"' for x in devs) or "nullptr"
        out.append(f"inline const char* const kDevices{i}[] = {{{lst}}};")
    has = {sku: sum(1 << i for i, f in enumerate(FAMILIES) if f in fam) for sku, fam in families}
    out.append("inline const Sku kSkus[] = {")
    out += [f'    {{"{n}", kDevices{i}, {len(devs)}, {p}, {has.get(i, 0)}u, '
            + ", ".join("true" if v else "false" for v in flags) + f", {kib}}},"
            for i, (n, devs, p, flags, kib) in enumerate(skus)]
    if not skus:
        out.append('    {"none", nullptr, 0, -1, 0u, ' + ", ".join("false" for _ in LAUNCH_FLAGS) + ", 0},")
    out.append("};")
    rows_by_sku = expert_prefill or [-1] * max(1, len(skus))
    out.append("inline constexpr int kExpertPrefillRows[] = {" + ", ".join(map(str, rows_by_sku)) + "};")
    out.append("// The guessed experts a round asks L2 for before a sparse MoE, a one-row round and a round of more rows "
               "(0: the options' defaults); the blocks a launch's weights are asked of L2 from ahead of it (0: none are); "
               "the rows of a wide round one launch of a packed GEMM in 8 bits takes (0: 16 rows a launch); the waves "
               "of blocks a wide round's relative attention launch takes (0: the rule of 16 rows) and the least blocks "
               "it gives a row and KV head; the rows times controllers of a loop_control launch from which a gate "
               "block takes two outputs, and four (0: the table names none); the far key tiles of relative attention "
               "from which a round's row takes them on binary16 tensor cores (0: never) and the rows times far keys "
               "from which a prompt pass takes them on a kernel of their own (0: never); the rows a round of several "
               "sequences takes in all (0: FLYX_MAX_ROWS).")
    for key, array, *_ in SKU_COUNTS:
        counts = (sku_counts or {}).get(key) or [0] * max(1, len(skus))
        out.append(f"inline constexpr int {array}[] = {{" + ", ".join(map(str, counts)) + "};")
    out.append("// The rows from which a staged packed expert dp4a GEMM takes whole experts as its tasks, and the "
               "pairs from which such a task takes its task slots in parts, by GPU and block type "
               "([sku][ggml_type_index]; 0: never).")
    for key, array, _, _, _ in EXPERT_BY_TYPE:
        tasks = (expert_by_type or {}).get(key) or [None] * max(1, len(skus))
        out.append(f"inline constexpr int {array}[][{len(GGML_TYPES)}] = {{")
        for by_type in tasks:
            out.append("    {" + ", ".join(str((by_type or {}).get(t, 0)) for t in GGML_TYPES) + "},")
        out.append("};")
    out.append(f"inline constexpr int kSkuCount = {len(skus)};")
    out.append("// The table of a GPU that has none of its own, by its compute capability (major * 10 + minor).")
    out.append("struct ArchTable { int cc, sku; };")
    out.append("inline const ArchTable kArchTables[] = {")
    out += [f"    {{{cc}, {sku}}}," for cc, sku in archs]
    if not archs:
        out.append("    {-1, -1},")
    out.append("};")
    out.append(f"inline constexpr int kArchTableCount = {len(archs)};")
    out.append("// The sku whose rules of `family` serve a GPU of table `tuning`: its own, or the nearest it inherits that")
    out.append("// has them; -1: the defaults.")
    out.append("inline int rules_sku(int tuning, unsigned family) {")
    out.append("  for (int s = tuning; s >= 0; s = kSkus[s].parent)")
    out.append("    if (kSkus[s].families & family) return s;")
    out.append("  return -1;")
    out.append("}")
    out.append("// fmt: 0 bf16, 1 nvfp4, 2 w12; 3 bf16_rows, 4 bf16_draft (cfg: a bf16_mt configuration).  l1, a")
    out.append("// bf16 rule's carveout (skinny_l1): 1 the least shared memory that keeps its occupancy, 0 the driver's,")
    out.append("// -1 the table's default (Sku::skinny_l1 of the GPU that runs it).")
    out.append("struct Rule { int sku, fmt, n, k, lo, hi, cfg, l1; };")
    out.append("inline const Rule kRules[] = {")
    out += [f"    {{{', '.join(str(v) for v in r)}}}," for r in rules]
    if not rules:
        out.append("    {-1, 0, 0, 0, 0, 0, 0, -1},")
    out.append("};")
    out.append(f"inline constexpr int kRuleCount = {len(rules)};")
    out.append("struct FlashGqaRule { int sku, nh, nkv, hd, rows, keys, hb, row_min, row_max, partial_history; };  // FP8 staged key windows")
    out.append("inline constexpr FlashGqaRule kFlashGqa[] = {")
    out += [f"    {{{', '.join(str(v) for v in r)}}}," for r in flash_gqa]
    if not flash_gqa:
        out.append("    {-1, 0, 0, 0, 0, 0, 0, 0, 0, 0},")
    out.append("};")
    out.append("struct GdnRule { int sku, round_max_rows, prep_group_from, prep_group_step, gated_norm_group_from, gated_norm_group_step; };")
    out.append("inline constexpr GdnRule kGdnRules[] = {")
    out += [f"    {{{', '.join(str(v) for v in r)}}}," for r in gdn]
    if not gdn:
        out.append("    {-1, 0, 0, 0, 0, 0},")
    out.append("};")
    out.append(f"inline constexpr int kGdnRuleCount = {len(gdn)};")
    out.append("struct AttentionRowsRule { int sku, lo, hi, max_warps, min_blocks; };")
    out.append("inline constexpr AttentionRowsRule kAttentionRows[] = {")
    out += [f"    {{{', '.join(str(v) for v in r)}}}," for r in attention_rows]
    if not attention_rows:
        out.append("    {-1, 0, 0, 0, 0},")
    out.append("};")
    out.append(f"inline constexpr int kAttentionRowsCount = {len(attention_rows)};")
    out.append("struct FlashGqaSplitRule { int sku, nh, nkv, hd, prefix_min, row_min, row_max, hb, splits; };")
    out.append("inline constexpr FlashGqaSplitRule kFlashGqaSplit[] = {")
    out += [f"    {{{', '.join(str(v) for v in r)}}}," for r in flash_gqa_split]
    if not flash_gqa_split:
        out.append("    {-1, 0, 0, 0, 0, 0, 0, 0, 0},")
    out.append("};")
    out.append("// Relative-position attention's prompt passes: the query heads a block takes at a head shape and the")
    out.append("// rows of each, over binary16 caches (fp8 0) or FP8 ones")
    out.append("struct RelFlashRule { int sku, fp8, nh, nkv, hd, heads, rows; };")
    out.append("inline constexpr RelFlashRule kRelFlash[] = {")
    out += [f"    {{{', '.join(str(v) for v in r)}}}," for r in rel_flash]
    if not rel_flash:
        out.append("    {-1, 0, 0, 0, 0, 0, 0},")
    out.append("};")
    out.append("struct BlocksDecodeOnceRule { int sku, dtype, n, k, min_rows; };")
    out.append("inline constexpr BlocksDecodeOnceRule kBlocksDecodeOnce[] = {")
    out += [f"    {{{sku}, FLYX_DT_GGML_{t}, {n}, {k}, {mr}}}," for sku, t, n, k, mr in blocks_decode_once]
    if not blocks_decode_once:
        out.append("    {-1, -1, 0, 0, 0},")
    out.append("};")
    out.append(f"inline constexpr int kBlocksDecodeOnceCount = {len(blocks_decode_once)};")
    out.append("// A GPU's own choices between kernels or shapes that give the same bits, by shape and a pass's rows")
    out.append("// (variants/prefill_shapes.h).")
    for section, name, members in (
            ("rel_flash_heads", "RelFlashHeads", "sku, nh, nkv, hd, fp8, d_rel, rel_extent, window, lo, hi"),
            ("route_pass", "RoutePass", "sku, experts, k, bf16, lo, hi, rows_a_block"),
            ("prefill_tc", "PrefillTc", "sku, n, k, lo, hi, cfg"),
            ("q8_0_tiles", "Q8_0Tiles", "sku, n, k, lo, hi")):
        entries = (prefill_shapes or {}).get(section, [])
        struct = name + "Rule"
        out.append(f"struct {struct} {{ int {members}; }};")
        out.append(f"inline constexpr {struct} k{name}[] = {{")
        out += [f"    {{{', '.join(str(v) for v in r)}}}," for r in entries]
        if not entries:
            out.append("    {" + ", ".join(["-1"] + ["0"] * members.count(",")) + "},")
        out.append("};")
        out.append(f"inline constexpr int k{name}Count = {len(entries)};")
    out.append("struct StrataPlacement { int sku, copies, host, bits, nkv, hd, min_capacity, edge_host; };")
    out.append("inline constexpr StrataPlacement kStrataPlacement[] = {")
    out += [f"    {{{', '.join(str(v) for v in r)}}}," for r in strata_placement]
    if not strata_placement:
        out.append("    {-1, 0, 0, 0, 0, 0, 0, 0},")
    out.append("};")

    def rows_of(family):
        return [(sku, r) for sku, fam in families if family in fam for r in fam[family]]
    out.append("// bf16 (and W12) shapes no table lists: by the rows, and the shapes in a box (more than n_min and at")
    out.append("// most n_max columns, K more than k_min and at most k_max), the first rule that takes a GEMM; l1 as")
    out.append("// Rule's.")
    out.append("struct Bf16Rule { int sku, lo, hi, n_min, n_max, k_min, k_max, cfg, l1; };")
    out.append("inline const Bf16Rule kBf16Rows[] = {")
    out += [f"    {{{sku}, {', '.join(str(v) for v in r)}}}," for sku, r in rows_of("bf16")]
    out.append("};")
    out.append("// bf16 shapes no table lists, 17..64 rows (bf16_mt configurations): a round's")
    out.append("struct RowsRule { int sku, lo, hi, cfg; };")
    out.append("inline const RowsRule kBf16RowsRules[] = {")
    out += [f"    {{{sku}, {lo}, {hi}, {cfg}}}," for sku, (lo, hi, cfg) in rows_of("bf16_rows")]
    out.append("};")
    out.append("// A drafting pass's K partition: its chunks by K alone, in every table and at every row count, so the")
    out.append("// weights one launch takes on the same rows each get the sums of a launch of their own.")
    out.append(f"inline constexpr int kDraftLongK = {DRAFT_LONG_K}, kDraftChunks = {DRAFT_CHUNKS[0]}, "
               f"kDraftChunksLong = {DRAFT_CHUNKS[1]};")
    out.append("inline constexpr int draft_chunks(int K) {")
    out.append("  return K >= kDraftLongK ? kDraftChunksLong : kDraftChunks;")
    out.append("}")
    out.append("// bf16 shapes no table lists, 17..64 rows, a drafting pass's: the configuration of each partition")
    out.append("struct DraftRule { int sku, lo, hi, cfg, cfg_long; };")
    out.append("inline const DraftRule kBf16DraftRules[] = {")
    out += [f"    {{{sku}, {lo}, {hi}, {cfg}, {cfg_long}}}," for sku, (lo, hi, cfg, cfg_long) in rows_of("bf16_draft")]
    out.append("};")
    out.append("// NVFP4 shapes no table lists: one configuration (one K partition) for K % 128 == 0, one for the rest")
    out.append("struct Nvfp4Rule { int sku, k128, k64; };")
    out.append("inline const Nvfp4Rule kNvfp4Rules[] = {")
    out += [f"    {{{sku}, {fam['nvfp4'][0]}, {fam['nvfp4'][1]}}}," for sku, fam in families if "nvfp4" in fam]
    out.append("};")
    out.append("struct BlocksRule { int sku, n_max, lo, hi, cfg; };  // layers of up to n_max columns, rows lo..hi")
    out.append("inline const BlocksRule kBlocks[] = {")
    out += [f"    {{{sku}, {n}, {lo}, {hi}, {cfg}}}," for sku, (n, lo, hi, cfg) in rows_of("blocks")]
    out.append("};")
    out.append("// block type (-1: every type no rule names), passes of lo..hi rows, layers of up to n_max columns")
    out.append("struct BlocksQ8Rule { int sku, dtype, lo, hi, n_max, cfg; };")
    out.append("inline const BlocksQ8Rule kBlocksQ8[] = {")
    for sku, (types, lo, hi, n, cfg) in rows_of("blocks_q8"):
        out += ([f"    {{{sku}, FLYX_DT_GGML_{t}, {lo}, {hi}, {n}, {cfg}}}," for t in types]
                or [f"    {{{sku}, -1, {lo}, {hi}, {n}, {cfg}}},"])
    out.append("};")
    out.append("struct BlocksQ8Runs { int sku, n_max, k_max, runs; };  // layers of up to n_max columns and k_max of K")
    out.append("inline const BlocksQ8Runs kBlocksQ8Runs[] = {")
    out += [f"    {{{sku}, {n}, {k}, {r}}}," for sku, (n, k, r) in rows_of("blocks_q8_runs")]
    out.append("};")
    out.append("// block type (-1: every type), rounds of lo..hi rows, layers of more than n_min and at most n_max columns;")
    out.append("// the first rule that matches.  kernel: 0 dp4a in configuration cfg; else tensor cores (cfg -1):")
    out.append("// 1 rows, 2 columns, 3 split, 4 split_columns, 5 warps.")
    out.append("struct BlocksRoundRule { int sku, dtype, lo, hi, n_min, n_max, cfg, kernel; };")
    out.append("// constexpr: a stack's kernels are compiled only in the configurations a rule gives (round_cfg_ruled)")
    out.append("inline constexpr BlocksRoundRule kBlocksRound[] = {")
    for sku, (types, lo, hi, n_min, n_max, cfg, e) in rows_of("blocks_round"):
        out += ([f"    {{{sku}, FLYX_DT_GGML_{t}, {lo}, {hi}, {n_min}, {n_max}, {cfg}, {e}}}," for t in types]
                or [f"    {{{sku}, -1, {lo}, {hi}, {n_min}, {n_max}, {cfg}, {e}}},"])
    out.append("};")
    out.append("// MoE layers' packed expert dp4a GEMMs: the original tiles' configuration (FLYX_MOE_DP4A), every type's;")
    out.append("// the fused gate|up GEMM's rules: block type (-1: every type no rule names), passes of lo..hi rows, the")
    out.append("// first rule that matches.")
    out.append(f"inline constexpr int kMoeDp4aOriginal = {c.moe.index(MOE_ORIGINAL)};")
    out.append("struct MoeGateUpRule { int sku, dtype, lo, hi, cfg; };")
    out.append("inline constexpr MoeGateUpRule kMoeGateUp[] = {")
    for sku, (types, lo, hi, cfg) in rows_of("moe_gate_up"):
        out += ([f"    {{{sku}, FLYX_DT_GGML_{t}, {lo}, {hi}, {cfg}}}," for t in types]
                or [f"    {{{sku}, -1, {lo}, {hi}, {cfg}}},"])
    out.append("};")
    wide = rows_of("wide_prefill")
    out.append("// Prefill passes of an automatic size wider than the engine's own for a model of MXFP4 pass experts:")
    out.append("// an expert getting lo..hi rows of a pass of `rows` rows on average (rows * top_k / n_experts),")
    out.append("// passes of `rows` rows where the weights leave the device `free` bytes or more (wide_prefill; no")
    out.append("// two of a sku overlap).")
    out.append("struct WidePrefillRule { int sku, lo, hi, rows; unsigned long long free; };")
    out.append("inline constexpr WidePrefillRule kWidePrefill[] = {")
    out += [f"    {{{sku}, {lo}, {hi}, {rows}, {free}ull}}," for sku, (lo, hi, rows, free) in wide]
    if not wide:
        out.append("    {-2, 0, 0, 0, 0ull},")
    out.append("};")
    out.append(f"inline constexpr int kWidePrefillCount = {len(wide)};")
    bf16_pass = rows_of("mxfp4_bf16_pass")
    out.append("// The bf16 MXFP4 expert passes' tasks: a sku's first rule whose rows lo..hi hold the pass's and whose e_max")
    out.append("// the rows its experts average (pairs <= e_max * n_experts): tasks of `tasks` rows for every expert, 0 two")
    out.append("// classes (experts of up to 112 rows in tasks of 32, the others in tasks of 128: moe_mxfp4_bf16_pass_plan).")
    out.append("struct Mxfp4Bf16PassRule { int sku, lo, hi, e_max, tasks; };")
    out.append("inline constexpr Mxfp4Bf16PassRule kMxfp4Bf16Pass[] = {")
    out += [f"    {{{sku}, {lo}, {hi}, {e_max}, {tasks}}}," for sku, (lo, hi, e_max, tasks) in bf16_pass]
    out.append("};")
    out.append(f"inline constexpr int kMxfp4Bf16PassCount = {len(bf16_pass)};")
    q8_0_pass = rows_of("q8_0_pass")
    out.append("// Q8_0 linears' prompt passes with inputs in 8 bits on gemm_q8_0_pass's tiles from `rows` rows")
    out.append("// (q8_0_pass, gemm_q8_0_pass_takes; a sku's one rule).")
    out.append("struct Q8_0PassRule { int sku, rows; };")
    out.append("inline constexpr Q8_0PassRule kQ8_0Pass[] = {")
    out += [f"    {{{sku}, {rows}}}," for sku, (rows,) in q8_0_pass]
    out.append("};")
    out.append(f"inline constexpr int kQ8_0PassCount = {len(q8_0_pass)};")
    if sku_archs is None:
        sku_archs = [0] * len(skus)
    reach = compute_reachability(c, skus, sku_archs, rules, families, sku_counts)
    n_buckets = len(ARCH_BUCKETS)
    any_bucket = ARCH_BUCKETS.index(0)
    bucket_doc = " ".join(f"{i}:{'any' if cc == 0 else ('80(8x)' if cc == 80 else cc)}"
                          for i, cc in enumerate(ARCH_BUCKETS))
    bucket_expr = " : ".join(f"cc == {cc} ? {i}" for i, cc in enumerate(ARCH_BUCKETS) if cc) + f" : {any_bucket}"
    out.append("// Per-SKU compute capability (0: any) and exact first-match reachable kernel bitmasks per arch bucket.")
    out.append("inline constexpr int kSkuArch[] = {" + (", ".join(str(a) for a in sku_archs) or "0") + "};")
    out.append(f"inline constexpr int kArchBucketCount = {n_buckets};  // {bucket_doc}")
    out.append(f"inline constexpr int kArchBucketAny = {any_bucket};")
    out.append("#ifdef __CUDACC__")
    out.append("#define FLYX_TABLES_HD __host__ __device__")
    out.append("#else")
    out.append("#define FLYX_TABLES_HD")
    out.append("#endif")
    out.append("FLYX_TABLES_HD constexpr int arch_bucket(int cc) {")
    out.append(f"  return {bucket_expr};")
    out.append("}")
    out.append("FLYX_TABLES_HD constexpr int ggml_type_index(int dtype) {")
    out.append("  switch (dtype) {")
    out += [f"    case FLYX_DT_GGML_{t}: return {i};" for i, t in enumerate(GGML_TYPES)]
    out.append("    default: return -1;")
    out.append("  }")
    out.append("}")
    out.append("#undef FLYX_TABLES_HD")
    def emit_mat(name, mat):
        out.append(f"inline constexpr unsigned {name}[{n_buckets}][{len(GGML_TYPES)}] = {{")
        for row in mat:
            out.append("    {" + ", ".join(f"{v:#x}u" for v in row) + "},")
        out.append("};")
    emit_mat("kReachRoundDp4a", reach["round_dp4a"])
    emit_mat("kReachRoundStack", reach["round_stack"])
    emit_mat("kReachRoundGlu", reach["round_glu"])
    # kReachRoundTc bits: 0:mma8 1:mma16 2:cols8 3:split8 4:split16 5:split_cols8 6:warps8 7:warps16 8:split1_8
    # 9:split1_16 10:warps8_8 11:warps8_16 12:split_wide (ROUND_WIDE_TC_BIT, a wide round's 17 to 32 rows)
    emit_mat("kReachRoundTc", reach["round_tc"])
    emit_mat("kReachBlocksQ8", reach["blocks_q8"])
    # bit i: moe_dp4a configuration i for fused gate|up ([arch_bucket][rows > 1][ggml_type])
    out.append(f"inline constexpr unsigned kReachMoeDp4a[{n_buckets}][2][{len(GGML_TYPES)}] = {{")
    for bmat in reach["moe"]:
        out.append("    {")
        for row in bmat:
            out.append("        {" + ", ".join(f"{v:#x}u" for v in row) + "},")
        out.append("    },")
    out.append("};")
    out.append(f"inline constexpr unsigned kReachBlocksSkinny[{n_buckets}] = {{" +
               ", ".join(f"{v:#x}u" for v in reach["blocks_skinny"]) + "};")
    out.append("inline constexpr unsigned kReachBf16Mt[7] = {" + ", ".join(f"{v:#x}u" for v in reach["mt"]) + "};")
    for name, key_name in (("kReachBf16Skinny", "bf16"), ("kReachW12Skinny", "w12"), ("kReachFp4Skinny", "fp4")):
        out.append(f"inline constexpr unsigned {name}[{n_buckets}][2] = {{" +
                   ", ".join(f"{{{lo:#x}u, {hi:#x}u}}" for lo, hi in reach[key_name]) + "};")
    out.append("}  // namespace flyx::cuda::tables")
    return "\n".join(out) + "\n"


def q8_list(sku: str, by_sku: dict, defaults: list, where: str, seen=()) -> list:
    """The blocks_q8 list a GPU of table `sku` takes, as written: its own (composed with blocks_q8_of's), else its
    parent's, else the defaults'."""
    if sku in seen:
        raise SystemExit(f"{where}: the tables' blocks_q8_of and inherit chain goes round at {sku!r}")
    if sku not in by_sku:
        raise SystemExit(f"{where}: no table of sku {sku!r}")
    path, t = by_sku[sku]
    rules = t.get("rules", {})
    if "blocks_q8_of" in rules:
        of = rules["blocks_q8_of"]
        if not isinstance(of, str) or of not in by_sku or of == sku:
            raise SystemExit(f"{path}: blocks_q8_of names another table's sku, not {of!r}")
        if "blocks_q8" not in rules:
            raise SystemExit(f"{path}: blocks_q8_of takes blocks_q8 rules of this table's own")
        base = q8_list(of, by_sku, defaults, path, (*seen, sku))
        return q8_compose(base, rules["blocks_q8"], f"{path} [rules]")
    if "blocks_q8" in rules:
        return rules["blocks_q8"]
    if t.get("inherit"):
        return q8_list(t["inherit"], by_sku, defaults, path, (*seen, sku))
    return defaults


def _load_toml(path: str) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("tables", nargs="*")
    a = ap.parse_args(argv)
    cand = _load_toml(a.candidates)
    c = Compiled(cand, a.candidates)
    defaults = family_rules(cand["defaults"], f"{a.candidates} [defaults]", c, every=True)

    skus, sku_archs, rules, families, archs, flash_gqa, strata_placement = [], [], [], [], [], [], []
    expert_prefill, attention_rows, flash_gqa_split, gdn, blocks_decode_once = [], [], [], [], []
    rel_flash = []
    sku_counts = {key: [] for key, *_ in SKU_COUNTS}
    expert_by_type = {key: [] for key, *_ in EXPERT_BY_TYPE}
    prefill_shapes = {section: [] for section in PREFILL_SHAPE_SECTIONS}
    tables = [(p, _load_toml(p)) for p in sorted(a.tables)]
    names = [t["sku"] for _, t in tables]
    if len(set(names)) != len(names):
        raise SystemExit(f"two tables name one sku: {names}")
    # A GPU takes the table that names its CUDA device name (gemm_tuning_for): one table a name, or the last would win.
    owner = {}
    for path, t in tables:
        for dev in t.get("devices", []):
            if dev in owner:
                raise SystemExit(f"{path}: device {dev!r} is already named by the table of sku {owner[dev]!r}")
            owner[dev] = t["sku"]
    by_sku = {t["sku"]: (path, t) for path, t in tables}
    for path, t in tables:
        if t.get("inherit") and t["inherit"] not in names:
            raise SystemExit(f"{path}: inherits unknown sku {t['inherit']!r}")
        parent = names.index(t["inherit"]) if t.get("inherit") else -1
        for flag in LAUNCH_FLAGS:
            if not isinstance(t.get(flag, False), bool):
                raise SystemExit(f"{path}: {flag} takes true or false, not {t[flag]!r}")
        rows = t.get("expert_prefill_rows", -1)
        if type(rows) is not int or ("expert_prefill_rows" in t and rows < 2):
            raise SystemExit(f"{path}: expert_prefill_rows takes an integer of at least two")
        expert_prefill.append(rows)
        for key, _, most, what in SKU_COUNTS:
            n = t.get(key)
            if n is not None and (isinstance(n, bool) or not isinstance(n, int) or not 0 <= n <= most):
                raise SystemExit(f"{path}: {key} takes a count of {what} from 0 to {most}, not {n!r}")
            if key == "blocks_round_wide" and n is not None and n not in ROUND_WIDE_ROWS:
                raise SystemExit(f"{path}: blocks_round_wide takes the rows a launch of the split kernel holds "
                                 f"({', '.join(map(str, ROUND_WIDE_ROWS))}), not {n!r}")
            if key == "rel_round_wide_least" and n and not t.get("rel_round_wide_waves"):
                raise SystemExit(f"{path}: rel_round_wide_least goes with rel_round_wide_waves")
            if key == "batch_rows" and n is not None and not BATCH_ROWS[0] <= n <= BATCH_ROWS[1]:
                raise SystemExit(f"{path}: batch_rows takes the rows of a round of several sequences past its 16 "
                                 f"({BATCH_ROWS[0]} to {BATCH_ROWS[1]}), not {n!r}")
            sku_counts[key].append(n)
        if t.get("loop_gate_two") and t.get("loop_gate_four") and t["loop_gate_four"] < t["loop_gate_two"]:
            raise SystemExit(f"{path}: loop_gate_four takes no less than loop_gate_two ({t['loop_gate_two']}), "
                             f"not {t['loop_gate_four']}")
        for key, _, lo, hi, what in EXPERT_BY_TYPE:
            by_type = t.get(key)
            if by_type is not None:
                if not isinstance(by_type, dict) or any(k not in MOE_EXPERT_TYPES for k in by_type):
                    raise SystemExit(f"{path}: {key} takes a table of {what}, by block type "
                                     f"({', '.join(sorted(MOE_EXPERT_TYPES))}), not {by_type!r}")
                for k, n in by_type.items():
                    if isinstance(n, bool) or not isinstance(n, int) or not (n == 0 or lo <= n <= hi):
                        raise SystemExit(f"{path}: {key} takes {what} ({lo} to {hi}) or 0 for {k}, not {n!r}")
                # kernels/moe.cu reads these rules by the table a GPU runs, its own or its architecture's.
                if any(by_type.values()) and t.get("architectures"):
                    raise SystemExit(f"{path}: {key} is one GPU's measurement, which the kernels read by the table: a "
                                     f"table that also serves an architecture's GPUs (architectures = "
                                     f"{t['architectures']!r}) names none")
            expert_by_type[key].append(by_type)
        kib = t.get("nvfp4_planes_kib")
        if kib is not None and (isinstance(kib, bool) or not isinstance(kib, int) or not 0 <= kib <= 1024):
            raise SystemExit(f"{path}: nvfp4_planes_kib takes KiB from 0 to 1024, not {kib!r}")
        skus.append((t["sku"], list(t.get("devices", [])), parent, tuple(t.get(f) for f in LAUNCH_FLAGS), kib))
        sku_archs.append(table_arch(path, t))
        sid = len(skus) - 1
        for arch in t.get("architectures", []):
            cc = parse_arch(arch)
            if cc is None:
                raise SystemExit(f"{path}: architectures takes compute capabilities like \"8.9\", not {arch!r}")
            if any(cc == have for have, _ in archs):
                raise SystemExit(f"{path}: another table already serves compute capability {arch}")
            archs.append((cc, sid))
        rules += shape_rules(path, t, sid, c)
        flash_gqa += flash_gqa_rules(path, t, sid)
        gdn += gdn_rules(path, t, sid)
        attention_rows += attention_rows_rules(path, t, sid)
        for section in PREFILL_SHAPE_SECTIONS:
            prefill_shapes[section] += prefill_shape_rules(path, t, sid, section)
        flash_gqa_split += flash_gqa_split_rules(path, t, sid)
        own_rel_flash = rel_flash_rules(path, t, sid)
        # One section a head shape and cache: a pass's block has one answer in a table (launch_rel_flash asks both).
        for sku, nh, nkv, hd, fp8, *_ in prefill_shapes["rel_flash_heads"]:
            if sku == sid and any(r[1:5] == (fp8, nh, nkv, hd) for r in own_rel_flash):
                raise SystemExit(f"{path}: rel_flash and rel_flash_heads both name the head shape {(nh, nkv, hd)} over "
                                 f"{'FP8' if fp8 else 'binary16'} caches: a table gives a shape's block in one of them")
        rel_flash += own_rel_flash
        blocks_decode_once += blocks_decode_once_rules(path, t, sid)
        strata_placement += strata_placement_rules(path, t, sid)
        rules_d, where = t.get("rules", {}), f"{path} [rules]"
        if "blocks_q8_of" in rules_d:
            rules_d, of = dict(rules_d), rules_d["blocks_q8_of"]
            del rules_d["blocks_q8_of"]
            rules_d["blocks_q8"] = q8_list(t["sku"], by_sku, cand["defaults"]["blocks_q8"], path)
            where += f" (blocks_q8: {of}'s, with this table's lists of types)"
        own = family_rules(rules_d, where, c, every=False, defaults=defaults)
        if own:
            families.append((sid, own))
    for sid, (_, _, parent, _, _) in enumerate(skus):  # an inheritance chain ends
        seen, s = set(), sid
        while s >= 0:
            if s in seen:
                raise SystemExit(f"the tables' inherit chain from {skus[sid][0]} goes round")
            seen.add(s)
            s = skus[s][2]
    # Each launch flag and nvfp4_planes_kib: a table's own, else the nearest inherited table's that says, else off (0).
    resolved = []
    for name, devs, parent, flags, kib in skus:
        values = []
        for i, v in enumerate(flags):
            s = parent
            while v is None and s >= 0:
                v, s = skus[s][3][i], skus[s][2]
            values.append(bool(v))
        s = parent
        while kib is None and s >= 0:
            kib, s = skus[s][4], skus[s][2]
        resolved.append((name, devs, parent, tuple(values), kib or 0))
    # A table's own counts alone: they are its GPU's measurement, which no other table takes.
    sku_counts = {key: [n or 0 for n in counts] for key, counts in sku_counts.items()}
    skus = resolved
    families.append((-1, defaults))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    text = emit(c, skus, rules, families, archs, flash_gqa, strata_placement, sku_archs, expert_prefill,
                attention_rows, flash_gqa_split, gdn, rel_flash=rel_flash, sku_counts=sku_counts,
                expert_by_type=expert_by_type, blocks_decode_once=blocks_decode_once, prefill_shapes=prefill_shapes)
    existing = None
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as f:
            existing = f.read()
    if existing != text:
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
