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
    format = "nvfp4"          # or "bf16"
    n = 18432
    k = 2560
    rules = [{ rows = [1, 8], span = 128, chunks = 4, nt = 1, warps = 4, unroll = 4 }, ...]

and may carry, in its [rules], the GPU's own rules of any family the defaults
have (FAMILIES: written as the defaults write them, checked the same way).  A
lookup takes the rules of a family from the GPU's table, else from the nearest
table it inherits that has them, else the defaults: a family's rules come whole
from one place. A GPU's blocks_round list can end with `{ defaults = true }`
to append the default round rules after its measured type-specific exceptions.
Use `{ inherit = true }` instead to append the parent's round rules, including
its measured exceptions, when that GPU would otherwise be the fallback.
A blocks_round rule that names types may say ``own = true``: its GPU's own
measurement, which a GPU takes only where the table that holds the rule is its
own (kernels/gemm_blocks_round.cu: round_rule, by options.cuh's own_table).  A
GPU whose table takes the list from one it inherits (with `{ inherit = true }`
or without a list of its own) and a GPU that runs the table as its
architecture's go on to the rules after it.
A GPU's blocks_q8 list can be another table's with rules of its own for some
block types: ``blocks_q8_of = "rtx5090"`` beside it takes that table's list (its
own, else as it inherits it, else the defaults') with each list of types the GPU
gives (consecutive rules naming the same types) in place of that table's list of
those types; a list of types that table's has none of goes before its rules for
every other type.  The result is checked as any table's.
[[attention_rows]] entries select launch bounds by row range for FP8 or NVFP4
attention with one or two warps per row (warps_a_row = 1 or 2, default 1; kv =
"fp8" or "nvfp4", default "fp8"; optional head dim hd) and no split-window
state, and may name the key tiles' copy stages (stages) and the rows a block
(rows_a_block): the same bits as the default configuration's. Only the named
SKU uses them.
[[round_splits]] names for a head shape (nh, nkv, hd) the key splits of a
round's attention (round_splits): other bits than the default count's, the same
for every round of the shape whatever its rows; at head dims up to 256 no fewer
than the default 64 (kRoundSplits), the partials strata's rounds and EAGLE-4's
steps write into a round's. Only the named SKU's own GPU takes them; a GPU that
runs the table as its architecture's keeps the default.
[[rel_flash_heads]], [[route_pass]], [[prefill_tc]], [[q8_0_tiles]], [[q5_0_pass]], [[q4_0_pass]] and
[[iq4_nl_pass]] name,
for one shape and a band of a prompt pass's rows, which of two kernels or shapes
with the same bits the named SKU takes: relative attention one head a block
instead of the grouped three-head kernel (for one cache dtype kv = "fp8" or
"binary16", d_rel, the bias table's rel_extent and the exact window, 0 for the full context); the rows a block
of the router's one-launch pass (for one weight dtype, weights = "bf16" or
"float32": the kernels' stagings differ); a bf16 GEMM's tensor-core configuration
(kTcConfigs; kTcTma's TMA pipeline runs where the GPU, sm_120a, and the call
allow it, and its cp.async tile elsewhere); a wide Q8_0 projection on
gemm_q8_0_pass's tiles instead of the TMA kernel; a Q5_0, Q4_0 or IQ4_NL one on
them instead of the blocks_q8 rules'.  Only the named SKU uses them, and only
for a shape it names whole:
a dtype, d_rel or window it does not name keeps the kernel's own choice.
[[rel_flash_block]] names for a head shape (nh, nkv, hd) over one cache dtype
(kv) the block relative attention's prompt passes take there, whatever their
rows, d_rel, rel_extent and window: attn_gqa_block = 0 a head, 1 a KV head's
three query heads with 64 rows of each where they fit (option attn_gqa_block's
values; a pass [[rel_flash_heads]] names takes its head a block).  It is a
measurement of the GPUs the table names: a GPU that runs the table as its
architecture's takes none.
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
KernelOptions::moe_tc does not name a configuration.  ``moe_q8_l1 = true``, Q8_0
and Q5_0 experts' prefill passes (moe_q8_fast) with shared memory for one block
an SM, the rest of it L1 (the driver's carveout holds two).  None changes the bits: a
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
of it (blocks_ahead in kernels/moe.cu: a block's requests reach L2
one after another, so the blocks set the rate the bytes are asked at), a
relative attention group's input projections ``ahead_blocks = 8`` (as the
block starts), a gated delta net's output projection in GGML blocks
``gdn_ahead_blocks = 8`` (as its mixer starts: regions/layers.cpp: gdn_layer)
and a gated delta net or attention block's input projection in GGML blocks
``mixer_ahead_blocks = 8`` (as the MoE block before it ends: regions/plan.cpp:
before_node): each the table's own alone (a count is one GPU's
measurement: a table that inherits takes none, and no GPU that runs the table
as its architecture's takes one), else 0 (the options' defaults of the experts;
no blocks ahead).  And the rows of a
wide round (17 and more) one launch of a GEMM on packed weights with 8-bit
inputs takes, ``blocks_round_wide = true``: the split kernel's launch of 32 rows
(kRoundWideRows, a slice of 16 rows an MMA: kernels/gemm_blocks_round.cu), a table's own, which no table
inherits (a GPU whose table says none, or that runs the table as its
architecture's, takes 16 rows a launch).  And how many blocks of threads a wide
round's relative attention gives a row and KV head (rel_round_ctas in
kernels/rel_attention.cu: as many as the kernel's waves of the blocks the GPU runs at
once hold), ``rel_round_wide_least = 4``, that many at least; a table's own as
well (a GPU whose table names none, or that runs the table as its
architecture's, takes the rule of a round of 16 rows or fewer).
And the outputs a block of loop_control's gate kernel takes (kernels/loop_ctrl.cu:
loop_gate_outs), by a launch's rows times its controllers: the products from
which a block takes two outputs and four, ``loop_gate_two = 6`` and
``loop_gate_four = 18``, a table's own counts, which no table inherits and no
GPU that runs the table as its architecture's takes (a GPU without them keeps
the kernel's rule).  None of them changes a bit.  And the far key tiles of
relative-position attention on a layer without a sliding window (the tiles of
32 keys that lie wholly beyond the bias extent of their rows; kernels/
rel_attention.cu): the tiles from which a round's row takes them on binary16
tensor cores, ``attn_round_far = 128`` (k_rel_round_far; a row's own position
decides, so its bits are the same in a round of any rows), and the rows times
far keys from which a prompt pass takes them on a kernel of their own,
``attn_far_pairs = 1048576`` (k_rel_flash_prefill_far: rel_far_pass); each a
table's own count, which no table inherits and no GPU that runs the table as
its architecture's takes, else 0 (never).  attn_far_pairs changes no bit.
attn_round_far does (the float32 kernel's bits without it): a table names it
for the GPUs it was timed on, with the count its accuracy was held with
(docs/design/numerics.md), and every other GPU keeps 0.
And the widest row of 8-bit inputs of which a round of one row norms a
block's output into the residual and the next block's input in one launch
(norm_add_rmsnorm_split; launchers/rows.cuh: sandwich_q8_takes),
``round_sandwich_q8 = 2816``: a table's own count, which no table inherits and
no GPU that runs the table as its architecture's takes, else 0 (the width a
prompt pass has it at); it changes no bit.
And a round's Hyper-Connection projections (kernels/hyper_connection.cu):
``hc_down_slices = 2``, the rows from which the down projection takes its K in
8 slices over clusters of 8 blocks (k_hc_down_silu_q8_sliced, sm_90 and later),
and ``hc_up_rows4 = 8``, the rows up to which the up projection of 5 rows or
more takes 4 rows a block of 32 columns (8 without); each a table's own count,
which no table inherits and no GPU that runs the table as its architecture's
takes, else 0 (never; 8 rows a block).  Neither changes a bit.
And whether a round's side stream goes ahead of the stream it forks from,
``side_ahead = true`` (BackendOptions::side_ahead: the side stream at the
device's greatest priority, a round's graphs with their kernels' priorities,
and a MoE round's shared expert on it from the layer's input read, beside the
router; backend.h create_side, regions/layers.cpp MoeRun::shared_from_read): a
table's own, which no table inherits and no GPU that runs the table as its
architecture's takes, else off (the side stream at the default priority, and
the shared expert after the routing); it changes no bit.
And whether a DFlash2 session with a selector holds its walk's table of scores,
so that a walk over codebooks on the device scores every step's candidates at
once (selector_walk's pairs in kernels/draft.cu), ``selector_pairs = true``: a
table's own switch, which no table inherits and no GPU that runs the table as
its architecture's takes (a GPU without it walks a step at a time); it changes
no bit.
And whether draft_select_cands' partitioned selector reads a scanner's row
over 4 threads, each with up to 16 loads in flight (k_draft_select_part in
kernels/draft_head.cu), ``select_loads16 = true``: a table's own switch, which
no table inherits and no GPU that runs the table as its architecture's takes (a
GPU without it reads a scanner's row on one thread of 2); it changes no bit.
And whether a target's Q8_0 head on 8-bit inputs is held as planes of its codes,
which a drafted round's greedy choice screens (kernels/head_planes.cu:
head_screen_pick), ``head_screen = true``: a table's own, which no table
inherits and no GPU that runs the table as its architecture's takes (a GPU
whose table says none keeps the head as the file lays it out); it changes no
bit and no token.
And whether the 8-bit rounds' NVFP4 gate|up of 2 to 16 rows keeps two units a
lane in flight, as at one row (kernels/moe_blocks_nvfp4.cu: nvfp4_q8_gu_q8out),
``moe_gu_units2 = true``: a table's own switch, which no table inherits and no
GPU that runs the table as its architecture's takes (a GPU without it keeps one
unit a lane); it changes no bit.
And whether a MoE round's Hyper-Connection scatter after the routed experts
reads its inputs but their rows, and computes the shared expert's gate, before
it waits for their down projection (kernels/hyper_connection.cu:
hc_moe_scatter_rmsnorm's inputs_ahead; BackendOptions::scatter_ahead,
regions/layers.cpp MoeRun::leave), ``scatter_ahead = true``: a table's own,
which no table inherits and no GPU that runs the table as its architecture's
takes (a GPU without it reads them after the wait); it changes no bit.
And whether a DFlash2 drafter's round runs its context step on the rows kept
on the side stream beside the drafter's first layer, joined at that layer's
attention (regions/plan.cpp: kept_context), ``context_beside = true``: a
table's own, which no table inherits and no GPU that runs the table as its
architecture's takes (a GPU without it runs the step ahead of the drafting);
it changes no bit.
``w4a4_tma_rows = 385``: the least rows of a prompt pass from which the dense
W4A4 GEMM (gemm_w4a4.cu) takes its warp-specialized TMA pipeline (configuration
4, where K % 256 == 0) instead of the 128 x 128 tiles, the named SKU's alone
(not inherited; else the kernel's own cut, 513 rows); every configuration gives
a row the same bits.
``[[i8_row_tma]] rows = 1024, n_min = 2048, k_min = 1024``, up to four:
where a Q8_0 prompt pass of 8-bit inputs takes the per-row INT8 TMA GEMM (its
weights requantized per row on each call, gemm_blocks_impl.cuh
try_gemm_i8_row_tma) rather than the Q8_0 TMA kernel: a layer any rule takes,
from its rows on, of at least n_min columns and k_min of K; the named SKU's
alone (else the kernel's own cut, 512 rows).  The per-row path rounds
otherwise, so this moves bits by a pass's rows and its layer's shape alone,
whatever the drafter.

Checked here: every rule names a compiled configuration; the rules of a shape
cover rows 1..16 once; an NVFP4 shape uses one K partition (span, chunks) for
all its rules, because the partition decides the bits and plain decoding must
match verification exactly.

An NVFP4 configuration may name the wide-tile TMA kernel (``bn``, ``cw``,
``stages`` and ``split``, FP4_TMA; a rule names it with the same keys): it runs
where the GPU (sm_120a) and the call allow it, and the plain kernel of the
configuration's ``nt``, ``warps`` and ``unroll`` elsewhere, both with the bits
of its span and chunks.  ``split = 1`` shares each tile's chunks among the
persistent blocks (every SM busy where the tiles are fewer than the SMs) through
partial sums a round set holds only where its GPU's table names such a shape
rule (kNvfp4SplitFloats: the most any of them keeps), so a family rule names
none, and a split rule takes at most ROUND_COUNTS tiles x consumer warps.

An NVFP4 configuration may name the weights-as-A kernel (``wa = 1``, an even
``nt`` and no TMA keys; a rule names it the same way): for 1..8 rows, on code
compiled for sm_120, k_gemm_skinny_fp4_wa multiplies the block's 8 nt weight
rows as the MMA's A operand (16 a tile) by the rows as its B, half the plain
kernel's MMAs; for 9..16 rows and on other GPUs the plain kernel of its ``nt``,
``warps`` and ``unroll`` runs.  Both give the bits of its span and chunks.

bf16 GEMMs of 17..64 rows run on k_gemm_skinny_mt (``bf16_mt``: tile, chunks,
unroll, input parts), with rules of their own by the rows and, per shape, as
the format ``bf16_rows`` (a round's: three parts and 16 chunks, each row the
bits the 1..16-row kernel gives it, so every such configuration gives the same
bits), covering rows 17..64 once.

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
fused gate|up GEMM (``moe_gate_up``) by block type and the pass's rows, and for
their down projection (``moe_down``) by block type, rows and optional ``k_max``
(default: any K).  The original tiles are the one configuration every block type
compiles; non-original full-warp configurations are compiled for MOE_DP4A_TYPES
alone, so only rules naming those types may pick one.  In ``moe_down``, a rule
may instead select the half-warp down tile (``half = 1``, ``2`` or ``4``,
mutually exclusive with ``columns`` and ``units``, ``k_max`` defaulting to 512
and at most 512) for types in MOE_DP4A_HALF_TYPES (the 32-value tables-free
types plus the 256-value MOE_DP4A_TYPES); each type group and the rules for
every other type still end with a full-warp catch-all rule so K > 512 and
``moe_down_half=off`` always resolve to a compiled full-warp configuration.
Every one gives the same bits.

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
I8_ROW_RULES = 4  # a GPU's [[i8_row_tma]] rules at most
BF16_KEYS = ("nt", "warps", "unroll")
# A bf16 family rule's box of shapes, with what a bound left out says: more than n_min and at most n_max columns, K
# more than k_min and at most k_max.
BF16_BOX = {"n_min": 0, "n_max": INF, "k_min": 0, "k_max": INF}
MT_KEYS = ("nt", "chunks", "unroll", "parts")
FP4_KEYS = ("span", "chunks", "nt", "warps", "unroll", "bn", "cw", "stages", "split", "wa")
# An NVFP4 configuration's wide-tile TMA kernel (gemm_decode_nvfp4_tma.cu, sm_120a): weight rows a block (bn, 0: none),
# consumer warps (cw) and stages, the instances FLYX_FP4_TMA_INSTANCES compiles, for spans of 128; a consumer
# warp takes one MMA tile of 16 weight rows (bn = 16 cw); split 1: blocks share tiles' chunks through the scratch's
# fp4_parts, which a round set holds where its GPU's table names such a rule (nvfp4_split_floats); a family rule names
# none.  Left out: none (the plain kernel).  The plain kernel's nt, warps and unroll serve where the TMA kernel cannot
# run (other GPUs, K % 256 != 0): the same bits either way.
# wa 1: the weights-as-A kernel (k_gemm_skinny_fp4_wa, gemm_decode.cu) for 1..8 rows on sm_120 code, the same nt
# (even: pairs of 8-row tiles make its A tiles of 16 weight rows), warps and unroll; left out: 0, none.
FP4_DEFAULTS = {"bn": 0, "cw": 0, "stages": 0, "split": 0, "wa": 0}
# The bits of a family's kReach* mask where it is not 32 (unsigned): the NVFP4 configurations' (kReachFp4Skinny,
# unsigned long long): tiles, K partitions and schedules multiply, and 32 would leave the tuner room for one more.
REACH_BITS = {"fp4": 64}
FP4_TMA = {(0, 0, 0), (128, 8, 3), (64, 4, 4)}
# The counters every scratch holds for split launches, one a tile's consumer warp (launchers/scratch.cuh: kRoundCounts).
ROUND_COUNTS = 4608
BLOCKS_KEYS = ("nt", "nw", "kw")
Q8_KEYS = ("bn", "qk", "bm")
ROUND_KEYS = ("rows", "columns", "ahead", "warps", "staged", "parts")
ROUND_DEFAULTS = {"warps": 8, "staged": 0, "parts": 1}  # a block of 8 warps; the rows read from global memory
# The types k_round_blocks_warps takes (gemm_blocks_round_impl.cuh: WarpsType).
WARPS_TYPES = frozenset({"IQ2_S", "IQ2_XS", "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q4_K", "Q5_K", "Q6_K"})
WARPS8_TYPES = frozenset({"IQ2_S", "IQ2_XS", "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q4_K", "Q5_K"})
ROUND_ROWS = (1, 2, 4, 8, 12, 16)  # the rows a dp4a round kernel holds; a round runs the fewest that take its rows
# The most rows of a round whose stack of runs of different types goes in one launch (gemm_blocks_round.cu
# stack_cfg; kRoundStackRows): only those rounds' configurations are compiled with a stack's runs after the first.
# Qwen3.8-27B UD-IQ3_XXS on an RTX 5070 Ti (stacks=0 against the default, 4 runs each way): 1 row +0.6%, 2 rows
# +0.7% decode with the stack, 4 and 8 rows none (the side stream takes the narrow runs as well); the stacks of
# rounds of 3 to 16 rows were 55 of the 70 MB (uncompressed, sm_80/89/120) of the stack kernels' code.
ROUND_STACK_ROWS = 2


def round_key(d: dict) -> tuple:
    """A dp4a round configuration: (rows held, columns a warp, groups ahead, warps a block, rows staged in shared
    memory: 0 or 1, warps that share a column set, each its part of the rows)."""
    return key({**ROUND_DEFAULTS, **d}, ROUND_KEYS)
# GGML block types by name: FLYX_DT_GGML_<name> in include/flyx/backend_types.h
GGML_TYPES = ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ2_XXS", "IQ2_XS",
              "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "IQ4_NL", "IQ4_XS", "MXFP4", "Q2_0", "NVFP4")
# The families of rules: bit i of a sku's `families` is FAMILIES[i]; the keys each takes in [defaults] or [rules].
FAMILIES = {"bf16": ("bf16",), "nvfp4": ("nvfp4_k128", "nvfp4_k64"), "blocks": ("blocks",),
            "blocks_q8": ("blocks_q8",), "blocks_q8_runs": ("blocks_q8_runs",), "blocks_round": ("blocks_round",),
            "bf16_rows": ("bf16_rows",), "moe_gate_up": ("moe_gate_up",),
            "moe_down": ("moe_down",), "mxfp4_bf16_pass": ("mxfp4_bf16_pass",),
            "q8_0_pass": ("q8_0_pass",)}
# A table's counts, each an array by sku: its key, the array it fills, the most it takes, what it counts.  A count is
# its GPU's measurement: a table's own, 0 where it says none (no table takes an inherited table's).  The guessed
# experts a round prefetches before a sparse MoE; the blocks a launch's weights are asked of L2 from ahead of it, a
# relative attention group's input projections, a gated delta net's output projection and a gated delta net or
# attention block's input projection; the rows of a wide round one launch of a packed GEMM in 8 bits takes
# (blocks_round_wide = true: ROUND_WIDE_ROWS; 0: 16 rows a launch); the least blocks a wide round's relative
# attention gives a row and KV head (0: the rule of a round of 16 rows or
# fewer); the rows times controllers of a loop_control launch (up to 64 rows of three) from which a block of
# its gate kernel takes two outputs, and four (0: the table names none); the far key tiles of relative attention from
# which a round's row takes them on binary16 tensor cores (0: never; a count that changes bits) and the rows times far
# keys from which a prompt pass takes them on a kernel of their own (0: never); the rows from which a round's
# Hyper-Connection down projection takes its K in slices over clusters of blocks (0: never) and the rows up to which
# its up projection takes 4 rows a block from 5 (0: 8 rows a block); whether a round's side stream goes ahead of the
# stream it forks from (side_ahead = true: 1; 0: no); whether a DFlash2 session holds its selector walk's table of
# scores (selector_pairs = true: 1; 0: the walk a step at a time); whether the partitioned draft selector reads a
# scanner's row over 4 threads, each with up to 16 loads in flight (select_loads16 = true: 1; 0: one thread of 2);
# whether a target's Q8_0 head is held as planes, a drafted round's greedy choice screening it (head_screen = true: 1;
# 0: the file's layout); whether the 8-bit rounds' NVFP4 gate|up of 2 to 16 rows keeps two units a lane in flight
# (moe_gu_units2 = true: 1; 0: one); whether a MoE round's Hyper-Connection scatter reads its inputs but the routed
# experts' rows before it waits for their down projection (scatter_ahead = true: 1; 0: after the wait); whether a
# drafted round's context step runs beside its drafting (context_beside = true: 1; 0: ahead of it).
SKU_COUNTS = (("guess_experts", "kGuessExperts", 256, "experts"),
              ("prefetch_experts", "kPrefetchExperts", 256, "experts"),
              ("ahead_blocks", "kAheadBlocks", 64, "blocks"),
              ("gdn_ahead_blocks", "kGdnAheadBlocks", 64, "blocks"),
              ("mixer_ahead_blocks", "kMixerAheadBlocks", 64, "blocks"),
              ("blocks_round_wide", "kBlocksRoundWide", 32, "rows"),
              ("rel_round_wide_least", "kRelRoundWideLeast", 64, "blocks"),
              ("loop_gate_two", "kLoopGateTwo", 192, "rows times controllers"),
              ("loop_gate_four", "kLoopGateFour", 192, "rows times controllers"),
              ("attn_round_far", "kAttnRoundFar", 1 << 20, "far key tiles"),
              ("attn_far_pairs", "kAttnFarPairs", 1 << 30, "rows times far keys"),
              ("round_sandwich_q8", "kRoundSandwichQ8", 8192, "values a row"),
              ("hc_down_slices", "kHcDownSlices", 16, "rows"),
              ("hc_up_rows4", "kHcUpRows4", 16, "rows"),
              ("side_ahead", "kSideAhead", 1, "switch"),
              ("selector_pairs", "kSelectorPairs", 1, "switch"),
              ("select_loads16", "kSelectLoads16", 1, "switch"),
              ("head_screen", "kHeadScreen", 1, "switch"),
              ("moe_gu_units2", "kMoeGuUnits2", 1, "switch"),
              ("scatter_ahead", "kScatterAhead", 1, "switch"),
              ("context_beside", "kContextBeside", 1, "switch"))
# The rows a launch of the split kernel holds, 16 a slice (launchers/types.cuh: kRoundWideRows): blocks_round_wide's.
ROUND_WIDE_ROWS = 32
# The counts a table gives as switches, true or false: the count a table's true stands for.
SKU_SWITCHES = {"blocks_round_wide": ROUND_WIDE_ROWS, "side_ahead": 1, "selector_pairs": 1, "select_loads16": 1,
                "head_screen": 1, "moe_gu_units2": 1, "scatter_ahead": 1, "context_beside": 1}
# The bit of kReachRoundTc that compiles the split kernel of a wide round's rows (gemm_blocks.cuh: kRoundWideTcBit).
ROUND_WIDE_TC_BIT = 12
# MoE layers' packed expert dp4a GEMMs (moe_dp4a): output columns a warp, units a lane has in flight.
MOE_KEYS = ("columns", "units")
MOE_ORIGINAL = (0, 0)  # the original tiles, which every block type compiles
# The types every moe_dp4a configuration is compiled for, the others the original tiles alone (launchers/moe.cuh:
# kMoeDp4aTypes).
MOE_DP4A_TYPES = frozenset({"IQ3_XXS", "IQ3_S", "IQ2_S", "IQ2_XXS", "IQ2_XS", "IQ4_NL", "Q4_K", "Q8_0", "NVFP4"})
# The 32-value tables-free types that default to half-warp C = 2 on original moe_down for K <= 512
# (variants/moe_down.h: is_moe_dp4a_half_default_type).
MOE_DP4A_HALF_DEFAULT_TYPES = frozenset({"Q4_0", "Q5_0", "Q8_0", "IQ4_NL", "NVFP4"})
# All block types k_moe_blocks_q8_dp4a_half supports (launchers/moe.cuh: kMoeDp4aHalfTypes): 32-value tables-free
# types plus 256-value MOE_DP4A_TYPES whose <= 8-lane block/shuffle groups stay inside each 16-lane half-warp.
MOE_DP4A_HALF_TYPES = MOE_DP4A_HALF_DEFAULT_TYPES | MOE_DP4A_TYPES
MOE_DOWN_HALF_CS = (1, 2, 4)
MOE_HALF_MAX_K = 512  # 16 units of 32 values: maximum K for half-warp down tile
# bf16 GEMMs of 17..64 rows on k_gemm_skinny_mt (bf16_mt): a round's in three parts.
MT_PARTS = {"bf16_rows": 3}
MT_ROWS = (17, 64)
# How kernels launch on a table's GPU: true or false, a table's own, else the nearest inherited table's that says, else
# off.  pdl and skinny_l1, the KernelOptions of these names (skinny_l1 where the bf16 rule that serves a GEMM does not
# say: skinny_l1_of); moe_bf16_k64, a bf16 experts' pass's configuration where KernelOptions::moe_tc does not say;
# moe_q8_l1, the carveout of moe_q8_fast's kernel.
LAUNCH_FLAGS = ("pdl", "skinny_l1", "moe_bf16_k64", "moe_q8_l1")
MAX_PREFILL_ROWS = 16384  # a pass's rows at most (the CUDA backend's kMaxPrefillRows)
# The rows kernel's configurations a table may name for FP8 or NVFP4 attention (kernels/attention_rows.cu compiles each
# where a table's GPU runs the code): (max_warps, min_blocks, stages, rows_a_block) -- a block's warps, the blocks an
# SM its launch bounds ask, the cp.async stages of key tiles in flight and the rows a block at most; a rule that does
# not say takes two stages, min(8, max_warps) rows, kv = "fp8", warps_a_row = 1 and any head dim (hd = 0).
# Configurations with max_warps > 8 (512 threads/block, e.g. 8 rows/block at G = 16) require hd <= 128 so the
# 128-register-per-thread cap fits without heavy spilling.
ATTENTION_ROWS_FIELDS = ("rows", "max_warps", "min_blocks", "stages", "rows_a_block", "kv", "warps_a_row", "hd")
ATTENTION_ROWS_CONFIGS = (
    (8, 1, 2, 8), (6, 2, 2, 6), (8, 2, 2, 8), (8, 0, 3, 8), (6, 2, 2, 8),
    (16, 0, 2, 8), (16, 1, 2, 8), (16, 0, 3, 8), (16, 1, 3, 8),
)
# Matches flyx::kv_storage::KvFormat (0 binary16, 1 fp8, 2 nvfp4).
ATTENTION_ROWS_KV = {"fp8": 1, "nvfp4": 2}
# A round's key splits at head dims up to 256 where no table names a count (the backend's kRoundSplits): the partials
# strata's rounds and EAGLE-4's steps write into a round's, so a table names no fewer there.
ROUND_SPLITS = 64
BF16_PASS_KEYS = ("rows", "expert_rows_max", "tasks")
BF16_PASS_TASKS = {32: 32, 64: 64, 128: 128, (32, 128): 0}  # a rule's tasks -> the generated code: 0 the two classes
MIN_PASS_ROWS = 17  # a prompt pass's rows at least (16 or fewer: a round's kernels)
# GGML block types supported by the decode-once + exact block-scaled int8 GEMM path (kValues=256).
DECODE_ONCE_TYPES = frozenset({"IQ3_XXS", "IQ3_S", "IQ4_XS", "IQ2_XXS", "IQ1_S", "IQ2_S", "IQ2_XS", "Q3_K", "Q6_K",
                               "IQ1_M", "Q4_K", "Q5_K"})


def key(d: dict, keys) -> tuple:
    return tuple(int(d[k]) for k in keys)


def fp4_key(d: dict) -> tuple:
    """An NVFP4 configuration or rule's key (FP4_KEYS), the TMA keys left out as FP4_DEFAULTS."""
    return key({**FP4_DEFAULTS, **d}, FP4_KEYS)


class Compiled:
    """The configurations candidates.toml compiles, checked."""

    def __init__(self, cand: dict, where: str):
        self.bf16 = [key(c, BF16_KEYS) for c in cand["bf16_skinny"]]
        self.fp4 = [fp4_key(c) for c in cand["nvfp4_skinny"]]
        for c in self.fp4:
            span, chunks, nt, warps, _, bn, cw, stages, split, wa = c
            if span not in (64, 128) or chunks % warps:
                raise SystemExit(f"{where}: bad nvfp4 configuration {c}")
            if (bn, cw, stages) not in FP4_TMA or split not in (0, 1) or (bn and span != 128) or (split and not bn):
                raise SystemExit(f"{where}: an nvfp4 configuration's TMA kernel takes (bn, cw, stages) of "
                                 f"{sorted(FP4_TMA - {(0, 0, 0)})}, span 128 and split 0 or 1 (none: all left out): {c}")
            if wa not in (0, 1) or (wa and (nt % 2 or bn)):
                raise SystemExit(f"{where}: an nvfp4 configuration's weights-as-A kernel takes wa 0 or 1, and wa 1 an "
                                 f"even nt (A tiles of 16 weight rows) and no TMA keys: {c}")
        if len(set(self.fp4)) != len(self.fp4):
            raise SystemExit(f"{where}: an nvfp4 configuration listed twice")
        for c in self.bf16:
            if 16 % c[1]:
                raise SystemExit(f"{where}: bf16 warps must divide 16: {c}")
        self.mt = [key(c, MT_KEYS) for c in cand["bf16_mt"]]
        for nt, chunks, unroll, parts in self.mt:
            if nt not in (1, 2, 4) or parts != 3 or chunks != 16 or unroll < 1:
                raise SystemExit(f"{where}: bf16_mt takes nt 1, 2 or 4, parts 3 with chunks 16 (the 1..16-row "
                                 f"kernel's): {(nt, chunks, unroll, parts)}")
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
            raise SystemExit(f"{where}: blocks_round takes rows 1, 2, 4, 8, 12 or 16, columns 0, 1, 2 or 4, ahead "
                             f"0, 1, 2 or 4, warps 8 or 16, staged 0, 1 or 2 (windows) and parts 1, 2 or 4 dividing rows and "
                             f"warps, each configuration once; got {self.rounds}")
        self.moe = [key(c, MOE_KEYS) for c in cand["moe_dp4a"]]
        if (len(set(self.moe)) != len(self.moe) or MOE_ORIGINAL not in self.moe
                or any(m != MOE_ORIGINAL and (m[0] not in (1, 2, 4) or m[1] not in (1, 2)) for m in self.moe)):
            raise SystemExit(f"{where}: moe_dp4a takes the original tiles (columns 0, units 0) and columns 1, 2 or 4 "
                             f"with units 1 or 2, each configuration once; got {self.moe}")
        for fam, items in (("bf16", self.bf16), ("fp4", self.fp4), ("blocks", self.blocks),
                           ("blocks_q8", self.q8), ("rounds", self.rounds), ("moe_dp4a", self.moe)):
            bits = REACH_BITS.get(fam, 32)
            if len(items) >= bits:
                raise SystemExit(f"{where}: {fam}: {len(items)} candidates exceeds {bits}-bit reachability mask")


def skinny_l1_of(r: dict, where: str) -> int:
    """A bf16 rule's carveout: 1 the least shared memory that keeps its occupancy, 0 the driver's, -1 (it does not
    say) the table's default, the GPU's that runs it."""
    if "skinny_l1" not in r:
        return -1
    if not isinstance(r["skinny_l1"], bool):
        raise SystemExit(f"{where}: skinny_l1 takes true or false, not {r['skinny_l1']!r}: {r}")
    return int(r["skinny_l1"])


def bf16_rules(rules, where, c: Compiled):
    """The rules for bf16 shapes no table lists: by the rows, and where a rule names a box of shapes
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


def mt_rules(rules, where, c: Compiled, family: str):
    """bf16 GEMMs of 17..64 rows, rows 17..64 once.  bf16_rows (a round's, three parts): (lo, hi, cfg) of bf16_mt
    configurations of three parts."""
    lo_all, hi_all = MT_ROWS
    out, covered = [], [0] * (hi_all + 1)
    for r in rules:
        lo, hi = r["rows"]
        if not lo_all <= lo <= hi <= hi_all:
            raise SystemExit(f"{where}: a {family} rule takes rows within {lo_all}..{hi_all}: {r}")
        k = key(r, MT_KEYS)
        if k not in c.mt or k[3] != MT_PARTS[family]:
            raise SystemExit(f"{where}: a {family} rule takes a compiled bf16_mt configuration of "
                             f"{MT_PARTS[family]} parts: {r}")
        for i in range(lo, hi + 1):
            covered[i] += 1
        out.append((lo, hi, c.mt.index(k)))
    if covered[lo_all:] != [1] * (hi_all - lo_all + 1):
        raise SystemExit(f"{where}: the {family} rules cover rows {lo_all}..{hi_all} once")
    return out


def nvfp4_rules(d, where, c: Compiled):
    """The configuration of NVFP4 shapes no table lists: (K % 128 == 0, otherwise), one each, so one partition.  No
    split: the partial sums a round set holds are sized by the shapes its table lists (nvfp4_split_floats)."""
    out = []
    for name, k_mult in (("nvfp4_k128", 128), ("nvfp4_k64", 64)):
        k = fp4_key(d[name])
        if k not in c.fp4 or k_mult % k[0]:
            raise SystemExit(f"{where}: {name} is a compiled configuration whose span divides {k_mult}: {d[name]}")
        if k[8]:
            raise SystemExit(f"{where}: {name} names no split configuration (a shape no table lists has no partial "
                             f"sums sized for it, kNvfp4SplitFloats): {d[name]}")
        out.append(c.fp4.index(k))
    return tuple(out)


def nvfp4_split_floats(n, hi, cfg):
    """The floats an NVFP4 rule's configuration keeps for its partial sums at n columns and up to hi rows: the
    TMA kernel's split schedule, every chunk of every tile of bn weight rows, a consumer warp's accumulators as its
    lanes hold them, a tile of 8 rows (1..8 rows) or two (9..16); 0 without one
    (launchers/gemm.cuh: gemm_fp4_tma_split_floats, the same rule)."""
    chunks, bn, cw, split = cfg[1], cfg[5], cfg[6], cfg[8]
    tiles = -(-n // bn) if bn else 0
    if not split or not bn or tiles * cw > ROUND_COUNTS:
        return 0
    return chunks * tiles * bn * (16 if hi > 8 else 8)


def split_floats_by_sku(skus, rules, c: Compiled):
    """Each table's ScratchRoom::fp4_parts (kNvfp4SplitFloats): the most floats an NVFP4 shape rule it runs keeps
    (nvfp4_split_floats; a shape whose K the TMA kernel does not take, K % 256, none), the rules of a shape as
    shape_rule finds them, its own, else those of the nearest table it inherits that lists the shape."""
    out = []
    for sid in range(len(skus)):
        listed, most, s = set(), 0, sid
        while s >= 0:
            own = [r for r in rules if r[0] == s and r[1] == 1 and (r[2], r[3]) not in listed]
            for _, _, n, k, _, hi, cfg, _ in own:
                if k % 256 == 0:
                    most = max(most, nvfp4_split_floats(n, hi, c.fp4[cfg]))
            listed |= {(r[2], r[3]) for r in own}
            s = skus[s][2]
        out.append(most)
    return out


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
    warps, k_round_blocks_warps, for the types it takes: WARPS_TYPES; "split1", the split kernel with one weight slot;
    "warps8", the 8-warp split-among-warps kernel, for WARPS8_TYPES).  A GPU's rule that names types may be its own
    (`own = true`: only a GPU whose own table holds it takes it); the defaults' are every GPU's.
    (types, lo, hi, n_min, n_max, cfg or -1, kernel: 0 dp4a, 1 rows, 2 columns, 3 split, 4 split columns, 5 warps,
    6 split1, 7 warps8, own: 1 the GPU's own, else 0)."""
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
                             f"5-8, 9-12, 13-16; or 9-16 for tensor_cores or kernel = 16), a kernel that holds them "
                             f"and n_min < n_max, and either a dp4a configuration or tensor_cores = \"rows\", "
                             f"\"columns\", \"split\", \"split1\", \"split_columns\" (at most 8 rows), \"warps\" "
                             f"(types {sorted(WARPS_TYPES)}) or \"warps8\" (types {sorted(WARPS8_TYPES)}): {r}")
        own = r.get("own", False)
        if not isinstance(own, bool) or (own and (default_rounds is None or not types)):
            raise SystemExit(f"{where}: own takes true or false, true in a GPU's table on a rule that names types (its "
                             f"GPU's own measurement; the rules for every type and the defaults' serve every GPU): {r}")
        cfg = -1
        if engine is None:
            k = round_key({**r, "rows": kernel})
            if k not in c.rounds:
                raise SystemExit(f"{where}: blocks_round rule {r}: configuration {k} is not compiled")
            cfg = c.rounds.index(k)
        if types and generic:
            raise SystemExit(f"{where}: blocks_round rules that name types come before the others")
        generic = generic or not types
        out.append((types, lo, hi, n_min, n_max, cfg, engines[engine], int(own)))
    # The rules for every type: each round's rows and every width reach one (the first that matches).
    rest = [(lo, hi, n_min, n_max) for types, lo, hi, n_min, n_max, *_ in out if not types]
    for rows in range(1, 17):
        # a gap between the rules' widths starts at 1 or just past some rule's n_max
        for n in sorted({1, INF} | {v for *_, n_min, n_max in rest for v in (n_min + 1, n_max, n_max + 1) if v <= INF}):
            if not any(lo <= rows <= hi and n_min < n <= n_max for lo, hi, n_min, n_max in rest):
                raise SystemExit(f"{where}: no blocks_round rule for every type takes {rows} rows on a layer of {n} "
                                 "columns")
    return out


def moe_rules(rules, where, c: Compiled, family: str = "moe_gate_up"):
    """MoE layers' packed expert dp4a GEMMs (moe_gate_up or moe_down): the first rule that matches the block types
    it names (none: every other type), the pass's rows (1 and more), and for moe_down optional k_max (1..INF; defaults
    to INF for full-warp rules, 512 for half-warp rules).  Rules naming types come first, and each list of types, like
    the rules for every other type, ends with a full-warp rule for the rest (no rows, no k_max, no half), so every
    (dtype, rows, K) — including K > 512 and moe_down_half=off — is served by its own rules alone.
    - Full-warp rules name `columns` and `units`; only MOE_DP4A_TYPES may pick a configuration beside MOE_ORIGINAL.
    - In moe_down alone, a rule may instead name `half = 1 | 2 | 4` (mutually exclusive with `columns`/`units`,
      `k_max <= 512`, types in MOE_DP4A_HALF_TYPES) for k_moe_blocks_q8_dp4a_half.
    Returns (types, lo, hi, cfg) for moe_gate_up, and (types, lo, hi, k_max, cfg, half) for moe_down."""
    is_down = family == "moe_down"
    allowed = {"types", "rows", *MOE_KEYS, "k_max", "half"} if is_down else {"types", "rows", *MOE_KEYS}
    out, groups, generic = [], [], False
    for r in rules:
        if not isinstance(r, dict):
            raise SystemExit(f"{where}: a {family} rule must be a table: {r}")
        if not is_down and "half" in r:
            raise SystemExit(f"{where}: half is only valid in moe_down rules, not {family}: {r}")
        raw_types = r.get("types", [])
        if not isinstance(raw_types, list) or any(not isinstance(t, str) or t not in GGML_TYPES for t in raw_types):
            raise SystemExit(f"{where}: a {family} rule names known block types: {r}")
        types = tuple(raw_types)
        if set(r) - allowed:
            if is_down:
                raise SystemExit(f"{where}: a moe_down rule names known block types, maybe rows and k_max, and "
                                 f"either columns and units or half: {r}")
            raise SystemExit(f"{where}: a {family} rule names known block types, maybe rows, and columns and units: "
                             f"{r}")
        rows = r.get("rows", [1, INF])
        if not _int_pair(rows, 1, INF):
            raise SystemExit(f"{where}: a {family} rule takes rows from 1 on and a compiled moe_dp4a "
                             f"configuration: {r}")
        lo, hi = rows
        if is_down and "half" in r:
            if "columns" in r or "units" in r:
                raise SystemExit(f"{where}: a moe_down rule takes either half or columns and units, not both: {r}")
            half = r["half"]
            if type(half) is not int or half not in MOE_DOWN_HALF_CS:
                raise SystemExit(f"{where}: moe_down half takes 1, 2 or 4 (outputs per half-warp): {r}")
            if not types or any(t not in MOE_DP4A_HALF_TYPES for t in types):
                raise SystemExit(f"{where}: moe_down half rule {r}: only {', '.join(sorted(MOE_DP4A_HALF_TYPES))} "
                                 "support k_moe_blocks_q8_dp4a_half")
            k_max = r.get("k_max", MOE_HALF_MAX_K)
            if type(k_max) is not int or not 1 <= k_max <= MOE_HALF_MAX_K:
                raise SystemExit(f"{where}: moe_down half-warp rules require k_max within 1..{MOE_HALF_MAX_K}: {r}")
            cfg = -1
        else:
            if not set(MOE_KEYS) <= set(r):
                if is_down:
                    raise SystemExit(f"{where}: a moe_down rule names columns and units, or half: {r}")
                raise SystemExit(f"{where}: a {family} rule names known block types, maybe rows, and columns and "
                                 f"units: {r}")
            if any(type(r[m]) is not int for m in MOE_KEYS):
                raise SystemExit(f"{where}: a {family} rule takes rows from 1 on and a compiled moe_dp4a "
                                 f"configuration: {r}")
            k = key(r, MOE_KEYS)
            if k not in c.moe:
                raise SystemExit(f"{where}: a {family} rule takes rows from 1 on and a compiled moe_dp4a "
                                 f"configuration: {r}")
            if k != MOE_ORIGINAL and (not types or any(t not in MOE_DP4A_TYPES for t in types)):
                raise SystemExit(f"{where}: {family} rule {r}: only {', '.join(sorted(MOE_DP4A_TYPES))} compile "
                                 "configurations beside the original tiles (columns 0, units 0)")
            half = 0
            k_max = r.get("k_max", INF) if is_down else INF
            if is_down and (type(k_max) is not int or not 1 <= k_max <= INF):
                raise SystemExit(f"{where}: a moe_down rule's k_max must be an integer within 1..{INF}: {r}")
            cfg = c.moe.index(k)
        if types and generic:
            raise SystemExit(f"{where}: {family} rules that name types come before the others")
        generic = generic or not types
        if not groups or groups[-1][0] != types:
            groups.append((types, []))
        if is_down:
            groups[-1][1].append((lo, hi, k_max, half))
            out.append((types, lo, hi, k_max, cfg, half))
        else:
            groups[-1][1].append((lo, hi))
            out.append((types, lo, hi, cfg))
    named = [t for types, _ in groups for t in types]
    catch_all = (1, INF, INF, 0) if is_down else (1, INF)
    if (not generic or len(named) != len(set(named)) or len(groups) != len({types for types, _ in groups})
            or any(rs[-1] != catch_all for _, rs in groups)):
        if is_down:
            raise SystemExit(f"{where}: each list of types in the {family} rules, and the rules for every other type, "
                             "are consecutive and end with a rule for the rest (full-warp, no rows, no k_max); a type "
                             "is named once")
        raise SystemExit(f"{where}: each list of types in the {family} rules, and the rules for every other type, "
                         "are consecutive and end with a rule for the rest (no rows); a type is named once")
    return out


def _int_pair(v, lo: int, hi: int) -> bool:
    """Whether v is a 2-element list of exact ints [a, b] with lo <= a <= b <= hi."""
    return isinstance(v, list) and len(v) == 2 and all(type(x) is int for x in v) and lo <= v[0] <= v[1] <= hi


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
            if not _int_pair(span, 17, INF):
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
        elif family in ("moe_gate_up", "moe_down"):
            out[family] = moe_rules(d[family], where, c, family)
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
    -1 in the other formats); the format bf16_rows (fmt 3: 17..64 rows, bf16_mt configurations)
    as its family's rules have them."""
    rules = []
    for g in t.get("gemm", []):
        fmt = {"bf16": 0, "nvfp4": 1, "bf16_rows": 3}[g["format"]]
        where = f"{path}: {g['format']} {g['n']}x{g['k']}"
        if fmt >= 3:
            rules += [(sid, fmt, g["n"], g["k"], lo, hi, cfg, -1)
                      for lo, hi, cfg in mt_rules(g["rules"], where, c, g["format"])]
            continue
        covered = [0] * 17
        parts = set()
        for r in g["rules"]:
            lo, hi = r["rows"]
            if not 1 <= lo <= hi <= 16:
                raise SystemExit(f"{path}: rows {r['rows']} outside 1..16")
            if "skinny_l1" in r and fmt != 0:  # NVFP4 weights launch their own kernels
                raise SystemExit(f"{where}: skinny_l1 is a bf16 rule's (k_gemm_skinny's carveout): {r}")
            for i in range(lo, hi + 1):
                covered[i] += 1
            if fmt != 1:
                cfg = c.bf16.index(key(r, BF16_KEYS)) if key(r, BF16_KEYS) in c.bf16 else -1
            else:
                k = fp4_key(r)
                cfg = c.fp4.index(k) if k in c.fp4 else -1
                parts.add(k[:2])
                if g["k"] % k[0]:
                    raise SystemExit(f"{path}: span {k[0]} does not divide K={g['k']}")
                if k[8] and -(-g["n"] // k[5]) * k[6] > ROUND_COUNTS:
                    raise SystemExit(f"{where} rows {r['rows']}: a split configuration takes at most {ROUND_COUNTS} "
                                     f"tiles x consumer warps (the scratch's counters, kRoundCounts), else it would "
                                     f"run whole tiles: {r}")
            if cfg < 0:
                raise SystemExit(f"{path}: {g['format']} {g['n']}x{g['k']} rows {r['rows']}: configuration "
                                 f"{ {k: r[k] for k in (FP4_KEYS if fmt == 1 else BF16_KEYS) if k in r} } is not in candidates")
            rules.append((sid, fmt, g["n"], g["k"], lo, hi, cfg, skinny_l1_of(r, where)))
        if covered[1:] != [1] * 16:
            raise SystemExit(f"{path}: {g['format']} {g['n']}x{g['k']}: rules must cover rows 1..16 exactly once")
        if len(parts) > 1:
            raise SystemExit(f"{path}: nvfp4 {g['n']}x{g['k']}: one K partition per shape, got {sorted(parts)}")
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


def gdn_round_rules(path, table, sid):
    entries = table.get("gdn_round", [])
    if not isinstance(entries, list):
        raise SystemExit(f"{path}: gdn_round takes an array of tables")
    rules = []
    seen = set()
    for rule in entries:
        if not isinstance(rule, dict) or set(rule) != {"nv", "round_max_rows"}:
            raise SystemExit(f"{path}: gdn_round takes nv and round_max_rows")
        nv, rmax = rule["nv"], rule["round_max_rows"]
        if type(nv) is not int or not 1 <= nv <= 256:
            raise SystemExit(f"{path}: gdn_round nv must be within 1..256")
        if type(rmax) is not int or not 1 <= rmax <= 8:
            raise SystemExit(f"{path}: gdn_round round_max_rows must be within 1..8")
        if nv in seen:
            raise SystemExit(f"{path}: duplicate gdn_round rule for nv={nv}")
        seen.add(nv)
        rules.append((sid, nv, rmax))
    return rules


def attention_rows_rules(path, table, sid):
    entries = table.get("attention_rows", [])
    if not isinstance(entries, list):
        raise SystemExit(f"{path}: attention_rows takes an array of tables")
    rules = []
    for rule in entries:
        if not isinstance(rule, dict) or not {"rows", "max_warps", "min_blocks"} <= set(rule) <= set(ATTENTION_ROWS_FIELDS):
            raise SystemExit(f"{path}: attention_rows takes rows, max_warps and min_blocks, and may take stages, "
                             "rows_a_block, kv, warps_a_row and hd")
        rows = rule["rows"]
        if not _int_pair(rows, 1, 16):
            raise SystemExit(f"{path}: attention_rows takes a row range within 1..16")
        lo, hi = rows
        kv_name = rule.get("kv", "fp8")
        if not isinstance(kv_name, str) or kv_name not in ATTENTION_ROWS_KV:
            raise SystemExit(f"{path}: attention_rows kv takes \"fp8\" or \"nvfp4\", not {kv_name!r}")
        kv = ATTENTION_ROWS_KV[kv_name]
        warps_a_row = rule.get("warps_a_row", 1)
        if type(warps_a_row) is not int or warps_a_row not in (1, 2):
            raise SystemExit(f"{path}: attention_rows warps_a_row takes 1 or 2, not {warps_a_row!r}")
        if "hd" in rule:
            hd = rule["hd"]
            if type(hd) is not int or hd not in (32, 64, 128, 256):
                raise SystemExit(f"{path}: attention_rows hd takes 32, 64, 128 or 256 (or omitted for any), not {hd!r}")
        else:
            hd = 0
        max_warps = rule["max_warps"]
        default_rows = min(8, max_warps) if type(max_warps) is int else max_warps
        config = (max_warps, rule["min_blocks"], rule.get("stages", 2),
                  rule.get("rows_a_block", default_rows))
        if any(type(v) is not int for v in config) or config not in ATTENTION_ROWS_CONFIGS:
            raise SystemExit(f"{path}: attention_rows configuration {config} is not compiled")
        if config[0] > 8 and hd not in (32, 64, 128):
            raise SystemExit(f"{path}: attention_rows with max_warps > 8 requires hd = 32, 64 or 128 "
                             "(register cap at 512 threads/block)")
        if any(r[7] == kv and r[8] == warps_a_row and (r[9] == 0 or hd == 0 or r[9] == hd) and
               r[1] <= hi and lo <= r[2] for r in rules):
            raise SystemExit(f"{path}: overlapping attention_rows range {rows}")
        rules.append((sid, lo, hi, *config, kv, warps_a_row, hd))
    return rules


def round_splits_rules(path, table, sid):
    entries = table.get("round_splits", [])
    if not isinstance(entries, list):
        raise SystemExit(f"{path}: round_splits takes an array of tables")
    fields = ("nh", "nkv", "hd", "splits")
    rules = []
    for rule in entries:
        if not isinstance(rule, dict) or set(rule) != set(fields) or any(type(rule[f]) is not int for f in fields):
            raise SystemExit(f"{path}: round_splits takes integers nh, nkv, hd and splits")
        nh, nkv, hd, splits = (rule[f] for f in fields)
        if nkv < 1 or nh < nkv or nh % nkv or hd not in (32, 64, 128, 256, 512) or not 2 <= splits <= 128:
            raise SystemExit(f"{path}: round_splits takes whole groups of query heads, a head dim the rows kernel "
                             "takes and 2 to 128 splits")
        if hd <= 256 and splits < ROUND_SPLITS:
            raise SystemExit(f"{path}: round_splits takes {ROUND_SPLITS} splits or more at head dims up to 256 (the "
                             "partials strata's rounds and EAGLE-4's steps write into a round's)")
        if any(r[1:4] == (nh, nkv, hd) for r in rules):
            raise SystemExit(f"{path}: duplicate round_splits rule for {(nh, nkv, hd)}")
        rules.append((sid, nh, nkv, hd, splits))
    return rules


def flash_gqa_split_rules(path, table, sid):
    rules = []
    int_fields = ("nh", "nkv", "hd", "prefix_min", "splits")
    all_fields = set(int_fields) | {"rows"}
    for rule in table.get("flash_gqa_split", []):
        if set(rule) != all_fields or any(type(rule[f]) is not int or not 0 < rule[f] <= INF for f in int_fields):
            raise SystemExit(f"{path}: flash_gqa_split takes positive integers for {', '.join(int_fields)} and rows = [lo, hi]")
        rows = rule["rows"]
        if not _int_pair(rows, 17, INF):
            raise SystemExit(f"{path}: flash_gqa_split takes a row range within 17..{INF}")
        row_min, row_max = rows
        nh, nkv, hd, prefix_min, splits = (rule[f] for f in int_fields)
        if hd != 256 or nh % nkv or not 2 <= splits <= 8:
            raise SystemExit(f"{path}: flash_gqa_split configuration is not compiled")
        if prefix_min < 128 * splits:
            raise SystemExit(f"{path}: flash_gqa_split needs a long prefix")
        shape = sid, nh, nkv, hd
        if any(r[:len(shape)] == shape and r[5] <= row_max and row_min <= r[6] for r in rules):
            raise SystemExit(f"{path}: overlapping flash_gqa_split row range {rows} for {shape[1:]}")
        rules.append((*shape, prefix_min, row_min, row_max, splits))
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


# section -> (shape keys, value keys, the least rows a band may start at; None: the section names no band, its
# entries hold for every prompt pass)
PREFILL_SHAPE_SECTIONS = {
    "rel_flash_heads": (("nh", "nkv", "hd", "kv", "d_rel", "rel_extent", "window"), (), MIN_PASS_ROWS),
    "rel_flash_block": (("nh", "nkv", "hd", "kv"), ("attn_gqa_block",), None),
    "route_pass": (("experts", "k", "weights"), ("rows_a_block",), 257),  # fewer rows: linear_f32_pass and moe_route
    "prefill_tc": (("n", "k"), ("cfg",), MIN_PASS_ROWS),
    "q8_0_tiles": (("n", "k"), (), MIN_PASS_ROWS),
    "q5_0_pass": (("n", "k"), (), MIN_PASS_ROWS),
    "q4_0_pass": (("n", "k"), (), MIN_PASS_ROWS),
    "iq4_nl_pass": (("n", "k"), (), MIN_PASS_ROWS),
}
TC_CONFIGS = 9  # gemm_prefill.cu kTcTiles
# the keys naming a dtype: their values, in the order of the 0 / 1 the tables emit (prefill_shapes.h's bool)
PREFILL_SHAPE_DTYPES = {"kv": ("binary16", "fp8"), "weights": ("float32", "bf16")}


def prefill_shape_rules(path, table, sid, section):
    """A table's [[section]] entries as rows (sid, *shape, lo, hi, *values): shapes and row bands a GPU's own (a
    section without bands: (sid, *shape, *values))."""
    shape_keys, value_keys, rows_from = PREFILL_SHAPE_SECTIONS[section]
    entries = table.get(section, [])
    if not isinstance(entries, list):
        raise SystemExit(f"{path}: {section} takes an array of tables")
    banded = rows_from is not None
    fields = (*shape_keys, *(("rows",) if banded else ()), *value_keys)
    rules = []
    for rule in entries:
        if not isinstance(rule, dict) or set(rule) != set(fields):
            raise SystemExit(f"{path}: {section} takes {', '.join(fields)}")
        rows = rule["rows"] if banded else [MIN_PASS_ROWS, INF]
        if not _int_pair(rows, rows_from or MIN_PASS_ROWS, INF):
            raise SystemExit(f"{path}: {section} takes rows = [lo, hi] within {rows_from}..{INF}")
        for f in shape_keys:
            if f in PREFILL_SHAPE_DTYPES and rule[f] not in PREFILL_SHAPE_DTYPES[f]:
                names = " or ".join(f'"{v}"' for v in PREFILL_SHAPE_DTYPES[f])
                raise SystemExit(f"{path}: {section} takes {f} = {names}")
        if any(type(rule[f]) is not int or not 0 <= rule[f] <= INF for f in (*shape_keys, *value_keys)
               if f not in PREFILL_SHAPE_DTYPES):
            raise SystemExit(f"{path}: {section} takes integers")
        if section in ("rel_flash_heads", "rel_flash_block") and (
                rule["hd"] != 128 or rule["nkv"] < 1 or rule["nh"] != 3 * rule["nkv"]):
            raise SystemExit(f"{path}: {section} takes the grouped kernel's shapes (nh = 3 nkv, hd 128)")
        if section == "rel_flash_heads":
            if rule["rel_extent"] < 1:
                raise SystemExit(f"{path}: rel_flash_heads takes rel_extent >= 1")
            if not 1 <= rule["d_rel"] <= 64:
                raise SystemExit(f"{path}: rel_flash_heads takes d_rel within 1..64 (launch_rel_flash)")
        if section == "rel_flash_block" and rule["attn_gqa_block"] not in (0, 1):
            raise SystemExit(f"{path}: rel_flash_block takes attn_gqa_block 0 or 1 (the option's blocks)")
        shape = tuple(PREFILL_SHAPE_DTYPES[f].index(rule[f]) if f in PREFILL_SHAPE_DTYPES else rule[f]
                      for f in shape_keys)
        if section == "route_pass" and (not 33 <= rule["experts"] <= 128 or rule["k"] < 8 or rule["k"] % 8
                                        or rule["rows_a_block"] not in (8, 16, 24)):
            raise SystemExit(f"{path}: route_pass takes 33..128 experts, k % 8 == 0 and rows_a_block 8, 16 or 24")
        if section == "prefill_tc" and (rule["n"] < 1 or rule["k"] < 32 or rule["k"] % 32 or rule["cfg"] >= TC_CONFIGS):
            raise SystemExit(f"{path}: prefill_tc takes n, k % 32 == 0 and cfg below {TC_CONFIGS}")
        if section == "q8_0_tiles" and (rule["n"] < 1024 or rule["k"] < 64 or rule["k"] % 64):
            raise SystemExit(f"{path}: q8_0_tiles takes n >= 1024 and k % 64 == 0 (gemm_q8_0_pass_takes)")
        if (section in ("q5_0_pass", "iq4_nl_pass") and
                (rule["n"] < 1024 or rule["k"] < 128 or rule["k"] % 128)):
            raise SystemExit(f"{path}: {section} takes n >= 1024 and k % 128 == 0 (gemm_q8_0_pass_takes)")
        if section == "q4_0_pass" and (rule["n"] < 1024 or rule["k"] < 64 or rule["k"] % 64):
            raise SystemExit(f"{path}: q4_0_pass takes n >= 1024 and k % 64 == 0 (gemm_q8_0_pass_takes)")
        lo, hi = rows
        head = (sid, *shape)
        if not banded:
            if any(r[:len(head)] == head for r in rules):
                raise SystemExit(f"{path}: duplicate {section} for {shape}")
            rules.append((*head, *(rule[f] for f in value_keys)))
            continue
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


ARCH_BUCKETS = (80, 86, 89, 90, 100, 120, 0)  # 0: any (the union of the built cubins' buckets)
TABLE_ARCHS = (80, 86, 89, 90, 100, 120)  # the compute capabilities a table may belong to (table_arch)


def parse_built_archs(text: str | None):
    """FLYX_CUDA_ARCHS ("80-real;89-real;120-real", "120a-real", "86") -> the compute capabilities the build compiles
    device code for, or None: unknown (none given, or a name such as all-major), every table's configurations."""
    built = set()
    for item in re.split(r"[;,\s]+", (text or "").strip()):
        if not item:
            continue
        m = re.fullmatch(r"(\d+)[af]?(?:-(?:real|virtual))?", item)
        if not m:
            return None
        built.add(int(m.group(1)))
    return frozenset(built) or None


def bucket_accepts(built):
    """{bucket: the compute capabilities whose tables (0: the defaults and a table of no architecture) its cubin runs}.

    A cubin runs its own architecture's tables.  sm_80's also runs sm_86's (the GGML block kernels build no sm_86
    cubin beside sm_80's: CUDA minor-version binary compatibility) and sm_89's where the build has no sm_89 cubin of
    its own (a device takes the cubin of its own architecture where there is one).  Any: the union of the built
    cubins' buckets; every table where the build's architectures are unknown or include one with no bucket of its
    own (whose device code is compiled as the any bucket's)."""
    accept = {cc: {cc, 0} for cc in TABLE_ARCHS}
    accept[80] |= {86} if built is not None and 89 in built else {86, 89}
    if built is None or any(cc not in accept for cc in built):
        accept[0] = None  # every table
    else:
        accept[0] = set().union(*(accept[cc] for cc in built))
    return accept


def compute_reachability(c: Compiled, skus, sku_archs, rules, families, sku_counts, built=None):
    """Exact first-match reachable kernel bitmasks per compute-capability bucket (for pruned release builds).

    A bucket's masks are the configurations the tables its cubin runs reach (bucket_accepts; `built`: the compute
    capabilities the build compiles, parse_built_archs).  Every bucket includes the defaults (-1) so tuning=defaults
    never hits an uncompiled kernel.
    """
    fam_by_sku = {sku: fam for sku, fam in families}
    defaults = fam_by_sku[-1]
    accepts = bucket_accepts(built)

    def resolve(sid, family):
        s = sid
        while s >= 0:
            if s in fam_by_sku and family in fam_by_sku[s]:
                return fam_by_sku[s][family]
            s = skus[s][2]
        return defaults[family]

    def skus_for_bucket(bucket):
        accept = accepts[bucket]
        return [sid for sid, cc in enumerate(sku_archs) if accept is None or cc in accept] + [-1]

    dt_idx = {dt: i for i, dt in enumerate(GGML_TYPES)}
    n_b, n_dt = len(ARCH_BUCKETS), len(GGML_TYPES)
    round_dp4a = [[0] * n_dt for _ in range(n_b)]
    round_stack = [[0] * n_dt for _ in range(n_b)]
    round_glu = [[0] * n_dt for _ in range(n_b)]
    round_tc = [[0] * n_dt for _ in range(n_b)]
    blocks_q8 = [[0] * n_dt for _ in range(n_b)]
    blocks_skinny = [0] * n_b
    bf16_mask = [[0, 0] for _ in range(n_b)]
    fp4_mask = [[0, 0] for _ in range(n_b)]
    mt_mask = [0] * n_b  # bf16_mt configurations (k_gemm_skinny_mt, 17..64 rows)
    # moe_dp4a configurations for fused gate|up and down by rows band (0: rows == 1, 1: rows >= 2);
    # the original tiles stay compiled for every type in both bands (and for unfused gate|up projections).
    # moe_down_half bit c (1 << c for c in {1, 2, 4}): half-warp down tile C outputs/half-warp by band and type;
    # default C = 2 stays compiled for MOE_DP4A_HALF_DEFAULT_TYPES in both bands on every architecture.
    orig_bit = 1 << c.moe.index(MOE_ORIGINAL)
    half_default_bit = 1 << 2
    moe = [[[orig_bit] * n_dt for _ in range(2)] for _ in range(n_b)]
    moe_down = [[[orig_bit] * n_dt for _ in range(2)] for _ in range(n_b)]
    moe_down_half = [
        [[half_default_bit if dt in MOE_DP4A_HALF_DEFAULT_TYPES else 0 for dt in GGML_TYPES] for _ in range(2)]
        for _ in range(n_b)
    ]

    # Per-SKU shape rules; bf16_rows (fmt 3) names bf16_mt configurations, not a 1..16-row kernel's
    rules_by_sku = {}
    for sid, fmt, n, k, lo, hi, cfg, _ in rules:
        rules_by_sku.setdefault(sid, []).append((fmt, lo, hi, cfg))

    for bi, bucket in enumerate(ARCH_BUCKETS):
        bskus = skus_for_bucket(bucket)
        # bf16 / fp4 (a bf16 rule with a box of shapes: its configuration too, whatever the shapes)
        for sid in bskus:
            for lo, hi, *_, cfg, _ in resolve(sid, "bf16"):
                if lo <= 8:
                    bf16_mask[bi][0] |= 1 << cfg
                if hi > 8:
                    bf16_mask[bi][1] |= 1 << cfg
            for cfg in resolve(sid, "nvfp4"):
                fp4_mask[bi][0] |= 1 << cfg
                fp4_mask[bi][1] |= 1 << cfg
            for _, _, _, cfg in resolve(sid, "blocks"):
                blocks_skinny[bi] |= 1 << cfg
            # 17..64 rows: a round's rules
            for _, _, cfg in resolve(sid, "bf16_rows"):
                mt_mask[bi] |= 1 << cfg
            if sid >= 0:
                # Include inherited shape rules too
                s = sid
                while s >= 0:
                    for fmt, lo, hi, cfg in rules_by_sku.get(s, ()):
                        if fmt >= 3:
                            mt_mask[bi] |= 1 << cfg
                            continue
                        target = bf16_mask if fmt == 0 else fp4_mask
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
        # blocks_round (exact first-match, plus GLU at rows == 1 & N >= 128 and stack at 2048 < N <= 65536 with S != 2
        # in rounds of at most ROUND_STACK_ROWS rows)
        # The GPU whose own table holds a list takes its first rule that matches; another GPU that takes the list (its
        # table inherits it, or it runs the table as its architecture's) the first that is not the own GPU's (own).
        lists = [resolve(sid, "blocks_round") for sid in bskus]
        for rr in lists + [[r for r in rr if not r[7]] for rr in lists if any(r[7] for r in rr)]:
            ns = sorted({1, 128, 2049, 65536, INF} | {v for _, _, _, nmin, nmax, *_ in rr for v in (nmin + 1, nmax, nmax + 1) if v <= INF})
            for dt in GGML_TYPES:
                di = dt_idx[dt]
                for rows in range(1, 17):
                    for n in ns:
                        for types, lo, hi, nmin, nmax, cfg, eng, _ in rr:
                            if (not types or dt in types) and lo <= rows <= hi and nmin < n <= nmax:
                                if eng == 0:
                                    round_dp4a[bi][di] |= 1 << cfg
                                    r_cfg, _, _, _, s_cfg, p_cfg = c.rounds[cfg]
                                    if 2048 < n <= 65536 and s_cfg != 2 and rows <= ROUND_STACK_ROWS:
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
        # blocks_round_wide: the split kernel's launch of a wide round's rows, every type (bit 12,
        # launchers/gemm_blocks.cuh's kRoundWideTcBit: bits 0 to 11 are the kernels of rounds of 16 rows or fewer)
        wide = sku_counts["blocks_round_wide"]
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
        # moe_down (exact first-match by type, rows and K; allow_half=True collects reached half-warp C values
        # and full-warp configs, allow_half=False ensures moe_down_half=off also hits a compiled full-warp config)
        for sid in bskus:
            mr = resolve(sid, "moe_down")
            row_probes = sorted({1, 2, INF} | {v for _, lo, hi, *_ in mr for v in (lo, hi, hi + 1) if v <= INF})
            k_probes = sorted({1, MOE_HALF_MAX_K, MOE_HALF_MAX_K + 1, INF}
                              | {v for _, _, _, kmax, *_ in mr for v in (kmax, kmax + 1) if v <= INF})
            for dt in GGML_TYPES:
                di = dt_idx[dt]
                for rows in row_probes:
                    band = 0 if rows == 1 else 1
                    for k in k_probes:
                        for allow_half in (True, False):
                            for types, lo, hi, kmax, cfg, half in mr:
                                if (not allow_half and half) or not ((not types or dt in types)
                                                                     and lo <= rows <= hi and k <= kmax):
                                    continue
                                if half:
                                    moe_down_half[bi][band][di] |= 1 << half
                                else:
                                    moe_down[bi][band][di] |= 1 << cfg
                                break
    return {
        "round_dp4a": round_dp4a, "round_stack": round_stack, "round_glu": round_glu,
        "round_tc": round_tc, "blocks_q8": blocks_q8, "blocks_skinny": blocks_skinny,
        "bf16": bf16_mask, "fp4": fp4_mask, "mt": mt_mask, "moe": moe, "moe_down": moe_down,
        "moe_down_half": moe_down_half,
    }


def emit(c: Compiled, skus, rules, families, archs=(), strata_placement=(), sku_archs=None,
         attention_rows=(), flash_gqa_split=(), gdn=(), *, sku_counts,
         blocks_decode_once=(), prefill_shapes=None, gdn_round=(), built=None, w4a4_tma=(), i8_row=(),
         split_floats=(), round_splits=()) -> str:
    """families: (sku, {family: rules}), the skus' first, the defaults (sku -1) last; archs: (cc, sku); built: the
    compute capabilities the build compiles device code for (parse_built_archs; None: unknown)."""
    out = ["// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0",
           "// Generated by tools/codegen/gen_gemm_tables.py from backends/cuda/variants: do not edit.", "#pragma once", "",
           '#include "flyx/backend_types.h"', ""]

    def emit_xmacro(macro: str, comment: str, items):
        out.append(f"// {comment}")
        out.append(f"#define {macro}(X) \\")
        out.extend(f"  X({i}, {', '.join(str(x) for x in v)}) \\" for i, v in enumerate(items))
        out.append("")
        out.append(f"#define {macro}_COUNT {len(items)}")

    emit_xmacro("FLYX_BF16_SKINNY", "X(index, nt, warps, unroll)", c.bf16)
    emit_xmacro("FLYX_BF16_MT", "X(index, nt, chunks, unroll, parts)", c.mt)
    emit_xmacro("FLYX_FP4_SKINNY", "X(index, span, chunks, nt, warps, unroll, bn, cw, stages, split, wa)", c.fp4)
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
    out.append("// prefill pass in k-tiles of 64 (moe_bf16_pass); moe_q8_l1, moe_q8_fast's kernel one block an SM, the")
    out.append("// rest of the SM's shared memory L1;")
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
    out.append("// The floats of an NVFP4 round set's partial sums (ScratchRoom::fp4_parts, the TMA GEMM's split "
               "schedule): the most a shape rule the table runs keeps (0: none names a split configuration).")
    floats = list(split_floats) or [0] * max(1, len(skus))
    out.append("inline constexpr unsigned long long kNvfp4SplitFloats[] = {"
               + ", ".join(f"{v}ull" for v in floats) + "};")
    out.append("// The guessed experts a round asks L2 for before a sparse MoE, a one-row round and a round of more rows "
               "(0: the options' defaults); the blocks a launch's weights are asked of L2 from ahead of it, a relative "
               "attention group's input projections, a gated delta net's output projection and a gated delta net or "
               "attention block's input projection (0: none are); "
               "the rows of a wide round one launch of a packed GEMM in 8 bits takes (0: 16 rows a launch); the least "
               "blocks a wide round's relative attention gives a row and KV head (0: the rule of 16 rows); the rows "
               "times controllers of a loop_control launch from which a gate block takes two outputs, and four (0: the "
               "table names none); the far key tiles of relative attention from which a round's row takes them on "
               "binary16 tensor cores (0: never) and the rows times far keys from which a prompt pass takes them on a "
               "kernel of their own (0: never); the widest 8-bit row a one-row round's sandwich norm is one launch "
               "of (0: a prompt pass's width); the rows from which a round's Hyper-Connection down projection takes "
               "its K in slices (0: never) and the rows up to which its up projection takes 4 rows a block from 5 "
               "(0: 8 rows a block); whether a round's side stream goes ahead of the stream it forks from (1; 0: no); "
               "whether a DFlash2 session holds its selector walk's table of scores (0: the walk a step at a time); "
               "whether the partitioned draft selector reads a scanner's row over 4 threads, each with up to 16 "
               "loads in flight (0: one thread of 2); "
               "whether a target's Q8_0 head is held as planes, a drafted round's greedy choice screening it (0: the "
               "file's layout); whether the 8-bit rounds' NVFP4 gate|up of 2 to 16 rows keeps two units a lane in "
               "flight (0: one); whether a MoE round's Hyper-Connection scatter reads its inputs but the routed "
               "experts' rows before it waits for their down projection (0: after the wait); whether a drafted "
               "round's context step runs beside its drafting (0: ahead of it).")
    for key, array, *_ in SKU_COUNTS:
        counts = sku_counts[key] or [0] * max(1, len(skus))
        out.append(f"inline constexpr int {array}[] = {{" + ", ".join(map(str, counts)) + "};")
    out.append("// The least rows of a pass the dense W4A4 GEMM takes its TMA pipeline from (-1: the kernel's own cut).")
    tma_by_sku = list(w4a4_tma) or [-1] * max(1, len(skus))
    out.append("inline constexpr int kW4a4TmaRows[] = {" + ", ".join(map(str, tma_by_sku)) + "};")
    out.append("// Where a Q8_0 prompt pass takes the per-row INT8 GEMM: any rule's rows, n_min and k_min (rows -1 ends a")
    out.append("// GPU's rules; none: the kernel's own cut).")
    out.append("struct I8RowRule { int rows, n_min, k_min; };")
    out.append(f"inline constexpr int kI8RowRuleCount = {I8_ROW_RULES};")
    i8_by_sku = list(i8_row) or [[]] * max(1, len(skus))
    def i8_rules(rs):
        rs = list(rs) + [(-1, 0, 0)] * (I8_ROW_RULES - len(rs))
        return "{" + ", ".join("{%d, %d, %d}" % r for r in rs) + "}"
    out.append("inline constexpr I8RowRule kI8RowRules[][kI8RowRuleCount] = {" +
               ", ".join(i8_rules(rs) for rs in i8_by_sku) + "};")
    out.append(f"inline constexpr int kSkuCount = {len(skus)};")
    def emit_table(struct_name, fields, array_name, entries, *, qual="constexpr", empty=None, count=None,
                   struct_comment="", array_comment=None):
        if fields is not None:
            suffix = f"  // {struct_comment}" if struct_comment else ""
            out.append(f"struct {struct_name} {{ {fields}; }};{suffix}")
        if array_comment:
            out.append(array_comment)
        out.append(f"inline {qual} {struct_name} {array_name}[] = {{")
        out.extend(f"    {{{', '.join(str(v) for v in r)}}}," for r in entries)
        if not entries and empty is not None:
            out.append(f"    {{{empty}}},")
        out.append("};")
        if count is not None:
            out.append(f"inline constexpr int {count} = {len(entries)};")

    def rows_of(family):
        return [(sku, r) for sku, fam in families if family in fam for r in fam[family]]

    def typed_rows(family):
        return [
            (sku, f"FLYX_DT_GGML_{t}" if t is not None else -1, *rest)
            for sku, (types, *rest) in rows_of(family)
            for t in (types or (None,))
        ]

    out.append("// The table of a GPU that has none of its own, by its compute capability (major * 10 + minor).")
    emit_table("ArchTable", "int cc, sku", "kArchTables", archs, qual="const", empty="-1, -1", count="kArchTableCount")
    out.append("// The sku whose rules of `family` serve a GPU of table `tuning`: its own, or the nearest it inherits that")
    out.append("// has them; -1: the defaults.")
    out.append("inline int rules_sku(int tuning, unsigned family) {")
    out.append("  for (int s = tuning; s >= 0; s = kSkus[s].parent)")
    out.append("    if (kSkus[s].families & family) return s;")
    out.append("  return -1;")
    out.append("}")
    out.append("// fmt: 0 bf16, 1 nvfp4; 3 bf16_rows (cfg: a bf16_mt configuration).  l1, a")
    out.append("// bf16 rule's carveout (skinny_l1): 1 the least shared memory that keeps its occupancy, 0 the driver's,")
    out.append("// -1 the table's default (Sku::skinny_l1 of the GPU that runs it).")
    emit_table("Rule", "int sku, fmt, n, k, lo, hi, cfg, l1", "kRules", rules, qual="const",
               empty="-1, 0, 0, 0, 0, 0, 0, -1", count="kRuleCount")
    emit_table("GdnRule", "int sku, round_max_rows, prep_group_from, prep_group_step, gated_norm_group_from, gated_norm_group_step",
               "kGdnRules", gdn, empty="-1, 0, 0, 0, 0, 0", count="kGdnRuleCount")
    emit_table("GdnRoundRule", "int sku, nv, round_max_rows", "kGdnRoundRules", gdn_round,
               empty="-1, 0, 0", count="kGdnRoundRuleCount")
    emit_table("AttentionRowsRule",
               "int sku, lo, hi, max_warps, min_blocks, stages, rows_a_block, kv, warps_a_row, hd",
               "kAttentionRows", attention_rows, empty="-1, 0, 0, 0, 0, 0, 0, 0, 0, 0",
               count="kAttentionRowsCount")
    out.append("// A GPU's own key splits of a round's attention for one head shape (variants/attention_rows.h:")
    out.append("// round_splits_rule).")
    emit_table("RoundSplitsRule", "int sku, nh, nkv, hd, splits", "kRoundSplitsRules", round_splits,
               empty="-1, 0, 0, 0, 0", count="kRoundSplitsRuleCount")
    emit_table("FlashGqaSplitRule", "int sku, nh, nkv, hd, prefix_min, row_min, row_max, splits", "kFlashGqaSplit",
               flash_gqa_split, empty="-1, 0, 0, 0, 0, 0, 0, 0")
    emit_table("BlocksDecodeOnceRule", "int sku, dtype, n, k, min_rows", "kBlocksDecodeOnce",
               [(sku, f"FLYX_DT_GGML_{t}", n, k, mr) for sku, t, n, k, mr in blocks_decode_once],
               empty="-1, -1, 0, 0, 0", count="kBlocksDecodeOnceCount")
    out.append("// A GPU's own choices between kernels or shapes that give the same bits, by shape and a pass's rows")
    out.append("// (variants/prefill_shapes.h).")
    for section, name, members in (
            ("rel_flash_heads", "RelFlashHeads", "sku, nh, nkv, hd, fp8, d_rel, rel_extent, window, lo, hi"),
            ("rel_flash_block", "RelFlashBlock", "sku, nh, nkv, hd, fp8, attn_gqa_block"),
            ("route_pass", "RoutePass", "sku, experts, k, bf16, lo, hi, rows_a_block"),
            ("prefill_tc", "PrefillTc", "sku, n, k, lo, hi, cfg"),
            ("q8_0_tiles", "Q8_0Tiles", "sku, n, k, lo, hi"),
            ("q5_0_pass", "Q5_0Pass", "sku, n, k, lo, hi"),
            ("q4_0_pass", "Q4_0Pass", "sku, n, k, lo, hi"),
            ("iq4_nl_pass", "Iq4NlPass", "sku, n, k, lo, hi")):
        emit_table(f"{name}Rule", f"int {members}", f"k{name}", (prefill_shapes or {}).get(section, []),
                   empty=", ".join(["-1"] + ["0"] * members.count(",")), count=f"k{name}Count")
    emit_table("StrataPlacement", "int sku, copies, host, bits, nkv, hd, min_capacity, edge_host", "kStrataPlacement",
               strata_placement, empty="-1, 0, 0, 0, 0, 0, 0, 0")

    out.append("// bf16 shapes no table lists: by the rows, and the shapes in a box (more than n_min and at")
    out.append("// most n_max columns, K more than k_min and at most k_max), the first rule that takes a GEMM; l1 as")
    out.append("// Rule's.")
    emit_table("Bf16Rule", "int sku, lo, hi, n_min, n_max, k_min, k_max, cfg, l1", "kBf16Rows",
               [(sku, *r) for sku, r in rows_of("bf16")], qual="const")
    out.append("// bf16 shapes no table lists, 17..64 rows (bf16_mt configurations): a round's")
    emit_table("RowsRule", "int sku, lo, hi, cfg", "kBf16RowsRules",
               [(sku, *r) for sku, r in rows_of("bf16_rows")], qual="const")
    out.append("// NVFP4 shapes no table lists: one configuration (one K partition) for K % 128 == 0, one for the rest")
    emit_table("Nvfp4Rule", "int sku, k128, k64", "kNvfp4Rules",
               [(sku, fam["nvfp4"][0], fam["nvfp4"][1]) for sku, fam in families if "nvfp4" in fam], qual="const")
    emit_table("BlocksRule", "int sku, n_max, lo, hi, cfg", "kBlocks",
               [(sku, *r) for sku, r in rows_of("blocks")], qual="const",
               struct_comment="layers of up to n_max columns, rows lo..hi")
    out.append("// block type (-1: every type no rule names), passes of lo..hi rows, layers of up to n_max columns")
    emit_table("BlocksQ8Rule", "int sku, dtype, lo, hi, n_max, cfg", "kBlocksQ8", typed_rows("blocks_q8"), qual="const")
    emit_table("BlocksQ8Runs", "int sku, n_max, k_max, runs", "kBlocksQ8Runs",
               [(sku, *r) for sku, r in rows_of("blocks_q8_runs")], qual="const",
               struct_comment="layers of up to n_max columns and k_max of K")
    out.append("// block type (-1: every type), rounds of lo..hi rows, layers of more than n_min and at most n_max columns;")
    out.append("// the first rule that matches.  kernel: 0 dp4a in configuration cfg; else tensor cores (cfg -1):")
    out.append("// 1 rows, 2 columns, 3 split, 4 split_columns, 5 warps, 6 split1, 7 warps8.  own 1: the GPU's own")
    out.append("// (own = true), which a GPU takes only where sku is its own table (own_table).")
    emit_table("BlocksRoundRule", "int sku, dtype, lo, hi, n_min, n_max, cfg, kernel, own", "kBlocksRound",
               typed_rows("blocks_round"),
               array_comment="// constexpr: a stack's kernels are compiled only in the configurations a rule gives (round_cfg_ruled)")
    out.append("// MoE layers' packed expert dp4a GEMMs: the original tiles' configuration (FLYX_MOE_DP4A), every type's;")
    out.append("// the fused gate|up GEMM's rules: block type (-1: every type no rule names), passes of lo..hi rows, the")
    out.append("// first rule that matches.")
    out.append(f"inline constexpr int kMoeDp4aOriginal = {c.moe.index(MOE_ORIGINAL)};")
    out.append(f"inline constexpr int kMoeDownHalfMaxK = {MOE_HALF_MAX_K};")
    emit_table("MoeGateUpRule", "int sku, dtype, lo, hi, cfg", "kMoeGateUp", typed_rows("moe_gate_up"))
    out.append("// MoE down projection dp4a rules: block type (-1: every type no rule names), passes of lo..hi rows and")
    out.append("// K <= k_max, the first rule that matches.  half 0: full-warp configuration cfg (FLYX_MOE_DP4A);")
    out.append("// half 1, 2 or 4 (cfg -1, k_max <= kMoeDownHalfMaxK): half-warp down tile C outputs/half-warp.")
    emit_table("MoeDownRule", "int sku, dtype, lo, hi, k_max, cfg, half", "kMoeDown", typed_rows("moe_down"),
               count="kMoeDownCount")
    out.append("// The bf16 MXFP4 expert passes' tasks: a sku's first rule whose rows lo..hi hold the pass's and whose e_max")
    out.append("// the rows its experts average (pairs <= e_max * n_experts): tasks of `tasks` rows for every expert, 0 two")
    out.append("// classes (experts of up to 112 rows in tasks of 32, the others in tasks of 128: moe_mxfp4_bf16_pass_plan).")
    emit_table("Mxfp4Bf16PassRule", "int sku, lo, hi, e_max, tasks", "kMxfp4Bf16Pass",
               [(sku, *r) for sku, r in rows_of("mxfp4_bf16_pass")], count="kMxfp4Bf16PassCount")
    out.append("// Q8_0 linears' prompt passes with inputs in 8 bits on gemm_q8_0_pass's tiles from `rows` rows")
    out.append("// (q8_0_pass, gemm_q8_0_pass_takes; a sku's one rule).")
    emit_table("Q8_0PassRule", "int sku, rows", "kQ8_0Pass",
               [(sku, *r) for sku, r in rows_of("q8_0_pass")], count="kQ8_0PassCount")
    if sku_archs is None:
        sku_archs = [0] * len(skus)
    reach = compute_reachability(c, skus, sku_archs, rules, families, sku_counts, built)
    accepts = bucket_accepts(built)
    n_buckets = len(ARCH_BUCKETS)
    any_bucket = ARCH_BUCKETS.index(0)
    bucket_doc = " ".join(f"{i}:{'any' if cc == 0 else ('80(8x)' if cc == 80 else cc)}"
                          for i, cc in enumerate(ARCH_BUCKETS))
    bucket_expr = " : ".join(f"cc == {cc} ? {i}" for i, cc in enumerate(ARCH_BUCKETS) if cc) + f" : {any_bucket}"
    out.append("// Per-SKU compute capability (0: any) and exact first-match reachable kernel bitmasks per arch bucket.")
    out.append("inline constexpr int kSkuArch[] = {" + (", ".join(str(a) for a in sku_archs) or "0") + "};")
    out.append(f"inline constexpr int kArchBucketCount = {n_buckets};  // {bucket_doc}")
    out.append(f"inline constexpr int kArchBucketAny = {any_bucket};  // the union of the built cubins' (bucket_runs)")
    out.append("#ifdef __CUDACC__")
    out.append("#define FLYX_TABLES_HD __host__ __device__")
    out.append("#else")
    out.append("#define FLYX_TABLES_HD")
    out.append("#endif")
    out.append("FLYX_TABLES_HD constexpr int arch_bucket(int cc) {")
    out.append(f"  return {bucket_expr};")
    out.append("}")
    out.append("// Whether the cubin of arch bucket b runs the tables of compute capability cc (0: the defaults and a table of")
    out.append("// no architecture): the tables its kReach* masks were worked out from (gen_gemm_tables.py bucket_accepts;")
    out.append(f"// the build's architectures: {', '.join(f'sm_{cc}' for cc in sorted(built)) if built else 'unknown, every table'}).")
    out.append("FLYX_TABLES_HD constexpr bool bucket_runs(int b, int cc) {")
    out.append("  switch (b) {")
    for i, cc in enumerate(ARCH_BUCKETS):
        accept = accepts[cc]
        cond = "true" if accept is None else " || ".join(f"cc == {a}" for a in sorted(accept))
        out.append(f"    case {i}: return {cond};")
    out.append("    default: return false;")
    out.append("  }")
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
    out.append(f"// The most rows of a round whose stack of runs goes in one launch (ROUND_STACK_ROWS; kReachRoundStack's).")
    out.append(f"inline constexpr int kRoundStackRows = {ROUND_STACK_ROWS};")
    emit_mat("kReachRoundStack", reach["round_stack"])
    emit_mat("kReachRoundGlu", reach["round_glu"])
    # kReachRoundTc bits: 0:mma8 1:mma16 2:cols8 3:split8 4:split16 5:split_cols8 6:warps8 7:warps16 8:split1_8
    # 9:split1_16 10:warps8_8 11:warps8_16 12:split_wide (ROUND_WIDE_TC_BIT, a wide round's 17 to 32 rows)
    emit_mat("kReachRoundTc", reach["round_tc"])
    emit_mat("kReachBlocksQ8", reach["blocks_q8"])
    # bit i: moe_dp4a configuration i for fused gate|up and down ([arch_bucket][rows > 1][ggml_type]);
    # kReachMoeDownHalf bit c (1u << 1, 1u << 2, 1u << 4): half-warp down tile C outputs/half-warp.
    for name, key_name in (("kReachMoeDp4a", "moe"), ("kReachMoeDownDp4a", "moe_down"),
                           ("kReachMoeDownHalf", "moe_down_half")):
        out.append(f"inline constexpr unsigned {name}[{n_buckets}][2][{len(GGML_TYPES)}] = {{")
        for bmat in reach[key_name]:
            out.append("    {")
            for row in bmat:
                out.append("        {" + ", ".join(f"{v:#x}u" for v in row) + "},")
            out.append("    },")
        out.append("};")
    out.append(f"inline constexpr unsigned kReachBlocksSkinny[{n_buckets}] = {{" +
               ", ".join(f"{v:#x}u" for v in reach["blocks_skinny"]) + "};")
    out.append("inline constexpr unsigned kReachBf16Mt[7] = {" + ", ".join(f"{v:#x}u" for v in reach["mt"]) + "};")
    # The NVFP4 configurations' mask holds 64 (REACH_BITS), the others' 32.
    for name, key_name, ctype, suffix in (("kReachBf16Skinny", "bf16", "unsigned", "u"),
                                          ("kReachFp4Skinny", "fp4", "unsigned long long", "ull")):
        out.append(f"inline constexpr {ctype} {name}[{n_buckets}][2] = {{" +
                   ", ".join(f"{{{lo:#x}{suffix}, {hi:#x}{suffix}}}" for lo, hi in reach[key_name]) + "};")
    out.append("}  // namespace flyx::cuda::tables")
    return "\n".join(out) + "\n"


def inherited_rounds(sku: str, by_sku: dict, where: str) -> list:
    """Prepend measured exceptions to the parent GPU's ordered list, preserving every unmeasured shape.  The rules a
    table it inherits marks as its own GPU's (own = true) stay that GPU's: the list goes on without them."""
    seen, result, table_sku = set(), [], sku
    while sku:
        if sku in seen:
            raise SystemExit(f"{where}: blocks_round inheritance goes round at {sku!r}")
        if sku not in by_sku:
            raise SystemExit(f"{where}: inherits unknown sku {sku!r}")
        seen.add(sku)
        _, table = by_sku[sku]
        rules = table.get("rules", {}).get("blocks_round")
        if rules is not None:
            taken = rules if sku == table_sku else [r for r in rules if r.get("own") is not True]
            if not any("inherit" in r for r in rules):
                return result + taken
            if (set(rules[-1]) != {"inherit"} or rules[-1]["inherit"] is not True or
                    any("inherit" in r or not r.get("types") for r in rules[:-1])):
                raise SystemExit(f"{where}: {{ inherit = true }} must end type-specific blocks_round rules")
            result.extend(taken[:-1])
        sku = table.get("inherit")
    raise SystemExit(f"{where}: blocks_round needs a parent with round rules, or use {{ defaults = true }}")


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
    ap.add_argument("--archs", default=None,
                    help="the CUDA architectures the build compiles (FLYX_CUDA_ARCHS); omitted: every table's kernels")
    ap.add_argument("tables", nargs="*")
    a = ap.parse_args(argv)
    built = parse_built_archs(a.archs)
    cand = _load_toml(a.candidates)
    c = Compiled(cand, a.candidates)
    defaults = family_rules(cand["defaults"], f"{a.candidates} [defaults]", c, every=True)

    skus, sku_archs, rules, families, archs, strata_placement = [], [], [], [], [], []
    attention_rows, flash_gqa_split, gdn, gdn_round, blocks_decode_once = [], [], [], [], []
    round_splits = []
    sku_counts = {key: [] for key, *_ in SKU_COUNTS}
    w4a4_tma, i8_row = [], []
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
        for key, _, most, what in SKU_COUNTS:
            n = t.get(key)
            if key in SKU_SWITCHES:  # a switch: what true counts, else none
                if n is not None and not isinstance(n, bool):
                    raise SystemExit(f"{path}: {key} takes true or false, not {n!r}")
                n = SKU_SWITCHES[key] if n else None
            elif n is not None and (isinstance(n, bool) or not isinstance(n, int) or not 0 <= n <= most):
                raise SystemExit(f"{path}: {key} takes a count of {what} from 0 to {most}, not {n!r}")
            sku_counts[key].append(n)
        if t.get("loop_gate_two") and t.get("loop_gate_four") and t["loop_gate_four"] < t["loop_gate_two"]:
            raise SystemExit(f"{path}: loop_gate_four takes no less than loop_gate_two ({t['loop_gate_two']}), "
                             f"not {t['loop_gate_four']}")
        tma_rows = t.get("w4a4_tma_rows", -1)
        if type(tma_rows) is not int or ("w4a4_tma_rows" in t and not 17 <= tma_rows <= INF):
            raise SystemExit(f"{path}: w4a4_tma_rows takes a prompt pass's rows (at least 17)")
        w4a4_tma.append(tma_rows)
        i8 = t.get("i8_row_tma", [])
        if (not isinstance(i8, list) or not len(i8) <= I8_ROW_RULES
                or any(not isinstance(r, dict) or set(r) != {"rows", "n_min", "k_min"}
                       or any(type(r[f]) is not int for f in r) or not 17 <= r["rows"] <= INF
                       or not 0 <= r["n_min"] <= INF or not 0 <= r["k_min"] <= INF for r in i8)):
            raise SystemExit(f"{path}: [[i8_row_tma]] takes up to {I8_ROW_RULES} rules of rows (at least 17), "
                             "n_min and k_min")
        i8_row.append([(r["rows"], r["n_min"], r["k_min"]) for r in i8])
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
        gdn += gdn_rules(path, t, sid)
        gdn_round += gdn_round_rules(path, t, sid)
        attention_rows += attention_rows_rules(path, t, sid)
        round_splits += round_splits_rules(path, t, sid)
        for section in PREFILL_SHAPE_SECTIONS:
            prefill_shapes[section] += prefill_shape_rules(path, t, sid, section)
        flash_gqa_split += flash_gqa_split_rules(path, t, sid)
        blocks_decode_once += blocks_decode_once_rules(path, t, sid)
        strata_placement += strata_placement_rules(path, t, sid)
        rules_d, where = t.get("rules", {}), f"{path} [rules]"
        if any("inherit" in rule for rule in rules_d.get("blocks_round", ())):
            rules_d = dict(rules_d, blocks_round=inherited_rounds(t["sku"], by_sku, where))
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
    text = emit(c, skus, rules, families, archs, strata_placement, sku_archs,
                attention_rows, flash_gqa_split, gdn, sku_counts=sku_counts,
                blocks_decode_once=blocks_decode_once, prefill_shapes=prefill_shapes, gdn_round=gdn_round,
                built=built, w4a4_tma=w4a4_tma, i8_row=i8_row, split_floats=split_floats_by_sku(skus, rules, c),
                round_splits=round_splits)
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
