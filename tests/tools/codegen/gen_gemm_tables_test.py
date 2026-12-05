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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))
from check import check, finish  # noqa: E402

ROOT =os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "../../.."))
spec = importlib.util.spec_from_file_location("gen_gemm_tables", os.path.join(ROOT, "tools/codegen/gen_gemm_tables.py"))
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)
CANDIDATES = os.path.join(ROOT, "backends/cuda/variants/candidates.toml")
INF = 2**31 - 1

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


def generate(tables):
    """The generated header for these tables (name -> TOML text), or the generator's refusal."""
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for name, text in tables.items():
            paths.append(os.path.join(d, name + ".toml"))
            open(paths[-1], "w", encoding="utf-8").write(text)
        out = os.path.join(d, "gemm_tables.inc")
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                gen.main(["--candidates", CANDIDATES, "--out", out] + paths)
        except SystemExit as e:
            return None, str(e)
        return open(out, encoding="utf-8").read(), None


def expert_task_rows(text, array="kMoeExpertTasks"):
    """A by-block-type array's rows (kMoeExpertTasks, kMoeExpertSpread), a GPU each: '{values by block type}'."""
    body = re.search(r"inline constexpr int %s\[\]\[\d+\] = \{(.*?)\n\};" % array, text, re.S).group(1)
    return [line.strip().rstrip(",") for line in body.strip().splitlines()]


def entries(text, array):
    body = re.search(r"inline (?:const|constexpr) \w+ %s\[\] = \{(.*?)\};" % array, text, re.S).group(1)
    return [line.strip().rstrip(",") for line in body.strip().splitlines()]


text, err = generate({"a": OWN, "b": INHERITS})
check(text is not None, "a table with rules of its own generates", err)
if text:
    skus = entries(text, "kSkus")
    round_bit, runs_bit = 1 << list(gen.FAMILIES).index("blocks_round"), 1 << list(gen.FAMILIES).index("blocks_q8_runs")
    check(skus[0] == f'{{"a", kDevices0, 1, -1, {round_bit | runs_bit}u, false, 0}}',
          "the GPU's table says which families it has", skus[0])
    check(skus[1] == '{"b", kDevices1, 1, 0, 0u, false, 0}',
          "the GPU that inherits has none of its own and names its parent", skus[1])
    rounds = entries(text, "kBlocksRound")
    own = [r for r in rounds if r.startswith("{0,")]
    check(own[:2] == [f"{{0, FLYX_DT_GGML_Q4_K, 7, 8, 0, {INF}, -1, 1}}", f"{{0, -1, 1, 1, 0, {INF}, 0, 0}}"],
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

FLASH = """
[[flash_gqa]]
fp8 = true
nh = 24
nkv = 4
hd = 256
rows = 128
keys = 1024
hb = 2
"""
text, err = generate({"a": OWN + FLASH, "b": INHERITS})
check(text and entries(text, "kFlashGqa") == ["{0, 24, 4, 256, 128, 1024, 2}"],
      "a staged FP8 attention rule names one SKU and one shape", err)

REL_FLASH = """
[[rel_flash]]
fp8 = false
nh = 24
nkv = 8
hd = 128
heads = 1
"""
REL_FLASH_FP8 = REL_FLASH.replace("fp8 = false", "fp8 = true").replace("heads = 1", "heads = 3")
text, err = generate({"a": OWN + REL_FLASH + REL_FLASH_FP8, "b": INHERITS})
check(text and entries(text, "kRelFlash") == ["{0, 0, 24, 8, 128, 1, 64}", "{0, 1, 24, 8, 128, 3, 32}"],
      "a relative-position attention rule names one SKU, one cache type and one head shape", err)
text, err = generate({"a": OWN + REL_FLASH.replace("heads = 1", "heads = 3\nrows = 64")})
check(text and entries(text, "kRelFlash") == ["{0, 0, 24, 8, 128, 3, 64}"],
      "a relative-position attention rule may give the group 64 rows of each head", err)
text, err = generate({"a": OWN, "b": INHERITS})
check(text and entries(text, "kRelFlash") == ["{-1, 0, 0, 0, 0, 0, 0}"], "tables without such a rule leave none", err)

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
    check(bool(compiled and rule and rule[0].endswith(f", {compiled.group(1)}, 0}}")),
          "its rule runs that configuration", rule)

# The tensor cores with the streams split among blocks: kernel 3, no dp4a configuration.
text, err = generate({"a": STAGED.replace('rows = [9, 16], tensor_cores = "rows"', 'rows = [9, 16], tensor_cores = "split"')})
check(text is not None, "a table naming the split kernel generates", err)
if text:
    rule = [r for r in entries(text, "kBlocksRound") if r.startswith("{0, -1, 9, 16,")]
    check(bool(rule and rule[0].endswith(", -1, 3}")), "its rule runs kernel 3", rule)

# Programmatic dependent launch by GPU: a table's own, else the one it inherits, else off.
text, err = generate({"a": 'sku = "a"\npdl = true\n', "b": 'sku = "b"\ninherit = "a"\n',
                      "c": 'sku = "c"\ninherit = "a"\npdl = false\n', "d": 'sku = "d"\n'})
check(text is not None, "tables that say pdl generate", err)
if text:
    pdl = [s.rsplit(", ", 2)[1] for s in entries(text, "kSkus")]
    check(pdl == ["true", "true", "false", "false"],
          "pdl: the table's own, the inherited one, an inheriting table's own, none", pdl)

# Where an NVFP4 stack's round set has its planes, by GPU: a table's own, else the one it inherits, else none (0).
text, err = generate({"a": 'sku = "a"\nnvfp4_planes_kib = 16\n', "b": 'sku = "b"\ninherit = "a"\n',
                      "c": 'sku = "c"\ninherit = "a"\nnvfp4_planes_kib = 0\n', "d": 'sku = "d"\n'})
check(text is not None, "tables that say nvfp4_planes_kib generate", err)
if text:
    kib = [s.rsplit(", ", 1)[1].rstrip("}") for s in entries(text, "kSkus")]
    check(kib == ["16", "16", "0", "0"],
          "nvfp4_planes_kib: the table's own, the inherited one, an inheriting table's own, none", kib)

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
    check(all(set(row.strip("{}").split(", ")) == {"0"} for row in expert_task_rows(text)),
          "moe_expert_tasks: none says", expert_task_rows(text))

# The rows from which the expert dp4a GEMMs take whole experts as their tasks, by GPU and block type: a table's own
# rules, else none (0): no table inherits them.
text, err = generate({"a": 'sku = "a"\nmoe_expert_tasks = { NVFP4 = 2, Q8_0 = 17 }\n',
                      "b": 'sku = "b"\ninherit = "a"\n',
                      "c": 'sku = "c"\ninherit = "b"\nmoe_expert_tasks = { NVFP4 = 9 }\n', "d": 'sku = "d"\n'})
check(text is not None, "tables that say moe_expert_tasks generate", err)
if text:
    rows = [[int(v) for v in row.strip("{}").split(", ")] for row in expert_task_rows(text)]
    nv, q8 = gen.GGML_TYPES.index("NVFP4"), gen.GGML_TYPES.index("Q8_0")
    got = [(r[nv], r[q8], sum(r) - r[nv] - r[q8]) for r in rows]
    check(got == [(2, 17, 0), (0, 0, 0), (9, 0, 0), (0, 0, 0)],
          "moe_expert_tasks: the table's own, none inherited, an inheriting table's own, none", got)
    check(all(set(row.strip("{}").split(", ")) == {"0"} for row in expert_task_rows(text, "kMoeExpertSpread")),
          "moe_expert_spread: none says", expert_task_rows(text, "kMoeExpertSpread"))

# The pairs from which a whole-expert task takes its task slots in parts, by GPU and block type, a table's own the
# same way, beside moe_expert_tasks.
text, err = generate({"a": 'sku = "a"\nmoe_expert_tasks = { NVFP4 = 2 }\nmoe_expert_spread = { NVFP4 = 5, Q8_0 = 8 }\n',
                      "b": 'sku = "b"\ninherit = "a"\nmoe_expert_spread = { Q8_0 = 0 }\n',
                      "c": 'sku = "c"\ninherit = "a"\n'})
check(text is not None, "tables that say moe_expert_spread generate", err)
if text:
    nv, q8 = gen.GGML_TYPES.index("NVFP4"), gen.GGML_TYPES.index("Q8_0")
    rows = [[int(v) for v in row.strip("{}").split(", ")] for row in expert_task_rows(text, "kMoeExpertSpread")]
    got = [(r[nv], r[q8], sum(r) - r[nv] - r[q8]) for r in rows]
    check(got == [(5, 8, 0), (0, 0, 0), (0, 0, 0)],
          "moe_expert_spread: the table's own, an inheriting table's own, none inherited", got)
    rows = [[int(v) for v in row.strip("{}").split(", ")] for row in expert_task_rows(text)]
    check([r[nv] for r in rows] == [2, 0, 0], "moe_expert_tasks beside moe_expert_spread: none inherited", rows)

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

# The rows of a wide round a launch of a packed GEMM in 8 bits takes, by GPU: a table's own, else none (0: 16 rows a
# launch): no table inherits them; the split kernel that takes them (bit 8 of a type's tensor-core kernels) is
# compiled for an architecture where a table of it says so.
def wide_split(text):
    """Whether each row of kReachRoundTc (an architecture's tables; the last: every table's) has bit 8 for every
    type."""
    body = re.search(r"kReachRoundTc\[\d+\]\[\d+\] = \{(.*?)\};", text, re.S).group(1)
    return [all(int(v, 16) & 0x100 for v in re.findall(r"0x[0-9a-f]+", row)) for row in body.strip().splitlines()]


text, err = generate({"a": 'sku = "a"\narchitectures = ["12.0"]\nblocks_round_wide = 32\n',
                      "b": 'sku = "b"\ninherit = "a"\n', "c": 'sku = "c"\narchitectures = ["8.9"]\n',
                      "d": 'sku = "d"\ninherit = "b"\narchitectures = ["9.0"]\nblocks_round_wide = 32\n'})
check(text is not None, "tables that say blocks_round_wide generate", err)
if text:
    wide = entries(text, "kBlocksRoundWide")[0].split(", ")
    check(wide == ["32", "0", "0", "32"],
          "blocks_round_wide: the table's own, none inherited, none, an inheriting table's own", wide)
    by_arch = dict(zip(gen.ARCH_BUCKETS, wide_split(text)))
    others = any(by_arch[cc] for cc in (80, 86, 89, 100))
    check(by_arch[120] and by_arch[90] and by_arch[0] and not others,
          "blocks_round_wide: the wide split kernel is compiled for the architectures of the tables that say so",
          by_arch)
text, err = generate({"a": 'sku = "a"\n'})
if text:
    check(not any(wide_split(text)), "blocks_round_wide: no wide split kernel where no table says so")

# The waves of blocks a wide round's relative attention launch takes and the least blocks it gives a row and KV
# head: a table's own, else none (0 waves: the rule of 16 rows or fewer): no table inherits them.
text, err = generate({"a": 'sku = "a"\nrel_round_wide_waves = 5\nrel_round_wide_least = 4\n',
                      "b": 'sku = "b"\ninherit = "a"\n', "c": 'sku = "c"\ninherit = "a"\nrel_round_wide_waves = 2\n'})
check(text is not None, "tables that say rel_round_wide_waves generate", err)
if text:
    waves = entries(text, "kRelRoundWideWaves")[0].split(", ")
    least = entries(text, "kRelRoundWideLeast")[0].split(", ")
    check(waves == ["5", "0", "2"] and least == ["4", "0", "0"],
          "rel_round_wide_waves and rel_round_wide_least: the table's own, none inherited, an inheriting table's own",
          (waves, least))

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
# cores (the one count of a table that changes bits) and the rows times far keys from which a prompt pass takes them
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

# The rows a round of several sequences takes in all: a table's own, else none (0: FLYX_MAX_ROWS): no table inherits
# them.
text, err = generate({"a": 'sku = "a"\nbatch_rows = 32\n', "b": 'sku = "b"\ninherit = "a"\n',
                      "c": 'sku = "c"\ninherit = "a"\nbatch_rows = 17\n', "d": 'sku = "d"\nbatch_rows = 64\n'})
check(text is not None, "tables that say batch_rows generate", err)
if text:
    rows = entries(text, "kBatchRows")[0].split(", ")
    check(rows == ["32", "0", "17", "64"],
          "batch_rows: the table's own, none inherited, an inheriting table's own, a wide round's most", rows)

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
                       if l.startswith("inline constexpr unsigned kReach") and "Bf16Mt" not in l]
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

# A drafting pass's K partition is K's alone (draft_chunks), in every table: a bf16_draft rule names the tile and the
# unroll, and serves a shape in its K's chunks (the shapes no table lists: in either partition, by K at run time).
DRAFT = """
sku = "a"
[[gemm]]
format = "bf16_draft"
n = 1536
k = 4608
rules = [{ rows = [17, 32], nt = 1, unroll = 4 }, { rows = [33, 64], nt = 2, unroll = 4 }]
[[gemm]]
format = "bf16_draft"
n = 2560
k = 1536
rules = [{ rows = [17, 64], nt = 2, unroll = 4 }]
[rules]
bf16_draft = [{ rows = [17, 48], nt = 1, unroll = 4 }, { rows = [49, 64], nt = 4, unroll = 4 }]
"""
text, err = generate({"a": DRAFT})
check(text is not None, "a table with drafting rules generates", err)
if text:
    listed = text.split("#define FLYX_BF16_MT(X)")[1].split("#define FLYX_BF16_MT_COUNT")[0]
    mt = {tuple(int(v) for v in m.groups()[1:]): int(m.group(1))
          for m in re.finditer(r"X\((\d+), (\d+), (\d+), (\d+), (\d+)\) \\", listed)}
    check({ch for (_, ch, _, parts) in mt if parts == 1} == set(gen.DRAFT_CHUNKS),
          "one part compiles only a drafting pass's partitions", sorted(mt))
    check([gen.draft_chunks(k) for k in (96, 256, 1536, 2048, 4095, 4096, 4608, 9728)] == [8] * 5 + [16] * 3,
          "the partition by K: 8 chunks, 16 from K = 4096")
    check(f"kDraftLongK = {gen.DRAFT_LONG_K}, kDraftChunks = 8, kDraftChunksLong = 16" in text,
          "the header says the same")
    rules = entries(text, "kRules")
    want = [f"{{0, 4, 1536, 4608, 17, 32, {mt[(1, 16, 4, 1)]}}}", f"{{0, 4, 1536, 4608, 33, 64, {mt[(2, 16, 4, 1)]}}}",
            f"{{0, 4, 2560, 1536, 17, 64, {mt[(2, 8, 4, 1)]}}}"]
    check(rules == want, "a shape's rules run its K's chunks (K 4608: 16, K 1536: 8)", rules)
    family = [r for r in entries(text, "kBf16DraftRules") if r.startswith("{0,")]
    check(family == [f"{{0, 17, 48, {mt[(1, 8, 4, 1)]}, {mt[(1, 16, 4, 1)]}}}",
                     f"{{0, 49, 64, {mt[(4, 8, 4, 1)]}, {mt[(4, 16, 4, 1)]}}}"],
          "the shapes no table lists: each rule's tile and unroll in both partitions", family)
with open(CANDIDATES, encoding="utf-8") as f:
    four = f.read().replace("[[nvfp4_skinny]]", "[[bf16_mt]]\nnt = 1\nchunks = 4\nunroll = 4\nparts = 1\n\n"
                                                "[[nvfp4_skinny]]", 1)
with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "candidates.toml")
    open(path, "w", encoding="utf-8").write(four)
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            gen.main(["--candidates", path, "--out", os.path.join(d, "out.inc")])
        err = None
    except SystemExit as e:
        err = str(e)
check(err is not None and "parts 1 with chunks 8 or 16" in err,
      "refused: a one-part configuration in a partition no K is given", err)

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
    check(entries(text, "kSkus")[0] == f'{{"a", kDevices0, 0, -1, {moe_bit}u, false, 0}}',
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
# Automatic prefill passes wider than the engine's own (wide_prefill): a GPU's rules by the rows an expert gets, in
# bytes; a table that inherits takes them from its parent (rules_sku); the defaults have none.
WIDE = """
sku = "a"
[rules]
wide_prefill = [
  { expert_rows = [256, 256], rows = 8192, free_gb = 24.69 },
  { expert_rows = [1024, 1024], rows = 8192, free_gb = 17.75 },
]
"""
text, err = generate({"a": WIDE, "b": INHERITS})
check(text is not None, "a table with wide_prefill rules generates", err)
if text and base:
    wide_bit = 1 << list(gen.FAMILIES).index("wide_prefill")
    check(entries(text, "kWidePrefill") ==
          ["{0, 256, 256, 8192, 24690000000ull}", "{0, 1024, 1024, 8192, 17750000000ull}"],
          "the GPU's wide_prefill rules: expert rows, the passes' rows and the memory in bytes (rounded)",
          entries(text, "kWidePrefill"))
    check("kWidePrefillCount = 2;" in text, "two rules counted")
    check(entries(text, "kSkus")[0] == f'{{"a", kDevices0, 0, -1, {wide_bit}u, false, 0}}' and
          entries(text, "kSkus")[1] == '{"b", kDevices1, 1, 0, 0u, false, 0}',
          "the table says it has the family; the one that inherits has none of its own and names its parent",
          entries(text, "kSkus")[:2])
    check(entries(base, "kWidePrefill") == ["{-2, 0, 0, 0, 0ull}"] and "kWidePrefillCount = 0;" in base,
          "the defaults name no wider passes (a placeholder no sku reaches)", entries(base, "kWidePrefill"))
wide_refusals = {
    "a wide_prefill rule without its memory": ("{ expert_rows = [256, 256], rows = 8192 }", "names expert_rows"),
    "a wide_prefill rule with a key it does not take": (
        "{ expert_rows = [256, 256], rows = 8192, free_gb = 30, types = [\"MXFP4\"] }", "names expert_rows"),
    "passes that are no whole 256 rows": (
        "{ expert_rows = [256, 256], rows = 8000, free_gb = 30 }", "a multiple of 256"),
    "passes past the backend's limit": (
        "{ expert_rows = [256, 256], rows = 32768, free_gb = 30 }", "a multiple of 256"),
    "no memory named": ("{ expert_rows = [256, 256], rows = 8192, free_gb = 0 }", "free_gb above 0"),
    "memory as true": ("{ expert_rows = [256, 256], rows = 8192, free_gb = true }", "free_gb above 0"),
    "expert rows backwards": ("{ expert_rows = [512, 256], rows = 8192, free_gb = 30 }", "1 <= lo <= hi"),
    "expert rows of one number": ("{ expert_rows = [256], rows = 8192, free_gb = 30 }", "1 <= lo <= hi"),
    "overlapping expert rows": ("{ expert_rows = [128, 512], rows = 8192, free_gb = 30 }, "
                                "{ expert_rows = [256, 1024], rows = 16384, free_gb = 60 }", "overlap"),
}
for what, (rules, says) in wide_refusals.items():
    _, err = generate({"a": f'sku = "a"\n[rules]\nwide_prefill = [{rules}]\n'})
    check(err is not None and says in err, "refused: " + what, err)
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
    check(entries(text, "kSkus")[0] == f'{{"a", kDevices0, 0, -1, {bf16_bit}u, false, 0}}' and
          entries(text, "kSkus")[1] == '{"b", kDevices1, 1, 0, 0u, false, 0}',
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
    check(entries(text, "kSkus")[0] == f'{{"a", kDevices0, 0, -1, {q8_bit}u, false, 0}}' and
          entries(text, "kSkus")[1] == '{"b", kDevices1, 1, 0, 0u, false, 0}',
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
        f'[rules]\nmoe_gate_up = [{{ types = ["Q8_0"], columns = 2, units = 1 }}, {MOE_REST}]\n',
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
    "host-copy edges wider than the host copies": (PLACEMENT.replace("edge_host = 2", "edge_host = 7"), "invalid strata_placement"),
    "two placements for one strata layout": (PLACEMENT + PLACEMENT, "duplicate strata_placement"),
    "a placement key it does not take": (PLACEMENT + "scan_halves = true\n", "strata_placement takes"),
    "round defaults before an exception": (f"[rules]\nblocks_round = [{{ defaults = true }}, {override}]\n", "must end"),
    "a false default marker": ("[rules]\nblocks_round = [{ defaults = false }]\n", "must end"),
    "a grouped attention configuration that is not compiled": (FLASH.replace("hb = 2", "hb = 4"), "not compiled"),
    "two grouped attention winners for one shape": (FLASH + FLASH.replace("hb = 2", "hb = 6"), "duplicate flash_gqa"),
    "a relative-position attention block shape that is not compiled": (REL_FLASH.replace("heads = 1", "heads = 2"),
                                                                       "rel_flash configuration is not compiled"),
    "a relative-position attention block of a head with 32 rows": (REL_FLASH + "rows = 32\n",
                                                                   "rel_flash configuration is not compiled"),
    "a relative-position attention rule for a head shape without its kernels": (
        REL_FLASH.replace("nkv = 8", "nkv = 6"), "rel_flash configuration is not compiled"),
    "two relative-position attention rules for one shape and cache type": (
        REL_FLASH + REL_FLASH.replace("heads = 1", "heads = 3"), "duplicate rel_flash"),
    "a relative-position attention rule without its cache type": (REL_FLASH.replace("fp8 = false\n", ""),
                                                                  "rel_flash takes fp8"),
    "pdl that is not true or false": ('pdl = "yes"\n', "pdl takes true or false"),
    "nvfp4_planes_kib that is not KiB": ('nvfp4_planes_kib = true\n', "nvfp4_planes_kib takes KiB"),
    "nvfp4_planes_kib past a page's half": ('nvfp4_planes_kib = 1025\n', "nvfp4_planes_kib takes KiB"),
    "prefetch_experts that is no count": ('prefetch_experts = "all"\n', "prefetch_experts takes a count"),
    "prefetch_experts past every bank": ('prefetch_experts = 257\n', "prefetch_experts takes a count"),
    "ahead_blocks that is no count": ('ahead_blocks = 1.5\n', "ahead_blocks takes a count"),
    "ahead_blocks past the blocks a launch asks from": ('ahead_blocks = 65\n', "ahead_blocks takes a count"),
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
    "moe_expert_tasks of one row": ('moe_expert_tasks = { NVFP4 = 1 }\n', "moe_expert_tasks takes the rows"),
    "moe_expert_tasks that is no table": ('moe_expert_tasks = 2\n', "moe_expert_tasks takes a table"),
    "moe_expert_tasks of a type without the kernel": ('moe_expert_tasks = { Q4_K = 2 }\n',
                                                      "moe_expert_tasks takes a table"),
    "moe_expert_spread of one pair": ('moe_expert_spread = { NVFP4 = 1 }\n', "moe_expert_spread takes the pairs"),
    "moe_expert_spread past a task's pairs": ('moe_expert_spread = { NVFP4 = 33 }\n',
                                              "moe_expert_spread takes the pairs"),
    "moe_expert_spread that is no table": ('moe_expert_spread = 5\n', "moe_expert_spread takes a table"),
    "moe_expert_tasks in a table that serves an architecture's GPUs": (
        'architectures = ["12.0"]\nmoe_expert_tasks = { NVFP4 = 2 }\n', "moe_expert_tasks is one GPU's measurement"),
    "moe_expert_spread in a table that serves an architecture's GPUs": (
        'architectures = ["12.0"]\nmoe_expert_spread = { NVFP4 = 2 }\n', "moe_expert_spread is one GPU's measurement"),
    "blocks_round_wide that the split kernel does not hold": ('blocks_round_wide = 24\n',
                                                              "blocks_round_wide takes the rows"),
    "blocks_round_wide of no rows": ('blocks_round_wide = 0\n', "blocks_round_wide takes the rows"),
    "blocks_round_wide past a launch's rows": ('blocks_round_wide = 48\n', "blocks_round_wide takes a count"),
    "rel_round_wide_waves past a launch's waves": ('rel_round_wide_waves = 17\n',
                                                   "rel_round_wide_waves takes a count"),
    "rel_round_wide_least without the waves": ('rel_round_wide_least = 4\n',
                                               "rel_round_wide_least goes with rel_round_wide_waves"),
    "batch_rows of a round's 16 rows": ('batch_rows = 16\n', "batch_rows takes the rows"),
    "batch_rows of no rows": ('batch_rows = 0\n', "batch_rows takes the rows"),
    "batch_rows past a wide round's rows": ('batch_rows = 65\n', "batch_rows takes a count"),
    "batch_rows that is no count": ('batch_rows = true\n', "batch_rows takes a count"),
    "a drafting rule that names its chunks": (
        "[rules]\nbf16_draft = [{ rows = [17, 64], nt = 1, chunks = 4, unroll = 4, parts = 1 }]\n",
        "names rows, nt and unroll alone"),
    "a drafting rule for shapes no table lists compiled in one partition only": (
        "[rules]\nbf16_draft = [{ rows = [17, 64], nt = 2, unroll = 8 }]\n", "both partitions"),
    "a drafting rule for a shape whose K's partition is not compiled in its tile and unroll": (
        '[[gemm]]\nformat = "bf16_draft"\nn = 1536\nk = 4608\nrules = [{ rows = [17, 64], nt = 2, unroll = 8 }]\n',
        "no compiled bf16_mt configuration"),
    "drafting rules that leave rows uncovered": ("[rules]\nbf16_draft = [{ rows = [17, 48], nt = 1, unroll = 4 }]\n",
                                                 "cover rows 17..64 once"),
    "an architecture that is no compute capability": ('architectures = ["sm_89"]\n', "compute capabilities like"),
    "a family that leaves rows uncovered": ("[rules]\nblocks_round = [{ rows = [1, 1], columns = 1, ahead = 2 }]\n",
                                            "takes 2 rows"),
    "a staged configuration that is not compiled": (
        "[rules]\nblocks_round = [{ rows = [2, 2], columns = 1, ahead = 0, staged = 1 }]\n", "is not compiled"),
    "half of a family": ("[rules]\nnvfp4_k128 = { span = 128, chunks = 4, nt = 1, warps = 4, unroll = 4 }\n",
                         "take nvfp4_k128, nvfp4_k64"),
    "a family that does not exist": ("[rules]\nblocks_rounds = []\n", "unknown rules"),
    "a configuration that is not compiled": ("[rules]\nblocks = [{ rows = [1, 16], nt = 3, nw = 1, kw = 1 }]\n",
                                             "compiled configuration"),
    "a K partition per shape broken": ("[rules]\nblocks_q8_runs = [{ runs = 1 }, { n_max = 5120, runs = 2 }]\n",
                                       "rising n_max"),
}
for what, (rules, says) in refusals.items():
    _, err = generate({"a": 'sku = "a"\n' + rules})
    check(err is not None and says in err, "refused: " + what, err)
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
    skus = [re.match(r'\{"([^"]+)", kDevices(\d+), (\d+),', e) for e in entries(text, "kSkus")]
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

sys.exit(finish("gen_gemm_tables_test"))
