# Hand-written plan files

A plan file (`core/plan/hand_plan.h`) is the owner's execution plan for a resource walk: the shape one
request runs as, for each object of the model's resource manifest whether it is resident, streamed, lent or
read in place, and how many steps ahead to pull. `core/plan/resource_walk.*` turns it into per-step pull,
release and write-back lists; the executor only follows them. There is no automatic planner behind a plan
file: every placement below is the writer's, and a plan that does not fit is refused, never quietly replaced
by `floor_plan()`.

## Schema

```json
{
  "name": "example",
  "model": "inkling2",
  "shape": {"rows": 32768, "order": "layer_by_layer", "sub_rows": 32768},
  "pull_ahead": 1,
  "default_keep": "streamed",
  "rules": [
    {"kind": "workspace", "keep": "lent"},
    {"kind": "expert_group", "layers": [20, 21, 22, 23], "keep": "resident"},
    {"kind": "dense_weights", "visits": "all", "keep": "streamed", "hold_between_uses": 0}
  ]
}
```

Fields:

- `name`, `model`, `description`, `comment` (optional strings): informational only. `core/plan` knows no
  model names, so `model` is not checked against the loaded model.
- `shape` (required object): `rows` (positive integer; `width` is accepted as an alias) is the rows of the
  one prefill pass the plan names — the request's `rows` and `pass_rows` are both that. `order` is
  `pass_by_pass` (default if omitted) or `layer_by_layer`. `sub_rows` is, for `layer_by_layer`, the rows of
  one sub-batch (omitted means `rows`: one sub-batch a visit); for `pass_by_pass` it is 0. One sub-batch a
  visit (`sub_rows >= rows`) runs the same steps as `pass_by_pass`, so the shape check treats the two
  spellings as the same shape.
- `pull_ahead` (integer, default 1): how many steps ahead a pull is issued, copied into
  `WalkPlan::pull_ahead`. A deeper pull-ahead keeps the earlier pull live for the extra steps (the walk's
  live bytes and peak count it); the executor waits on a ring of `pull_ahead` + 1 event slots indexed by the
  issuing step, so any depth works (the backend refuses a depth beyond the step count at load). 1 means the
  next step is pulled while this one computes, a ring of 2 visits.
  `ring_visits` (integer >= 2) is accepted as the same depth spelled the owner's way: pull_ahead =
  ring_visits − 1 ("keep x visits" is a ring of x). Both present must agree.
- `stage_ahead` (integer, default 0 = `pull_ahead`): for pageable objects (below), how many steps before the
  pull is issued their copy into the pinned staging ring starts. The walk emits a `stage` entry that many steps
  ahead of the step whose `pull_for_next` reads the slot; the executor's one CPU copy thread runs it and the
  pull waits for it. The ring holds `pull_ahead` + 1 slots of the largest staged piece and counts in the pinned peak.
- `default_keep` (or `default`): `resident`, `streamed`, `lent` or `host_read` for every object no rule
  matches. Default `streamed`.
- `rules` (array, in file order): each rule has `kind` (required) and `keep` (required), plus optional
  `hold_between_uses` (0, 1, true or false; only streamed objects read it: hold a piece across a reuse gap
  instead of releasing and re-pulling it), `host` (`pinned`, the default, or `pageable`: the object's host copy
  lives in ordinary RAM and is staged into the pinned ring before each pull; pageable bytes count against
  available RAM, not the pinned cap), and selectors `layers`, `visits`, `parts` (each `"all"` or an
  array of non-negative integers; absent means `"all"`). All given selectors must match (logical AND):
  `layers` matches objects owned by that physical layer, `visits` objects owned by that logical visit,
  `parts` the `part` siblings of a kind. Later rules win, per field they set: a later rule that sets only
  `keep` leaves an earlier rule's `hold_between_uses` standing.

Kinds are the manifest kinds' own names (`core/interfaces/resource_manifest.h`): `dense_weights`,
`expert_group`, `embed_weights`, `head_weights`, `drafter_weights`, `kv_exact`, `kv_draft`,
`recurrent_state`, `row_result`, `feature_tap`, `staging`, `graph`. Two aliases from the owner's sketch are
accepted: `dense` for `dense_weights`, and `workspace` for `staging` (the mover's buffers — expert gather
buffer, layer streaming ring). A step's workspace is not an object: the walk always counts it, lent from the
pool for that step.

Placements are `WalkPlan`'s (`core/plan/resource_walk.h`): `resident` (on the card for the whole walk),
`streamed` (in host memory, pulled in before a run of uses, released after, written back if changed),
`lent` (on the card from first use to last, from the pool between layers), `host_read` (never on the card;
read in place over PCIe). One physical limit is enforced: a `graph` object left anything but `resident` is
refused by name, because a graph exists only on the device.

## Errors and validation

Parsing refuses unknown top-level, shape and rule keys, unknown kinds, keeps and orders, and values out of
range — each error names what it refused. Building the walk plan against a manifest refuses a rule naming a
layer, visit or part the manifest has no object of that kind for, naming the kind and the index. A kind-only
rule over a kind the manifest does not carry (today's prefill manifests carry no `staging` or `graph`
objects) matches nothing and is allowed.

At load (`Engine::publish_load_resource_manifest`), the engine walks the plan's own shape with detail on
and refuses the load if it does not fit: peak live bytes against the device budget (device total less the
reserve floor), host-backed bytes (`WalkResult::host_bytes_needed`) against the backend's pinned capacity.
A refusal names the peak step, what is live there (by kind and by placement), the need, the budget and the
shortfall. At each prefill publish, the request's actual shape must be the plan's shape
(`check_hand_plan_shape`); a mismatch — like any refused publish (invalid walk, backend-rejected plan) —
fails the request with that reason (review finding F-12: `publish_prefill_resource_plan` returns the
refusal to `generation.cpp`, which fails the request instead of running on stale lists). No silent
fallback: without `--resource-plan-file`, the engine uses `floor_plan()` exactly as before.

Read-after-write pulls: a streamed run pulls only the part of its read union that was host-valid before
the run started (ranges an earlier run pulled or wrote back, plus `[read_begin, first_write_begin)`), and
allocates the rest at its first step with no H2D, because those bytes are produced on the device during
the run. Growing KV and ShortConv state therefore never ask the host for rows that do not exist there yet
(F-01 residue).

## The two plans here

- `inkling2-32k-ring2.json` — the owner's 32K plan (DESIGN section 12): one 32768-row pass, layer by layer,
  no sub-batching, pull_ahead 1 (a ring of 2 visits: while one visit computes, the next is pulled),
  everything streamed except the workspace (`staging` lent).
- `inkling2-32k-sub8192-floor.json` — today's floor placement for comparison: the same pass in 8192-row
  sub-batches, pull_ahead 1, everything streamed except the workspace.

Run one by naming it at load and forcing the same shape for the request (`--shape-*` are `flyx bench`
flags):

```sh
flyx bench MODEL --resource-plan-file tools/plans/inkling2-32k-ring2.json \
  --shape-width 32768 --shape-order layer_by_layer --shape-sub-rows 32768 \
  --prompts PROMPTS.jsonl
flyx bench MODEL --resource-plan-file tools/plans/inkling2-32k-sub8192-floor.json \
  --shape-width 32768 --shape-order layer_by_layer --shape-sub-rows 8192 \
  --prompts PROMPTS.jsonl
```

The prompt set must hold one 32768-row prompt (the plan's shape); a different pass width, order or
sub-batch is a shape mismatch. `--resource-plan` is accepted as the same flag as `--resource-plan-file`.

Measured peaks on the current manifest (Inkling-2-Mini-NVFP4.gguf, walk with detail, context 33280, no
speculation; `hand_plan_test` prints the same breakdown when `FLYX_HAND_PLAN_MODEL` names the file):

- Ring-2 (one 32768-row batch): peak **12,232,722,176 bytes (11,666.0 MiB)** at step 30
  (`visit 29 L17 pass 1`). Live there, by kind: workspace 7,917,797,376 bytes (7,551.0 MiB), row_result
  3,019,898,880 (2,880.0 MiB), expert_group 1,146,619,904 (1,093.5 MiB), dense_weights 79,093,504
  (75.4 MiB), kv_exact 69,206,016 (66.0 MiB), recurrent_state 106,496 (0.1 MiB). By placement: streamed
  3,400,174,976 bytes, prefetch 914,749,824, workspace 7,917,797,376, resident/lent 0; host-backed
  objects 23,943,735,296 bytes.
- Sub-8192 floor (same pass in 8192-row sub-batches): peak **4,874,526,464 bytes (4,648.7 MiB)** at step 191
  (`visit 46 L22 sub-batch 3`).

Window-layer K/V follows the backend layout (`KvRef::slot_of`): position p lives in slot p % ring_slots
(sink 0) when the ring is smaller than the context cap, else slot = p. A step reads only positions that
exist before it (global: [0, pos_end); window: [max(0, pos_begin - window + 1), pos_end)) plus its own
rows, and writes its rows at their positions; a range that wraps the ring is two slot intervals (slices
0 and 1), never a pretended-contiguous prefix. Visit-0 KV on a fresh 32768-row prompt therefore pulls
nothing: before the manifest fix the embedding step pulled 136,445,952 bytes of `K/V visit 0 (L0)`
(2,228,224 bytes of it after the walk's read-after-write split), rows that do not exist yet; after, the
whole 134,217,728-byte KV range at offset 0 is allocated at the visit step and written back after it.

Visit-0 KV at 32768 rows, before/after the read-after-write fix (embedding step's `pull_for_next`, and the
visit step's lists): before, the step pulled `K/V visit 0 (L0)` 136,445,952 bytes and `ShortConv visit 0
(L0)` 106,496 bytes, asking the host for rows produced during visit 0; after, it pulls only the
2,228,224-byte KV prefix that precedes the run's first write, allocates the remaining 134,217,728 bytes of
KV and the whole ShortConv object at the visit step, and writes the KV back 134,217,728 bytes after it.

## Tests

`tests/core/plan/hand_plan_test.cpp` (ctest `hand_plan`): parsing, rules and precedence, errors for unknown
kinds, layers, visits, parts and bad JSON, shape mismatch, pull_ahead 1 against 2 priced by hand, fit
refusals, and both files above on Inkling-2's manifest at 32768 rows. With `FLYX_HAND_PLAN_MODEL` naming a
real Inkling-2 model file, the ring-2 walk also runs on that model's own manifest and prints its peak
breakdown.
