# Hand-written plan files

A plan file (`core/plan/hand_plan.h`) is the owner's execution plan for a resource walk: the shape one
request runs as, for each object of the model's resource manifest whether it is resident, streamed, lent or
read in place, and how many steps ahead to pull. `core/plan/resource_walk.*` turns it into per-step pull,
release and write-back lists; the executor only follows them. An explicit plan that does not fit is refused.
Without a plan file the runtime selects placement automatically.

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
- `ownership` (optional rule field): `single_copy` or `keep_host_for_streaming` (`WalkPlan::ownership`). A
  single copy lives in one tier for the pass: resident on the device with no host copy, or read in place
  (`host_read`) from pinned memory. A keep-host object keeps its host copy beside a device copy. When no rule
  in a file sets `ownership`, the walk plan carries no ownership at all, which is the behavior every file had
  before the field existed. `single_copy` is refused on a rule keeping `streamed` or `lent`, and beside
  `host` on a `resident` rule (a single-copy resident keeps no host copy during the pass). A later rule that
  changes the keep of a single-copy object to `streamed` or `lent` must also set `keep_host_for_streaming`;
  otherwise the build refuses the object by name.

What a file states and what it does not: `host` is the plan's own host tier, the open tier the walk uses unless
the session has already fixed one. Facts about the session are never written into a file, and a file that
contains them is not changed by them: whether another phase moves a resident object off the device (the runtime
restores that before it walks: it decides whether a keep-host resident is charged a host copy), host copies
backed by the model file, tiers fixed when the model loaded, and keys the session pins.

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
rule over a kind the manifest does not carry (today's prefill manifests carry no `staging` objects, and no
generated manifest carries a `graph` object: the session's `seq_size` room pays the round graphs) matches
nothing and is allowed.

At load (`Engine::publish_load_resource_manifest`), the engine walks the plan's own shape with detail on
and refuses the load if it does not fit: peak live bytes against the device budget (device total less the
reserve floor), host-backed bytes (`WalkResult::host_bytes_needed`) against the backend's pinned capacity.
A refusal names the peak step, what is live there (by kind and by placement), the need, the budget and the
shortfall. At each prefill publish, the unified planner applies the plan's order and sub-batch rows to the
request's own rows (`UnifiedPlanner`'s hand-plan override; a pass no wider than `sub_rows` is one sub-batch a
visit) and `PlanAllocator` publishes it; any refused publish (invalid walk, backend-rejected plan) fails the
request with that reason (review finding F-12: `generation.cpp` fails the request instead of running on stale
lists). An explicit plan failure never triggers automatic replanning.

Read-after-write pulls: a streamed run pulls only the part of its read union that was host-valid before
the run started (ranges an earlier run pulled or wrote back, plus `[read_begin, first_write_begin)`), and
allocates the rest at its first step with no H2D, because those bytes are produced on the device during
the run. Growing KV and ShortConv state therefore never ask the host for rows that do not exist there yet
(F-01 residue).

## Plans a solve writes

`flyx solve-plan MODEL --rows 4096 --out prefill.json` previews the first prefill of a fresh session.
It loads the model and initializes one session, then runs the same planner and pass split as generation.
It stops before publishing the selected prefill layout or executing prompt tokens. Omit `--out` to write
JSON to stdout. Use `--resource-plan-file prefill.json` with the same model, options and prompt length to
replay the placement. A live server can choose a different plan when it reuses a prefix or shares KV pages
with other sessions.

The default search follows the backend's row limits. Use `--max-sub-rows` to cap the width, or
`--solve-order pbp|lbl`, `--solve-pass-rows` and `--solve-sub-rows` to test a particular split.
An infeasible explicit split fails. A diagnostic search never replaces the automatic winner in cache.
The summary includes the estimated time to move weights in, run the passes and return to decode.

`solve_prefill_residency` (with `emit_hand_plan_json`) writes its winner as a plan file and reads it back before
it returns it. The file has to hold every decision the solve made: keep for each object; ownership; hold for
streamed objects; host tier for every object except a single-copy resident; and `pull_ahead` and `stage_ahead`
exactly. The rules are written per kind, from a base rule, then visit, layer and part rules, and only fields
that change something are written. If the file built on the solved manifest does not reproduce those decisions,
the solve fails and returns no file. The same happens for decisions no file can state, with an error that names
the objects:
- two objects with no layer or visit owner, the same part and different placements;
- a single copy that is streamed;
- explicit `WalkPlan::host_tier` values;
- a compute target other than the one its keep implies;
- `host_read` from pageable memory.

This check runs once, for the winning plan only; candidate searches never write a file.

## The two plans here

- `inkling2-32k-ring2.json` — the owner's 32K plan (DESIGN section 12): one 32768-row pass, layer by layer,
  no sub-batching, pull_ahead 1 (a ring of 2 visits: while one visit computes, the next is pulled),
  everything streamed except the workspace (`staging` lent).
- `inkling2-32k-sub8192-floor.json` — today's floor placement for comparison: the same pass in 8192-row
  sub-batches, pull_ahead 1, everything streamed except the workspace.

Pass the plan file directly to `flyx bench`. Its `shape` specifies the prefill order and pass sizes.

```sh
flyx bench MODEL --resource-plan-file tools/plans/inkling2-32k-ring2.json \
  --prompts PROMPTS.jsonl
flyx bench MODEL --resource-plan-file tools/plans/inkling2-32k-sub8192-floor.json \
  --prompts PROMPTS.jsonl
```

The prompt set must hold one 32768-row prompt (the plan's shape); a different pass width, order or
sub-batch is a shape mismatch. `--resource-plan` is accepted as the same flag as `--resource-plan-file`.

Measured peaks on the current manifest (Inkling-2-Mini-NVFP4.gguf, walk with detail, context 33280, no
speculation; `hand_plan_test` prints the same breakdown when `FLYX_HAND_PLAN_MODEL` names the file):

- Ring-2 (one 32768-row batch): peak **10,531,081,984 bytes (10,043.2 MiB)** at step 30
  (`visit 29 L17 pass 1`). Live there, by kind: workspace 6,214,909,952 bytes (5,927.0 MiB), row_result
  3,019,898,880 (2,880.0 MiB), expert_group 1,146,619,904 (1,093.5 MiB), dense_weights 79,093,504
  (75.4 MiB), kv_exact 70,320,128 (67.1 MiB), recurrent_state 239,616 (0.2 MiB). By placement: streamed
  3,401,422,208 bytes, prefetch 914,749,824, workspace 6,214,909,952, resident/lent 0; host-backed
  objects 18,600,421,376 bytes.
- Sub-8192 floor (same pass in 8192-row sub-batches): peak **4,499,089,152 bytes (4,290.7 MiB)** at step 191
  (`visit 46 L22 sub-batch 3`).

Window-layer K/V follows the backend layout (`KvRef::slot_of`): position p lives in slot p % ring_slots
(sink 0, no ring pad) when the ring is smaller than the context cap, else slot = p. The ring is the
window plus one fresh sequence's row span (256 rows, the backend's `window_ring_slots` at sequence
creation), in whole 64s, widened to keep room for a 2048-row pass past the window as far as 4 MiB of
binary16 K/V a cache holds and the ring stays within half the context's positions
(`op_sizing::window_cache_ring_slots`, the backend's `swa_ring_slots`) — 2304 slots at window 1024 with
8 K/V heads of 128 at this context (1280 before the widening, which the peaks above were measured with) —
not the prompt's sub-batch width. A step reads
only positions that exist before it (global: [0, pos_end); window:
[max(0, pos_begin - window + 1), pos_end)) plus its own rows, and writes its rows at their positions; a
range that wraps the ring is two slot intervals (slices 0 and 1), and a range covering the whole ring
is one whole-ring interval, never a pretended-contiguous prefix. Each visit's K and V are objects of
their own with their FP8 scale planes laid after all their data slots. Visit-0 KV on a fresh 32768-row
prompt therefore pulls nothing: the step writes more rows than the ring holds, so the whole ring
(2,433,024 bytes per K/V object at FP8; 1,351,680 at 1280 slots) is allocated at the visit step and
written back whole after it, and the whole ShortConv window (239,616 bytes: 3 slots of conv-1 rows) with it. (Before the manifest
followed `slot_of` at all, the embedding step pulled 136,445,952 bytes of visit 0's KV — rows that do
not exist yet.)

## Tests

`tests/core/plan/hand_plan_test.cpp` (ctest `hand_plan`): parsing, rules and precedence, errors for unknown
kinds, layers, visits, parts and bad JSON, shape mismatch, pull_ahead 1 against 2 priced by hand, fit
refusals, and both files above on Inkling-2's manifest at 32768 rows. It also covers `ownership` parsing and
its refusals, and solve round trips: K/V and recurrent state kept resident with visit and part interleaved; a
mix of single-copy and keep-host residents with the runtime's `moves_off`; and K/V streamed from pageable RAM.
Each round trip checks that the read-back plan walks to the same held VRAM, pinned peak and private RAM, and
flattens to the same keep, host tier and `release_source_on_move`. Solves whose plan no file can state are
refused. With `FLYX_HAND_PLAN_MODEL` naming a
real Inkling-2 model file, the ring-2 walk also runs on that model's own manifest and prints its peak
breakdown.
