# 2D offload: unified layer-by-expert placement

Status: final, owner-approved 2026-12-05. This revision supersedes commit
`f9344d309`.

Design specification for the "2D offload" refactor. It aligns the design,
the boundary constraints (guarantees that must survive), and the deletable
scope before any implementation PR lands. It changes no code.

Baseline: `origin/main` (`15f79315`). Code facts cite `file:line` I
re-checked in this workspace; ranges I did not personally confirm are
attributed to the Gate 4 recheck (same baseline) or marked **UNVERIFIED**.
Numbers that need a GPU are **TO-BE-MEASURED**. `tools/check_docs.py`
forbids CJK text in `docs/`, so the required markers use these English tags.

Decided by the owner (not questions): the matrix of section 2 is the data
model; the VMM page mechanism is retained and the refactor does not replace
it; KV never temporarily unloads with weights in prefill; the load
publishes a decode-steady-state context cap and defers only weight upload
(section 8); GPU measurement is deferred and per-row compute time is an
external input with no extrapolation (section 4); no deletable line counts
or deletion totals appear in this spec.

Related documents: [architecture](architecture.md),
[weight offload](weight-offload.md#prefill-loans), [numerics](numerics.md).

---

## 0. Summary

Weights form one matrix: layers on the height axis, experts on the width
axis. "Layer offload" and "expert offload" are the two directions of the
same matrix, and candidates move both at once: which layer groups go to
which tier, with which experts of those layers resident. MTP layers are the
matrix's last rows; external drafters are independent models sharing the
budget. The work is split into four layers with narrow interfaces:
measurement produces unit-typed values; the backend MemoryTable owns the matrix,
per-sequence KV, shared tables, and resource memory_needed; a pure selector orders
candidate IDs from memory_needed, measurements, and workload; execution moves pages
and publishes results atomically. A cover inequality decides whether a
candidate's transfers hide inside its compute; the objective is whole-session
time with a decode residency floor. Gate 4 is fully released: the KL bar,
CPU-CI exact tests, and clean snapshot failure semantics hold the line.
The AUTO switch freeze is deleted; switch values reuse a snapshot only
where their exact-row counts agree at its saved position, else the restore
fails cleanly — because the snapshot hash mixes in the exact-row count at
its saved position, and no expert arithmetic.

Standing rule (owner): reason from first principles. Every rule, threshold,
and fallback in this spec follows from physics or a real resource limit. A
measurement that contradicts the physical model — e.g. 1024-row prefill
averaging slower per row than 256-row prefill on comparable compute — is a
defect to root-cause and fix, never a reason to fall back, narrow, or
work around.

---

## 1. Decisions (owner, 2026-12-05)

The owner took the recommended option for every question. Each row holds
only the chosen option, in its latest wording.

| # | Decision |
|---|---|
| D2 | KL gate: mean <= 0.02 / p99 <= 0.07 as the provisional start on an owner-confirmed paired corpus; GPU evidence required before enabling arithmetic changes or exiting old tests. Old baseline diffs cannot derive a cross-placement tail threshold. |
| D3 | Interim compute-time source while GPU work is deferred. Wall time, compute, and overlap are separate inputs, each memory_needed carrying its own kind and scope: `PassTimes` enters as scoped wall memory_needed (priced once on a scope match, never topped up, never coverage); a compute-only sample establishes compute (priced serially with the transfer) and a defensible compute lower bound proves coverage where overlap is evidenced, but neither stands in for wall and a candidate with only a lower bound or missing pass timing is refused into `rejected_candidates` rather than ranked; only explicit overlap evidence on the entry lets a transfer hide inside compute — the same rule as unknown arithmetic identity counts as a miss. Unmeasured widths get no memory_needed. A compute lower bound needs explicitly approved evidence for each bound. |
| D4 | Any new sequence may take the quoted (as memory_needed) switch at creation; reuse needs exact-row agreement at the saved position plus the other compat checks — on switch values that disagree there, or on arithmetic-identity mismatch, drop the candidate and recompute from a compatible anchor or tokens; unknown arithmetic identity is a miss. |
| D5 | Placement option migration: translate or deprecate only the explicitly listed old keys, documenting how each formerly-hard constraint keeps its semantics. Unknown keys fail the load today, and typos must stay loud. |
| D6 | Disk-cache cleanup scope: clean only retired prefixes/versions of flyx-managed files, skip caches/locks/custom dirs still used by other versions; profile path user-specifiable with the existing cross-process lock. |
| D7 | Telemetry/dashboard migration order: stabilize machine-readable fields first and schedule consumer migration, then change display sentences. |
| D8 | Published artifacts, in three items: regenerate tiers after the planner lands, re-emit pack metadata on repack, and compare first cold boot against no-local-profile before deciding prior removal. Built-in priors are routing statistics; generation with old parameters does not prove lossless removal. |
| D9 | Guarantee interval, target-rate source, and the single fallback order when unreachable. Interval = full context x committed sessions x unknown reply length (first-token pricing plus the no-slower rule); rate defaults to the load's measured plain-decode tok/s on the most-resident candidate the MemoryTable can quote as memory_needed — independent of the chosen split — with an override flag; fallback in order: narrower candidate meeting the floor, then reduce sellable context/sessions with an explicit message, never a silent target change. |
| D10 | No new PRs open until the owner approves an implementation plan. The candidates once listed here move to the "Future merge/enable conditions" subsection of section 12. |

D10 is history, not edited: the owner has since approved a PR plan (4 PRs,
open then review on the PR), so this spec no longer freezes PRs (section
12). KL 0.02/0.07 is D2; the table below references it without duplicating
it.

### Policy knobs (owner-decided 2026-12-05)

Each row: the knob, its value and source, what it governs, and the owner's
decision for it.

| Knob | Value (source) | Governs | Decision |
|---|---|---|---|
| Decode bar | 1% (`core/plan/load_fit.h:56`) | chat decode at most this much worse | Named owner SLO; kept. |
| TTFT bar | 5% (`core/plan/load_fit.h:57`) | fresh/long prompts and longest round at most this much worse | Named owner SLO; kept. |
| Workload prior | chat 0.9 / long 0.1 (`load_fit.h:62`); chat 3072 fresh + 1700/turn to 16384 (`load_fit.h:58-60`); 512-token reply (`load_fit.h:61`, `request_plan.h:47`) | what the load prices before requests exist | Kept as a named explicit scenario until workload data exists. |
| Default sessions | 8 resident / 2 offloaded (`core/exec/engine.h:57,60`) | sessions kept before spending VRAM on passes/experts | Named product choice; kept. |
| WDDM floors | 768 MiB paged / 256 MiB pieces (`backends/cuda/runtime/device_stats.cpp:354`) | VRAM kept free on Windows | Labelled conservative until GPU measurement derives them. |
| Drafter ladder | demotion order with reasons (`core/plan/plans.h:35-38`); a named drafter is never silently dropped (`core/exec/engine.cpp:2793`) | which drafter serves under pressure | Named policy; kept. Concessions to advertised context/session count follow the owner's service policy. |
| Hybrid wait bound | GPU wait `wait_ns` (`backends/cuda/kernels/hybrid.cu:172-200`); slow threshold 20 µs (`hybrid_pool.h:77`) | how long the GPU waits for a CPU answer | Derived from measured CPU/link critical paths and actual bytes; no fixed value. |
| Acceptance protocol | 32K prompt, median of 3 (section 12) | when a change may land | Explicit acceptance procedure; kept. Statistical precision from paired observations. |
| Cache anchors | every 10*1024 tokens (`core/exec/generation.h:47`) | prompt-prefix/disk checkpoint spacing | Named value; kept. |
| CPU Attention / mid-pass preemption | never (`section 6`) / waits for the boundary (`section 7`) | compute path / scheduling | Owner-decided, not a knob and not open. |

---

## 2. The four layers

The skeleton of the whole refactor. Every later section hangs under one of
these layers; no structure or function carries two layers' duties. Layer
dependencies point strictly inward (`AGENTS.md:9-20`): the selector depends
on the MemoryTable's memory_needed types and the measurement types, never on CUDA
internals; CUDA never depends on `core` planning types. Interfaces live in
the ABI or the shared declaration layer.

| Layer | Outputs | Must NOT know or do | Who holds what power |
|---|---|---|---|
| L1 boot measurement | A table of unit-typed values with scope and validity on every timing and rate (bytes/ms link rates at measured scope, per-row compute times at measured widths, OS memory boundaries); missing or out-of-scope stays unquoted | No requests, no placement decisions | Measures once per machine/configuration; caches by versioned key |
| L2 backend MemoryTable | Resource memory_needed and candidate IDs for a given candidate: measured bills, per-candidate traffic, move direction and cost, identity; each memory_needed carries its MemoryTable epoch | No sorting, no ranking; no scheduler admission | Holds the matrix, pages, layer groups, per-sequence KV, and actual usage; serves the read entry (memory_needed) |
| L3 pure selector | Ordered candidate IDs for given memory_needed, measurements, and request: compares valid, commensurate memory_needed only, no magic margins | No device access; no page or lease changes; cost breakdown in memory_needed terms only (bytes, ms, steady states), never execution internals | Consumes L1 + L2, returns order only |
| L4 execution | Given a candidate plus a reservation credential: applied, rejected, return_later, or isolated — typed outcomes with quiescence before remap and rollback on torn state | No re-ranking | Serves the write entry (apply_candidate): `core` holds admission, the backend holds moves and rollback; the apply_candidate return is the single publication point |

Naming (spec names; implementations map to them): `rows_per_pass` for rows per
prefill pass, `gpu_experts_per_layer` for the split,
`candidate_id` for a candidate's execution identity, `MemorySizeCalculator` for the
MemoryTable's byte model (today `JointShape` in `core/plan/joint_fit.h`, renamed
on the move into the MemoryTable in PR 2). `widen` and `borrowed` are
execution diagnostics, not selector inputs: L4 needs the actual borrow
targets and return state, L3 needs neither. A candidate's cost diagnosis is
reported beside its ID, never inside it. PR 1 code still calls the link model
`LinkModel` and the pass compute helper `PassCompute`; they will be renamed to
`CopySpeed` and `RowComputeTime` when their last old caller is removed. PR 2
renames the ledger to `MemoryTable` (today the ledger types), its per-candidate
quote to `memory_needed` / `MemoryNeeded` (today `quote` / `LedgerQuote`), its
write entry to `apply_candidate` returning `ApplyResult` with `ApplyStatus`
(`applied` / `rejected` / `return_later` / `isolated`; today `commit` with
`committed` / `refused` / `deferred-return` / `isolated`), its switch field to
`kv_full_precision_rows` (today `strata_from`, whose old user option keeps
working per section 11.1), and its planner flag to `FLYX_USE_NEW_PLANNER`
(today `FLYX_PLAN_SHAPE`). PR 3 renames `loan` / `lent` / `prefill_loan` to
`borrow` / `borrowed` / `prefill_borrow`, and `loan_fixture.h` /
`elastic_fake` / `loan_mock` to `borrow_test_helpers.h` (`tests/common/loan_fixture.h`)
/ `fake_backend` / `fake_borrow`.

Money is counted once: workspace, session, and weight bytes are mutually
exclusive line items. QSA traffic memory_needed (`qsa_round_bytes`,
`qsa_prompt_bytes`: expected host-read bytes per decode row and prompt row,
`include/flyx/backend_abi.h:1453-1457`) are a separate book from KV
capacity (`flyx_load_estimate` sizes: `backend_abi.h:1300-1327`); the
planner never substitutes one for the other.

Leases today: `core` holds the admission leases (device, host, and pageable
ledgers, `core/exec/engine.h:939-954`) while the backend does the actual
mapping and usage. That split stays, with one atomic publish boundary: no
available room is published before the physical pages have moved *and* the
MemoryTable has been updated (section 7). If a later change moves lease
ownership, it must name the single state and the atomic publish boundary
first — silent re-billing is a corruption bug, not a refactor detail.

One call chain from candidate generation to apply_candidate:

1. L2 enumerates the legal candidates from the matrix (today grouped per
   `(n_experts, top_k)` with per-group layers:
   `backends/cuda/runtime/offload/offload_plan.cpp:420-447`). L3 never
   invents candidates; it only orders what L2 can quote as memory_needed.
2. L2 issues a `candidate_id` per memory_needed: the candidate plus the MemoryTable epoch it
   was priced at. A memory_needed carries the effective borrow/return costs and the
   before/after steady states L3 compares on. A memory_needed that goes stale
   (resource or state change) is re-quoted by L2 on demand — refreshed or
   refused — never patched by L3.
3. L3 returns ordered IDs. L4 apply_candidate with `(candidate_id, admission
   token)`. The backend has exactly two entries: memory_needed (read) and apply_candidate
   (write). The apply_candidate return carries the result, the new candidate, and the
   new budget in one publication; `core` applies that publication to its
   MemoryTable mirror and publishes nothing of its own.
4. Each credential lives in exactly one place: the admission token in
   `core`, the apply_candidate result in the backend, the post-apply budget in the
   apply_candidate return. Sizes come from `seq_size`
   (`include/flyx/backend_abi.h:1686`); moves obey the residency contract
   (`backend_abi.h:1749-1762`); leases are recomputed from the load's
   figures, never step by step (`engine.h:615-621`).

---

## 3. MemoryTable (L2): matrix, KV, snapshots

### 3.1 The layer-by-expert matrix

One row per layer, one column per expert slot. Each cell records its tier
(VRAM / pinned / pageable / disk), its backend-measured bytes, and its
compute path. Dense layers are single-column rows, moved in multi-layer
groups. A candidate states all of these at once: which layer groups go to
which tier, which experts of those layers stay resident, the bound KV
layout, the pass order, and the lend/return targets. One two-axis
representation: a candidate fixes a layer-group placement and a per-layer
expert residency, and either axis may stay fixed — a pure layer-group move,
a pure expert move, or both. L2 enumerates the legal candidates first (per
`(n_experts, top_k)` groups with per-group layers today:
`offload_plan.cpp:420-447`); per-pass coverage checks then score them.
How layer positions change inside a joint candidate is bounded twice: by
the backend's independent capability (a prefill loan today lends resident
expert pages only, and KV cells are never borrowed) and by what the apply_candidate
scope can move without reopening (expert-only moves in place where mapped
experts are already active and dense layers did not move:
`engine.cpp:5130-5136`).

Two row counts are kept apart. Prompt-new rows (`prompt_new_rows`):
the unrepeated input rows that decide *which candidates are compared*. Pass
rows (`rows_per_pass`): the rows one pass takes, which price *that pass*.
Conflating them reprices every candidate at the wrong width.

Held by the backend (`LayerRing` layers plus the mapped-expert workspace:
`backends/cuda/runtime/offload/offload_runtime.h:70-81`). Read by the
planner (bytes, rates, routing ranks), the scheduler (admission against the
ledgers), and telemetry (one `candidate_id` per request). Written only
through the section 7 entry point. Inside a cell, VMM pages stay the
backend's business.

### 3.2 MTP and drafters

MTP layers are the matrix's last rows for accounting, but their prefill
pricing is two bills, not zero: MTP draft-predict steps run in rounds only
(no `DRAFT` nodes in the prefill program:
`models/qwen4exp/qwen4exp.cpp:100-115`), while MTP context/KV updates run
after every pass including prefill (`mtp_context` writes the K/V entries,
`backends/cuda/regions/layers.cpp:679-683`). Prefill therefore prices MTP
KV/context work and no prediction work; decode prices both at the
speculative depth.

External drafters (DSpark/DSpine/EAGLE-4 from their own file or directory)
are independent models with their own matrix, KV, and placement. They share
the load's link budget and session-room accounting but never the target's
cells. A drafter may be refused or demoted under pressure; a layer may not.

### 3.3 KV, the switch, and snapshot reuse

KV bytes are cells attributed to their layer: exact positions, low-bit
copies, grouped index keys, per-position scales. The two host budgets stay
separate ceilings. KV cells never temporarily unload with weights in
prefill: a prefill borrow lends (today loan) resident expert pages only, and the cover
inequality prices the borrow with KV where it is.

The AUTO switch changes tokens, so it is snapshot
identity — but identity is finer than "one switch per load":

- `layout_hash` mixes in the exact-row count at the saved position
  (`snapshot_exact_rows`, `backends/cuda/runtime/strata_snapshot.h:12-19`;
  mixed at `backends/cuda/runtime/runner.cpp:2891`), plus KV dims, GDN,
  sconv, index bufs, and ring width (`runner.cpp:2846-2892`). It mixes no
  expert arithmetic (cpu_ref's hash mixes even less:
  `backends/cpu_ref/cpu_ref.cpp:3062-3068`).
- Two switches may therefore stay compatible below their divergence: a new
  sequence may take the quoted (as memory_needed) switch, an existing sequence keeps its
  layout (per-sequence resolution exists today:
  `backends/cuda/runtime/state.cpp:1122-1133`).
- One rule for both: reuse iff the two sides' exact-rows agree at the
  saved position and every other compat check passes; on any identity
  mismatch the candidate is dropped and the request recomputes from a
  compatible anchor or from tokens. Cross-switch restore that fails the
  check fails cleanly in `validate_snapshot_header`
  (`runner.cpp:3189-3192`), never silently; checks that fail publish no
  state. Arithmetic identity is a minimal contract: it identifies the
  actual execution path, the rounding, and any change affecting that
  prefix — an unknown identity is a miss, not a guess.
- Live, rewind, host, and disk reuse each apply the same compat check
  (token prefix + switch rows + arithmetic identity where arithmetic
  matters). Prefix matching alone
  (`core/session/session.cpp:298,712,736`; `core/session/prefix_cache.cpp:22-50,73-176`)
  decides *candidate* reuse, never *value* reuse. Mid-write failure is not
  a compat verdict: a restore that fails partway resets or discards the
  partial sequence (prepare's rewind path resets state and clears tokens:
  `session.cpp:750-759`; the loader's guarded restore at
  `runner.cpp:3193-3214` runs only after validation passes).

### 3.4 PLE, vision, embed

PLE tables, `mmproj` vision weights, and large embeddings are cells with a
disk tier. `vision_disk.cpp` already streams vision weights from disk
(bit-identical to host/GPU placement per `architecture.md`); `packed_rows.h`
already does quota-limited async disk reads. Both are reused as the disk
tier's blocks. A PLE table that must not page is bounded by both host
ceilings, and PLE submission failures drain the stream before slots or
latches are reused (`backends/cuda/runtime/ple_io.h:8-18`).

### 3.5 Byte truth

The backend reports every byte; `core` never sums sizes. Capacity memory_needed
(estimate struct) and traffic memory_needed (QSA bytes) are separate books
(section 2). Session, row-growth, and prefill-buffer bills come from the
backend's own session sizing; the planner prices splits by `weights_bytes`
as `memory()` reports them, never by floors it cannot move. Failure reasons
name the missing resource and the feasible alternative.

---

## 4. Selector (L3): objective and memory_needed

Candidates are generated from `prompt_new_rows`, including mixed
layer-group plus in-layer-expert candidates and single-axis degradations. Each
actual pass is then verified on its own: for one pass of `B` rows_per_pass with
that pass's traffic `M`, `transfer = M / BW`, and covered iff the transfer
hides inside that pass's compute. Coverage needs compute-only evidence:
`covered` holds iff `M <= B * (t_row(B) * BW)` for a compute-only `t_row`,
i.e. a compute-only sample or a defensible lower bound on compute time.
Without either, coverage is unknown. Monotonic scaling is a validation
criterion for comparable compute, not a curve fit: with equivalent work
per row and reusable setup, `T(B)/B` carries an amortized term proportional
to `1/B`, so a wider pass must not average slower per row. Raw evidence is
kept; an unexplained regression is flagged, its performance memory_needed withheld
from production until diagnosed, and a narrower winner caused by the
anomaly is a defect signal (section 13). Scoped `PassTimes` stay available
for shadow observation. This is a feasibility condition,
not the objective. The objective is whole-session time:

```
whole = prefill + switch + E[decode] + E[future requests]
```

- **Units.** Link rates are bytes/ms; the decode floor is tokens/s:
  `round bytes/token <= 1000 * link_bytes_per_ms / target_tok_s`. One token
  a round is the valid decode width for plain decoding; multi-row means and
  floating-point roundings carry error bounds, never tuning targets.
- **Floors are slices, not scalars.** No expert-count monotonicity holds
  across KV layouts, layer groups, paths, or drafters. The floor
  `experts >= f(rows)` is computed per slice with the other variables
  fixed: filter the decode interval first (piecewise check at switch,
  device-position, and QSA-start boundaries:
  `core/plan/request_plan.cpp:67-86`), then sort the feasible candidates by
  session cost including prefill, both move directions, and decode.
- **Unreachable targets fail explicitly.** A candidate that cannot meet the
  floor is not ranked; where no candidate meets it, the load steps down or
  refuses with the feasible alternative — never by silently degrading.
- **Wall, compute, and overlap are separate inputs.** A pass with a matching
  scoped wall-time memory_needed pays that wall time once: the sample already holds
  whatever the transfer cost, so the candidate's transfer is never added to
  it. A pass with only a compute memory_needed pays compute plus the candidate's
  transfer at the measured rate (serial): unproven overlap earns no credit.
  Only explicit overlap evidence on that entry lets a pass hide its transfer
  inside compute, and then only where the transfer fits the compute budget —
  `covered` holds iff `M <= B * (t_row(B) * BW)` for a compute-only `t_row`
  with overlap evidence on the single selected entry. A compute-only sample (or a defensible compute
  lower bound, one approval per bound) establishes compute; it never stands
  in for wall time, and a wall sample never proves coverage. Each memory_needed
  carries its own kind, scope, full candidate identity (`candidate_id`
  `L/E/D/H/S/R`), and pass position (`pass_pos`); wall time applies only on
  an exact match of all four at the actual pass rows (no interpolation, no
  wildcard, and non-finite or negative timings are rejected everywhere), so a
  wall sample from another candidate or pass is never a candidate's pass
  price. No
  quantity is derived by subtraction (wall minus estimated link) or by
  extrapolation past the measured interval: unmeasured widths get no memory_needed.
  A lower bound proves coverage where the selected entry carries overlap
  evidence with exact identity and the bound covers the link, but fabricates
  no exact total: any candidate with an unquoted executed pass (including a
  prompt-forced tail or empty scope) or a lower-bound-only pass is refused into
  `rejected_candidates` with its position, row count, coverage status, and link
  subtotal — zero partial candidates enter the ranked output. Uncovered
  candidates that do have exact compute timing still rank, priced serially,
  instead of being excluded.
- **Missing data policy (GPU deferral decided).** The selector runs P0 and
  shadow comparison on given samples: wall memory_needed, compute memory_needed with the
  rows intervals they were measured at, and an explicit overlap-evidence
  list. `PassTimes` measures total pass time — compute plus overlapped
  transfer — not compute-only `t_row`; it enters as wall memory_needed, usable for
  end-to-end ranking, never for overlap credit and never topped up.
  Coverage stays unknown until overlap evidence arrives with a compute
  budget the transfer fits. Boot measurement (L1) and MemoryTable
  probes stay separate operations. Unknown stays unknown:
  no 16 GB/s link fallback, no unbounded host room on a missing memory_needed (a
  measured zero is real room, and only an explicit memory_needed counts), no
  guessed speculative yield and no defaulted decode geometry (plain decode
  is an explicit flag with exact 1 token in 1 row; speculative decode needs
  explicit positive rows and yield, and the two together are contradictory)
  — a candidate that needs
  an unknown input is unquoted on that term (or explicitly scoped), never
  defaulted. A move prices only quoted bytes each way: only an explicit zero
  move or a verified candidate-identity match with no contradictory quoted
  bytes skips pricing — equal counts and equal device bytes alone prove
  nothing.
- **Only constraint semantics survive as steady state — picked once, not
  both.** Hard constraints, each with the constraint it encodes: the
  no-slower decode check (never regress decode for a faster prefill:
  `request_plan.cpp:67-86`); the owner-bar load guards (chat decode at most
  1% worse, TTFT at most 5% worse — section 1.1 policy knobs). A switch is
  priced by its measured cost inside the objective — uploads, downloads,
  relower, and graph work in both directions from the memory_needed, never the net
  device-byte change. No 10% hysteresis, no 2% admission gain, no 0.5% tie
  band, no fuller/narrower preference: equal costs sort by stable
  `candidate_id`. Shadow-only (old-policy comparisons, never steady state):
  the EWMA expected-gain blend (`request_plan.cpp:244-251`), the
  judge_switch margin/reversal/horizon accounting (`:261-281`), and the
  horizon/dwell/cost-factor knobs as such — deleted with Track A.
  Transient refusals are deduped per round, not learned across rounds.
  Track A carries these constraints forward, never the old policy math.
- **Granularity is derived.** The cover check, evaluated per pass at the
  candidate's widths, scores the L2-enumerated candidates — pure
  layer-group moves, pure expert moves, or both — plus single-axis
  degradations as ordinary candidates where a real resource bound rules the
  other candidate out (section 8). Widths stay
  on the `lcm(base, align)` grid (`prefill_borrow.cpp:176-184`, today
  `prefill_loan.cpp:176-184`) under the
  Class K constraints (section 9).

---

## 5. Acceptance: token contract and KL

### 5.1 What is no longer guaranteed; what still holds

No longer guaranteed: bit-identical tokens across paths, splits, drafters,
batch mates, or cache hits; prompt-pass vs round identity where the
contract already excludes it. Still holds: every kernel within its float64
row (gate 1); fused == generic (gate 2); determinism on identical inputs at
one placement, from fixed orders and no float atomics; no rounding coarser
than `llama.cpp` without measured justification (gate 5); reproducible
sampling per placement. Gate 4's speculation rule is replaced by the KL
gate below; gates 1-3 and 5 and the fixed-arithmetic regressions stay
exact (`AGENTS.md:24-29`).

### 5.2 CPU CI: executable acceptance

CPU CI verifies three things executably: the lend/return state machine,
the fixed arithmetic, and the fault injection. `cpu_ref` (whose offload entries are null:
`backends/cpu_ref/cpu_ref.cpp:3253-3274`) runs fixed arithmetic with
same-order replay, comparing logits, snapshots, sequence positions, and
accepted tokens. The fake-backend fixture injects, per stage: cancels,
partial moves, return refusals, late results, and device loss — asserting
exact page IDs and ownership, lease balances, apply counts, slot
generation, and the next request's result. Different sentinel pages or
session data per test single-step wrong-page reads and double applies, the
small-KL bugs a threshold cannot see. CUDA same-path equivalence and
mailbox race tests migrate too; the CPU fixture does not cover the GPU.
There is no automated hosted GPU check, so the KL gate never runs as one:
manual or nightly GPU runs are the prerequisite for enabling any arithmetic
change and for exiting any old test.

### 5.3 GPU KL gate

Same model, same token history, same positions, full-vocabulary logits;
fixed reference version, corpus, and layered statistics. Each group covers
drafter on/off, both switch sides, cache hit/miss, batch composition, and
CPU/GPU completion plus fallback, reporting mean, p99, and anomaly
positions per group. Each group records the execution path it actually
took: a draft-on group confirms draft verification really happened, a
fallback group confirms a real timeout or refusal — groups that all
silently ran plain prove nothing. The `kld` tool stays the probability comparator
(teacher-forced single-row plain rounds, per-position full-vocab
log-probs, mean/p90/p99/top-1/perplexity:
`bench/quality/kld.cpp:21-28`); its execution driver is extended to the
groups above. top-2 gap is a diagnostic, not the gate. Existing
cross-placement KL tests (`inkling2_test.cpp:1584-1678`, resident-vs-CPU
`kl_limit`/`cpu_kl_limit`) become the template. Threshold, corpus, and
pre-enable acceptance: D2. The gate runs on GPU only (manual or nightly;
no hosted CI runner has a GPU: `.github/workflows/cuda-compile.yml:4`) —
no automated hosted GPU check exists, so PR CI runs the section 5.2 exact
tests instead.

### 5.4 External promise changes

`README.md:56` ("same tokens on every path") becomes same-values-on-one-
placement, KL-bounded across placements; localized READMEs mirror it.
`check_real_model.py`: drafted-vs-plain identity (`:246-251`) and penalties
identity (`:257-262`) become KL/top-1 checks; plain-vs-transformers stays
exact with its top-2-gap diagnostic (`:228-245`); the template segment
(`:138-174`) is untouched. `bench/tiers`: `mismatches.txt must be empty`
(`bench/tiers/README.md:68`) becomes the KL gate; the drafted-match rules
(`tiers_table.py:157,176,788`), the load-sentence regexes (`:231-247`),
and the run script's mismatch-is-a-bug rule (`run_tiers.sh:37`) move with
it, as does the publicity copy (`bench/tiers/texts/en.txt:50,83`).
`docs/server.md`: the live-share ("never changes a value", `:166`),
`expert_cpu_driver` ("same results", `:213`), and the q8x bit account
(`:241`) are rewritten to the KL contract. `AGENTS.md` gate 4
("Speculation never changes output", `AGENTS.md:27`) and gate 3's
"confirms all drafters reproduce plain decoding" (`AGENTS.md:26`) are
rewritten the same way at merge (by the reviewer; this spec touches no
other file).

### 5.5 Invariant verdicts (A1-A4)

Exact-equality assertions that fail move to the KL pair tests (5.3);
state-machine and memory-safety coverage in the same files stays, with
mixed-in token assertions cut out. Failing: split guards
(`elastic_load_test.cpp:8821-8935,9243-9660,2564-2665,2773-2830`;
`loader_test.cpp:5146-5341`; `inkling2_test.cpp:4540-4673`);
CPU/GPU-bit tests (`op_test_hybrid.cu` bit-identity ranges;
`cpu_gate_up_test.cpp`; `cold_dot_test.cpp:1368-1760`); width/chunk
equality (`elastic_load_test.cpp:1453,1571,2173-2178`;
`inkling2_test.cpp:1711,1885-1891`); plain-vs-drafted, checkpoint,
multi-session, post-borrow equality (`inkling2_test.cpp:4566,4625-4633,
1259-1295,2467-2478,3542`; `golden_test.cpp:894,1323,5161-5366,4120-5130`).
Kept exact and re-homed: lend/return states, session and reserve
guarantees, OOM taxonomy, drafter ladder, fast-fail discipline, and the
anti-jitter tests except "same input gives the same split", which relaxes
to "the same KL-equivalent split". `cpu_gate_up_test.cpp` is deleted with
its code (ISA coverage for the kept fastest kernel moves to
`cold_dot_test.cpp`); `prefill_resources_test.cpp` stays;
`strata_profile_test.cpp` is re-homed to the new decision point.

---

## 6. Compute mixing: fixed shares, measured tuner

One cold-expert executor upward; per-layer shares fixed at load. Each share
derives from measured CPU/link critical paths and actual bytes — the old
2/3 fraction applies only where the layout proves it — and is fixed at
load.
Observation and trial publication are separate paths and only one survives:
`consume_observation` (`hybrid_pool.cpp:468-483`) keeps measuring and feeds
shadow plus diagnostics; every share write funnels through the gate and the
publish side is deleted — both the per-round `publish_arm` (`:454-466`,
called at `:346` and `:483`) and the 1ms probe's direct `set_share`
(`:381-385`). No share changes outside the gate. CPU never
computes Attention (owner-decided). Under the default NVFP4 file the CPU path
already matches the GPU's bits (q8x); full release deletes the bit-exact
CPU kernels and keeps the fastest whole-expert SIMD kernel per block type,
with one ordering rule: `cpu_gate_up.*` goes only after the hybrid CPU side
converges to the whole-expert fast kernel (`hybrid_pool.cpp:250,305,329`
call it today), or hybrid has no CPU kernel left. The in-graph mailbox is
the single handoff (`numerics.md:422`; prompt passes never hand over),
but the between-graphs handoff and the fallback kernels delete only after
the mailbox proves coverage of the original dtypes, topologies, low row
counts, and late/refused paths (`hybrid_moe.cpp:360,548-551`;
`k_hybrid_wait` generation/ticket/refused/timeout at `hybrid.cu:172-200`;
the mailbox race ranges in `op_test_hybrid.cu`). Timeout GPU self-compute
stays usable regardless: after both roundings change it still commits one
result per visit, with late CPU+GPU double-compute resolved by the
ticket/generation ordering — results need not be
bit-identical. The wait bound is a policy knob (section 1.1); repeated
lateness inside the supported envelope is a defect (section 13), never a
reason to retune shares or timeouts. Mapped hybrid keeps whole-round
graphs (`offload_runtime.h:24-25`).

---

## 7. Execution (L4): borrow/return as verifiable states

Four states, no others. No mid-way preemption (owner-decided): admission waits for the
pass/batch boundary, and a cancelled borrow settles when the last request
closes.

| State (`ApplyStatus`) | Physical candidate | What may run | Next action |
|---|---|---|---|
| applied | new candidate wholly moved, leases re-based, budget published together | new-candidate work | serve on the new candidate |
| rejected | nothing moved, reason named, old candidate and MemoryTable verified | work fitting the unchanged candidate | take the next candidate; transient refusals deduped per round |
| return_later | borrowed pages still out at the recorded split (`loan_.current_experts`, while `dyn_.experts` tracks what the device holds until the return is made: `request_plans.cpp:2097-2111`) | all work, including new admissions after the yield, fits the recorded borrowed split and keeps the return reservation intact; decode needing the restored residency waits | two distinct returns: at the sole-request barrier the borrow returns in place (`request_boundary(s, 2)`), otherwise the return stays due with `ws_lease` retained and settles only after the last request closes (`settle_loan_return`: `request_plans.cpp:2134-2147`); the lease releases only after the physical return and the MemoryTable update |
| isolated | possibly partially moved, unverifiable (device loss is one example; any negative ABI return may leave moved pages standing) | nothing to apply | fail the load cleanly; reset or discard the partial sequence |

Rules, all verified in current code and preserved before the old fallback
branches are deleted: drain submitted prefill work first
(`request_plans.cpp:2076-2080`); the sole-request barrier lets one
request's own return through (`request_boundary(s, 2)` at `:2100`), pages
stay borrowed while another request is open (`:2097-2111`); waiting requests
are admitted only after the yield at the next pass boundary
(`generation.cpp:333-339`; `scheduler.cpp:699-700`); return-page memory
is retained (`KeepLentPages` at `:2083`, `ws_lease` at `:2106-2110`); lock
order is borrow-then-session (today `loan-then-session`: `open_request` at `:2053-2069`,
`end_prefill_loan` at `:2072-2074`, `settle_loan_return` at `:2134-2147`
settles at the last request's close); admission never spends return space
(`ledger_.reserve` for workspace and restore at `:1912-1929`);
split-unknown and torn moves land in the old `split_known=false` /
`plans_off` paths (`:2041-2049`) and must become unreachable before those
branches are deleted; refused copies stop the move with pages as the tables
say (`tiers.cpp:494-506`). The next candidate is tried only after the old
candidate and the MemoryTable verify. Transient refusals are deduped per round.
Address preservation covers existing expert VMM moves only; width, order,
or graph-capacity changes re-verify or rebuild graphs.

---

## 8. Load: memory_needed first, readiness second (decided)

The load publishes the decode-steady-state context cap and defers only
weight upload. Before publishing it quotes as memory_needed and reserves the full context,
the committed session count, and the return space
(`engine.cpp:5556,6114-6116`; the workspace-plus-restore reservation
pattern at `request_plans.cpp:1912-1929`). The first request waits for the
layers and weights it actually accesses — readiness is per accessed layer,
never inferred from row counts. Where the first request may take a new
switch, the initial memory_needed covers the allowed layouts. Three timestamps are
new telemetry fields, recorded separately: load-complete, weights-ready,
first-request TTFT. Tier tooling keeps parsing the existing fit logs
(`tiers_table.py:398-420` reads context, GPU positions, dropped flags, and
layers per load) — related but distinct; the new fields need their own
stable names before any consumer reads them. Deferred upload is billed to
the cold-start latency it causes; it is
not free.

Typed outcomes (what the ranked-candidate list absorbs): the feasible set
is quoted up front — the ranked candidate plus single-axis and optional-drafter
candidates wherever genuinely resource-feasible. Changed resources get a
new epoch and a requote: estimate-miss before open, pass floor + split
step-down, context-for-VRAM trades, and the default-off joint fit go to
the next candidate; a VRAM/host shortfall (including PLE moves off device,
`engine.cpp:5746-5757`) requotes under the new epoch where the backend can
migrate within the existing layout, else refuses cleanly with the feasible
alternative — never a silent target change. An unchanged-epoch violation
(a reserved, valid memory_needed refused at the same allocator epoch) reports the
defect and keeps safe state: same-resource retries after `session_extra`
(`engine.cpp:2498`), `widen_prefill` refusal (`engine.cpp:1041`), or
PLE/open failures are removed, not retried. Estimate-passed-but-open-OOM,
dense session-over-estimate, the drafter ladder, and device failure stay
opens or clean failures; pass-compute repricing disappears with L1 probes;
cost switches, plain probes, CPU-arithmetic binds, and split guards are
deleted with their guarantees (G1/G2); the host-RAM cap is already in
place; the reserve change is two mechanisms (`budget.cpp:459-464` replay,
`engine.cpp:1332-1335` retry).

---

## 9. Cannot-delete list

Each entry: what it guarantees, and who guarantees it after.

1. **GDN checkpoint grid.** Passes start at alignment multiples; the
   layer-major path refuses GDN models (`offload_plan.cpp:326-328`).
2. **Short-tail rule, in two kept parts.** (a) Tails of 16 rows or fewer
   compute as rounds (`FLYX_MAX_ROWS`, `backend_abi.h:70`). (b) Real
   checkpoint geometry: passes start at alignment multiples, snapshot
   positions clamp to what the session rings keep (`max_snap_lag`,
   `generation.cpp:423-424`), and `max_rows` / `max_snap_lag` are
   session-safety caps (`backend_abi.h:1360-1369`): prefill past them fails
   instead of corrupting state. Class K tail parity moves to item 13.
3. **Switch identity and compatible reuse.** The snapshot hash mixes in
   the exact-row count at the saved position (`snapshot_exact_rows`,
   `strata_snapshot.h:12-19`): different switch values may
   reuse a snapshot only where their exact-row counts agree at its saved
   position, else the restore fails cleanly, never silently (section 3.3).
4. **MemoryTable invariants.** Leases before allocation, never shrunk silently
   (`ledger.h:6-8`); recompute-from-load-values (`engine.h:617`); host
   pinned/pageable ceilings; the process-kill ceiling.
5. **`host_keep` OS facts.** CMA, cgroup v2, WDDM commit, driver-pool
   accounting, read-only and decoupled from planning loops.
6. **WDDM placement floors and refused-remap recovery.** Probed per load,
   never a startup-only check.
7. **Session guarantees and full-context room.** Caps (`engine.h:55-60`),
   never-without-sequence, plans never consuming session room, admission in
   the MemoryTable.
8. **Elastic drafter ladder.** `refused_drafter` with reasons
   (`plans.h:35-38`); named drafters never silently dropped; non-OOM errors never retried as OOM.
9. **OOM taxonomy.** Host-vs-device wording, feasible-context reporting,
   zero/retry open discipline.
10. **Fake-backend fault hooks.** Re-homed to `apply_candidate`; the fixture
    from section 12 lands before track D.
11. **QSA staging as a backend option.** Chosen by options, never toggled
    per request.
12. **Round-buffer and graph room.** Per-session graph budgets, batch-graph
    shares, pooled-copy mechanics.
13. **`unmerged_chunk_` / `prefill_base`, per consumer only.** Kept where a
    specific consumer needs whole-prompt reassembly. The Class K tail
    parity — the join preserving each original short tail
    (`engine.cpp:1205-1210`) and the round-tail machinery
    (`generation.cpp:340-404`) forcing old chunking for same-token — goes
    to deletable evaluation: keep it only where a consumer proves it needs
    that parity, otherwise delete.
14. **Layer-major full refusal.** GDN, special drafters, HC/PLE/indexer,
    and adapters refused whole (`offload_plan.cpp:326-339`); PLE failure
    drain and CPU host-commit guard stay with it.
15. **Split-round path.** Stays usable until the in-graph mailbox proves
    coverage of the original dtypes, topologies, low row counts, and
    late/refused paths (`hybrid_moe.cpp:360,548-551`; `hybrid.cu:172-200`;
    mailbox race ranges in `op_test_hybrid.cu`); ticket/generation, timeout
    GPU self-compute, and same-slot reuse protection stay, and late
    double-compute: commit one result per visit (ticket/generation).

---

## 10. Deletable scope

For each code to change: what it guarantees today, and who guarantees it
after. No line counts, no totals.

### Track A: planning convergence (`plan_shadow` deleted last)

| File | Guarantees today | New owner |
|---|---|---|
| `core/exec/request_plans.cpp` | per-request moves, borrow orchestration (today loan), measured price bounds | planner + L4 entry; bounds stay in `PassPrice` |
| `core/exec/engine.cpp` + `engine.h` | probe fits, width ladder, cost/joint fits, reopen loop, pass-compute probe | rank-ordered selector, sections 4/8, L4 entry; `unmerged_chunk_` restore kept per item 13 |
| `core/plan/chooser.h` + `chooser.cpp` | shadow selection, hybrid seeding, calibration I/O | selector; hybrid seeding moves to section 6 load logic |
| `core/exec/plan_shadow.h` + `plan_shadow.cpp` | old-vs-new per-request comparison | nothing (tooling); deleted last |
| `tools/plan_calibrate.py` | offline 19-parameter fit | nothing; replaced by L1 probes |
| `core/plan/prefill_loan.h` + `prefill_loan.cpp` | borrow candidate grid + measured bounds (today loan) | selector `borrowed` branch (today `lent`); bounds kept |
| `core/plan/request_plan.h` + `request_plan.cpp` | per-request cost, EWMA/dwell/guards | section 4 objective (constraints only; old policy math runs in shadow) |
| `core/plan/joint_fit.h` + `joint_fit.cpp` | decode-steady-state split | section 4 floor + margins |
| `core/plan/load_fit.h` + `load_fit.cpp` | load-time chat/long blend | section 4 prior (same blend, one caller) |
| `core/plan/pass_width.h` + `pass_width.cpp` | width candidates | section 4 grid |
| `core/plan/residency_fitter.h` | host-room trial fits | track B: MemoryTable + byte truth |
| `core/plan/budget.h` + `budget.cpp` | fit orchestration | selector; freeze deleted, clean failure kept (section 9 item 3) |
| `core/plan/host_keep.h` + `host_keep.cpp` | keep (item 5) | facts interface |
| `core/plan/plans.h` + `plans.cpp` | keep | program lowering container |

### Track C: cold-path encapsulation (Gate G1; G3 rows below)

| File | Guarantees today | New owner |
|---|---|---|
| `offload/cpu_gate_up.h` + `cpu_gate_up.cpp` | bit-exact CPU whole-expert | deleted; fastest whole-expert SIMD kernel kept per block type. Dependency first: hybrid CPU side converges to that kernel (`hybrid_pool.cpp:250,305,329` call it today) |
| `offload/cold_q8.cpp` (q8x portion) | GPU-order 8-bit rounds under q8x | deleted under q8x default; `cold_dot.cpp` float32 dots kept |
| `offload/expert_path.h` + `expert_path.cpp` + `expert_path_rates.cpp` | path resolution + rate probes | small probe + per-layer share table (section 6) |
| `offload/hybrid_pool.h` + `hybrid_pool.cpp` | slot controller, teams, pools, online tuner | tuner keeps measuring; per-round publish path deleted (section 6) |
| `offload/hybrid_cache.h` + `hybrid_cache.cpp` | takes calibration | deleted; rates come from L1 probes |
| `kernels/hybrid_mailbox.h` + `kernels/hybrid.cu` | in-graph handoff | kept and simplified as the single handoff; fallback kernels delete only after the coverage premise in section 9 item 15 |
| `offload/expert_order.h` | routing heat order | slimmed to ranking only |
| `runtime/plan_facts.cpp` | chooser/shadow/hybrid facts | deleted with its consumers; `plan_facts` ABI entry kept |
| `runtime/strata_probe.h` + `strata_probe.cpp` + `strata_profile.h` + `strata_profile.cpp` | switch probing + `.strata` cache | folded into L1 probes + versioned record |

Third Gate layer (G3): the freeze (`budget.cpp:926-1070` region,
`engine.cpp:1321,1327`), hybrid seeding/restart/mode-prior
(`hybrid_pool.h` tuner comments, seeding and `plan_apply` call sites),
split-guard call sites, and KV/width guard relaxations — deleted or
relaxed per sections 3.3, 6, and 9; the tuner body, the graph machinery,
and `FLYX_MAX_ROWS` as a kernel-feasibility shape are not Gate 4
deletions.

Kept as is: `expert_store.*`, `cold_dot.*`, `offload_runtime.*`,
`graphs.*`, `bus_bill.*`, `copy_calendar.*`, `draft_ring.*`,
`window_ring.*`, `row_pool.*`, `ple_io.*`, `commit_room.*`,
`working_set.*`, `device_stats.*`, `packed_rows.*`, `vision_disk.*`,
`ddr_envelope.*`, `ddr_scan.*`, `layer_ring.*`, `staging_ring.*`,
`cold_pool.*`, `expert_profile.*`. `offload_plan.cpp` rewritten, not
deleted. `mapped_experts.*` shrinks to the VMM cell mapper behind the L4
entry. `tiers.cpp` keeps KV tiering, prefill slab, and strata pools; loses
expert-page policy to the planner.

### Track D: lend/return atomicity

Section 7 states; verified before the old fallback branches are deleted.
No line target: deletion is measured by unreachable-branch removal,
verified by the re-homed fault tests.

### Track E: tests (migrate by invariant, 5.5)

Whole-file deletes: the four fit/width/plan test files, the borrow (today loan), chooser,
calibration, hybrid-cache, `cpu_gate_up`, and hybrid op-test files (the
hybrid op test replaced by a small single-executor test;
`op_test.cu:63,288` updated in the same PR). The elastic, loader,
inkling2, and golden suites shrink by invariant migration. Kept:
`budget_test`, `packed_rows_test`, `cold_dot_test` (plus the kept
kernel's ISA coverage), `prefill_resources_test`. `strata_profile_test`
re-homed. `qwen4exp_test` and `file_fit_test` migrate with their includes;
`tests/CMakeLists.txt` entries move in the same PRs.

---

## 11. External migration

### 11.1 Options (D5)

Only explicitly listed old keys are translated or deprecated. Each row
states the old hard semantics first, then the new handling. Misspelled
kernel keys still fail the load.

| Old key | Old hard semantics | New handling |
|---|---|---|
| `gpu_layers` / `gpu_experts` | pin resident layers / experts per layer | selector hint (upper bound), never a placement |
| `prefill_layer_major` | pass order mode | selector order input, subject to the refusal rules |
| `expert_path`, `expert_hybrid*` | compute-path mode | path shortlist for the selector; online share publishing deleted (section 6) |
| `strata_from` | pinned AUTO switch | `kv_full_precision_rows` quote-time switch per new sequence (old `strata_from` user option keeps working per this row); existing sequences keep theirs (section 3.3) |
| `qsa_host` / `qsa_stage`, `pageable_kv` | KV tiering | MemoryTable tier inputs |
| `draft_weights` / `draft_experts` | drafter arithmetic | drafter matrix inputs |
| `wide` | verification width | round-shape input to path pricing |
| `expert_cpu_order`, `moe_situ`, `expert_path_cache`, `expert_hybrid_cache`, `expert_profile`, `strata_profile` | bit-exact CPU alignment, cached rates/switches | deleted with their code; rates come from L1 probes, switches from memory_needed |

### 11.2 Caches (D6)

Only retired prefixes and versions of flyx-managed files are cleaned —
identified by name and version, never by age or size. Still in use means:
a prefix or version another supported release still writes, a lock file
with a live holder, or a custom directory the user configured. Everything
unidentifiable is left alone. The profile path is user-specifiable and
guarded by the existing cross-process lock
(`expert_profile.cpp:37-53,143-159`). Rate sources after deletion: L1
probes (replacing the path/takes tables) and the L4 MemoryTable (replacing the
move-time records). `drafter_speeds.json` and `serve.json` are untouched
except for the key migration in 11.1.

### 11.3 Telemetry, dashboard, i18n (D7)

Machine-readable fields stabilize first (`plan`/`plan_chooser` epoch,
`bus_bill`, load adjustments, degraded vocabulary). The log-sentence
regexes live with their consumers — `bench/tiers` and the dashboard's
model view rendering load, degraded, and drafter fields — which migrate on
a schedule; display sentences and the six locales move last, with the
producer-change-fails-the-test rule.

### 11.4 Artifacts (D8)

Three separate items, confirmed separately: (a) tier recommendations
regenerate after the planner lands, format kept; (b) `.flyx` pack metadata
re-emitted on repack, never rewritten in place; (c) built-in routing priors
are statistics, not constants — removal is decided by a cold-boot
comparison where both groups run with no local profile and only the
built-in prior is toggled (`bench/expert_profiles/generate.py:115-138`;
`weight-offload.md:130` records the prior then in force).

---

## 12. Landing order

```
Stage 0 (no implementation code)
  0a  this spec -> reviewer -> owner sign-off (section 1 decisions)
  0b  GPU measurement deferred (decided): selector runs on given samples
  0c  close the section 13 list by read-only audit
   |
   v
Track A first half (P0-P3: rank_candidates + shadow + L4 skeleton,
                     default-off, probe upper-bound fix;
                     P0 limits: decode-rate unit, missing workspace quote,
                     unmeasured widths — shadow-output limits, not evidence)
  + Track E head start: port the fake-backend fault hooks first
   |
   v
Track B (MemoryTable + byte truth)  ||  Track A second half (P4-P6, shadow-only)
   |                                   (cost/joint merge, order axis)
   v
Track C (needs section 6 + PR #70 note below)
   |
   v
Track D (needs B interfaces + section 7 states verified)
   |
   v
P7 in-place replacement (accepted only after B byte truth and D safe
apply_candidate; never parallel with either)
   |
   v
Track E completes per-PR throughout; plan_shadow deleted last
```

**Revision 1: B moves earlier, parallel with A second half.** The byte-truth
interface is what the selector prices against; landing later fits on
estimated bytes re-enacts the session_extra reopen class. Parallelize with
a frozen conservative interim estimator.

**Revision 2: freeze deletion (D4) decided in stage 0.** It constrains
snapshot identity (§3.3) and the A4 switch tests; leaving it open lets
tracks A/B assume different restoral semantics.

**In-flight gaps to close before production wiring.** The in-flight
`rank_candidates` (branch `pmzzs/2d-p0-rank-shapes`, `6f01dc752`) already
carries KV/switch identity in memory_needed (`candidate_id` `L/E/D/H/S/R`),
the legal `lcm(base, align)` grid, and explicit workspace quotes (missing
is a refusal, never zero). Its IDs are unique only within one fixed P0
scope: the selector builds them from the represented fields and
deduplicates them locally
(`core/plan/rank_candidates.cpp:69-75,196-200,371-388`). It still lacks
path/order/borrowed axes and a real apply/refuse protocol. The selector prices
a wall pass only on an exact match of full candidate identity (`candidate_id`
`L/E/D/H/S/R`), pass position, scope, and actual pass rows (no interpolation,
no wildcard: an unidentified or stripped-prefix wall entry is a miss), requires
matching `wall_end_to_end` or `compute_only` evidence for every executed pass
(including prompt-forced tails and non-empty scopes; when `prompt_rows == 0`,
zero prefill passes execute so decode plus switch alone ranks) and refuses
unquoted-pass, empty-scope, or lower-bound-only candidates into
`rejected_candidates` with position, row count, and diagnostics (zero partial
candidates in `top_candidates`), rejects non-finite or negative timings
everywhere, prices compute plus transfer serially unless the single selected
entry carries overlap evidence with exact full `candidate_id` and position
(`StartupMeasurements::Quote` with kind, scope, `candidate_id`, `pass_pos`, and
`overlap_evidenced`; coverage only where the evidenced link fits the compute
budget, and a lower bound records coverage status in its refusal reason without
fabricating a total; interpolated widths never claim overlap), prices switches by
quoted
directions (`download_bytes` plus `upload_bytes`, each at its directional
measured rate; only an explicit zero move or a verified `candidate_id`
match with no contradictory quoted bytes skips pricing), orders strictly by
cost with stable `candidate_id` ties (no cost band, no residency/width
preference), and refuses guessed inputs (missing link rate, host-budget or
transition memory_needed, or decode geometry/speculative yield refuse; a measured
zero host budget fits zero need; plain decode is an explicit flag,
speculative geometry explicit positive rows and yield, and the two together
are contradictory). Wider-is-slower pairs are flagged in shadow per quote
kind, scope, candidate or placement, and pass position (`wider_is_slower`,
`timing_looks_wrong`, `WiderIsSlower` with kind; wall and compute only, never
lower bounds) without altering rank order. Empty P0 shadow arrays stay out of the
telemetry payload until they carry data.
Owner-confirmed names are `OffloadCandidate`, `SessionMemoryUse`, and
`ChosenCandidate`; `JointShape` and `strata_from` stay as is for PR 1.
That selector work runs separately; this spec changes no code. Production needs what section 2
lines 114-119 specify: unique, MemoryTable-issued IDs that include the memory_needed
epoch and the full placement identity, plus measured or conservative
resource memory_needed and the real apply/refuse protocol. The MemoryTable's byte
truth (B) and safe apply_candidate (D) precede in-place replacement (P7); P4-P6
compare in shadow first. The shared fixture
(`borrow_test_helpers.h`, today `tests/common/loan_fixture.h`: partial-move/lost-device hooks plus
request-barrier/temp-plan/page-retention hooks) keeps both test classes;
track D adds the combination faults (e.g. partial return during deferral);
pure-success mocks never prove atomicity.

**PR #70.** Merged (`pmzzs/moe-cpu-cold-experts`: mapped experts, hybrid
and CPU paths, dense streaming, elastic placement — the system this
refactor starts from). Track C depends on its in-tree cold-expert kernels
and their validation, on no pending merge. The narrow-link/small-card gap
(NVFP4 CPU execution where the current kernels do not cover it) belongs to
a follow-up, scoped to the exact card, format, or missing path when that
follow-up lands, and bounds C's scope on small cards.

The D10 freeze is history: the owner approved a PR plan (4 PRs, open then
review on the PR). P0 stays offline (offline sorting and shadow fields
only) and the fixture stays test preparation; the gaps above are P0
shadow-output limits, not production evidence.

### Future merge/enable conditions (open then review on the PR)

When merging resumes, each PR meets these gates: same-load pinned-decision
exact tests on CPU CI; open counts only decrease; GPU runs before backend
PRs merge; 32K-prompt TTFT/decode median-of-3 no-regression; every PR
states the deleted code's guarantee and its new owner. Arithmetic changes
enable and old tests exit only with the GPU evidence of section 5; CPU-only
P0 and fixture work proceed meanwhile.

---

## 13. Defects and measurement backlog

Five anomaly entries. Each states what physics predicts, what was
observed, where to look, and how to confirm once GPU measurement resumes.
Until an entry is confirmed and fixed, the affected performance memory_needed is
withheld from production (section 4); the raw evidence stays for shadow.

1. **Compute-probe bias (~3x gap).** Subtraction cannot separate compute
   out of an overlapped pass: where `wall = max(compute, link)`,
   `wall - estimated link` can report zero with compute still running.
   Observed: the old probe (`engine.cpp:4815-4819`) against samples taken
   near position 0 while the bench mixes deeper attention, estimated
   transfers, and possibly another split (`measure_method_267.md:7-17,
   36-38`) — ~186 vs 62-67 µs/row unexplained, with no basis yet to blame
   a kernel. Confirm: pair actual-token intervals on the same build, model,
   placement, and depth; time compute-only; instrument the DMA/compute
   timeline; reconcile bench wall time phase by phase; exclude incompatible
   cache records.
2. **512→1024 scaling.** Physics (section 4): the per-row average must not
   worsen on comparable compute. Observed: 60-62 vs 62-67 µs/row bands
   (~0-12% worse at 1024); the 256-row 90-104 band is slower than both, so
   it does not show the owner's 256→1024 failure. Treat 512→1024 as a
   suspected performance defect. Look: equal token intervals and causal
   work per row, fixed routing/precision, workspace, clock/thermal state,
   transfer-free execution; attention vs MoE, dispatch/tile changes,
   workspace spills, occupancy, sync. Confirm with paired warmed repeats;
   the historic 4096→8192 regression (`weight-offload.md:96`) gets the same
   controlled check.
3. **Selector timing proxies.** Overlap credit needs both rates and
   schedule support; serial phases sum. Observed: max-overlap credited
   universally with link-only partial totals, and net device bytes priced
   as moved pages — yet a same-size page exchange still moves data.
   (`rank_candidates.cpp:203-242`, `:223-229` on branch `pmzzs/2d-p0-rank-
   shapes`.) Look: scope-tagged predictions against event traces and
   directional transfer counters, including unknown tails, contended
   copies, and zero-net-byte swaps. Fix the memory_needed fields and the pricing,
   not the width grid.
4. **memory_needed/apply_candidate mismatch.** A reserved, valid memory_needed at an unchanged
   allocator epoch must cover peak allocation. Observed: same-resource
   retries after `session_extra`, widen refusal, and PLE/open failures.
   Look: graph capture, scratch/temporary plans, page rounding, driver
   reserves, concurrent use. Confirm: rerun memory_needed→reserve→apply_candidate at
   identical and deliberately changed headroom; require a match or a typed,
   explained resource transition. Retries that conceal underbilling are
   removed (section 8).
5. **Recurring hybrid misses.** A share quoted to finish before the
   consumer reads it finishes within its measured envelope. Observed:
   repeated lateness in the supported envelope, or a permanently slow
   handoff path. Look: record refused, unavailable, and late separately;
   replay fixed routing at controlled CPU/DDR load; check queue wait,
   mailbox publication, kernel handoff, and GPU recompute time. Keep
   single-result safety while fixing lateness; never recover normal
   throughput by retuning timeouts or shares.

**UNVERIFIED** (still open; no GPU needed to close): (a) the missing
arithmetic-identity check on the restore paths that lack it — a common
compatibility check across all four restore paths is a design
requirement, not what the code has today: the live and rewind paths use
token/media prefix and head/checkpoint checks
(`core/session/session.cpp:736-783`), while only the CUDA snapshot
restore checks the layout hash
(`backends/cuda/runtime/runner.cpp:3189-3192`) — this is implementation
work; (b) the concurrency proof for the four restore paths under
concurrent requests (settler: `borrow_test_helpers.h` (today `loan_fixture`) combination faults, e.g.
partial return during deferral, plus a targeted concurrency test — the
fixture verifies transaction semantics); the in-flight `rank_candidates`
path/order/borrowed axes and the real apply/refuse protocol (settler: read
the landing PR — align on landing). Closed in stage 0c by reading:
recheck-attributed test line ranges, `expert_order` fitter internals,
cache writer sites, `tunables`/probe bodies, `tests/CMakeLists.txt`
entries, per-point estimate cost (corrected below), and the fixture
contents (`tests/common/loan_fixture.h` on `pmzzs/2d-loan-fixture`,
`97c3af01`). A cap memory_needed can call `estimate_load` once at the caller,
but the CUDA estimate is neither generally CPU-only nor linear: it calls
`plan_offload` (`backends/cuda/loader/bind.cpp:2633-2635`), which sorts
expert groups (`backends/cuda/runtime/offload/offload_plan.cpp:420-447`)
and can probe the CUDA driver (`offload_plan.cpp:381-386`;
`backends/cuda/runtime/tiers.cpp:803-812`). Record the warmed-cache cost
and the cold-probe cost separately.

**TO-BE-MEASURED** (GPU-deferred remainder): the KL threshold validation
(D2), and GPU coverage of the four divergence paths with real device
timing. (Compute-only `t_row` / link-rate measurement now lives in defect
entries 1-3 above.) Until then: given samples for P0/shadow,
end-to-end ranking only, every transfer priced serial.

---

## Appendix: merge-time notes

This spec touches no other file. At merge, the reviewer adds the `llms.txt`
index link (`tools/check_docs.py:190-203` requires it; the check runs in CI
at `.github/workflows/ci.yml:64-68`). `tools/check_docs.py` is static-only
and was run against this file: the sole failure is that missing link.
