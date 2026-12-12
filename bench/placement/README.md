# Where a request ends: measured placement costs and policies

The 2D offload planner ([design](../../docs/design/2d-offload.md)) prices each request from the load's placement R0
and back to it: a prompt may prefill on fewer experts with wider passes, and its experts come back before decode
(`end_candidate_id` is R0). This directory asks what that rule leaves behind: what if a request may end where its
prefill left the GPU, or anywhere else, and the next request starts there?

Two scripts, no engine change:

- [`measure.py`](measure.py): on one GPU, the load's split R0 and its timed residency moves (`flyx bench -v`), then
  a grid of fixed splits (`--gpu-experts E --prefill-chunk W --plan-switch off --strict`): a 17K-token document's
  prefill and a token's decode after a long and a short prompt. `--budget-gb` emulates a smaller card.
- [`simulate.py`](simulate.py): placement policies on request traces from those costs. A request in state x
  prefills in p and decodes in d, the next starts in d; a move is priced by the experts a layer it takes off the
  GPU and brings back, at the measured rates. Six policies, from `stay` (never move) and `return` (the planner's rule)
  to `forecast` (online: which request followed which among the last 16 gives the next ones, and a stochastic
  dynamic program over 8 of them picks where this one ends) and `optimum` (the whole trace known: the bound).

```sh
python bench/placement/measure.py --flyx <build>/bin/flyx --model Inkling-2-Mini-UD-IQ2_XXS.gguf --out out/local
python bench/placement/simulate.py out/local/costs.json
```

## What it does not measure

The policies other than `stay` are simulated: the engine cannot run them yet. A move is priced as its expert
pages alone (the load's timed `set_expert_residency` steps) plus 50 ms a width change (`--width-ms`, not measured);
a session's state moving, a round graph's capture and a temporary plan's workspace are left out. Prefill time is
linear between the two measured prompt lengths. A reply's length is taken as known (`max_tokens`) by `myopic` and
`forecast`.

## Results

Inkling-2-Mini-UD-IQ2_XXS, `--no-spec`, 32K context, on three setups. Each setup's grid, measured costs and every
table are in [`results/`](results/): `costs.json` per setup, all of `simulate.py`'s output in
[`results/simulate.md`](results/simulate.md).

| setup | R0 (experts a layer, pass rows) | move down / up (ms an expert a layer) | doc prefill at R0 → fastest |
|---|---|---|---|
| RTX 5060 Ti 8 GB, Windows 11, driver 610.88, a desktop on it | 46, 512 | 39.8 / 25.4 | 10.9 s → 7.1 s (8 experts, 2048 rows) |
| RTX PRO 6000, Linux, driver 620.70.06, budget 4.7 GB | 22, 1024 | 15.3 / 10.3 | 3.6 s → 2.3 s (5 experts, 2048 rows) |
| RTX PRO 6000, Linux, driver 620.70.06, budget 7.5 GB | 58, 1024 | 22.3 / 21.8 | 2.4 s → 1.6 s (8 experts, 4096 rows) |

The PRO 6000's budgets are emulated with `--vram-reserve`, pinned at each load. The 5060 Ti's grid was the same
commands and prompts run by hand, one load at a time, before `measure.py` pinned the budget (the desktop's own use
moved between loads; a second run with the pin failed when the desktop grew to 6.2 GB).

Total time against `return` (the planner's rule), negative is faster. A 17K-token document with a 64-token reply,
chats of 27 tokens with 512-token replies; mixed traces are the mean of 5 seeds.

| trace | 5060 Ti: stay | forecast | optimum | PRO 4.7 GB: stay | forecast | optimum | PRO 7.5 GB: stay | forecast | optimum |
|---|---|---|---|---|---|---|---|---|---|
| docs only | +11.9% | -13.7% | -13.7% | +20.5% | -6.5% | -6.5% | 0 | -15.6% | -15.6% |
| bursts of 16 | +6.3% | -6.4% | -6.9% | +6.4% | -1.7% | -1.9% | 0 | -5.2% | -5.5% |
| 80% docs | +9.1% | -6.1% | -8.0% | +11.7% | -1.7% | -2.8% | 0 | -5.1% | -6.4% |
| 50% docs | +5.6% | -0.7% | -3.1% | +5.5% | -0.3% | -0.8% | 0 | 0 | -1.6% |
| alternating | +6.3% | +0.2% | 0 | +6.4% | +0.1% | 0 | 0 | +0.2% | 0 |

What the tables say:

- **Where a request ends matters when long prompts come in runs and replies are short.** With a 16-token reply a
  run of documents gains 15-26%; with 64 tokens 6-16%; with 256 tokens 0-2%, as decode on R0 pays back the trip.
- **At 7.5 GB `return` never moves** (a round trip costs more than the wider passes save, so it is `stay`), while
  ending on fewer experts and staying there for the next document gains 15.6%: the fixed home hides that gain.
- **`forecast` stays within 1% of `return` at worst** over every table (at worst +1.0%, 7.5 GB with moves twice as
  dear) and reaches the optimum on runs of documents; on mixes it leaves 1-3 points of the optimum.
- `myopic` (end where this request alone is cheapest) loses up to 5% on alternation; `ski` (move after the saving
  would have paid a move) is worse than `return` with 64-token replies on two setups.
- Moves on the Windows card cost 1.2-2.6× what they cost on the PRO 6000 under Linux, so the trip `return`
  makes is dearer there.
