# Default expert routing corpus

The flyx authors wrote the 20 short requests and three synthetic workshop logs in
`corpus.py` for these profiles. Each category has its own stable IDs. The project
releases the prompt text, document generator and resulting routing table under
Apache-2.0. The generator uses no external text or model responses as inputs.
`corpus.sha256` hashes each UTF-8 JSONL record including its newline, then the
concatenated file in training order.

The held-out inputs include the six requests in `bench/prompts/moe_offload.jsonl`
(including town), `p512.txt`, and the other benchmark fixtures under
`bench/prompts/`. Keep them and the PR's profile-comparison prompts outside
`corpus.py`. To inspect the complete training requests, run
`python bench/expert_profiles/corpus.py`.

## Regenerate the table

Use a CUDA build of flyx with unified placement, the ggml-org NVFP4 GGUF and
the unsloth Q8_0 DSpark GGUF. The generator checks both files against their pinned
SHA-256 digests and verifies the corpus manifest before training.

```sh
python bench/expert_profiles/generate.py --flyx build/bin/flyx \
  --model /models/Inkling-2-Mini-NVFP4.gguf \
  --drafter /models/dspark-Inkling-2-Mini-Q8_0.gguf \
  --output models/inkling2/default_expert_scores.inc
```

Each request generates 128 greedy tokens with DSpark width 3 in a fresh session.
The planner selects expert placement. The run uses exact KV, context 4096 and 1024-row prefill
chunks. A separate one-token probe identifies the physical router associated
with each pair of projection handles. The exporter checks the local profile's
version, shape, fingerprint, checksum and count range, then stores the observed
routing counts as unsigned 16-bit integers. The decoder links the resulting
table into the binary.

To regenerate the Qwen3.8-Flash-Next (`qwen4exp`, 48 layers × 512 experts) table
from the same Apache-2.0 corpus and the pinned 3-shard UD-IQ1_S GGUF:

```sh
python bench/expert_profiles/generate.py --preset flash-next \
  --flyx build/bin/flyx \
  --model /models/Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf \
  --output models/qwen4exp/default_expert_scores.inc
```

This runs plain greedy decoding (`--no-spec --no-vision`,
context 4096, 1024-row prefill chunks, 128 output tokens per prompt) and embeds
the resulting 48×512 counts in `models/qwen4exp/default_expert_scores.inc`,
matched by each layer's router fingerprint (`ffn_gate_inp.weight`). Only the
pinned `UD-IQ1_S` checkpoint has been verified so far; whether other Flash-Next
quantizations share identical router fingerprints has not yet been checked
(any checkpoint whose router tensor matches byte-for-byte inherits the prior
automatically, and any other falls back cleanly to local profiling).

To regenerate the Qwen4-35B-A3B (`qwen4exp`, 40 layers and the file's MTP layer
× 256 experts) table from the same corpus and the pinned UD-Q4_K_XL GGUF
(unsloth revision `85a51187`, both shards in one folder):

```sh
python bench/expert_profiles/generate.py --preset qwen4-35b \
  --flyx build/bin/flyx \
  --model /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --output models/qwen4exp/default_expert_scores_35b_a3b.inc
```

This decodes with the file's MTP drafter at width 3 (`--drafter mtp --width 3
--no-vision`, context 4096, 1024-row prefill chunks, 128
output tokens per prompt). The MTP layer is trained too because the default
16 GB load keeps MTP beside offloaded experts, and the mapped path uses the
shipped prior only when every offloaded layer has one. The 41 rows go in
`models/qwen4exp/default_expert_scores_35b_a3b.inc`.

Unlike the Inkling-2 and Flash-Next tables, this one weighs as a single corpus
prompt: the generator divides each count by the corpus' 23 prompts, rounded to
nearest (76,129 counts in all, 152,258 slots at two slots a count). At the
whole corpus' weight (3,505,152 slots) the table outweighed about 30 requests'
routes. On an RTX 5070 Ti 16 GB (Windows), UD-IQ4_XS at the default split,
six code requests in a row then kept the corpus' placement: their hit rate
stayed at 68 to 80% where a local profile alone reached 86 to 92% from the
second request, and they decoded 9.1% slower than without the table. The first
request's ranking does not depend on the table's scale. Dividing moves 3.4
experts a layer on average (at most 8) across the boundary of the 148 most
routed. On an RTX 5090 at 128 resident experts a layer (UD-IQ4_XS, MTP, six
prompts from `bench/prompts/chat_short.jsonl` and from `code_short.jsonl`, three
runs each), the divided table decoded the first request 9.2% (chat) and 9.3%
(code) faster than no table, and the six requests 5.2% faster and 0.2% slower.
The undivided table gave +9.6% and +7.7% on the first request, but -0.2% and
-15.0% over the six.

The 41 routers (`ffn_gate_inp.weight`, F32) are byte-identical in unsloth's
UD-IQ4_XS, UD-Q4_K_XL and UD-Q5_K_XL files, so this one table covers all three.
On an RTX 5090 (driver 595.112.07), the generator took 76 s, and a rerun gave
the same table byte for byte. Training with 224 resident experts a layer gave
the same counts as with 128: the routes do not depend on the split. Training
on UD-IQ4_XS instead gave a mean per-layer Spearman correlation of 0.980
(minimum 0.971) with the shipped UD-Q4_K_XL table, and on average 120.5 of
the top 128 experts a layer were the same. Of UD-IQ4_XS's own routes, the
shipped table's top 128 experts a layer hold 86.4%. UD-IQ4_XS's own top 128
hold 86.9%, and a uniform split holds 50%.

## Transfer across quantizations

On a verified RTX 5070 Ti (16,303 MiB, driver 595.112.07, Ryzen 9 7900X), all
24 router-and-bias fingerprints matched across ggml-org NVFP4, unsloth
UD-Q2_K_XL and unsloth UD-IQ3_XXS. Training the two unsloth models separately
on the same requests gave mean per-layer Spearman correlations with NVFP4 of
0.973 for Q2 and 0.991 for IQ3. On average 66.6 and 68.8 of the top 71 experts
per layer were shared. These observations motivated shipping a single table.

The initial threshold policy at `085708ef` used a production server that
received a 16-token Hello and the six held-out requests
in `bench/prompts/moe_offload.jsonl`, each with 256 output tokens. The France
request used the long-form system instruction from PR 70, as did the NVFP4 sea
poem to avoid early EOS. Two fresh-server trials reversed arm order. The rates
below pool 1,530 post-first tokens over the engine decode durations at 71/128.

| Weights | Default server tok/s, off / embedded / locally warm | Single reused session tok/s, same order |
| --- | ---: | ---: |
| NVFP4 | 51.9 / 71.7 / 69.5 | 78.8 / 79.5 / 80.0 |
| UD-Q2_K_XL | 81.6 / 104.8 / 103.7 | 109.1 / 111.5 / 113.1 |
| UD-IQ3_XXS | 68.0 / 90.3 / 88.4 | 94.3 / 96.2 / 97.0 |

Use the command below with an empty `XDG_CACHE_HOME` for embedded placement,
add `--backend-opt expert_profile=0` for the disabled control, or set the cache root to a fresh copy of the warm cache.
On Windows use `LOCALAPPDATA` in place of `XDG_CACHE_HOME`. The local comparison
trained one cache per quant on the 17 separate PR 70 training prompts. Set
`--sessions 1` to measure reuse. Individual results varied. The Q2 date parser
on one reused session took 2.42% more engine time at 69/128, and decoded 4.49%
more slowly at 74/128.

```sh
flyx serve MODEL.gguf --backend cuda --no-browser --no-monitor --ctx 4096 \
  --prefill-chunk 1024 --kv-method exact --no-lookup --width 3 -v \
  --drafter dspark --drafter-file dspark-Inkling-2-Mini-Q8_0.gguf
```

### Permanent prior and sole-session reuse

The revision at `011cdf0b` credits each embedded count with two slots and adds
the observed local counts. Across all 24 physical layers this gives 4,635,648
prior slots. When a second request reuses the same sole session, the normalized
combined profile contributes up to one slot per four live prompt and round slots
to its adaptive ranking. The first request preserves the load seed for a server
that subsequently opens more sessions.

The same HTTP protocol and model files on a second RTX 5070 Ti (driver
595.91.07, PCIe 5 x16, Core Ultra 7 265F) gave the following results at 71/128.
The warm arm started from a copy of the 17-request local cache for its quant.

| Weights | Default server tok/s, disabled / empty / warm | Single reused session tok/s, same order |
| --- | ---: | ---: |
| NVFP4 | 33.2 / 50.3 / 51.1 | 58.0 / 58.7 / 59.1 |
| UD-Q2_K_XL | 58.5 / 81.9 / 82.9 | 86.9 / 91.5 / 92.6 |
| UD-IQ3_XXS | 46.8 / 68.1 / 52.3 | 72.2 / 75.7 / 76.6 |

Across the seven offloaded quant/cap combinations, all 42 multi-session
requests took less engine time with an empty cache than with profiling disabled.
On the single reused session, pooled decode rose from 70.61 to 72.39 tok/s
and mean engine time fell from 4,187 to 4,074 ms. Fourteen of the 42 prompts took longer. The two
largest time losses were the NVFP4 Python date parser (+4.21%) and word
sequence (+4.02%) at 69/128. Two additional pairs on that configuration put the
four-pair time increases at 2.42% and 2.83%, respectively. On a streamed
cached NVFP4 town turn at 71/128, decode rose from 35.3 to 58.1 tok/s.

On Q2 at 71/128, eight successive local snapshots seeded eight independent
town probes. At request six, which crossed the earlier cutoff, the revised
policy gave 84.149% resident hits and 99.04 tok/s against 83.756% and 97.49
tok/s with an empty cache. Request one averaged 0.35 tok/s below empty.
Request two lost 49 resident hits out of 148,992 slots. Requests three through
eight exceeded empty on both measures.

The 17-request warm cache slowed two default-server configurations relative to
empty. IQ3 at 71/128 went from 68.1 to 52.3 tok/s and NVFP4 at 74/128 from
53.1 to 41.0 tok/s. Both still exceeded the disabled rates (46.8 and 34.6).
With `expert_gather=0` in a separate single-repetition diagnostic, empty and
warm gave 30.2 and 31.5 tok/s on IQ3, and 28.1 and 28.7 on NVFP4.
