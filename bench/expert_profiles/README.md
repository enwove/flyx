# Inkling-2-Mini routing corpus

The flyx authors wrote the 20 short requests and three synthetic workshop logs in
`corpus.py` for this profile. Each category has its own stable IDs. The project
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

Use a CUDA build of flyx with mapped expert placement, the ggml-org NVFP4 GGUF and
the unsloth Q8_0 DSpark GGUF. The generator checks both files against their pinned
SHA-256 digests and verifies the corpus manifest before training.

```sh
python bench/expert_profiles/generate.py --flyx build/bin/flyx \
  --model /models/Inkling-2-Mini-NVFP4.gguf \
  --drafter /models/dspark-Inkling-2-Mini-Q8_0.gguf \
  --output backends/cuda/runtime/offload/default_expert_scores.inc
```

Each request generates 128 greedy tokens with DSpark width 3 in a fresh session.
The run uses 71/128 GPU experts, exact KV, context 4096, and 1024-row prefill
chunks. A separate one-token probe identifies the physical router associated
with each pair of projection handles. The exporter checks the local profile's
version, shape, fingerprint, checksum and count range, then stores the observed
routing counts as unsigned 16-bit integers. The decoder links the resulting
table into the binary.

## Transfer across quantizations

On a verified RTX 5070 Ti (16,303 MiB, driver 595.112.07, Ryzen 9 7900X), all
24 router-and-bias fingerprints matched across ggml-org NVFP4, unsloth
UD-Q2_K_XL and unsloth UD-IQ3_XXS. Training the two unsloth models separately
on the same requests gave mean per-layer Spearman correlations with NVFP4 of
0.973 for Q2 and 0.991 for IQ3. On average 66.6 and 68.8 of the top 71 experts
per layer were shared. These observations motivated shipping a single table.

The production server received a 16-token Hello and the six held-out requests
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
add `--backend-opt expert_profile=0` for the disabled control, or point
`expert_profile` at a fresh copy of the warm cache. The local comparison
trained one cache per quant on the 17 separate PR 70 training prompts. Set
`--sessions 1` to measure reuse. Individual results varied. The Q2 date parser
on one reused session took 2.42% more engine time at 69/128, and decoded 4.49%
more slowly at 74/128.

```sh
flyx serve MODEL.gguf --backend cuda --no-browser --no-monitor --ctx 4096 \
  --prefill-chunk 1024 --kv-method exact --no-lookup --width 3 -v --gpu-experts 71 \
  --drafter dspark --drafter-file dspark-Inkling-2-Mini-Q8_0.gguf
```
