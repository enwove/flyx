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
