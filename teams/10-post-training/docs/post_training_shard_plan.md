# Post-training data delivery plan

Team 10 proposes three independently versioned shard sets. Each has its own directory, release manifest and list of eligible shard IDs. A consumer opens one explicit manifest. Training jobs must never discover their input by recursively scanning a shared directory. This plan covers packaging and acceptance. Release counts, storage locations and checksums come from the actual build.

| Set and proposed release manifest | Contents and source of truth | Consumer and information boundary |
|---|---|---|
| SFT, `sft/manifest.json` | Admitted conversations from pinned sources after the applicable decontamination and held-out exclusions. Preserve message order, effort and assistant loss spans from the [SFT record checker](../sft/sft_v1_records.py). | The SFT loader reads train or development shards explicitly. A private sidecar keyed by document ID stores the token-aligned loss mask or spans. Tool outputs, prompt tokens and the terminal EOS stay masked according to the source record. |
| RL prompt pools, `rl_prompts/manifest.json` | Admitted training prompts with stable problem IDs from the [pool manifests](../rl-data/manifests). Keep train and held-out pool memberships separate. Store enough structured metadata to reconstruct the serving prefix, including the template revision and effort. | The sampler receives the generation prefix only. Keep answers, tool state and executable verifier inputs in access-controlled sidecars keyed by problem ID. The scorer resolves them after generation. Held-out pool IDs cannot enter policy updates. |
| Mini benchmarks, `mini_benchmarks/manifest.json` | Frozen evaluation prompt IDs, slot order, source and split pins from the [effort manifest](../eval/effort_manifest_v3_proposed.json). Record the exact accepted revision at build time. Preserve unavailable or unsupported slots in the evaluator accounting. | The evaluator alone opens this manifest. Keep rubrics, reference answers and gold tool calls separate from the model input. Never refill a missing slot from training data or use a benchmark generation as an SFT example. |

## Storage prefixes and access

Proposed object-key prefixes within the TSAI-approved store follow the [shared and private store convention](../../02-data-b/pipeline/stream_v1.md). Place each version's manifest and shards under its own release ID.

| Set | Release prefix | Access |
|---|---|---|
| SFT | `corpus/shared/post_training/sft/<release>/` | Shared with authorized training workers. Admit only records cleared for shared storage, including their training targets. |
| RL prompt pools | `corpus/private/post_training/rl_prompts/<release>/` | Private. TSAI serves authorized workers only the eligible train prompts. Keep held-out prompts and verifier references under separately restricted keys. |
| Mini benchmarks | `corpus/private/post_training/mini_benchmarks/<release>/` | Private to authorized evaluation jobs. Training workers have no read access. Give the scorer separate access to gold answers. |

TSAI configures the store permissions. A prefix name alone does not enforce them. Restricted (TSAI-only) data and NVIDIA-derived data are barred from the shared SFT prefix. Exclude any source requiring private handling from the shared SFT release and record the exclusion. Publish only approved aggregate receipts in Git.

## One physical format

Use Team 1's [shard contract](../../01-data-a/shards/shard_format_v1.md) for all three sets. One document per record, one pack and split per shard. Each shard has a version-2 `.bin` with a 1,024-byte header, tokenizer digest in slots 3–10 and little-endian uint32 IDs, an int64 `.idx.npy` ending at the token count, a `.docs.parquet` row per document and the standard per-shard JSON manifest. A release manifest indexes these per-shard manifests. Keep role-specific sidecars outside the binary layout.

Encode with the release-pinned tokenizer. Store exactly one terminal EOS per document. For SFT, compare stored IDs and masks to the validated SFT record, including the already-present EOS. For RL and benchmarks, remove the storage EOS when reconstructing the generation prefix and compare the resulting IDs with the existing serving template, including its open assistant turn. Never count the storage EOS as an extra generation token.

## Build and accept a release

1. Freeze the source revisions, licences, allowed generators, split memberships, tokenizer, chat template and conversion code. Pin the accepted decontamination fingerprints and removal report. An unresolved licence, source eligibility, native-reader requirement or firewall decision leaves the affected material out of the release. Keep held-out source files and references in their permitted storage.
2. Partition by source family or problem before encoding. Check overlap across train, RL held-out and benchmark partitions by stable ID and the approved text/benchmark decontamination procedure. Record counts by source, split, language and exclusion reason. A distinct document ID alone cannot establish disjoint content.
3. Write each set in a separate staging directory. Its release manifest records set role and version, allowed consumers, source/split revisions, tokenizer and template SHA-256, build revision, and for each shard its relative path, hashes, split, document and token counts, and sidecar schema and hashes. Reconcile input, admitted, excluded and output counts. Publish the manifest after all payloads verify.
4. Use [Team 1's verifier](../../01-data-a/shards/verify_shards.py) for headers, digests and offsets. Check the role-specific contract against source records: exact SFT token/mask parity, exact serving-prefix parity for RL and eval, one-to-one sidecar keys, and unchanged benchmark slot order. Refuse duplicate keys, cross-role training inputs, mismatched tokenizer digests and missing scorer references. Include a negative test that supplies the benchmark manifest to the training loader.
5. On delivery, record the three manifest hashes, per-set counts, exclusion reports and consumer smoke logs. Team 10 owns the acceptance evidence; Team 9 resolves benchmark/firewall questions. Publish aggregate receipts in the lab repo and keep restricted payloads in approved storage. A changed source, mask, split or template produces a new manifest version.

## Production check

The [R1 entry point](../eval/r1_production_run.py) consumes the delivered checkpoint and config. Verify the actual tokenizer, context and model source hashes. Measure rendered prompt lengths with the release template. Report unsupported context/effort cells in the denominator and keep the same generation cap across compared labels where required. The existing R1 runner uses its pinned manifest and source directories; consuming the proposed shards requires a reader or verified reconstruction with identical IDs. Production build and consumer parity evidence are still due when the inputs arrive.
