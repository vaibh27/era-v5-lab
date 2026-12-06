# PRD-6 orchestration baseline

Scope: shared draft contracts and machine-readable historical readiness baseline.

Follow-up evidence: [synthetic converter-to-dispatch handoff](synthetic-handoff-v1/README.md).
Sprint starting commit: `afa7eb4263e08917c9e2c156bbe90709454a4f1b`.
Implementation parent: `04ab00563e7a3f577fc2711904723bb1af89700d`.
Implementation revision: use the commit containing this delivery; no self-hash.

The [contracts](../../../contracts/README.md) preserve the existing converter
interface and define pending execution-request fields. The tracker pins its
historical input by SHA-256 and records all 167 candidate packs. Historical
proposal selection is not current readiness or approval. All current gates and
approval states start pending. Production configurations remain unchanged.

Reproduce offline from the repository root:

```bash
B2=teams/01-data-a/onboarding
python3 "$B2/readiness_tracker.py" --out "$(mktemp -d)/b2-readiness-baseline.json"
python3 "$B2/readiness_tracker.py" --check \
  --out "$B2/results/production-readiness/prd6/readiness-baseline.json"
python3 -m unittest discover -s "$B2/tests" -p test_readiness_tracker.py
```

Generation refuses to overwrite an existing file. No network, acquisition, raw
documents or private attribution is involved. Baseline generation is linear in
pack count; it loads only the small historical metadata proposal.

Outstanding: interface agreement, inventory expansion, populated current evidence,
owner assessments, independent review and TSAI decisions. The follow-up
[offline preflight](../../../contracts/readiness-gate.md) now validates report and
decision bindings; it does not wire gates into production runners. Final evidence
consolidation, resource enforcement, checkpoint/recovery and integrated regressions
remain subsequent work. This delivery is not authorization
to submit or execute production jobs.

The current draft baseline includes the `special_tokens` gate as pending for
every historical candidate. A dispatch smoke test establishes the handoff only.
Production and training also require registered dedup inputs, the applicable
R2b lane and cap, and code lexer coverage where applicable.
See the [readiness contract](../../../contracts/readiness-gate.md).

[PR #1259 Linux validation and baseline comparison](pr1259-validation.md).
