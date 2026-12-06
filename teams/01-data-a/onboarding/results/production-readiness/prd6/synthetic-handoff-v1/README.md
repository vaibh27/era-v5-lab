# Synthetic converter-to-dispatch handoff v1

Owner: Vijay / prd6. Implementation parent: `98cb82db92679450d9985559b6bb9d4218539c73`.
Use the commit containing this script for a committed reproduction. The initial
run uses that parent plus the working-tree code hashes in `summary.json`.

This is source-independent interface evidence. All four input documents are
generated synthetic text. The fixture uses actual candidate ID `b2-fineweb`
with the converter's existing local-fixture identity and explicit fixture flag;
no remote sources, credentials, access grants or terms acceptance are involved.
Candidate routing comes from the existing isolated proposal, never a production
configuration edit. No source or cleaner is approved by this run.

Run from the repository root using a Python environment containing the onboarding
requirements, cleaner dependencies and pytest:

```bash
B2=teams/01-data-a/onboarding
python "$B2/synthetic_handoff.py" --out out/b2-synthetic-handoff-next \
  --implementation-revision "$(git rev-parse HEAD)"
python -m pytest "$B2/tests/test_synthetic_handoff.py" \
  "$B2/tests/test_readiness_gate.py" "$B2/tests/test_readiness_tracker.py" -q
```

The output must be fresh and under local `out/`; existing output is refused.
An ignore boundary protects the complete run directory. Do not commit its
Parquet, input documents, expected text, attribution sidecars, candidate cleaner
or synthetic decision registry. Only the metadata summary is published here.
Request hashes include local absolute output paths, so they can differ between
run locations. The reproduced invariants, rather than those hashes, are compared.

Checks exercised:

- Existing converter runs with part sizes two and three. Verify shard hashes,
  sizes/counts, string columns without nulls, NFC preservation, distinct IDs and
  identical logical records across part sizes, including duplicate-text records.
- Verify sidecar hash, row count, ID order, original row ordinals and synthetic
  asset/revision/licence provenance. Emit a separate proposed contract manifest;
  do not silently replace the converter's current manifest.
- Pass converter records through the existing dispatch bundle writer unchanged.
  Execute the real clean-job entry point with the isolated candidate cleaner.
  Verify candidate behavior and all 38 original control packs. Tests independently
  assert private-email removal and preservation of compatibility/joiner text.
- Emit hash-bound, explicitly fixture-only reports for synthetic metadata terms,
  conversion and dispatch. The dispatch report establishes the exercised cleaner
  interface only; it does not establish complete downstream readiness.
- Pending approval blocks acquisition preflight. A local synthetic-only decision
  registry exercises the positive acquisition preflight path. Removing evidence
  or modifying its bytes blocks. Production preflight remains blocked on missing
  representative-sampling evidence; gold/harm and other gates also remain pending.

Synthetic acquisition PASS means only the validator's fixture path works. It is
not permission to acquire any candidate source. Real approval decisions remain
outside this fixture, and production/training admission remain blocked.

Limitations: this is four-row interface coverage, not representative sampling,
human gold/harm or a scale benchmark. Only one converter/cleaner worker runs;
interruption recovery and worker-count invariance remain prd4 work. Resource
limits in the draft request are declarations, not enforced caps. Tokenization,
dedup/F2, final shard writing, real attribution consumer support and production
runner gate enforcement remain open for Narasimha/Kunal interface review.

Initial validation: full onboarding suite passed (449 tests, two subtests);
the final focused handoff/readiness rerun passed (18 tests, two subtests).
The standalone handoff passed all 39 dispatch parts and all four negative cases.
Production files are hash-checked unchanged by the handoff integration test.
