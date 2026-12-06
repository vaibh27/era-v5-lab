# Ranked #959 intake for B2

The intake values and pins are unchanged. Only the ownership table and summary
are committed; ranked/eligibility/card subsets are generated locally. See the
[current evidence index](../README.md) for cleanup and validation.

Merged #959 source revision: `7c1428475a29831ab3e275f8a624579d316e00ea`.
The checked-in LF snapshots verify against the original CRLF Git blob hashes:
inventory `77afba04fe29e1207a357c18830ffd08ccc86ca6`, ranking
`b37f6813567546cfde3b8307024ebf8552007b16`. See [summary](summary.json).

Rechecked against the merged supply files on 1 Dec 2026. The final inventory
is identical to the earlier intake. The final ranking updates the Code-v1
licence-status claim to match the inventory; row order and token amounts are
unchanged. The merged supply tests also exclude unmeasured gated card counts
from all totals. Snapshot equality and licence-status consistency are tested.
Licence metadata does not resolve the pending model-terms review.

The committed [ownership queue](ownership_queue.csv) is the authoritative 81-row
table. Its columns contain stage/owner, rank and token basis, historical evidence,
access/terms claims and next actions. Filter it for the 49 Data A rows, 42 eligible
rows, seven held rows, seven eligible additions or six gated-card rows; sort
nonempty ranks by `rank_position` for the 21-row queue. These are views of the
same rows, not independent evidence.

`inventory_handoff.py --out <fresh-local-directory>` still generates all seven
CSV views when needed. The [summary](summary.json) preserves counts and input pins.

The original 35-source/167-pack evidence is unchanged. The increase from 79 to
81 rows replaces one held OpenThoughts3 row by math/code/science domains; it does
not add two eligible datasets. There are 14 current source/domain rows outside
the original 35: seven held, seven eligible. Held rows are OpenCodeInstruct,
OpenThoughts3's three domains, OpenMathReasoning and both Nemotron tool-call sets.

The first new ranked source is **OpenCodeReasoning-2** (rank 3): prepare its
immutable schema/text mapping and verify recorded terms. Nemotron-SFT-Math-v4
(rank 8) needs nested-message mapping. xLAM (rank 12) needs existing authorized
access and a JSON-array/tool-call mapping. Nemotron-Pretraining-SFT code/math are
after-access rows. The eligible general subset and PG-19 are tracked outside the
short-lane ranking. No new acquisition or completed adapter is claimed here.

The latest #959 update corrects the ranking description to **five rows from four
datasets**. It also reads the public NVIDIA cards while their data files remain
gated. Six rows from three repositories carry NVIDIA-tokenizer counts, licence,
generator and format claims. Their p1536 counts remain empty, and the card
numbers are not used as ranked token amounts or measured supply. The code
checks this separation. Metadata read from a card does not establish file/schema
access or measurement.

All three NVIDIA cards flag potential Qwen/DeepSeek redistribution/use terms for
trained models. The per-row claims are retained, with terms review pending. Team
10 says none of these datasets is yet in its licence table, and applicability is
TSAI's decision. See [Tejaskumar's update](https://github.com/theschoolofai/era-v5-lab/pull/959#issuecomment-7312583893)
and [Team 10's response](https://github.com/theschoolofai/era-v5-lab/pull/959#issuecomment-7312736024).

Every ranked row includes the historical evidence status/path/revision and a
next action. Preserve the upstream `yes` versus `partly` distinction: ranked
token estimates are not verified unique supply or training authorization.
Revision mismatches remain explicit; historical evidence is never relabelled
as executing a different source revision. The old acquisition catalog remains
bounded to the original 35 sources until reviewed adapters/configs are added.

`inventory_intake.pretraining_blocker` rejects explicit non-pretraining labels
and known held repositories, even if an older catalog omits or overrides the
stage label. Batch acquisition, record-template acquisition, direct pack
execution, stratified sampling and the lower-level converter call this gate.
This prevents a stage-routing error; source approval, gold/harm, production
dispatch and downstream acceptance remain separate blockers.

The separate 83-row North-East catalog is a Data B/Team 10 routing reference:
57 eligible labels, 25 SFT-only and one reference-only. It is not added to Data A
execution or current Indic supply totals; allocation/G3 rates are unresolved.

F2 status: #909, #1017 and #1136 are merged, but Data A still pins v2. Formal
validation is not adoption. No F2 work or pin changes are performed here.

Reproduce offline with fresh destinations:

```bash
B2=teams/01-data-a/onboarding
python "$B2/inventory_handoff.py" --out out/b2-ranked-intake-next \
  --privacy-evidence "$B2/results/privacy-v2-final"
python "$B2/cleaning_decisions.py" --out out/b2-cleaning-decisions-next
python -m pytest "$B2/tests" -q --disable-warnings
```

`cleaning_decisions.py` joins the 167 historical pack proposals to this pinned
intake. Its source-level queue does not fabricate pack IDs for new or held rows.
Raw terminal logs stay under ignored local `out/`; published test evidence omits
personal machine paths. Earlier inventory/cleaning reports remain historical.

Validation: [180 tests passed, zero skipped](https://github.com/patilvijay23/era-v5-lab/blob/4d21a5124b6a66b85e23b737d89a1ee3dbc9a42f/teams/01-data-a/onboarding/results/inventory-v3/tests.txt). Tests cover both pins,
rank/inventory consistency, stage routing, and held-source refusal before source
reads/conversion, including stale catalogs and case-normalized repository IDs.
[Verification](https://github.com/patilvijay23/era-v5-lab/blob/4d21a5124b6a66b85e23b737d89a1ee3dbc9a42f/teams/01-data-a/onboarding/results/inventory-v3/verification.json) records implementation hashes, seven identical
regenerated intake CSVs and the unchanged historical evidence directories.
