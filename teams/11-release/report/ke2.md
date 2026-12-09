# Run report: KE2 (first draft)

**Date:** 9 Dec 2026
**Owner of this section:** KE2
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## KE2

[text: waiting for TSAI. What KE2 is, and how the model uses it, go here once TSAI publishes the model design]

### What the KE2 team did

KE2 is the lab team that tests its embedding method on the lab's tokenizer.
TSAI reviews the work of the lab at fixed review points, called gates.
TSAI took the decisions on KE2 at the gates, and the results of the team were part of the evidence.

- At Gate 2, TSAI accepted the KE2 team's check of the tokenizer candidate C3 ([#372](https://github.com/theschoolofai/era-v5-lab/pull/372)).
- At Gate 3, TSAI chose the KE2 output head for the model, in place of the dense untied head ([#694](https://github.com/theschoolofai/era-v5-lab/pull/694), [#702](https://github.com/theschoolofai/era-v5-lab/pull/702)).
  The output head is the last part of the model, which scores each token as the next token.
  A dense untied head is the standard output head.
- The KE2 team gave Architecture reference values for the KE2 layers ([#765](https://github.com/theschoolofai/era-v5-lab/pull/765)).
  With these values, the training code can be checked against the KE2 team's own version.
- Architecture added the KE2 output head to the training code on 24 Nov 2026 ([#717](https://github.com/theschoolofai/era-v5-lab/pull/717)).
  The second dry run used this head.

C3 and p1536 are names of tokenizer candidates. The lab froze p1536 for training.

### How the team checked its work

The KE2 team checked its code against references that do the same maths in float64 (double precision).
Its checks of speed and correctness are in the section Training Speed and Correctness.

The team also studied the frozen tokenizer p1536 ([#1444](https://github.com/theschoolofai/era-v5-lab/pull/1444), [#1448](https://github.com/theschoolofai/era-v5-lab/pull/1448)).
Some token IDs hold only part of a character, so their bytes are not valid text on their own.
The team listed these IDs.
It also counted, for each language, the words that the tokenizer splits inside a character.
Such a word needs more tokens than a word that the tokenizer keeps whole.
The counts are [number: waiting for TSAI].

### A converter for the data pipeline

IndicCorpV2 is a source of Indian-language text that comes as plain text files.
The KE2 team wrote a converter for these files, with its tests ([#1462](https://github.com/theschoolofai/era-v5-lab/pull/1462), [#1489](https://github.com/theschoolofai/era-v5-lab/pull/1489), [#1511](https://github.com/theschoolofai/era-v5-lab/pull/1511)).
TSAI ruled what a document is in these files, and the converter follows the rulings.
The converter reads one byte range of a file and writes each line that the range owns as one document.
It reads its own output back and compares it with the input before it marks the work as done.
[text: waiting for TSAI, whether the data of the main run uses this converter]

### Experiments for Capstone Lab 5

For Capstone Lab 5, the KE2 team ran small experiments on [text: waiting for TSAI, the design changes that the team tested] ([#1196](https://github.com/theschoolofai/era-v5-lab/pull/1196), [#1200](https://github.com/theschoolofai/era-v5-lab/pull/1200), [#1205](https://github.com/theschoolofai/era-v5-lab/pull/1205)).
It also wrote [text: waiting for TSAI, a step of the growth tests] for the Architecture team ([#1423](https://github.com/theschoolofai/era-v5-lab/pull/1423), [#1431](https://github.com/theschoolofai/era-v5-lab/pull/1431)).
TSAI keeps the list of new results, because unpublished work stays internal.
[text: waiting for TSAI, the results that TSAI publishes]

### What this section cannot tell

This section states no part of the KE2 design, and no result that TSAI has not approved.
The small experiments used much smaller models and much less text than the main run.
[text: waiting for TSAI. The limits that apply to the published design go here]

---

## Review record (remove this section before publishing)

This record is public, like the rest of the pull request. Put only public facts in it: yes or no, and links to
public pull requests. Never link to the CAP chat.

How to fill it:

1. KE2 writes the section, or sends the text to Release.
2. Release edits for style only, and sends the edit back.
3. The KE2 lead gives an OK in a pull request comment.
4. Write `[number: waiting for TSAI]` for any number that TSAI has not approved.
5. Run `python teams/11-release/style/check_style.py <this file> --numbers` and clear every error.
6. TSAI approves and merges this pull request.

| Part | Owner team | Source | Lead OK |
|---|---|---|---|
| Opening: what KE2 is, and how the model uses it | KE2 | Waits until TSAI publishes the model design ([TSAI review on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7257191448)) | KE2: no |
| What the KE2 team did | KE2 | `updates/gate2.md`, `updates/gate3.md`, `updates/gate4.md`, `teams/04-ke2/gate3.md`, [#372](https://github.com/theschoolofai/era-v5-lab/pull/372), [#694](https://github.com/theschoolofai/era-v5-lab/pull/694), [#702](https://github.com/theschoolofai/era-v5-lab/pull/702), [#717](https://github.com/theschoolofai/era-v5-lab/pull/717), [#765](https://github.com/theschoolofai/era-v5-lab/pull/765) | KE2: no |
| How the team checked its work | KE2 | `teams/04-ke2/raw_bytes/README.md`, [#1444](https://github.com/theschoolofai/era-v5-lab/pull/1444), [#1448](https://github.com/theschoolofai/era-v5-lab/pull/1448) | KE2: no |
| A converter for the data pipeline | KE2 | `teams/04-ke2/txt_pieces/README.md`, [#1462](https://github.com/theschoolofai/era-v5-lab/pull/1462), [#1489](https://github.com/theschoolofai/era-v5-lab/pull/1489), [#1511](https://github.com/theschoolofai/era-v5-lab/pull/1511) | KE2: no |
| Experiments for Capstone Lab 5 | KE2 | [#1196](https://github.com/theschoolofai/era-v5-lab/pull/1196), [#1200](https://github.com/theschoolofai/era-v5-lab/pull/1200), [#1205](https://github.com/theschoolofai/era-v5-lab/pull/1205), [#1423](https://github.com/theschoolofai/era-v5-lab/pull/1423), [#1431](https://github.com/theschoolofai/era-v5-lab/pull/1431) | KE2: no |
| Not in the text yet: the KE2 team's tool for the dictionary of the main run | KE2 | [#1515](https://github.com/theschoolofai/era-v5-lab/pull/1515). It describes part of the model design, so it waits for TSAI | KE2: no |

- [ ] The text names teams only, and no person
- [ ] The text states no model design detail
- [ ] Every number is approved by TSAI, or reads `[number: waiting for TSAI]`
- [ ] A team member commented on this pull request
- [ ] TSAI approved this pull request
