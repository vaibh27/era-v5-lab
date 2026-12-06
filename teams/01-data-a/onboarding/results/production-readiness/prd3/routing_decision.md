# PRD-3: language routing for B2's mixed-language packs (proposal)

**Status:** an engineering direction from patilvijay23 on patilvijay23/era-v5-lab#98 (3 Dec), pending agreement on the
conversion and dispatch interfaces. Nothing here admits a source or adopts a cleaner; both stay separately gated, and
every pack named stays PENDING. No pack is split by this file.

## The packs

Five B2 packs have no single language (item 1, `prd3-metadata-v1/reconciliation.csv`, "metadata gap"):

| Pack | Source at the pinned revision | Access | What is mixed | Asset B2 records |
|---|---|---|---|---|
| `b2-the-stack-v2-dedup` | `bigcode/the-stack-v2-dedup` at `611ef38f` | gated-auto | programming languages | `data/1C_Enterprise/train-00000-of-00001.parquet` |
| `b2-stack-edu` | `HuggingFaceTB/stack-edu` at `eeec5caa` | open | programming languages | `C/train-00000-of-00002.parquet` |
| `b2-nemotron-pretraining-code-v1-synthetic` | `nvidia/Nemotron-Pretraining-Code-v1` at `01393d3b` | gated-manual | programming languages | `Synthetic-Code/part_000000.parquet` |
| `b2-proof-pile-2-algebraic-stack-unresolved` | `EleutherAI/proof-pile-2` at `901a9273` | open | notebook kernels | `algebraic-stack/train/jupyter-notebook0000.jsonl.zst` |
| `b2-nemotron-cc-v2-synthetic-translated-diverse-qa` | `nvidia/Nemotron-CC-v2` at `2669787c` | gated-manual | natural languages (15, B2's record) | `Translated-Diverse-QA/part_000000.parquet` |

Sources: `results/batch-43854e40/source_catalog.json`, `results/algebraicstack-901a9273/source_catalog.json`.

## Direction (patilvijay23, 3 Dec)

- Prefer language-specific B2 packs, each derived from explicit upstream metadata: an upstream subset or directory, or
  a record's own language field.
- For Stack v2, Stack-Edu and Nemotron code: document the available fields and agree exact label-to-pack mappings
  before any split is implemented.
- Unknown or conflicting labels, and the Proof-Pile notebook kernel, stay withheld. Python is not assumed.
- Translated QA is handled separately: its natural-language metadata and intended scope are checked first.
- `lang_label` keeps its downstream convention; the programming language is not put in it. The parser or lexer
  selector is a separate setting.
- A split keeps each row's original asset path, row ordinal and document identity, and the routed and withheld counts
  account for every input row.
- Per-record routing stays an alternative only where compatible downstream handling is shown.

## Interfaces

**Dispatch (kunal2016, 3 Dec, confirmed):** language-specific packs fit the current pipeline without changes;
per-record routing does not, and is not recommended now. What the code at `g1-b2-production-readiness` `ed00a5b0` does:
- **Clean job:** `pipeline/clean_job.py` cleans one pack per part and stops on a row whose `pack_id` differs from its
  manifest entry. The cleaner's rule scopes (`clean.SCOPE`) are keyed by pack, so a mixed-language part would get one
  rule set for every language in it.
- **Dedup:** `dedup/overlap_rules.py` chooses the code tokenizer by pack: `domain()` treats a pack as code only when its
  ID starts with `code-`, and then stops unless `CODE_LEXERS` names a Pygments lexer for it. `CODE_LEXERS` has six
  entries today (`code-cpp`, `code-go`, `code-java`, `code-js-ts`, `code-python`, `code-rust`). Each new language
  pack needs an entry before dedup admits it; a language without a reliable lexer stays withheld.
- **Identity:** splitting by pack keeps `doc_id`, asset path and row ordinal. Kunal notes the dedup drop list of
  theschoolofai/era-v5-lab#1298 is keyed on `pack_id`, `split`, `part`, `row_in_part` and `doc_id`. Routed plus withheld
  rows must equal the rows read, per asset.
- **Labels:** `lang_label` stays the production convention; the programming language lives in the pack ID and the
  lexer selector.

**Open on dispatch:** B2 pack IDs start with `b2-`, so `domain()` returns `prose` for them today, with no error. Before
dedup admits a B2 code pack, either its ID or `domain()`'s rule must say it is code. This file proposes no change to
either; it is for the dispatch owner to decide.

**Conversion (narasimhatejav):** not yet confirmed.

## Mappings

### Proof-Pile-2 AlgebraicStack: in place

`language_routing.py` (policy `algebraic-stack-path-v1`) routes by the pinned training-file names and the card's
language table, with no syntax classifier. It accounts for every training asset and excludes the held-out test and
validation assets. Before conversion, `validate_algebraic_records` checks any `lang`, `language` or
`programming_language` field in a record against its asset's route and stops on a conflict.

79 training assets: 78 routed, 1 withheld.

| Language pack (`b2-proof-pile-2-algebraic-stack-…`) | Assets |
|---|---:|
| `python` | 42 |
| `julia` | 6 |
| `cpp` | 5 |
| `fortran`, `matlab` | 4 each |
| `coq`, `tex` | 3 each |
| `isabelle`, `lean` | 2 each |
| `agda`, `c`, `gap`, `haskell`, `idris`, `maple`, `r` | 1 each |
| `unresolved` (withheld) | 1: `jupyter-notebook0000.jsonl.zst`, kernel not recorded |

### Stack-Edu: one upstream configuration per language

At `eeec5caa` the card (blob `9df1d79e`) declares 15 configurations, each reading its own directory (`<name>/train-*`):
`C`, `CSharp`, `Cpp`, `Go`, `Java`, `JavaScript`, `Markdown`, `PHP`, `Python`, `Ruby`, `Rust`, `SQL`, `Shell`, `Swift`,
`TypeScript`. The repository's top level holds exactly these 15 directories, a `.gitattributes` and the card.

**Fields** (the card's `dataset_info`, the same in every configuration): `blob_id`, `language`, `repo_name`, `path`,
`src_encoding`, `length_bytes`, `score`, `int_score`, `detected_licenses`, `license_type`. `Go` also has
`detected_licenses_right` and `license_type_right`. There is no text column: the files hold Software Heritage blob IDs,
and the card says the contents are downloaded from Software Heritage. B2 records this as "external content retrieval
required"; its text mapping (`text`) applies only after that retrieval.

**Mapping:** one pack per configuration, routed by its directory; each record's `language` must name the same language,
or the row is withheld and counted. `lang_label` stays `code`.

| Configuration | Proposed pack | Data A pack whose lexer would apply | Dedup today |
|---|---|---|---|
| `Python` | `b2-stack-edu-python` | `code-python` (`python`) | needs a `CODE_LEXERS` entry |
| `Cpp` | `b2-stack-edu-cpp` | `code-cpp` (`cpp`) | needs an entry |
| `Java` | `b2-stack-edu-java` | `code-java` (`java`) | needs an entry |
| `JavaScript` | `b2-stack-edu-javascript` | `code-js-ts` (`typescript`) | needs an entry |
| `TypeScript` | `b2-stack-edu-typescript` | `code-js-ts` (`typescript`) | needs an entry |
| `Go` | `b2-stack-edu-go` | `code-go` (`go`) | needs an entry |
| `Rust` | `b2-stack-edu-rust` | `code-rust` (`rust`) | needs an entry |
| `C`, `CSharp`, `PHP`, `Ruby`, `SQL`, `Shell`, `Swift` | `b2-stack-edu-<name in lower case>` | none | withheld: no lexer agreed |
| `Markdown` | `b2-stack-edu-markdown` | none: markup, not code | withheld: its route is the markup owner's call |

### Stack v2 (dedup): one upstream directory per language

At `611ef38f` the Hub lists 658 directories under `data/` and no files, one per language, in Linguist-style names
(`1C_Enterprise`, `C++`, `Jupyter_Notebook`, `Text`, …). The card and the files are gated: a read without a Hub login
returned 401 on 3 Dec ("restricted … must have access to it and be authenticated"), so its fields were not read. B2 records that, as for Stack-Edu, the Hub holds file and
blob IDs, not document text.

**Mapping:** one pack per directory, by an explicit table, not a name rule. The seven directories whose language has
a Data A lexer: `Python` → `b2-the-stack-v2-dedup-python`, `C++` → `…-cpp`, `Java` → `…-java`, `JavaScript` →
`…-javascript`, `TypeScript` → `…-typescript`, `Go` → `…-go`, `Rust` → `…-rust`. Each needs a `CODE_LEXERS` entry,
as for Stack-Edu. The other 651 directories stay withheld until a route and, for code, a lexer are agreed; they include
prose and markup (`Text`, `Markdown`, `HTML`, `TeX`) and notebooks (`Jupyter_Notebook`). Once the card can be
read, its fields are recorded here, and any record-level language field is checked against its directory.

### Nemotron-Pretraining-Code-v1, synthetic code: withheld

At `01393d3b` the Hub lists 316 files under `Synthetic-Code/`, `part_000000.parquet` to `part_000315.parquet`; no path
carries a language. B2 records the card and files as gated-manual, readable only after access is granted, so the
fields and any language label are unknown. The pack stays whole and withheld; a mapping is proposed only after
access.

### Translated QA: separate, withheld

B2 records it as 15-language translated QA, `en` historically and now unresolved, with per-language routing and
ownership unresolved. The source is gated-manual, and access is pending NVIDIA's approval, so its natural-language
metadata cannot be checked. It is not a programming-language split: its packs would carry natural-language labels. It
stays withheld.

## Unresolved cases

| Case | Why it is withheld | What would resolve it |
|---|---|---|
| Proof-Pile notebook kernel (1 asset) | the kernel is not recorded; Python is not assumed | a recorded kernel or language field per record |
| Stack v2's fields | the card is gated (401 without a Hub login) | a read with access, at `611ef38f` |
| Stack v2's other 651 directories, Stack-Edu's other 8 configurations | no lexer or route agreed | a route, and for code a `CODE_LEXERS` entry |
| Nemotron code, synthetic | gated-manual; fields unknown; paths carry no language | access, then this file's field and mapping review |
| Translated QA | gated-manual; 15 natural languages | access, then its language field and the scope owner's call |
| any directory or record label with no lexer entry | dedup cannot tokenize it | a `CODE_LEXERS` entry, agreed by the dispatch owner |
| any record whose label conflicts with its route | the route cannot be trusted for that row | none: the row is withheld and counted |

## Agreement links

- Direction: patilvijay23, [3 Dec](https://github.com/patilvijay23/era-v5-lab/pull/98#issuecomment-7376954698).
- Dispatch: kunal2016, [3 Dec](https://github.com/patilvijay23/era-v5-lab/pull/98#issuecomment-7384139458).
- Conversion: narasimhatejav, not yet.

## Not covered

- Only Hub metadata was read, on 3 Dec, at the pinned revisions: Stack-Edu's file list and card, Stack v2's `data/`
  directory list, and Nemotron code's `Synthetic-Code/` file list. Stack v2's card returned 401 to a read without a login. No data rows were read,
  and translated QA was not read.
- Stack-Edu is filtered from Stack v2, so the two overlap; that is dedup's question, not routing's.
- Source admission, cleaner adoption and each new pack's rule scope are separate decisions.
