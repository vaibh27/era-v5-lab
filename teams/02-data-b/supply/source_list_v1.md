# T02 R2 and R8: source list per lane (Indic, code-adjacent, code, English, math, science)

TSAI's production-readiness task 2 for Team 2 (3 Dec): "Source list per lane: dataset, pinned revision, files, size in
GB, licence, gated or not. One table."

The table below has one row per source: every corpus-v1 pack of Team 2's two lanes, the new Indic sources of #1223
with their approval group, and (TSAI's follow-up, G2 3 Dec, and TSAI's review on #1310) every other row of Team 1's
dataset list: the code, English, math and science lanes, the two NVIDIA rows (Nemotron-CC), HPLT's pin and size, and
a `worker` column. T02 R8 (the Admin, G2 4 Dec) adds the Stage 1 plan sources (section "R8" below). The file lists
name 74,328 files, each with its bytes, its sha256 at the pinned revision where the
source gives one, and its download URL. They are the part lists a downloader works from (T02 R1), and every
downloaded file can be checked against them. Nemotron-CC's 31,279 files are counted and pinned, but not sized or
listed (see Notes). Nothing was downloaded to make this list.

## Totals

| Lane | Status | Sources | Files | GB |
|---|---|---:|---:|---:|
| code-adjacent | corpus v1 | 3 | 306 | 20.8 |
| indic | corpus v1 | 21 | 609 | 366.6 |
| indic | proposed, #1223 groups 1 to 4 (awaiting TSAI's approval by name and size) | 21 | 248 | 107.9 |
| indic | on hold, #1223 (Latin share, or Sangraha unverified) | 8 | 13 | 2.5 |
| indic | `ind-hi-hplt`: in the 38, not staged for corpus v1, not on the Hub | 1 | 6 | 60.0 |
| code | corpus v1 (gated) | 6 | 319 | 116.0 |
| english | corpus v1 (`en-fineweb-edu`) | 1 | 2,410 | 4,522.7 |
| english | in the 38, blocked (corpus-v1 staging) (`en-dclm`) | 1 | 27,938 | 7,419.7 |
| math | corpus v1 (`math-megamath`) | 1 | 4,950 | 886.5 |
| math | in the 38, blocked (corpus-v1 staging) (`math-finemath`) | 1 | 64 | 18.4 |
| science | corpus v1 (`sci-finepdfs`) | 1 | 579 | 2,481.5 |
| english | in the 38, blocked (corpus-v1 staging) (`en-nemotroncc`, `en-nemotroncc-synth`; NVIDIA) | 2 | 21,138 + 10,141 (counted, not listed) | not read (Common Crawl: 10.4 TiB together) |
| code | R8, Stage 1 plan (`code-stack-v3`, `code-nemotron-code-v2`, `code-swallow-code-v2`, `code-nemotron-cc-code`, `code-opc-annealing`, `code-ling-coder-sqa`) | 6 | 9,141 | 5,999.6 |
| math | R8, Stage 1 plan (`math-nemotron-cc-math`, `math-swallow-math-v2`, `math-open-web-math`) | 3 | 515 | 396.9 |
| english | R8, Stage 1 plan (`en-finephrase`, `en-smollm-cosmopedia-v2`) | 2 | 27,208 | 5,284.0 |
| science | R8, Stage 1 plan (`sci-pes2o`) | 1 | 22 | 87.1 |

- **Gated:** the 6 code sources (`bigcode/starcoderdata`, `gated: auto`, access granted on request at once), and the
  3 NVIDIA R8 rows (`Nemotron-Pretraining-Code-v2` and `Nemotron-CC-Code-v1` `gated: manual`, `Nemotron-CC-Math-v1`
  `gated: auto`). The other Hub datasets have `gated: false`.
- **Worker:** 12 `tsai-only` (the 6 gated code sources, `en-dclm` and the two Nemotron-CC rows under special terms,
  and the 3 NVIDIA R8 rows), 67 `shared`. The rule is
  in the section "Worker" below.
- **Pins:** every Hub pin is a full commit sha, and every pin is still the dataset's `main` today (`pin_is_main`).
  HPLT's and Nemotron-CC's pins are the sha256 of their file indexes.
- **Pins of the corpus-v1 packs:** Team 1's dataset list (`teams/01-data-a/supply/dataset_list.csv`, #959). The new
  sources pin the revision #1223 read. The revisions are FineWeb-2 `af9c1333`, Sangraha `8b813c3f`, IndicCorpV2
  `2d7285e6`, commitpackft `fc56fe33`, issues-kaggle-notebooks `ef882ad1` and starcoder2data-extras `1ba0d4f3`.
- **Pins and sizes of the other lanes:** Team 1's dataset list (#959), unchanged. Every new row has #959's file
  count and `stored_bytes` exactly, except `sci-finepdfs`, which pins `train` only (see Notes).

## The table

| Lane | Pack | Status | Dataset | Pinned revision | Files (path) | GB | Licence | Gated | Worker |
|---|---|---|---|---|---|---:|---|---|---|
| indic | `ind-bn-fw2` | corpus v1 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 5 (`data/ben_Beng/train`) | 23.895 | ODC-By v1.0 | no | shared |
| indic | `ind-gu-fw2` | corpus v1 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 1 (`data/guj_Gujr/train`) | 3.339 | ODC-By v1.0 | no | shared |
| indic | `ind-hi-fw2` | corpus v1 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 8 (`data/hin_Deva/train`) | 34.273 | ODC-By v1.0 | no | shared |
| indic | `ind-kn-fw2` | corpus v1 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 1 (`data/kan_Knda/train`) | 3.526 | ODC-By v1.0 | no | shared |
| indic | `ind-ml-fw2` | corpus v1 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 2 (`data/mal_Mlym/train`) | 5.915 | ODC-By v1.0 | no | shared |
| indic | `ind-mr-fw2` | corpus v1 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 2 (`data/mar_Deva/train`) | 6.279 | ODC-By v1.0 | no | shared |
| indic | `ind-or-fw2` | corpus v1 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 1 (`data/ory_Orya/train`) | 1.373 | ODC-By v1.0 | no | shared |
| indic | `ind-sa-fw2` | corpus v1 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 1 (`data/san_Deva/train`) | 0.088 | ODC-By v1.0 | no | shared |
| indic | `ind-ta-fw2` | corpus v1 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 2 (`data/tam_Taml/train`) | 9.438 | ODC-By v1.0 | no | shared |
| indic | `ind-te-fw2` | corpus v1 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 1 (`data/tel_Telu/train`) | 3.950 | ODC-By v1.0 | no | shared |
| indic | `ind-bn-sangraha-v` | corpus v1 | `ai4bharat/sangraha` | `8b813c3f` | 77 (`verified/ben`) | 29.900 | CC-BY-4.0 | no | shared |
| indic | `ind-hi-sangraha-v` | corpus v1 | `ai4bharat/sangraha` | `8b813c3f` | 100 (`verified/hin`) | 37.341 | CC-BY-4.0 | no | shared |
| indic | `ind-kn-sangraha-v` | corpus v1 | `ai4bharat/sangraha` | `8b813c3f` | 21 (`verified/kan`) | 7.650 | CC-BY-4.0 | no | shared |
| indic | `ind-mr-sangraha-v` | corpus v1 | `ai4bharat/sangraha` | `8b813c3f` | 34 (`verified/mar`) | 12.782 | CC-BY-4.0 | no | shared |
| indic | `ind-ta-sangraha-v` | corpus v1 | `ai4bharat/sangraha` | `8b813c3f` | 53 (`verified/tam`) | 18.708 | CC-BY-4.0 | no | shared |
| indic | `ind-te-sangraha-v` | corpus v1 | `ai4bharat/sangraha` | `8b813c3f` | 41 (`verified/tel`) | 15.104 | CC-BY-4.0 | no | shared |
| indic | `ind-hi-sangraha-s` | corpus v1 (translated) | `ai4bharat/sangraha` | `8b813c3f` | 64 (`synthetic/hin_Deva`) | 17.186 | CC-BY-4.0 | no | shared |
| indic | `ind-kn-sangraha-s` | corpus v1 (translated) | `ai4bharat/sangraha` | `8b813c3f` | 64 (`synthetic/kan_Knda`) | 18.526 | CC-BY-4.0 | no | shared |
| indic | `ind-ta-sangraha-s` | corpus v1 (translated) | `ai4bharat/sangraha` | `8b813c3f` | 64 (`synthetic/tam_Taml`) | 19.270 | CC-BY-4.0 | no | shared |
| indic | `ind-te-sangraha-s` | corpus v1 (translated) | `ai4bharat/sangraha` | `8b813c3f` | 64 (`synthetic/tel_Telu`) | 18.122 | CC-BY-4.0 | no | shared |
| indic | `ind-hi-indiccorp` | corpus v1 | `ai4bharat/IndicCorpV2` | `2d7285e6` | 3 (`data/hi-1.txt, data/hi-2.txt, data/hi-3.txt`) | 79.983 | CC-BY-4.0 | no | shared |
| indic | `ind-hi-hplt` | in the 38, not staged | `data.hplt-project.org/three/sorted` | map sha256 `0c9f42b9` | 6 (`hin_Deva.map`) | 59.972 | CC0-1.0 (packaging) / Web terms | no (not on the Hub) | shared |
| indic | `ind-pa-fw2` | proposed #1223 g 1 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 1 (`data/pan_Guru/train`) | 1.578 | ODC-By v1.0 | no | shared |
| indic | `ind-pa-sangraha-v` | proposed #1223 g 1 | `ai4bharat/sangraha` | `8b813c3f` | 12 (`verified/pan`) | 4.145 | CC-BY-4.0 | no | shared |
| indic | `ind-pa-indiccorp` | proposed #1223 g 1 | `ai4bharat/IndicCorpV2` | `2d7285e6` | 1 (`data/pa.txt`) | 9.481 | CC-BY-4.0 | no | shared |
| indic | `ind-as-fw2` | proposed #1223 g 1 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 1 (`data/asm_Beng/train`) | 0.385 | ODC-By v1.0 | no | shared |
| indic | `ind-as-sangraha-v` | proposed #1223 g 1 | `ai4bharat/sangraha` | `8b813c3f` | 3 (`verified/asm`) | 0.979 | CC-BY-4.0 | no | shared |
| indic | `ind-as-indiccorp` | proposed #1223 g 1 | `ai4bharat/IndicCorpV2` | `2d7285e6` | 1 (`data/as.txt`) | 1.183 | CC-BY-4.0 | no | shared |
| indic | `ind-ne-fw2` | proposed #1223 g 2 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 2 (`data/npi_Deva/train`) | 6.683 | ODC-By v1.0 | no | shared |
| indic | `ind-ne-sangraha-v` | proposed #1223 g 2 | `ai4bharat/sangraha` | `8b813c3f` | 25 (`verified/nep`) | 16.864 | CC-BY-4.0 | no | shared |
| indic | `ind-ne-indiccorp` | proposed #1223 g 2 | `ai4bharat/IndicCorpV2` | `2d7285e6` | 1 (`data/ne.txt`) | 14.773 | CC-BY-4.0 | no | shared |
| indic | `ind-mai-fw2` | proposed #1223 g 3 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 1 (`data/mai_Deva/train`) | 0.047 | ODC-By v1.0 | no | shared |
| indic | `ind-mai-indiccorp` | proposed #1223 g 3 | `ai4bharat/IndicCorpV2` | `2d7285e6` | 1 (`data/mai.txt`) | 0.198 | CC-BY-4.0 | no | shared |
| indic | `ind-gom-fw2` | proposed #1223 g 3 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 1 (`data/gom_Deva/train`) | 0.011 | ODC-By v1.0 | no | shared |
| indic | `ind-gom-indiccorp` | proposed #1223 g 3 | `ai4bharat/IndicCorpV2` | `2d7285e6` | 1 (`data/gom.txt`) | 0.533 | CC-BY-4.0 | no | shared |
| indic | `ind-doi-fw2` | proposed #1223 g 3 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 1 (`data/doi_Deva/train`) | 0.002 | ODC-By v1.0 | no | shared |
| indic | `ind-doi-indiccorp` | proposed #1223 g 3 | `ai4bharat/IndicCorpV2` | `2d7285e6` | 1 (`data/dg.txt`) | 0.001 | CC-BY-4.0 | no | shared |
| indic | `ind-brx-fw2` | proposed #1223 g 3 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 1 (`data/brx_Deva/train`) | 0.003 | ODC-By v1.0 | no | shared |
| indic | `ind-brx-sangraha-v` | proposed #1223 g 3 | `ai4bharat/sangraha` | `8b813c3f` | 1 (`verified/brx`) | 0.005 | CC-BY-4.0 | no | shared |
| indic | `ind-brx-indiccorp` | proposed #1223 g 3 | `ai4bharat/IndicCorpV2` | `2d7285e6` | 1 (`data/bd.txt`) | 0.045 | CC-BY-4.0 | no | shared |
| indic | `ind-pa-sangraha-s` | proposed #1223 g 4 (translated) | `ai4bharat/sangraha` | `8b813c3f` | 64 (`synthetic/pan_Guru`) | 17.373 | CC-BY-4.0 | no | shared |
| indic | `ind-as-sangraha-s` | proposed #1223 g 4 (translated) | `ai4bharat/sangraha` | `8b813c3f` | 64 (`synthetic/asm_Beng`) | 17.960 | CC-BY-4.0 | no | shared |
| indic | `ind-ne-sangraha-s` | proposed #1223 g 4 (translated) | `ai4bharat/sangraha` | `8b813c3f` | 64 (`synthetic/npi_Deva`) | 15.696 | CC-BY-4.0 | no | shared |
| indic | `ind-mai-sangraha-v` | hold #1223 (Latin share) | `ai4bharat/sangraha` | `8b813c3f` | 1 (`verified/mai`) | 0.047 | CC-BY-4.0 | no | shared |
| indic | `ind-gom-sangraha-v` | hold #1223 (Latin share) | `ai4bharat/sangraha` | `8b813c3f` | 1 (`verified/gom`) | 0.032 | CC-BY-4.0 | no | shared |
| indic | `ind-doi-sangraha-v` | hold #1223 (Latin share) | `ai4bharat/sangraha` | `8b813c3f` | 1 (`verified/doi`) | 0.000 | CC-BY-4.0 | no | shared |
| indic | `ind-mni-fw2` | hold #1223 (Latin share) | `HuggingFaceFW/fineweb-2` | `af9c1333` | 1 (`data/mni_Beng/train`) | 0.010 | ODC-By v1.0 | no | shared |
| indic | `ind-mni-sangraha-v` | hold #1223 (Latin share) | `ai4bharat/sangraha` | `8b813c3f` | 1 (`verified/mni`) | 0.005 | CC-BY-4.0 | no | shared |
| indic | `ind-pa-sangraha-u` | hold #1223 (unverified) | `ai4bharat/sangraha` | `8b813c3f` | 2 (`unverified/pan`) | 0.456 | CC-BY-4.0 | no | shared |
| indic | `ind-as-sangraha-u` | hold #1223 (unverified) | `ai4bharat/sangraha` | `8b813c3f` | 1 (`unverified/asm`) | 0.055 | CC-BY-4.0 | no | shared |
| indic | `ind-ne-sangraha-u` | hold #1223 (unverified) | `ai4bharat/sangraha` | `8b813c3f` | 5 (`unverified/nep`) | 1.881 | CC-BY-4.0 | no | shared |
| code-adjacent | `cadj-commits` | corpus v1 | `bigcode/commitpackft` | `fc56fe33` | 277 (`data`) | 1.580 | mit (per-file upstream repository licences; attribution required) | no | shared |
| code-adjacent | `cadj-notebooks` | corpus v1 | `HuggingFaceTB/issues-kaggle-notebooks` | `ef882ad1` | 11 (`kaggle`) | 2.223 | apache-2.0 | no | shared |
| code-adjacent | `cadj-stackexchange` | corpus v1 | `bigcode/starcoder2data-extras` | `1ba0d4f3` | 18 (`stackoverflow`) | 17.009 | cc-by-sa-4.0 (attribution) | no | shared |
| code | `code-go` | corpus v1 | `bigcode/starcoderdata` | `9fc30b57` | 24 (`go`) | 8.090 | other (per-file permissive Stack licences; attribution required) | yes (auto) | tsai-only |
| code | `code-js-ts` | corpus v1 | `bigcode/starcoderdata` | `9fc30b57` | 92 (`javascript, typescript`) | 35.407 | other (per-file upstream licensing; attribution required) | yes (auto) | tsai-only |
| code | `code-java` | corpus v1 | `bigcode/starcoderdata` | `9fc30b57` | 87 (`java`) | 29.997 | other (per-file permissive Stack licences; attribution required) | yes (auto) | tsai-only |
| code | `code-cpp` | corpus v1 | `bigcode/starcoderdata` | `9fc30b57` | 48 (`cpp`) | 16.423 | other (per-file permissive Stack licences; attribution required) | yes (auto) | tsai-only |
| code | `code-rust` | corpus v1 | `bigcode/starcoderdata` | `9fc30b57` | 9 (`rust`) | 2.883 | other (per-file permissive Stack licences; attribution required) | yes (auto) | tsai-only |
| code | `code-python` | corpus v1 | `bigcode/starcoderdata` | `9fc30b57` | 59 (`python`) | 23.159 | other (per-file permissive Stack licences; attribution required) | yes (auto) | tsai-only |
| english | `en-fineweb-edu` | corpus v1 | `HuggingFaceFW/fineweb-edu` | `87f09149` | 2,410 (`data`) | 4,522.728 | ODC-By v1.0 | no | shared |
| english | `en-dclm` | in the 38, blocked | `mlfoundations/dclm-baseline-1.0-parquet` | `817d6752` | 27,938 (`filtered`) | 7,419.668 | CC-BY-4.0 (card: research purposes statement) | no | tsai-only |
| math | `math-megamath` | corpus v1 | `IFM/MegaMath` | `3cbc6461` | 4,950 (`megamath-web`) | 886.527 | ODC-By v1.0 (web subset only) | no | shared |
| math | `math-finemath` | in the 38, blocked | `HuggingFaceTB/finemath` | `e92b25a6` | 64 (`finemath-4plus`) | 18.365 | ODC-By v1.0 | no | shared |
| science | `sci-finepdfs` | corpus v1 | `HuggingFaceFW/finepdfs` | `220bac3a` | 579 (`data/eng_Latn/train`) | 2,481.501 | ODC-By v1.0 | no | shared |
| english | `en-nemotroncc` | in the 38, blocked | `data.commoncrawl.org/contrib/Nemotron/Nemotron-CC` | index sha256 `d8201c1e` | 21,138 (`data-jsonl.paths.gz`, `/kind=actual/`) | not read | Common Crawl terms (pipeline Apache-2.0) | no (not on the Hub) | tsai-only |
| english | `en-nemotroncc-synth` | in the 38, blocked | `data.commoncrawl.org/contrib/Nemotron/Nemotron-CC` | index sha256 `d8201c1e` | 10,141 (`data-jsonl.paths.gz`, `/kind=synthetic/`) | not read | Common Crawl terms + synthetic by Mistral-NeMo-12B-Instruct (Apache-2.0) | no (not on the Hub) | tsai-only |
| code | `code-stack-v3` | R8 | `HuggingFaceCode/stack-v3-train` | `159792e7` | 8,192 (`data`) | 3,545.643 | odc-by (card; per-file upstream licences) | no | shared |
| code | `code-nemotron-code-v2` | R8 | `nvidia/Nemotron-Pretraining-Code-v2` | `7b1a453d` | 320 (`Synthetic-Code`) | 886.205 | card: other; LICENSE.md is behind the Hub gate and was not read | yes (manual) | tsai-only |
| code | `code-swallow-code-v2` | R8 | `tokyotech-llm/swallow-code-v2` | `a98c80e3` | 150 (`stage5-auto-format/python/medium`) | 953.667 | apache-2.0 | no | shared |
| code | `code-nemotron-cc-code` | R8 | `nvidia/Nemotron-CC-Code-v1` | `a3f1fc25` | 167 (`data`) | 563.192 | card: cc-by-4.0; cc-by-sa-4.0; gfdl; other. LICENSE.md is behind the Hub gate and was not read | yes (manual) | tsai-only |
| code | `code-opc-annealing` | R8 | `OpenCoder-LLM/opc-annealing-corpus` | `078e4bc1` | 191 (`algorithmic_corpus, synthetic_code_snippet, synthetic_qa`) | 26.813 | odc-by | no | shared |
| code | `code-ling-coder-sqa` | R8 | `inclusionAI/Ling-Coder-SyntheticQA` | `c10e53a2` | 121 (`data`) | 24.073 | apache-2.0 | no | shared |
| math | `math-nemotron-cc-math` | R8 | `nvidia/Nemotron-CC-Math-v1` | `397a2502` | 193 (`3, 4plus, 4plus_MIND`) | 259.938 | card: other; LICENSE.md is behind the Hub gate and was not read | yes (auto) | tsai-only |
| math | `math-swallow-math-v2` | R8 | `tokyotech-llm/swallow-math-v2` | `b59a686b` | 208 (`stage3-qa, stage3-textbook`) | 109.504 | apache-2.0 | no | shared |
| math | `math-open-web-math` | R8 | `open-web-math/open-web-math` | `fde8ef8d` | 114 (`data`) | 27.431 | ODC-By 1.0 + Common Crawl terms of use | no | shared |
| english | `en-finephrase` | R8 | `HuggingFaceFW/finephrase` | `78cf4a5e` | 27,104 (`faq, math, table, tutorial`) | 5,161.649 | odc-by | no | shared |
| english | `en-smollm-cosmopedia-v2` | R8 | `HuggingFaceTB/smollm-corpus` | `3ba9d605` | 104 (`cosmopedia-v2`) | 122.361 | odc-by | no | shared |
| science | `sci-pes2o` | R8 | `allenai/peS2o` | `636a503e` | 22 (`data/v2`) | 87.129 | odc-by | no | shared |

Licence: the string of Team 10's `licence_table.md` (Stage 0) for the corpus-v1 packs, and for the new sources the same
dataset's string. The CSV also gives each dataset's card licence. The card has none for IndicCorpV2 (its README says
CC-0; the table's CC-BY-4.0 is kept, see #1223), issues-kaggle-notebooks or starcoder2data-extras. For those, the
licence comes from the table only. For the code, English, math and science rows the card licence agrees with the
table (`other` for starcoderdata, `cc-by-4.0` for DCLM, `odc-by` for the rest).

## R8: the Stage 1 plan sources

The Admin, G2 4 Dec 11:16: "The Stage 1 plan needs code as half of the first data", and the merged list had 137 GB of
code. R8 adds the sources of that message as rows, with pin, files, GB, licence, gated flag and worker: 12 rows, because
finepdfs-edu is already in the list (below). Together they are 11,767.6 GB (code 5,999.6, English 5,284.0, math 396.9,
science 87.1); code in the list goes from 137 GB to 6,136 GB. The Admin agreed the choices below (G2, 4 Dec).

- **Hub ids and pins.** #959's `dataset_list.csv` has no row for these sources (they appear there only as fallbacks
  or overlaps, and a few in Team 1's `b2_candidates.csv`). Each row takes the dataset's official Hub id (the owner's
  repo, found by the Hub search) and pins the full commit sha of its `main` on 4 Dec.
- **Which subsets.** Where a dataset has more than one, the row takes:

| Pack | Paths | Why |
|---|---|---|
| `code-nemotron-code-v2` | `Synthetic-Code` | the part with text, 886.2 GB. `Nemotron-Code-Metadata` (20.9 GB) is metadata only and not queued (the Admin on #1362) |
| `code-swallow-code-v2` | `stage5-auto-format/python/medium` | ONE variant (the Admin): the card names this folder "SwallowCode-v2" and makes it the default config. The other stages are its pipeline steps (stage 3 high 534 GB, stage 4 809 GB) |
| `code-opc-annealing` | `algorithmic_corpus`, `synthetic_code_snippet`, `synthetic_qa` | the card's three configs |
| `math-nemotron-cc-math` | `3`, `4plus`, `4plus_MIND` | all three: 259.9 GB, the Admin's 260 GB |
| `math-swallow-math-v2` | `stage3-qa`, `stage3-textbook` | the card's two configs; `stage3-ablations` and stages 1 and 2 are left out |
| `en-finephrase` | `faq`, `math`, `table`, `tutorial` | the card's `all` config |
| `en-smollm-cosmopedia-v2` | `cosmopedia-v2` | the synthetic part (the Admin: "English synthetic"). `fineweb-edu-dedup` (550 GB) repeats `en-fineweb-edu`; `python-edu` holds only blob ids |
| `sci-pes2o` | `data/v2` | the card: "peS2o V2 (Latest)" |

- **finepdfs-edu: no row.** `HuggingFaceFW/finepdfs-edu` (English `train`: 100 files, 298.7 GB) holds "educational PDFs
  filtered from FinePDFs" (its card) by an educational classifier, and `sci-finepdfs` already has all of FinePDFs' English `train` (579 files, 2,481.5 GB). The
  Admin: "keep one row and say so".
- **Nemotron-Pretraining-Code-v2: `Nemotron-Code-Metadata` is metadata only, its text needs a fetch.** The card: "This
  dataset contains the metadata corresponding to the raw source-code update" to Nemotron-Pretraining-Code-v1, 377M
  GitHub files; its columns are `commit_id` (first 7 characters), `rel_path` and `language`. The sizes agree: 128
  files, 20,918,840,105 bytes for 377M files is about 55 bytes per file, so no code text. The code itself has to be
  fetched from GitHub by commit and path. The part with text is `Synthetic-Code` (question answering, code review,
  student-teacher, rewriting, transpilation; the `content` column): 320 files, 886,205,205,768 bytes (886.2 GB). The row
  queues `Synthetic-Code` only: the Admin on #1362, "Nemotron-Code-Metadata must leave the queue". So the row is
  886.2 GB, not 907.1, and its `note` (new optional input column) says the metadata folder is "metadata only, text
  needs a fetch" and not queued. The row is gated, so this was read from the card, not from
  the files.
- **Licences.** The card's licence, at the pinned revision. `open-web-math` has none in the card's metadata; its README
  says ODC-By 1.0 and the Common Crawl terms of use. The three NVIDIA datasets keep their licence in `LICENSE.md`,
  which is behind the Hub gate: the row says so instead of guessing, and TSAI can fill it.
- **Not decided here:** TSAI's licence check (Team 10's `licence_table.md` has no row for these yet), and the
  overlaps (finephrase and cosmopedia are rewrites of web text; open-web-math overlaps `math-megamath` and
  `math-finemath`), which Data A's dedup finds after download.

## Worker

`worker` = `tsai-only` if the Hub says the dataset is gated, or the row's `special_terms` is not empty; else `shared`
(TSAI, G2 3 Dec: "`shared`, or `tsai-only` for anything gated or under special terms"). The rule is in
`source_list_v1.py` (`worker`), and `special_terms` is filled only where #959 itself writes a restriction:

| Pack | `special_terms` (from #959) | Worker |
|---|---|---|
| `en-dclm` | licence: "card: research purposes statement" | tsai-only |
| `code-js-ts` | notes: "G10: training-use rights need verification" | tsai-only (gated anyway) |
| `en-nemotroncc`, `en-nemotroncc-synth` | TSAI's review on #1310: "Add them with worker = tsai-only" | tsai-only |
| `code-nemotron-code-v2`, `code-nemotron-cc-code`, `math-nemotron-cc-math` | the same rule for NVIDIA rows (the Admin's R8 message: "NVIDIA rows tsai-only") | tsai-only (gated anyway) |

**HPLT:** `ind-hi-hplt`'s licence is "CC0-1.0 (packaging) / Web terms". TSAI's review on #1310: "HPLT stays
shared".

## Notes

- **FinePDFs: the `train` split only, like FineWeb-2.** #959 pins `data/eng_Latn`, which also holds a `test`
  split: one file, 10,582,426 bytes. That is exactly the difference from #959 (580 files, 2,481,511,699,610 bytes).
- **Gated code: no sha256 in the file list.** For a gated dataset the Hub lists files and sizes without a token, but
  hides the sha256 (`****`). The 319 code files and the 680 files of the three NVIDIA R8 rows have an empty `sha256`; the `note`
  column says so. A downloader with
  access can check the bytes, and TSAI can fill the sha256 with a token.
- **HPLT 3.0** is not on the Hub. Its pin is the sha256 of `https://data.hplt-project.org/three/sorted/hin_Deva.map`
  (`0c9f42b94ae80ee3ec3d56556314dc8b7dc6154dc6fa4dd1a2df2839fdbdd536`), the list of its 6 file URLs. Sizes come from
  an HTTP HEAD of each file: 59,972,025,657 bytes, the same as #959. HPLT publishes no per-file checksum, so these
  files have no sha256. If the map changes, `pin_is_main` says `no (map is now ...)`.
- **Nemotron-CC (NVIDIA, two rows)** is on Common Crawl, not on the Hub. Its index
  `https://data.commoncrawl.org/contrib/Nemotron/Nemotron-CC/data-jsonl.paths.gz` lists 31,279 object keys; its pin
  is the sha256 of that file as published (`d8201c1e05b5e9fecef7678457c172f98a19a25f1dd656cdba1f937e7a29e68e`). The
  `select` column splits it: `/kind=actual/` (real text, 21,138 files) and `/kind=synthetic/` (10,141 files).
  **Sizes are not read:** data.commoncrawl.org refused the bulk HEAD requests (HTTP 403) after the first run asked
  too fast, and the S3 listing (`s3://commoncrawl/contrib/Nemotron/`) needs an AWS account. Common Crawl's index
  page gives 10.4 TiB and 31,279 objects for both together. So these two rows have no bytes and no file rows (a
  downloader needs each file's bytes); `sizes` in the input says why. With an AWS account, one S3 listing of the
  prefix gives every size; filling them is a rerun with `sizes` emptied, at one request at a time.
- **The download URL** of every file is in the `url` column, and R1's `make-queue` (`pipeline/stream_v1.py`) now
  downloads from it. HPLT's files are in `source_list_v1_files.csv` with the other indic files.
- **Files without a sha256** (HPLT, and the gated code files): R1's `download` checks their bytes only, since the
  source publishes no checksum. Every other file is still checked against its bytes and sha256.
- **FineWeb-2: the `train` split only.** Team 1's list pins the whole language folder, which also holds a `test`
  split. That split is FineWeb-2's held-out text, so it is left out here: for example, `ind-bn-fw2` has 5 train files
  (23.9 GB), and the folder has 6.
- **IndicCorpV2 Hindi** is three files of exactly 26,661,096,882 bytes each (`hi-1/2/3.txt`). Their sha256 values
  differ, so they are not copies: the text was split by bytes, which cuts one line at each of the two boundaries.
- **The approval groups of #1223.** Groups 1 to 3 are native text; group 4 is translated text, which counts inside the
  8%. The on-hold rows wait for a reader (Latin share of 10% or more in the sample), or are Sangraha's unverified split.
  No file of them is downloaded before TSAI approves it.
- **`file_list_sha256`** (CSV) is the sha256 of the source's sorted `path bytes sha256` lines. It pins the set of files
  as well as the revision: if a file is added or replaced, the value changes.
- **What this list does not settle:**
  - overlap between sources (the same page in FineWeb-2 and Sangraha, for example), which Data A's dedup finds after
    download;
  - the files' content, beyond their bytes and sha256.

## Command

```bash
python3 -I teams/02-data-b/supply/source_list_v1.py --sources teams/02-data-b/supply/source_list_v1_sources.csv \
    --out-dir teams/02-data-b/supply
```

Run on 4 Dec 2026 (R8, after the Admin's review of #1362): 267.1 s wall time (one request per second to the Hub API),
7.4 s CPU. Output:

```
code: 12 sources, 9460 files, 6115.6 GB, tsai-only 8
code-adjacent: 3 sources, 306 files, 20.8 GB, tsai-only 0
english: 6 sources, 88835 files, 17226.4 GB, tsai-only 3, 2 without sizes
indic: 51 sources, 876 files, 537.1 GB, tsai-only 0
math: 5 sources, 5529 files, 1301.8 GB, tsai-only 1
science: 2 sources, 601 files, 2568.6 GB, tsai-only 0
wrote source_list_v1.csv (79 rows) and source_list_v1_files.csv (1182 rows), source_list_v1_files_code.csv (9460 rows), source_list_v1_files_english_1.csv (7728 rows), source_list_v1_files_english_2.csv (6617 rows), source_list_v1_files_english_3.csv (6617 rows), source_list_v1_files_english_4.csv (6617 rows), source_list_v1_files_english_5.csv (10953 rows), source_list_v1_files_english_6.csv (13935 rows), source_list_v1_files_english_7.csv (5089 rows), source_list_v1_files_math.csv (5529 rows), source_list_v1_files_science.csv (601 rows)
```

The English GB (17,226.4) leaves out Nemotron-CC; the 88,835 files include Nemotron-CC's 31,279, which are
counted but not sized.

The 67 rows of #1310 have the same values as before, and its 37,442 file rows are unchanged; R8 adds 12 rows and
36,886 file rows. R1's `queue_from_source_list` builds 74,328 parts from all the file lists, with unique ids, and every
source's file rows add up to its files and bytes in the table.

`python3 test_source_list_v1.py`: 25 tests (2 new: the R8 rows; a source's `note` starts the row's note), with the Hub, HPLT and Common Crawl replaced by stubs (no network). All
pass. `python3 ../pipeline/test_stream_v1.py`: R8 does not change the pipeline; its tests all pass.

## Files

| File | What |
|---|---|
| `source_list_v1_sources.csv` | the input: one row per source with its pin, paths, licence and status |
| `source_list_v1.py` | reads the Hub API and writes the two CSVs (standard library only) |
| `test_source_list_v1.py` | 25 tests |
| `source_list_v1.csv` | the table above, with bytes, card licence, `pin_is_main` and `file_list_sha256` |
| `source_list_v1_files.csv` | one row per file of the indic and code-adjacent lanes, HPLT included (the file R1's make-queue reads): lane, pack, dataset, revision, path, bytes, sha256, url |
| `source_list_v1_files_<lane>.csv` | the same for code, math and science; English in seven parts (`_1` to `_7`), each under 4.5 MB (pr-guard: 5 MB per file). `en-dclm`'s rows run across parts 1 to 5, and `en-finephrase`'s across 5 to 7, so a queue for one reads all of its parts. A rerun removes any part it does not write again |
