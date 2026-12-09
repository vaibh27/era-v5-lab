"""Write ../clean.py, cleaner v1.4: cleaner v1.3 with the 11 non-parquet packs of the source list registered, and the cards of
../sheets/specv1_4_cards.md.

  python -I build_clean.py [--sheet ../../spec_v1_3/sheets/specv1_3.md] [--out ../clean.py]

Cleaner v1.4 is what spec v1.3's own builder (../../spec_v1_3/build/build_clean.py, loaded from its file and not changed) makes
from the spec v1.3 sheet followed by the v1.4 cards, with these of its settings changed:
- NO_MEDICINE_PACKS also names the 11 packs that are in neither the cleaner's table nor the shards pack table (TSAI, 5 Dec 2026):
  IndicCorpV2 pa, as, ne, mai, gom, doi and brx; code-swallow-code-v2 and code-opc-annealing; math-swallow-math-v2; sci-pes2o.
  They are the rows of teams/02-data-b/supply/non_parquet_v1.csv (#1402) that cleaner v1.3 does not know. They have no medicine
  of their own, so only the shared cards run on them (keys, DA-E3-005; e-mail addresses, DA-F1-007), as on the six packs that
  v1.3 registered.
- CLEANER_VERSION is "1.4".
- rules() reads the sheet and then the v1.4 cards. A card in REPLACED takes the place of the sheet's card with the same ID,
  number, family and code, which must be the sheet's last medicine: the sheet is read without it, and the card keeps its
  place in sheet order. Every other card is numbered on from the sheet's last medicine and goes in front of its family's
  first rule, so it runs before the family's other rules; the cards in FIRST go in front of the other cards of their
  family. factory() names the cards file in a card's comment.

The v1.4 cards narrow the e-mail card DA-F1-007 with TSAI's option A (#1449: an address at a reserved example name is kept),
map U+202F (narrow no-break space) to a plain space on the English, math and science packs (#1463), and repair broken UTF-8
that holds a C1 control on the English and math packs, before the U+202F card (#1463, option 1, protected). The sheet, the
other rules and every other pack are as in v1.3. spec_v1_3/ is not changed: its clean.py keeps the pin that the corpus-v1
stream run of record names. pipeline/clean.json keeps v1.3 until G1 and G2 move it together with cleaner_sha256 in
teams/02-data-b/pipeline/pins_v1.json (#1502).
"""
import argparse
import importlib.util
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent
V13 = SPEC.parent / "spec_v1_3"
V13_BUILDER = V13 / "build" / "build_clean.py"
V13_SHEET = V13 / "sheets" / "specv1_3.md"
CARDS = SPEC / "sheets" / "specv1_4_cards.md"
CLEANER_VERSION = "1.4"
REPLACED = ("DA-F1-007",)  # cards that take the place of the sheet's card with the same ID (TSAI's option A on #1449)
FIRST = ("DA-A3-003", "DA-A3-004")  # cards that run before the family's other cards: the C1 repair, then U+202F (#1463)
HEADING = r"^## Medicine \d+ — \w+ / \w+ / `{}`\n"  # a medicine's heading line, as v1.3's SECTION reads it
# pack_id -> family: the 11 of non_parquet_v1.csv's order first, then the 27 of the registration PR. A family is a key of _PIPELINES: indic, code, math or sci.
NEW_PACKS = {
    "ind-pa-indiccorp": "indic", "ind-as-indiccorp": "indic", "ind-ne-indiccorp": "indic", "ind-mai-indiccorp": "indic",
    "ind-gom-indiccorp": "indic", "ind-doi-indiccorp": "indic", "ind-brx-indiccorp": "indic",
    "code-swallow-code-v2": "code", "code-opc-annealing": "code", "math-swallow-math-v2": "math", "sci-pes2o": "sci",
    # registered with the registration PR (TSAI, 7 Dec 2026): the packs of PACK_COVERAGE_7Dec.md that the cleaner did not know
    "ind-as-fw2": "indic", "ind-brx-fw2": "indic", "ind-doi-fw2": "indic", "ind-gom-fw2": "indic", "ind-mai-fw2": "indic", "ind-mni-fw2": "indic", "ind-ne-fw2": "indic", "ind-pa-fw2": "indic",
    "ind-as-sangraha-s": "indic", "ind-as-sangraha-u": "indic", "ind-as-sangraha-v": "indic", "ind-brx-sangraha-v": "indic", "ind-doi-sangraha-v": "indic", "ind-gom-sangraha-v": "indic", "ind-mai-sangraha-v": "indic",
    "ind-mni-sangraha-v": "indic", "ind-ne-sangraha-s": "indic", "ind-ne-sangraha-u": "indic", "ind-ne-sangraha-v": "indic", "ind-pa-sangraha-s": "indic", "ind-pa-sangraha-u": "indic", "ind-pa-sangraha-v": "indic",
    "code-ling-coder-sqa": "code", "code-stack-v3": "code", "en-finephrase": "english", "en-smollm-cosmopedia-v2": "english",
    "math-open-web-math": "math",
}


def cards_text():
    """The v1.4 cards, from their first medicine heading on."""
    text = CARDS.read_text(encoding="utf-8")
    return text[text.index("\n## Medicine ") + 1:]


def sheet_text(sheet, encoding):
    """The sheet without the cards REPLACED names. Each must be the sheet's last medicine, with the same heading line as the
    v1.4 card that replaces it, so the medicines stay numbered 1, 2, 3, ... and the card keeps the sheet card's place."""
    text, cards = Path(sheet).read_text(encoding=encoding), cards_text()
    for rid in reversed(REPLACED):
        [head] = re.finditer(HEADING.format(re.escape(rid)), text, re.M)
        [card] = re.finditer(HEADING.format(re.escape(rid)), cards, re.M)
        assert head.group() == card.group(), f"{rid}: the v1.4 card's heading is not the sheet's: {card.group()!r}"
        assert not re.search(r"^## Medicine ", text[head.end():], re.M), f"{rid}: not the sheet's last medicine"
        text = text[:head.start()]
    return text


class SheetAndCards:
    """A sheet without the cards REPLACED names, followed by the v1.4 cards: what v1.3's rules() reads. Its name is the sheet's."""

    def __init__(self, sheet):
        self.sheet = Path(sheet)
        self.name = self.sheet.name

    def read_text(self, encoding):
        return sheet_text(self.sheet, encoding).rstrip("\n") + "\n\n\n" + cards_text()


def builder():
    """Spec v1.3's builder, loaded from its file, with the v1.4 settings. build(sheet, dest) writes the cleaner."""
    spec = importlib.util.spec_from_file_location("build_clean_v1_3", V13_BUILDER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert not set(NEW_PACKS) & set(module.NO_MEDICINE_PACKS), "a v1.4 pack is registered in v1.3 already"
    module.NO_MEDICINE_PACKS = {**module.NO_MEDICINE_PACKS, **NEW_PACKS}
    module.CLEANER_VERSION = CLEANER_VERSION
    card_ids = [section[3] for section in module.SECTION.findall(cards_text())]
    assert card_ids, "the v1.4 cards file has no card"
    assert set(REPLACED) <= set(card_ids), "a card in REPLACED is not in the cards file"
    assert set(FIRST) <= set(card_ids) - set(REPLACED), "a card in FIRST is not a numbered-on card of the cards file"
    moved = [rid for rid in card_ids if rid not in REPLACED]  # the cards that go in front of their family's first rule
    moved.sort(key=lambda rid: rid not in FIRST)  # the cards in FIRST first; each group keeps the file's order
    v13_rules, v13_factory = module.rules, module.factory

    def rules(sheet, include_deferred=False):
        out = v13_rules(SheetAndCards(sheet), include_deferred)
        cards = sorted((r for r in out if r["id"] in moved), key=lambda r: moved.index(r["id"]))
        rest = [r for r in out if r["id"] not in moved]
        for card in reversed(cards):  # in front of the family's first rule; the cards keep their order
            rest.insert(next(i for i, r in enumerate(rest) if r["family"] == card["family"]), card)
        return rest

    module.rules = rules
    module.factory = lambda r, sheet: v13_factory(r, CARDS.name if r["id"] in card_ids else sheet)
    return module


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", type=Path, default=V13_SHEET)
    ap.add_argument("--out", type=Path, default=SPEC / "clean.py")
    args = ap.parse_args()
    builder().build(args.sheet, args.out)
