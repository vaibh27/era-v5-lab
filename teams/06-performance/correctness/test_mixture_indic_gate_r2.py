"""R2: corpus-v1 Indic split contract, against synthetic shard-v1 manifests.

Run from teams/06-performance with PYTHONPATH=. and pytest -q
correctness/test_mixture_indic_gate_r2.py. No corpus download or GPU required.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import pytest

from dataio.mixture import loader as ml
from correctness.test_mixture_loader import Corpus

REPO = Path(__file__).resolve().parents[3]
SPLIT = REPO / "teams/02-data-b/mix/indic_share_v2.csv"
APPROVED = {
    "hi": 1.24, "gu": 0.83, "bn": 0.77, "mr": 0.76, "ml": 0.76,
    "or": 0.76, "kn": 0.74, "te": 0.73, "ta": 0.73, "sa": 0.68,
}
TRANSLATED = {
    "ind-hi-sangraha-s": "hi",
    "ind-kn-sangraha-s": "kn",
    "ind-te-sangraha-s": "te",
    "ind-ta-sangraha-s": "ta",
}


def _rows():
    with SPLIT.open(newline="") as f:
        return list(csv.DictReader(f))


def _synthetic_corpus(tmp_path, production_lanes=False):
    rows = _rows()
    # Use production CSV unmodified; generate tiny synthetic manifests for every staged pack.
    packs = {pk: ("indic", r["lang"], [5]) for r in rows for pk in r["packs"].split()}
    # At least one non-Indic lane must remain for the other 92% of the mix.
    packs["code-go"] = ("code", "go", [5])
    if production_lanes:
        # The shipped weight files give positive weight to all five lanes.
        # Include a synthetic pack for each, so missing='error' stays strict.
        packs.update({
            "cadj-commits": ("code-adjacent", "code", [5]),
            "en-web": ("english", "en", [5]),
            "math-web": ("math", "en", [5]),
            "sci-pdf": ("science", "en", [5]),
        })
    corpus = Corpus(tmp_path / "shards", packs=packs)
    cfg = corpus.config(rows=8, seq_len=64, lanes={"code": 1.0})
    cfg["weights"]["always_on"][0]["split_csv"] = str(SPLIT)
    return corpus, cfg, packs


def test_corpus_v1_split_matches_approved_indic_gate():
    rows = _rows()
    shares = {r["lang"]: float(r["share_of_batch_pct"]) for r in rows}
    assert len(rows) == 10 and shares == APPROVED
    assert sum(shares.values()) == pytest.approx(8.0, abs=1e-10)
    assert all("dataset_version=corpus-v1" in r["source"] for r in rows)
    assert all(not r["staged_without_shard"] for r in rows)
    packs = {pk: r["lang"] for r in rows for pk in r["packs"].split()}
    assert len(packs) == sum(len(r["packs"].split()) for r in rows) == 21
    for pack, lang in TRANSLATED.items():
        assert packs[pack] == lang
    assert sum(int(r["translated_tokens"]) for r in rows) == 75_799_857


def test_actual_split_applies_ten_language_weights_and_translated_packs(tmp_path):
    _, cfg, packs = _synthetic_corpus(tmp_path)
    loader = ml.MixtureLoader(cfg)
    assert len(loader.always_on) == 1
    entry = loader.always_on[0]
    assert entry["name"] == "indic" and entry["share"] == pytest.approx(0.08)
    assert set(entry["packs"]) == {p for p, (lane, _, _) in packs.items() if lane == "indic"}
    language_shares = defaultdict(float)
    for pack in entry["packs"]:
        language_shares[packs[pack][1]] += loader.weights[pack]
    for lang, pct in APPROVED.items():
        assert language_shares[lang] == pytest.approx(pct / 100.0, abs=1e-10)
    assert sum(language_shares.values()) == pytest.approx(0.08, abs=1e-10)
    assert all(loader.weights[p] > 0 for p in TRANSLATED)
    assert loader.weights["code-go"] == pytest.approx(0.92, abs=1e-10)


def test_omitting_translated_pack_from_split_fails_closed(tmp_path):
    _, cfg, _ = _synthetic_corpus(tmp_path)
    rows = _rows()
    for row in rows:
        if row["lang"] == "hi":
            row["packs"] = " ".join(p for p in row["packs"].split() if p != "ind-hi-sangraha-s")
    altered = tmp_path / "missing_translated.csv"
    with altered.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    cfg["weights"]["always_on"][0]["split_csv"] = str(altered)
    with pytest.raises(ValueError, match=r"ind-hi-sangraha-s.*not in missing_translated.csv"):
        ml.MixtureLoader(cfg)


# ---- R2 production configuration handoff (5 Dec decision pending) ----------------

PRODUCTION_WEIGHTS = (
    "weights_equal.yaml",
    "weights_skewed.yaml",
)
CONFIG_DIR = REPO / "teams/06-performance/configs/mixture"


@pytest.mark.parametrize("filename", PRODUCTION_WEIGHTS)
def test_production_weights_pin_v1_until_approved_switch(filename):
    """Record the actual shipped production config; do not silently claim v2 is live."""
    import yaml

    path = CONFIG_DIR / filename
    weights = yaml.safe_load(path.read_text())
    (indic,) = weights["always_on"]
    assert indic["name"] == "indic"
    assert indic["select"] == {"lane": "indic"}
    assert indic["share"] == pytest.approx(0.08)
    configured = (path.parent / indic["split_csv"]).resolve()
    assert configured.is_file()
    assert configured.name == "indic_share_v1.csv", (
        "Production split changed: update R2 handoff evidence and get the "
        "5 Dec configuration decision before treating v2 as live"
    )


@pytest.mark.parametrize("filename", PRODUCTION_WEIGHTS)
def test_production_lane_weights_with_v2_candidate_split(tmp_path, filename):
    """Exercise the actual production lane weights, replacing only the split for a v2 dry run."""
    import yaml

    path = CONFIG_DIR / filename
    weights = yaml.safe_load(path.read_text())
    _, cfg, packs = _synthetic_corpus(tmp_path, production_lanes=True)
    cfg["weights"] = weights
    (indic,) = cfg["weights"]["always_on"]
    # Candidate only: neither the shipped YAML files nor trainer configs are modified.
    indic["split_csv"] = str(SPLIT)
    loader = ml.MixtureLoader(cfg)
    expected_indic = {p for p, (lane, _, _) in packs.items() if lane == "indic"}
    assert set(loader.always_on[0]["packs"]) == expected_indic
    assert loader.always_on[0]["share"] == pytest.approx(0.08)
    assert sum(loader.weights[p] for p in expected_indic) == pytest.approx(0.08)
    assert all(loader.weights[p] > 0 for p in TRANSLATED)
    # Verify that all FIVE production lane weights are actually applied.
    lane_to_pack = {
        "code": "code-go", "code-adjacent": "cadj-commits",
        "english": "en-web", "math": "math-web", "science": "sci-pdf",
    }
    lane_weights = weights["lanes"]
    normalizer = sum(lane_weights.values())
    assert set(lane_weights) == set(lane_to_pack)
    for lane, pack in lane_to_pack.items():
        assert loader.weights[pack] == pytest.approx(0.92 * lane_weights[lane] / normalizer)
    assert sum(loader.weights.values()) == pytest.approx(1.0)
