"""A second vocabulary-dropout mask for the KAS V2 fixture, one that drops rows.

    python teams/04-ke2/fixtures/kas_v2/make_dropmask.py            # writes kas_v2_dropmask.npz and .json next to the fixture

The pinned fixture (``kas_v2_fixture.npz``, sha256 ``1d77a48e…``) carries one fixed ``keep`` mask, and that draw happened
to keep all 48 rows (about an 8% event at p = 0.05). Its ``logits_dropped`` therefore tests only the ``1 / 0.95``
rescaling, never a dropped row. This script derives a second mask from the same fixture arrays, with the same contract
arithmetic as ``check_kas_v2_fixture.reference_logits`` (``tok_u * keep / 0.95`` in the correction term, nothing else
touched), and writes it as a separate file. The pinned fixture, its sha256 and everything recorded against it
(#1007, the 1(b) pin, dry run 2) are unchanged.

The seed is fixed so the file is reproducible: ``numpy.random.default_rng(5)`` drops 4 of the 48 rows, including the
pinned ``b"!"`` (id 33) and tokens of length 2, 7 and 9.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEED, P = 5, 0.05


def _checker():
    spec = importlib.util.spec_from_file_location("check_kas_v2_fixture", HERE / "check_kas_v2_fixture.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    chk = _checker()
    meta = json.loads((HERE / "kas_v2_fixture.json").read_text(encoding="utf-8"))
    npz = HERE / "kas_v2_fixture.npz"
    assert hashlib.sha256(npz.read_bytes()).hexdigest() == meta["npz_sha256"], "kas_v2_fixture.npz does not match its JSON"
    z = np.load(npz, allow_pickle=False)
    V = len(meta["ids"])
    keep = (np.random.default_rng(SEED).random(V) >= P).astype(np.uint8)
    dropped = np.flatnonzero(keep == 0)
    assert len(dropped) > 0, "the seed must drop at least one row"
    M = chk.reference_positions(z["G"], [bytes.fromhex(h) for h in meta["bytes_hex"]])
    logits_dropped = chk.reference_logits(
        z["h"], M, z["lengths"], z["W_out"], z["beta"], z["unigram"], z["tok_u"], z["tok_c"], keep=keep, p=P
    )
    # the dropped rows lose exactly their correction term; the kept rows gain the 1/(1-p) rescaling of theirs
    ctx = z["h"] @ z["tok_c"].T
    expect = z["logits"] - ctx @ z["tok_u"].T + ctx @ (z["tok_u"] * keep[:, None] / (1 - P)).T
    assert np.abs(logits_dropped - expect).max() < 1e-12

    out = HERE / "kas_v2_dropmask.npz"
    np.savez(out, keep=keep, logits_dropped=logits_dropped)
    info = {
        "source": "kas_v2_fixture.npz",
        "source_npz_sha256": meta["npz_sha256"],
        "seed": SEED,
        "p": P,
        "dropped_fixture_index": dropped.tolist(),
        "dropped_ids": [int(meta["ids"][i]) for i in dropped],
        "dropped_lengths": [int(meta["lengths"][i]) for i in dropped],
        "n_dropped": len(dropped),
        "tolerance_float64_abs": meta["tolerances"]["float64_abs"],
        "npz_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    (HERE / "kas_v2_dropmask.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
