"""T03 R2: CPU test for bench_lanes.py. Uses the production release/tokenizer.json and small built-in texts (no data
download). Run: python -m pytest -q teams/03-tokenizer/speed_r2/test_bench_lanes.py"""
import hashlib
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_lanes as B  # noqa: E402

TOK = HERE.parent / "release" / "tokenizer.json"
TEXT = {"code": "def f(x):\n    return [i * i for i in range(x) if i % 2]\n",
        "math": "Let $x^2 + 3x - 4 = 0$. Then $(x+4)(x-1)=0$, so $x=1$ or $x=-4$.\n",
        "English": "The river rose quickly after three days of rain, and the village moved to higher ground.\n",
        "science": "Mitochondria produce ATP through oxidative phosphorylation across the inner membrane.\n",
        "Indic": "भारत एक विशाल देश है। ভারত একটি বড় দেশ। இந்தியா ஒரு பெரிய நாடு. ಭಾರತ ಒಂದು ದೊಡ್ಡ ದೇಶ.\n"}


def test_cut_chunk_exact_and_utf8_safe():
    docs = ["अ" * 1000] * 10                      # 3 bytes per char, 30,000 bytes in all
    out, used = B.cut_chunk(docs, limit=10_001)
    assert used <= 10_001 and used >= 10_001 - 3
    assert sum(len(d.encode("utf-8")) for d in out) == used
    out2, used2 = B.cut_chunk(["ab", "", "cd"], limit=100)
    assert out2 == ["ab", "cd"] and used2 == 4


def test_chunk_sha_is_stable():
    assert B.chunk_sha(["a", "b"]) == hashlib.sha256(b"a\x00b\x00").hexdigest()


def test_tokenizer_file_is_production():
    if not TOK.exists():
        pytest.skip("release/tokenizer.json not present")
    assert B.sha256_file(TOK) == B.P1536


def test_measure_every_lane():
    tokenizers = pytest.importorskip("tokenizers")
    if not TOK.exists():
        pytest.skip("release/tokenizer.json not present")
    tok = tokenizers.Tokenizer.from_file(str(TOK))
    for lane, t in TEXT.items():
        docs, used = B.cut_chunk([t] * 400, limit=20_000)
        r = B.measure(tok, docs, runs=2, warmup=1)
        assert r["bytes"] == used and r["tokens"] > 0 and r["MB_per_s"] > 0 and r["tokens_per_s"] > 0, lane
        assert r["tokens"] == sum(len(tok.encode(d, add_special_tokens=False).ids) for d in docs)


def test_public_lanes_every_file_is_pinned():
    import public_lanes as P
    files = P.all_files()
    assert len(files) == len(set(files)) and all(len(P.SHA.get(f, "")) == 64 for f in files)
    assert set(B.LANES) == set(B.PUBLIC_NAMES)
