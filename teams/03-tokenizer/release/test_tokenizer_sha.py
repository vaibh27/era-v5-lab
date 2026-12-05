"""T03 R1: the frozen p1536 tokenizer.json is in the repo and is the right file. CPU, standard library only.
Run: python -m pytest -q teams/03-tokenizer/release/test_tokenizer_sha.py   (or: python teams/03-tokenizer/release/test_tokenizer_sha.py)
Same sha as P1536_SHA256 in v5/data/tokenizer_p1536.py (era-v5-review-team-03)."""
import hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOK = HERE / "tokenizer.json"
P1536_SHA256 = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
VOCAB, MERGES, SPECIALS, EOS = 131072, 130460, 356, 130822


def _pinned():
    for line in (HERE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            if name.lstrip("*") == "release/tokenizer.json":
                return digest
    raise AssertionError("release/tokenizer.json not listed in SHA256SUMS")


def test_sha256_is_the_frozen_p1536():
    got = hashlib.sha256(TOK.read_bytes()).hexdigest()
    assert got == P1536_SHA256 == _pinned(), got


def test_structure_and_eos():
    t = json.loads(TOK.read_bytes())
    ids = sorted(t["model"]["vocab"].values())
    assert ids == list(range(VOCAB)), "vocab ids are not 0..131071"
    assert len(t["model"]["merges"]) == MERGES
    added = {a["id"]: a["content"] for a in t["added_tokens"]}
    assert len(added) == SPECIALS
    assert added[EOS] == "<|endoftext|>"
    assert all(0 <= i < VOCAB for i in added)


if __name__ == "__main__":
    test_sha256_is_the_frozen_p1536(); test_structure_and_eos(); print("2 passed")
