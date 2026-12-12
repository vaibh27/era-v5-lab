"""V10-PA-002: does a canary receipt describe THIS source? Reads a native-canary or memory-canary raw receipt and the pinned source tree, and says for every code hash in the
receipt whether a file of that name in the tree has exactly that sha256 (current), or the name exists with another hash (stale), or no such file exists (unresolved).
Also checks the receipt's own digest and whether the stage list it ran is retained beside it. Only a receipt with every hash current, a valid self digest and its stage list
retained is "current"; any other receipt is "historical": evidence of a past run of other code, not a qualification of this snapshot.

    python3 receipt_provenance.py --source SOURCE_ROOT --receipt RECEIPT.json [--stages STAGES.json] [--out REPORT.json]
Exit 0 only when current. Exit 2 otherwise (the report says why)."""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def self_digest_ok(rec):
    want = rec.get("receipt_sha256")
    body = {k: v for k, v in rec.items() if k != "receipt_sha256"}
    return isinstance(want, str) and hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() == want


def inventory(source):
    """basename -> {sha256: relative path} for every file of the source tree (the tree is small: code, not data)."""
    inv = {}
    root = Path(source)
    for p in root.rglob("*"):
        if p.is_file() and ".git" not in p.parts and p.stat().st_size < 50_000_000:
            inv.setdefault(p.name, {})[sha(p)] = str(p.relative_to(root))
    return inv


def check(source, receipt, stages=None):
    rec = json.loads(Path(receipt).read_text(encoding="utf-8"))
    inv = inventory(source)
    code = {}
    for name, want in sorted((rec.get("code_sha256") or {}).items()):
        have = inv.get(name, {})
        if want in have:
            code[name] = {"state": "current", "path": have[want]}
        elif have:
            code[name] = {"state": "stale", "receipt_sha256": want, "source_sha256": sorted(have)}
        else:
            code[name] = {"state": "unresolved", "receipt_sha256": want}
    problems = [f"{n}: {c['state']}" for n, c in code.items() if c["state"] != "current"]
    if not code:
        problems.append("the receipt records no code hashes")
    if not self_digest_ok(rec):
        problems.append("the receipt's own digest does not match its content")
    stage_state = "not retained"
    if stages is not None and Path(stages).is_file():
        digest = sha(stages)
        stage_state = "retained and matches" if digest in (rec.get("stages_file_sha256"), rec.get("effective_stages_sha256")) else "retained but matches neither stage digest of the receipt"
    if stage_state != "retained and matches":
        problems.append(f"the stage list the receipt ran: {stage_state}")
    verdict = "current" if not problems else "historical"
    return {"schema": "receipt-provenance/1", "receipt": str(receipt), "receipt_file_sha256": sha(receipt), "verdict": verdict, "code": code, "stages": stage_state,
            "self_digest_valid": self_digest_ok(rec), "problems": problems}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--stages", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    rep = check(a.source, a.receipt, a.stages)
    text = json.dumps(rep, indent=1, sort_keys=True)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    print(text)
    return 0 if rep["verdict"] == "current" else 2


if __name__ == "__main__":
    sys.exit(main())
