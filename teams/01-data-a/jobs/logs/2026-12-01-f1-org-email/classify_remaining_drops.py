"""For documents the shard writer would leave out as secret-like after a cleaner: why F1 kept each match.

role-mailbox / safe-domain / org:person-named / org:other / key-pattern / f1-regex-miss / private-but-kept?
org:person-named: F1 kept the address for an organisation word near it, and a token of its local part (split on . _ -,
digits removed, 3+ letters) is a capitalised word near it (or 1-2 initials plus such a word).
Writes doc_id, row, hit counts, kinds and shapes (Aa.a, trigger word, side, domain ending) only, never an address.

Usage: CLEANER=<path to a clean.py> python -I classify_remaining_drops.py <out.csv, or - for none> <part.parquet> [...]
The writer's SECRET pattern is read from shards/shard_writer.py of this repository (four folders up from this file).
"""
import ast
import csv
import importlib.util
import os
import re
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import pyarrow.parquet as pq

_spec = importlib.util.spec_from_file_location("clean", os.environ["CLEANER"])
clean = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(clean)
_writer = Path(__file__).resolve().parents[3] / "shards" / "shard_writer.py"
_node = next(n for n in ast.parse(_writer.read_text(encoding="utf-8")).body
             if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "SECRET" for t in n.targets))
_scope = {"re": re}
exec(compile(ast.Module([_node], []), str(_writer), "exec"), _scope)
SECRET = _scope["SECRET"]
CAP = re.compile(r"\b[A-Z][a-zA-Z'\-]{1,}\b")


def shape(s):
    s = re.sub(r"[A-Z]", "A", re.sub(r"[a-z]", "a", re.sub(r"[0-9]", "9", s)))
    return re.sub(r"(.)\1+", r"\1", s)


def person_named(text, start, end, local):
    near = {w.lower() for w in CAP.findall(text[max(0, start - 200):start] + " " + text[end:end + 60])}
    near = {w for w in near if len(w) >= 3}
    lo = re.sub(r"\d", "", local.lower())
    toks = [t for t in re.split(r"[._\-+]", lo) if len(t) >= 3]
    if any(t in near for t in toks):
        return True
    for w in near:
        if len(w) >= 4 and ((lo.endswith(w) and len(lo) - len(w) <= 2) or (lo.startswith(w) and len(lo) - len(w) <= 2)):
            return True
    return False


def classify(text, m):
    """(kind, detail) for one writer match."""
    if "@" not in m.group(0):
        return "key-pattern", ""
    f = next((e for e in clean._F1P_EMAIL.finditer(text, max(0, m.start() - 80), min(len(text), m.end() + 80))
              if e.start() <= m.start() < e.end() or m.start() <= e.start() < m.end()), None)
    if f is None:
        return "f1-regex-miss", ""
    local, domain = f.group(1), f.group(2)
    if clean._F1P_SAFE_DOMAIN.search(domain):
        return "safe-domain", ""
    if clean._F1P_ROLE_LOCAL.match(local):
        return "role-mailbox", ""
    if clean._F1P_email_is_private(text, f.start(), f.end(), local, domain):
        return "private-but-kept?", ""
    before = clean._F1P_EMAILISH.sub(" ", text[max(0, f.start() - 160):f.start()])
    after = clean._F1P_EMAILISH.sub(" ", text[f.end():f.end() + 40])
    org = clean._F1P_EMAIL_ORG.search(before + " " + after)
    word = org.group(0).lower() if org else "?"
    side = "after" if org and org.start() > len(before) else "before"
    kind = "org:person-named" if person_named(text, f.start(), f.end(), local) else "org:other"
    tld = domain.rsplit(".", 1)[-1].lower()
    return kind, f"{word}|{side}|{shape(local)}|{tld}"


def one(args):
    row, doc = args
    action, text = clean.clean(doc)
    if action == "drop":
        return None
    hits = list(SECRET.finditer(text))
    if not hits:
        return None
    cls = [classify(text, m) for m in hits]
    return {"doc_id": doc["doc_id"], "pack_id": doc["pack_id"], "row": row, "n_hits": len(hits), "chars": len(text),
            "kinds": ";".join(sorted({k for k, _ in cls})), "details": " ; ".join(d for _, d in cls if d), "_cls": cls}


def main():
    out_csv, parts = Path(sys.argv[1]), sys.argv[2:]
    rows = []
    for p in parts:
        t = pq.read_table(p, columns=["doc_id", "pack_id", "lang_label", "text"]).to_pylist()
        with Pool() as pool:
            res = [r for r in pool.imap(one, enumerate(t), chunksize=64) if r]
        for r in res:
            r["part"] = "/".join(Path(p).parts[-3:])
        rows += res
    if str(out_csv) != "-":  # "-": print only
        with out_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["part", "pack_id", "row", "doc_id", "n_hits", "chars", "kinds", "details"], extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    for pack in sorted({r["pack_id"] for r in rows}):
        rs = [r for r in rows if r["pack_id"] == pack]
        org = [r for r in rs if any(k.startswith("org:") for k, _ in r["_cls"])]
        like = [r for r in org if any(k == "org:person-named" for k, _ in r["_cls"])]
        only_person = [r for r in rs if all(k == "org:person-named" for k, _ in r["_cls"])]
        hits = Counter(k for r in rs for k, _ in r["_cls"])
        words = Counter(d.split("|")[0] for r in rs for k, d in r["_cls"] if k.startswith("org:"))
        sides = Counter(d.split("|")[1] for r in rs for k, d in r["_cls"] if k.startswith("org:"))
        print(f"== {pack}: {len(rs)} docs dropped; {len(org)} with an org-context email")
        print(f"   docs with a person-named org-context email (like 0b9be68720b81a40): {len(like)}")
        print(f"   docs saved if person-named org-context emails were masked (no other hit): {len(only_person)}")
        print(f"   hits by kind: {dict(hits)}")
        print(f"   documents with at least one hit of kind: {dict(Counter(k for r in rs for k in set(r['kinds'].split(';'))))}")
        print(f"   org trigger words: {words.most_common(15)}")
        print(f"   trigger side: {dict(sides)}")
        print(f"   examples, person-named: {[(r['doc_id'], r['row']) for r in like[:8]]}")
        print(f"   examples, org:other only: {[(r['doc_id'], r['row']) for r in org if r not in like][:8]}")


if __name__ == "__main__":
    main()
