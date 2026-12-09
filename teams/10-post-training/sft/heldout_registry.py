#!/usr/bin/env python3
"""A reviewed held-out family registry and the key mapping between OCR2's sha256 family keys and the converter's pf: keys.

    python heldout_registry.py build --rows heldout_rows.PRIVATE.jsonl [--aliases reviewed_aliases.json] --out registry.json
    python convert.py ... --heldout-registry registry.json --heldout-registry-sha256 <the sha256 build printed and a reviewer pinned>

--rows: one JSON object per line with `problem_family_key` (the OCR2 handoff's sha256:<64 hex> key of the held-out family) and `question`
(the question text of a row of that family). Each family gets every key form a converter can compute from that question: its OCR2 key, the
sha256 of the normalised question (source_index.family_sha256) and the converter's pf:<20 hex> (post_adapters.problem_family). A key that two
families would share is refused. Near duplicates and paraphrases are found by neither hash; a reviewer joins them with --aliases
([{"family": "sha256:..", "question": "...", "reason": "..."}]): each alias adds its keys to one existing family and needs a reason.
The registry is read only with its sha256 pinned (the pin is the review): a different file, schema or key form is refused.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCHEMA = "g10-heldout-family-registry/1"
SHA_KEY = re.compile(r"sha256:[0-9a-f]{64}")
PF_KEY = re.compile(r"pf:[0-9a-f]{20}")


class RegistryError(ValueError):
    pass


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_source_index = _load("g10_registry_source_index", HERE / "source_index.py")
_post = _load("g10_registry_post_adapters", HERE.parent / "adapters" / "post_adapters.py")


def keys_of(question: str) -> list[str]:
    """The converter-side keys of a question text (the same two forms convert.problem_family_keys_of computes)."""
    return [_post.problem_family(question), "sha256:" + _source_index.family_sha256(question)]


def _question(row, where):
    q = row.get("question") if isinstance(row, dict) else None
    if not isinstance(q, str) or not q.strip():
        raise RegistryError(f"{where}: question must be a non-empty string")
    return q


def build(rows, aliases=()) -> dict:
    fams: dict[str, set] = {}
    owner: dict[str, str] = {}

    def bind(family, key, where):
        if owner.setdefault(key, family) != family:
            raise RegistryError(f"{where}: key {key} would belong to two families ({owner[key]} and {family})")
        fams.setdefault(family, set()).add(key)

    for n, row in enumerate(rows):
        fam = row.get("problem_family_key") if isinstance(row, dict) else None
        if not isinstance(fam, str) or not SHA_KEY.fullmatch(fam):
            raise RegistryError(f"row {n}: problem_family_key must be sha256:<64 lowercase hex>")
        q = _question(row, f"row {n}")
        bind(fam, fam, f"row {n}")
        for k in keys_of(q):
            bind(fam, k, f"row {n}")
    reviewed: dict[str, int] = {}
    for n, al in enumerate(aliases):
        fam = al.get("family") if isinstance(al, dict) else None
        if fam not in fams:
            raise RegistryError(f"alias {n}: family {fam!r} is not a family of this registry")
        if not isinstance(al.get("reason"), str) or not al["reason"].strip():
            raise RegistryError(f"alias {n}: a reviewed alias needs a reason")
        for k in keys_of(_question(al, f"alias {n}")):
            bind(fam, k, f"alias {n}")
        reviewed[fam] = reviewed.get(fam, 0) + 1
    out = {"schema": SCHEMA, "families": {f: {"keys": sorted(ks), "reviewed_aliases": reviewed.get(f, 0)} for f, ks in sorted(fams.items())}}
    out["counts"] = {"families": len(fams), "keys": len(all_keys(out))}
    return out


def all_keys(reg: dict) -> list[str]:
    return sorted({k for f in reg["families"].values() for k in f["keys"]})


def dumps(reg: dict) -> str:
    return json.dumps(reg, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(reg: dict, path, check: bool = True) -> str:
    if check:
        validate(reg)
    Path(path).write_text(dumps(reg), encoding="utf-8")
    return sha256_file(path)


def validate(reg: dict) -> None:
    if not isinstance(reg, dict) or reg.get("schema") != SCHEMA:
        raise RegistryError(f"schema must be {SCHEMA}")
    seen: dict[str, str] = {}
    for fam, spec in reg.get("families", {}).items():
        if not SHA_KEY.fullmatch(fam):
            raise RegistryError(f"family key {fam!r} is not sha256:<64 lowercase hex>")
        for k in spec.get("keys", []):
            if not isinstance(k, str) or not (SHA_KEY.fullmatch(k) or PF_KEY.fullmatch(k)):
                raise RegistryError(f"key {k!r} of {fam} is not pf:<20 hex> or sha256:<64 hex>")
            if seen.setdefault(k, fam) != fam:
                raise RegistryError(f"key {k} belongs to two families")
        if fam not in spec.get("keys", []):
            raise RegistryError(f"family {fam} does not list its own key")


def load(path, expect_sha256) -> frozenset:
    """The registry's keys. The sha256 pin is required: it is the reviewer's approval of exactly this file."""
    if not expect_sha256:
        raise RegistryError("a held-out registry is read only with its pinned sha256 (--heldout-registry-sha256)")
    got = sha256_file(path)
    if got != expect_sha256:
        raise RegistryError(f"{Path(path).name} has sha256 {got}, not the pinned {expect_sha256}")
    reg = json.loads(Path(path).read_text(encoding="utf-8"))
    validate(reg)
    return frozenset(all_keys(reg))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--rows", type=Path, required=True)
    b.add_argument("--aliases", type=Path)
    b.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    try:
        rows = [json.loads(line) for line in a.rows.read_text(encoding="utf-8").splitlines() if line.strip()]
        aliases = json.loads(a.aliases.read_text(encoding="utf-8")) if a.aliases else []
        reg = build(rows, aliases)
        sha = write(reg, a.out)
    except RegistryError as exc:
        print(f"heldout_registry: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"out": a.out.name, "sha256": sha, **reg["counts"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
