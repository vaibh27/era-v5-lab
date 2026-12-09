"""Write DICT/MANIFEST.json for a top-1M dictionary directory (KE2, 4 Dec 2026). usage:
  make_dictionary_manifest.py DICT --version v5p-top1m-forced6-2026-12-03 [--eos 130822] [--source NAME=PATH ...] [--encoder PATH_TO_supertok_enc]
DICT layout:  tokenizer_p1536.json   tables/{atoms.bin,left.u32,right.u32,rowpos.u32,rules.u32,inv.u32,meta.json,uni.txt,units_bytes.pkl}   spec.json (listed if present)
              golden/golden_in.jsonl + golden/golden_ids.sha256   (conformance test: sha256 of the uint32 ids of golden_in.jsonl, EOS off; any encoder build must reproduce it)
--source NAME=PATH records the sha256 and size of a build input that is not shipped (units.tsv, merges.npz) under "sources". The dictionary sha does not depend on the encoder binary;
--encoder only records its sha under "built_with_encoder_sha256" (outside the hashed body).
The single `dictionary_sha256` is the sha of the canonical manifest (every file's sha256 and size, version, vocab size, EOS id, id space). The pipeline pins that one value."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokenize_stage import manifest_digest, sha256_file  # noqa: E402

REQUIRED = ["tokenizer_p1536.json", "tables/atoms.bin", "tables/left.u32", "tables/right.u32", "tables/rowpos.u32", "tables/rules.u32", "tables/inv.u32", "tables/meta.json", "tables/uni.txt",
            "tables/units_bytes.pkl"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dict_dir", type=Path)
    ap.add_argument("--version", required=True)
    ap.add_argument("--encoder", type=Path)
    ap.add_argument("--source", action="append", default=[], help="NAME=PATH of a build input that is not shipped (recorded with its sha256)")
    ap.add_argument("--eos", type=int, default=130_822)
    a = ap.parse_args()
    root = a.dict_dir
    files = list(REQUIRED) + [p for p in ("spec.json", "golden/golden_in.jsonl", "golden/golden_ids.sha256") if (root / p).is_file()]
    for rel in REQUIRED:
        if not (root / rel).is_file():
            sys.exit(f"{root / rel}: missing")
    meta = json.loads((root / "tables" / "meta.json").read_text())
    import numpy as np
    inv = np.fromfile(root / "tables" / "inv.u32", dtype=np.uint32)
    if not (inv == np.arange(len(inv), dtype=np.uint32)).all():
        sys.exit("tables/inv.u32 is not the identity: the production id space is dictionary order (Option B)")
    V = int(meta["V"])
    if len(inv) != V:
        sys.exit(f"inv.u32 has {len(inv)} rows, meta.json V is {V}")
    m = {"dictionary_version": a.version, "vocab_size": V, "eos_token_id": a.eos, "forced_placeholders": meta.get("forced", []), "id_space": "dictionary order: 0..131071 p1536 ids unchanged, then units, then forced rows",
         "files": {rel: {"sha256": sha256_file(root / rel), "bytes": (root / rel).stat().st_size} for rel in files}}
    if a.source:
        m["sources"] = {}
        for sp in a.source:
            n, _, path = sp.partition("=")
            m["sources"][n] = {"sha256": sha256_file(path), "bytes": Path(path).stat().st_size}
    m["dictionary_sha256"] = manifest_digest(m)
    if a.encoder:
        m["built_with_encoder_sha256"] = sha256_file(a.encoder)       # information only: outside the hashed body (see manifest_digest)
    (root / "MANIFEST.json").write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
    print("dictionary_sha256", m["dictionary_sha256"], "files", len(files), "V", V)


if __name__ == "__main__":
    main()
