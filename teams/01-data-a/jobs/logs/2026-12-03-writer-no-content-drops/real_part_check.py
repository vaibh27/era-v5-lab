"""Before and after for the shard writer on real parts: the writer of the base commit (secret check: e-mail and keys) and the writer of this
branch (key-only backstop), on the same cleaned documents, with the real p1536 tokenizer.

For each sample part: clean() every document (spec_v1_3/clean.py of this checkout; a document it drops is not written), make a
finished synthetic pipeline run over the kept documents (the shard tests' make_run: dedup and F2 remove nothing), run both
writers on it and compare. IDs and counts only, never text.

  python teams/01-data-a/jobs/logs/2026-12-03-writer-no-content-drops/real_part_check.py \
      --base-repo <a checkout of the base commit> --tokenizer <p1536 tokenizer.json> --work <empty folder> \
      --out real_part_check.json [--workers 4] <part.parquet> ...

Each part must lie in <split>/<pack>/<part>.parquet, with split train or heldout.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "teams" / "01-data-a" / "shards" / "tests"))
HEADER_BYTES = 1024  # 256 little-endian int32, then the uint32 token ids
CLEAN = REPO / "teams" / "01-data-a" / "spec_v1_3" / "clean.py"
# the writer requires these (R1): the frozen p1536 values
WRITER_PINS = ["--vocab-size", "131072", "--eos-id", "130822", "--special-start", "130725",
               "--tokenizer-sha256", "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"]


def load_clean():
    import importlib.util
    spec = importlib.util.spec_from_file_location("clean_candidate", CLEAN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def init():
    global clean
    clean = load_clean()


def clean_batch(args):
    pack, docs = args
    out = []
    for d in docs:
        action, text = clean.clean(dict(d, pack_id=pack))
        if action != "drop":
            out.append({"doc_id": d["doc_id"], "text": text, "url": "", "lang_label": d["lang_label"], "pack_id": pack})
    return out


def run_writer(repo, run, part, tokenizer, out):
    cmd = [sys.executable, str(repo / "teams" / "01-data-a" / "shards" / "shard_writer.py"), "--input", str(run / "final" / part),
           "--manifest", str(run / "pipeline_manifest.json"), "--tokenizer", str(tokenizer), "--language", "mixed", "--script", "mixed",
           "--lane", "test", "--domain", "web", "--dataset-version", "sample", "--out", str(out)] + WRITER_PINS
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"{repo} writer failed: {done.stderr[-600:]}")


def read_back(out):
    """doc_id -> sha256 of its token ids (EOS included), the left_out counts and doc_id lists summed over the shards."""
    docs, counts, listed = {}, {}, {}
    for report in sorted(Path(out).glob("*.quality_report.json")):
        q = json.loads(report.read_text(encoding="utf-8"))
        shard = report.name[: -len(".quality_report.json")]
        meta = pq.read_table(Path(out) / f"{shard}.docs.parquet").column("doc_id").to_pylist()
        idx = np.load(Path(out) / f"{shard}.idx.npy")
        tokens = np.fromfile(Path(out) / f"{shard}.bin", dtype="<u4", offset=HEADER_BYTES)
        for k, d in enumerate(meta):
            docs[d] = hashlib.sha256(tokens[idx[k]:idx[k + 1]].tobytes()).hexdigest()
        for why, n in q["left_out"].items():
            counts[why] = counts.get(why, 0) + n
        for why, ids in q["left_out_docs"].items():
            listed.setdefault(why, []).extend(x["doc_id"] if isinstance(x, dict) else x for x in ids)
    return docs, counts, listed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-repo", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("parts", nargs="+", type=Path)
    a = ap.parse_args()
    from _pytest.monkeypatch import MonkeyPatch
    from synthetic_run import make_run
    results = {}
    with Pool(a.workers, initializer=init) as pool:
        for path in a.parts:
            split, pack = path.parent.parent.name, path.parent.name
            part = f"{pack}/{path.name}"
            raw = pq.read_table(path, columns=["doc_id", "text", "lang_label"]).to_pylist()
            rows = [r for chunk in pool.imap(clean_batch, [(pack, raw[i:i + 512]) for i in range(0, len(raw), 512)]) for r in chunk]
            name = f"{split}-{pack}-{path.stem}"
            mp = MonkeyPatch()
            run = make_run(a.work / name, mp, {(split, part): rows})
            mp.undo()
            old, new = a.work / name / "old", a.work / name / "new"
            run_writer(a.base_repo, run, f"{split}/{part}", a.tokenizer, old)
            run_writer(REPO, run, f"{split}/{part}", a.tokenizer, new)
            d_old, c_old, l_old = read_back(old)
            d_new, c_new, l_new = read_back(new)
            only_new = sorted(set(d_new) - set(d_old))
            base_secret, branch_secret = sorted(l_old.get("secret", [])), sorted(l_new.get("secret", []))
            common = set(d_old) & set(d_new)
            results[name] = {
                "rows_read": len(raw), "kept_by_cleaner": len(rows), "docs_in_shards_base": len(d_old), "docs_in_shards_branch": len(d_new),
                "left_out_base": c_old, "left_out_branch": c_new,
                "only_in_branch_shards": len(only_new), "doc_ids_left_out_by_base_as_secret": base_secret,
                "doc_ids_left_out_by_branch_as_secret": branch_secret,
                # the branch writes what the base left out for an address, and still leaves out what holds a key
                "only_in_branch_equals_base_secret_minus_branch_secret": only_new == sorted(set(base_secret) - set(branch_secret)),
                "branch_secret_is_a_subset_of_base_secret": set(branch_secret) <= set(base_secret),
                # a format the hardened backstop names and the base check does not: the base writes the document, the branch leaves it out
                "docs_missing_from_branch_equal_branch_secret_minus_base_secret": sorted(set(d_old) - set(d_new)) == sorted(set(branch_secret) - set(base_secret)),
                "docs_missing_from_branch": sorted(set(d_old) - set(d_new)),
                "common_docs": len(common), "common_docs_with_different_tokens": sum(d_old[k] != d_new[k] for k in common),
                "same_empty_special_roundtrip_oversize_lists": all(sorted(map(str, l_old.get(w, []))) == sorted(map(str, l_new.get(w, [])))
                                                                    for w in ("empty", "special", "roundtrip", "oversize")),
                "branch_report_has_secret_key": "secret" in c_new,
            }
            print(name, json.dumps({k: v for k, v in results[name].items() if not isinstance(v, list)}), flush=True)
    a.out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
