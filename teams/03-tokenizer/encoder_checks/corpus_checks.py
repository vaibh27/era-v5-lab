"""T03 closure item 1, at corpus scale: the checks of encoder_checks.py (24 fixture cases) on real documents.
CPU only. Needs: tokenizers, numpy, pyarrow (for --heldout). Uses encoder_checks.Encoder, so swapping the encoder there
(KE2's dictionary + encoder v2) reruns these checks too.

  C1 shards reproduce   every document of TSAI's sample-1pct (p1536 shards, brahmic_u32_v2: 256 uint32 header words,
                        then ids; idx = doc_count + 1 offsets after the header): ends in one eos, no special id inside,
                        encode(decode(ids)) == ids (the production encoder writes exactly these shards),
                        byte table joined == decode as UTF-8
  C2 raw text           every held-out document of sample v0 (text is private; only counts are written):
                        decode(encode(x)) == normalizer(x); byte table == normalizer(x) as UTF-8; how many docs the
                        normalizer changes (== x is not the contract); special ids inside ordinary text
  C3 determinism        sha256 of the held-out id stream from fresh processes with RAYON_NUM_THREADS=1 and 4 and
                        encode_batch vs encode; all equal

    python teams/03-tokenizer/encoder_checks/corpus_checks.py --sample-1pct <unzipped sample-1pct-p1536-v1> \
        [--heldout <sample v0 folder with heldout/>] [--out teams/03-tokenizer/encoder_checks/results_corpus_p1536]
"""
import argparse
import glob
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("t03_encoder_checks", HERE / "encoder_checks.py")
ec = importlib.util.module_from_spec(_spec)
sys.modules["t03_encoder_checks"] = ec
_spec.loader.exec_module(ec)
MAGIC, HEADER = 20261025, 256


def shard_docs(folder):
    """(shard_id, ids of one document without its final eos, last id) for every document of every shard."""
    import numpy as np
    shards = sorted(glob.glob(os.path.join(folder, "shards", "*.json")))
    if not shards:
        raise SystemExit(f"{folder}: no shards/*.json")
    for j in shards:
        m = json.loads(Path(j).read_text(encoding="utf-8"))
        d = os.path.dirname(j)
        a = np.fromfile(os.path.join(d, m["payload_uri"]), dtype=np.uint32)
        if a[0] != MAGIC or int(a[2]) != m["token_count"] or m["tokenizer_sha256"] != ec.sha_file(ec.RELEASE / "tokenizer.json"):
            raise SystemExit(f"{j}: not a p1536 brahmic_u32_v2 shard of this tokenizer")
        ids = a[HEADER:]
        idx = np.load(os.path.join(d, m["index_uri"]))
        if len(ids) != m["token_count"] or len(idx) != m["doc_count"] + 1 or int(idx[-1]) != len(ids):
            raise SystemExit(f"{j}: index does not match the payload")
        for s, e in zip(idx[:-1], idx[1:]):
            yield m["shard_id"], ids[s:e - 1].tolist(), int(ids[e - 1])


def heldout_texts(folder):
    import pyarrow.parquet as pq
    files = sorted(glob.glob(os.path.join(folder, "heldout", "*", "*.parquet")))
    if not files:
        raise SystemExit(f"{folder}: no heldout/*/*.parquet")
    return [x for f in files for x in pq.read_table(f, columns=["text"])["text"].to_pylist()]


def stream_sha(all_ids):
    return ec.ids_sha(all_ids)


def child(args):
    enc = ec.Encoder(ec.RELEASE / "tokenizer.json")
    texts = heldout_texts(args.heldout)
    print(stream_sha(enc.encode_batch(texts)))


def child_sha(heldout, threads):
    env = dict(os.environ, RAYON_NUM_THREADS=str(threads), TOKENIZERS_PARALLELISM="true")
    r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--heldout", str(heldout), "--child-sha"],
                       capture_output=True, text=True, env=env, check=True)
    return r.stdout.strip()


def run(args):
    enc = ec.Encoder(ec.RELEASE / "tokenizer.json")
    special = {a["id"] for a in enc.json["added_tokens"] if a.get("special")}
    res, info = {}, {}

    if args.sample_1pct:
        t0 = time.time()
        docs = toks = no_eos = inside = reenc = table = 0
        first = []
        for sid, body, last in shard_docs(args.sample_1pct):
            docs += 1
            toks += len(body) + 1
            no_eos += last != ec.EOS
            inside += any(i in special for i in body)
            txt = enc.decode_text(body)
            if enc.encode(txt) != body:
                reenc += 1
                first.append(sid)
            table += enc.decode_bytes(body) != txt.encode("utf-8")
        info["sample_1pct"] = {"docs": docs, "tokens": toks, "seconds": round(time.time() - t0, 1)}
        res["C1a every doc ends in one eos, no special id inside"] = (no_eos == 0 and inside == 0,
                                                                     f"{docs:,} docs: {no_eos} without eos, {inside} with a special id inside")
        res["C1b encode(decode(ids)) == shard ids"] = (reenc == 0, f"{docs - reenc:,}/{docs:,} docs, {toks:,} tokens" +
                                                       (f"; first {first[:3]}" if reenc else ""))
        res["C1c byte table == decode as UTF-8"] = (table == 0, f"{docs - table:,}/{docs:,} docs")

    if args.heldout:
        texts = heldout_texts(args.heldout)
        t0 = time.time()
        ids = enc.encode_batch(texts)
        rt = tb = changed = inside = 0
        for x, d in zip(texts, ids):
            n = enc.normalize(x)
            changed += n != x
            rt += enc.decode_text(d) != n
            tb += enc.decode_bytes(d) != n.encode("utf-8")
            inside += any(i in special for i in d)
        info["heldout"] = {"docs": len(texts), "tokens": sum(map(len, ids)), "bytes": sum(len(x.encode("utf-8")) for x in texts),
                           "seconds": round(time.time() - t0, 1)}
        res["C2a decode(encode(x)) == normalizer(x)"] = (rt == 0, f"{len(texts) - rt:,}/{len(texts):,} docs")
        res["C2b byte table == normalizer(x) as UTF-8"] = (tb == 0, f"{len(texts) - tb:,}/{len(texts):,} docs")
        res["C2c special ids inside ordinary text"] = (inside == 0, f"{inside} of {len(texts):,} docs")
        res["N2 NOTE: docs the normalizer changes (decode(encode(x)) != x for them)"] = (
            None, f"{changed} of {len(texts):,} ({changed / len(texts):.2%}): NFC and p1536's chillu/nukta joins; the "
                  "round trip is defined against normalizer(x)")
        s0 = stream_sha(ids)
        one = stream_sha([enc.encode(x) for x in texts])
        s1, s4 = child_sha(args.heldout, 1), child_sha(args.heldout, 4)
        info["heldout"]["id_stream_sha256"] = s0
        res["C3 determinism: encode_batch == encode; fresh process 1 vs 4 threads"] = (
            one == s0 and s1 == s0 and s4 == s0, f"id stream sha256 {s0[:16]}…; encode {one == s0}, 1 thread {s1 == s0}, "
                                                 f"4 threads {s4 == s0}")
    return res, info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sample-1pct", type=Path)
    ap.add_argument("--heldout", type=Path, help="sample v0 folder (private; only counts are written)")
    ap.add_argument("--out", type=Path, default=HERE / "results_corpus_p1536")
    ap.add_argument("--child-sha", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    tok = ec.RELEASE / "tokenizer.json"
    if ec.sha_file(tok) != ec.pinned_sha():
        sys.exit(f"{tok} is not the tokenizer pinned in release/SHA256SUMS")
    if a.child_sha:
        return child(a)
    if not (a.sample_1pct or a.heldout):
        sys.exit("give --sample-1pct and/or --heldout")
    import tokenizers
    res, info = run(a)
    ok = all(v[0] is not False for v in res.values())
    for k, (p, d) in res.items():
        print(f"[{ec.lab(p)}] {k}: {d}")
    print(f"RESULT: {'PASS' if ok else 'FAIL'} ({sum(v[0] is False for v in res.values())} failed, "
          f"{sum(v[0] is None for v in res.values())} notes)")
    rep = {"task": "T03 closure item 1, corpus scale", "tokenizer_sha256": ec.sha_file(tok), "tokenizers": tokenizers.__version__,
           "python": platform.python_version(), "result": "PASS" if ok else "FAIL", "inputs": info,
           "checks": {k: {"pass": p, "detail": d} for k, (p, d) in res.items()}}
    a.out.with_suffix(".json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = ["# Production encoder checks on p1536 at corpus scale: closure item 1", "",
          f"**Result: {rep['result']}.** Same encoder and byte table as `results_p1536.md` (24 fixture cases), here on real "
          f"documents. Tokenizer sha256 `{rep['tokenizer_sha256']}`, tokenizers {tokenizers.__version__}, CPU.", ""]
    if "sample_1pct" in info:
        md.append(f"- sample-1pct (TSAI, zip sha256 `59fa869f…`): {info['sample_1pct']['docs']:,} docs, "
                  f"{info['sample_1pct']['tokens']:,} tokens, {info['sample_1pct']['seconds']} s.")
    if "heldout" in info:
        h = info["heldout"]
        md.append(f"- sample v0 held-out (private; counts only): {h['docs']:,} docs, {h['bytes']:,} bytes, {h['tokens']:,} "
                  f"tokens, id stream sha256 `{h['id_stream_sha256']}`.")
    md += ["", "| check | result | detail |", "|---|---|---|"]
    md += [f"| {k} | {ec.lab(p)} | {d.replace('|', '&#124;')} |" for k, (p, d) in res.items()]
    a.out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
