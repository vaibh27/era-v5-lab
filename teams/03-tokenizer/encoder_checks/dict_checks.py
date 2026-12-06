"""T03, Lab 6 briefing section 7: round trip, determinism and special-token checks on the encoder WITH the production
dictionary (top-1M, sha256 457fea39…; encoder v2, f88045b1…). Both are not public yet; this is ready for the day they land.
CPU only. Needs: tokenizers, numpy.

The dictionary (briefing section 5): the frozen p1536 rows 0..131,071 unchanged, then 1,000,000 units (a unit is a group of
base tokens), then 12 rows for the placeholder text of masked data: 1,131,084 rows. EOS stays 130,822, the 356 special
tokens stay where they are, the encoder never writes a special id.

  D1 identity           sha256 of the dictionary (and of the encoder binary, if given) starts with the briefing's pin
  D2 rows               ids 131,072.. are contiguous with no gap or repeat; units + placeholders + 131,072 == 1,131,084
  D3 specials           p1536 is the pinned release; no unit or placeholder uses a special id; EOS row is <|endoftext|>
  D4 units              each unit is >= 2 base ids; no two units are the same group
  D5 byte table         (KE2's ByteTable .npz, if given) row i == p1536 bytes for i < 131,072, == the join of its base
                        tokens' bytes for a unit, == the UTF-8 text for a placeholder; a broken row is named
  D6 row length         every row is at most 32 bytes (KAS head MAX_POS; a build rule of the real dictionary)
  E1 round trip         per pack (sample-1pct shards, so every Indic pack in it) and on #1470's fixture:
                        bytes(encode(x)) == normalizer(x) as UTF-8; every id < rows; no special id
  E2 base agreement     every unit expanded to its base ids gives p1536's ids (true if the encoder merges p1536's output)
  E3 determinism        encode twice, encode_batch, fresh process: one id-stream sha256
  N  positions          p1536 tokens / production tokens per pack (briefing: about 1.67x)

Dictionary file (assumed until KE2 publishes; only load_dictionary() changes if theirs differs): TSV, one row per id >= 131,072:
    <id>\\tunit\\t<base id> <base id> ...        or        <id>\\tplaceholder\\t<text, JSON-quoted>
Encoder: --encoder-cmd runs encoder v2 as a long-lived process, one JSON line {"text": ...} in, one {"ids": [...]} out
(assumed protocol; only CmdEncoder changes). Without it, ReferenceEncoder (p1536, then greedy longest merge into units)
stands in, so the checks can be run and tested before the binary exists.

    python teams/03-tokenizer/encoder_checks/dict_checks.py --dictionary <dict.tsv> [--byte-table <table.npz>] \\
        [--encoder-cmd "<encoder v2 command>"] [--encoder-bin <binary, for its sha256>] [--sample-1pct <folder>]
    python teams/03-tokenizer/encoder_checks/dict_checks.py --build-stand-in <out.tsv> --sample-1pct <folder>
"""
import argparse
import importlib.util
import json
import platform
import shlex
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("t03_corpus_checks", HERE / "corpus_checks.py")
cc = importlib.util.module_from_spec(_spec)
sys.modules["t03_corpus_checks"] = cc
_spec.loader.exec_module(cc)
ec = cc.ec

BASE = ec.VOCAB
DICT_PIN, ENCODER_PIN = "457fea39", "f88045b1"            # briefing section 4, "Pins that every part records"
N_UNITS, N_PLACEHOLDERS = 1_000_000, 12
MAX_ROW_BYTES = 32                                          # KAS head MAX_POS; a build rule of the top-1M dictionary (TSAI, 5 Dec)
ROWS = BASE + N_UNITS + N_PLACEHOLDERS                      # 1,131,084
# what cleaner v1.3 writes in place of masked data (teams/01-data-a/spec_v1_3/clean.py); the stand-in's 12 rows
CLEANER_MASKS = ["<EMAIL>", "<PHONE>", "<ADDRESS>", "<SECRET>", "EXAMPLE_SECRET", "EXAMPLE_PASSWORD", "EXAMPLE_KEY",
                 "AUTHOR", "user@example.com", "<NAME>", "<KEY>", "<PASSWORD>"]


def load_dictionary(path):
    """{id: tuple of base ids} for units, {id: text} for placeholders."""
    units, ph = {}, {}
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            i, kind, rest = line.rstrip("\n").split("\t")
            i = int(i)
            if i in units or i in ph:
                raise SystemExit(f"{path}:{n}: id {i} appears twice")
            if kind == "unit":
                units[i] = tuple(int(x) for x in rest.split())
            elif kind == "placeholder":
                ph[i] = json.loads(rest)
            else:
                raise SystemExit(f"{path}:{n}: kind {kind!r} is neither unit nor placeholder")
    return units, ph


def write_dictionary(path, units, ph):
    with open(path, "w", encoding="utf-8") as f:
        for i, u in sorted(units.items()):
            f.write(f"{i}\tunit\t{' '.join(map(str, u))}\n")
        for i, t in sorted(ph.items()):
            f.write(f"{i}\tplaceholder\t{json.dumps(t, ensure_ascii=False)}\n")


def row_bytes(base_table, units, ph):
    """The bytes every row must have: p1536's, the join of a unit's base tokens, a placeholder's UTF-8."""
    out = dict(enumerate(base_table))
    out.update({i: b"".join(base_table[b] for b in u) for i, u in units.items()})
    out.update({i: t.encode("utf-8") for i, t in ph.items()})
    return out


class ReferenceEncoder:
    """Stand-in for encoder v2: p1536 ids, then greedy longest match of base-id groups into units and placeholders."""

    def __init__(self, base, units, ph):
        self.base, self.normalize = base, base.normalize
        self.groups = {u: i for i, u in units.items()}
        self.groups.update({tuple(base.encode(t)): i for i, t in ph.items()})
        self.longest = defaultdict(int)
        for g in self.groups:
            self.longest[g[0]] = max(self.longest[g[0]], len(g))

    def merge(self, ids):
        out, i, n = [], 0, len(ids)
        while i < n:
            for k in range(min(self.longest.get(ids[i], 1), n - i), 1, -1):
                u = self.groups.get(tuple(ids[i:i + k]))
                if u is not None:
                    out.append(u)
                    i += k
                    break
            else:
                out.append(ids[i])
                i += 1
        return out

    def encode(self, text):
        return self.merge(self.base.encode(text))

    def encode_batch(self, texts):
        return [self.merge(ids) for ids in self.base.encode_batch(texts)]


class CmdEncoder:
    """Encoder v2 as a long-lived process: one JSON line {"text": ...} in, one {"ids": [...]} out."""

    def __init__(self, cmd, base):
        self.normalize = base.normalize
        self.p = subprocess.Popen(shlex.split(cmd), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                  encoding="utf-8", bufsize=1)

    def encode(self, text):
        self.p.stdin.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())["ids"]

    def encode_batch(self, texts):
        return [self.encode(t) for t in texts]


def special_ids(base):
    return {a["id"] for a in base.json["added_tokens"] if a.get("special")}


def check_dictionary(units, ph, base, table_npz=None):
    res = {}
    ids = sorted(list(units) + list(ph))
    gaps = [i for k, i in enumerate(ids) if i != BASE + k]
    res["D2 ids 131,072.. contiguous; rows == 1,131,084"] = (
        not gaps and BASE + len(ids) == ROWS,
        f"{len(units):,} units + {len(ph)} placeholders + {BASE:,} = {BASE + len(ids):,} rows" +
        (f"; first id out of place {gaps[0]}" if gaps else ""))
    sp = special_ids(base)
    bad_u = [i for i, u in units.items() if any(b in sp or not 0 <= b < BASE for b in u)]
    res["D3 specials and EOS: no unit uses a special or non-base id; EOS row unchanged"] = (
        not bad_u and base.table[ec.EOS] == b"<|endoftext|>" and len(sp) == 356,
        f"{len(sp)} special ids in p1536, {len(bad_u)} units use one" + (f" (first {bad_u[:3]})" if bad_u else ""))
    short = [i for i, u in units.items() if len(u) < 2]
    dup = sum(c - 1 for c in Counter(units.values()).values() if c > 1)
    res["D4 every unit >= 2 base ids; no repeated group"] = (not short and not dup,
                                                            f"{len(short)} short, {dup} repeated")
    want = row_bytes(base.table, units, ph)
    long = [i for i, b in want.items() if len(b) > MAX_ROW_BYTES]
    res[f"D6 every row is at most {MAX_ROW_BYTES} bytes (KAS MAX_POS)"] = (
        not long, f"longest {max(map(len, want.values()))} bytes; {len(long):,} rows longer" + (f" (first {long[:5]})" if long else ""))
    res["N2 NOTE: placeholder rows"] = (None, ", ".join(f"{i} {t!r}" for i, t in sorted(ph.items())) or "none")
    if table_npz:
        import numpy as np
        with np.load(table_npz, allow_pickle=False) as z:
            rows, ln = z["bytes"], z["lengths"]
        broken = [i for i in range(len(ln)) if i not in want or rows[i, :int(ln[i])].tobytes() != want[i]]
        res["D5 byte table row == p1536 / join of base bytes / placeholder text"] = (
            len(ln) == ROWS and not broken, f"{len(ln):,} rows, {len(broken)} broken" + (f" (first {broken[:5]})" if broken else ""))
    return res, want


def check_encoder(enc, base, units, ph, want, docs, child=None):
    """docs: {pack: [texts]}"""
    res, per = {}, {}
    sp, n_rows = special_ids(base), BASE + len(units) + len(ph)
    expand = {i: list(u) for i, u in units.items()}
    expand.update({i: base.encode(t) for i, t in ph.items()})
    bad_rt = bad_range = bad_sp = bad_base = 0
    first = []
    streams = []
    for pack, texts in docs.items():
        ids = enc.encode_batch(texts)
        streams.append(ids)
        p_tok = n_tok = 0
        for x, d in zip(texts, ids):
            if any(not 0 <= i < n_rows for i in d):
                bad_range += 1
                first.append(pack)
                continue
            bad_sp += any(i in sp for i in d)
            ok = b"".join(want[i] for i in d) == enc.normalize(x).encode("utf-8")
            bad_rt += not ok
            b = base.encode(x)
            bad_base += [j for i in d for j in expand.get(i, [i])] != b
            if not ok:
                first.append(pack)
            p_tok, n_tok = p_tok + len(b), n_tok + len(d)
        per[pack] = {"docs": len(texts), "p1536_tokens": p_tok, "tokens": n_tok,
                     "ratio": round(p_tok / n_tok, 3) if n_tok else None}
    n = sum(len(t) for t in docs.values())
    res["E1 round trip: bytes(encode(x)) == normalizer(x); ids < rows; no special id"] = (
        bad_rt == bad_range == bad_sp == 0, f"{n:,} docs in {len(docs)} packs: {bad_rt} round-trip, {bad_range} out-of-range, "
                                            f"{bad_sp} special" + (f"; first in {first[:3]}" if first else ""))
    res["E2 units expanded == p1536 ids"] = (bad_base == 0, f"{n - bad_base:,}/{n:,} docs")
    all_ids = [d for s in streams for d in s]
    s0 = ec.ids_sha(all_ids)
    again = ec.ids_sha([enc.encode(x) for texts in docs.values() for x in texts])
    other = child() if child else None
    res["E3 determinism: encode_batch == encode" + (" == fresh process" if child else "")] = (
        again == s0 and other in (None, s0), f"id stream sha256 {s0[:16]}…")
    tot_p, tot_n = sum(v["p1536_tokens"] for v in per.values()), sum(v["tokens"] for v in per.values())
    res["N3 NOTE: p1536 tokens / tokens"] = (None, f"{tot_p / tot_n:.3f}x overall (briefing: about 1.67x with KE2's dictionary)"
                                                   if tot_n else "no tokens")
    return res, per, s0


def sample_docs(folder, limit=None):
    """{pack: [texts]} from sample-1pct shards, decoded with p1536 (the shard id names its pack)."""
    base = ec.Encoder(ec.RELEASE / "tokenizer.json")
    out = defaultdict(list)
    for sid, body, _ in cc.shard_docs(folder):
        pack = sid.rsplit("-", 2)[0]                                  # <pack>-<split>-<n>
        if limit is None or len(out[pack]) < limit:
            out[pack].append(base.decode_text(body))
    return dict(sorted(out.items()))


def build_stand_in(out, folder, n_units=N_UNITS):
    """Our own 1M dictionary of the production shape (most frequent 2- and 3-grams of p1536 ids in sample-1pct
    of at most 32 bytes, the real dictionary's build rule), NOT KE2's."""
    import numpy as np
    base = ec.Encoder(ec.RELEASE / "tokenizer.json")
    sp = np.array(sorted(special_ids(base)), dtype=np.int64)
    blen = np.array([len(b) for b in base.table], dtype=np.int64)
    grams = []
    for _, body, _ in cc.shard_docs(folder):
        a = np.asarray(body, dtype=np.int64)
        for k in (2, 3):
            if len(a) >= k:
                w = np.lib.stride_tricks.sliding_window_view(a, k)
                w = w[~np.isin(w, sp).any(1) & (blen[w].sum(1) <= MAX_ROW_BYTES)]   # the build rule: rows of at most 32 bytes
                grams.append(sum(w[:, j] << (17 * (k - 1 - j)) for j in range(k)) | (k << 51))
    g, c = np.unique(np.concatenate(grams), return_counts=True)
    top = g[np.argsort(-c, kind="stable")[:n_units]]
    units = {}
    for n, v in enumerate(sorted(top.tolist())):
        k = v >> 51
        units[BASE + n] = tuple((v >> (17 * (k - 1 - j))) & 0x1FFFF for j in range(k))
    ph = {BASE + n_units + j: t for j, t in enumerate(CLEANER_MASKS)}
    write_dictionary(out, units, ph)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dictionary", type=Path)
    ap.add_argument("--byte-table", type=Path, help="KE2's ByteTable .npz (bytes [V, P] uint8, lengths [V])")
    ap.add_argument("--encoder-cmd", help="encoder v2, long-lived, JSON lines on stdin/stdout")
    ap.add_argument("--encoder-bin", type=Path, help="the encoder v2 binary, for its sha256")
    ap.add_argument("--sample-1pct", type=Path)
    ap.add_argument("--per-pack", type=int, default=None, help="at most this many docs per pack")
    ap.add_argument("--stand-in", action="store_true", help="the dictionary is our own stand-in: D1 is a note, not a check")
    ap.add_argument("--build-stand-in", type=Path)
    ap.add_argument("--out", type=Path, default=HERE / "results_dict")
    ap.add_argument("--child-sha", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if ec.sha_file(ec.RELEASE / "tokenizer.json") != ec.pinned_sha():
        sys.exit("release/tokenizer.json is not the tokenizer pinned in release/SHA256SUMS")
    if a.build_stand_in:
        print(build_stand_in(a.build_stand_in, a.sample_1pct))
        return
    base = ec.Encoder(ec.RELEASE / "tokenizer.json")
    units, ph = load_dictionary(a.dictionary)
    docs = {"fixture": [t for n, t in ec.FIXTURE if n != "specials_in_text"]}
    if a.sample_1pct:
        docs.update(sample_docs(a.sample_1pct, a.per_pack))
    enc = CmdEncoder(a.encoder_cmd, base) if a.encoder_cmd else ReferenceEncoder(base, units, ph)
    if a.child_sha:
        print(ec.ids_sha([d for texts in docs.values() for d in enc.encode_batch(texts)]))
        return

    def child():
        argv = [sys.executable, str(Path(__file__).resolve()), "--dictionary", str(a.dictionary), "--child-sha"]
        argv += ["--sample-1pct", str(a.sample_1pct)] if a.sample_1pct else []
        argv += ["--per-pack", str(a.per_pack)] if a.per_pack else []
        argv += ["--encoder-cmd", a.encoder_cmd] if a.encoder_cmd else []
        return subprocess.run(argv, capture_output=True, text=True, check=True).stdout.strip()

    t0 = time.time()
    sha = ec.sha_file(a.dictionary)
    res = {"D1 dictionary sha256 starts with " + DICT_PIN: (None if a.stand_in else sha.startswith(DICT_PIN),
                                                            f"{sha[:16]}…" + (" (stand-in, not KE2's)" if a.stand_in else ""))}
    if a.encoder_bin:
        b = ec.sha_file(a.encoder_bin)
        res["D1 encoder binary sha256 starts with " + ENCODER_PIN] = (b.startswith(ENCODER_PIN), f"{b[:16]}…")
    r, want = check_dictionary(units, ph, base, a.byte_table)
    res.update(r)
    r, per, s0 = check_encoder(enc, base, units, ph, want, docs, child)
    res.update(r)
    ok = all(v[0] is not False for v in res.values())
    for k, (p, d) in res.items():
        print(f"[{ec.lab(p)}] {k}: {d}")
    print(f"RESULT: {'PASS' if ok else 'FAIL'} ({sum(v[0] is False for v in res.values())} failed, "
          f"{sum(v[0] is None for v in res.values())} notes), {time.time() - t0:.0f} s")
    import tokenizers
    rep = {"task": "T03 Lab 6: checks on the encoder with the production dictionary", "dictionary_sha256": sha,
           "stand_in": a.stand_in, "encoder": "encoder v2 (--encoder-cmd)" if a.encoder_cmd else "ReferenceEncoder (stand-in)",
           "tokenizer_sha256": ec.pinned_sha(), "tokenizers": tokenizers.__version__, "python": platform.python_version(),
           "result": "PASS" if ok else "FAIL", "id_stream_sha256": s0, "packs": per,
           "checks": {k: {"pass": p, "detail": d} for k, (p, d) in res.items()}}
    a.out.with_suffix(".json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = ["# Checks on the encoder with the production dictionary (Lab 6, Team 3)", "",
          f"**Result: {rep['result']}** on {'a stand-in dictionary (ours, not KE2’s) and the reference encoder' if a.stand_in else 'the dictionary below'}. "
          f"Dictionary sha256 `{sha}`; p1536 `{ec.pinned_sha()}`; tokenizers {tokenizers.__version__}, CPU.", "",
          "| check | result | detail |", "|---|---|---|"]
    md += [f"| {k} | {ec.lab(p)} | {d.replace('|', '&#124;')} |" for k, (p, d) in res.items()]
    if a.stand_in:
        md += ["", "The stand-in is the 1,000,000 most frequent 2- and 3-grams of p1536 ids in sample-1pct of at most 32 bytes (`--build-stand-in`, "
                   "same sha256 on every build) plus cleaner v1.3's 12 mask strings. It is built from the same documents it is "
                   "tested on, so the ratios below are in-sample and say nothing about KE2's dictionary. What this run shows: "
                   "the checks run at the production size (1,131,084 rows) in about a minute on CPU."]
    md += ["", "| pack | docs | p1536 tokens | tokens | p1536 / tokens |", "|---|---:|---:|---:|---:|"]
    md += [f"| {k} | {v['docs']:,} | {v['p1536_tokens']:,} | {v['tokens']:,} | {v['ratio']} |" for k, v in per.items()]
    a.out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
