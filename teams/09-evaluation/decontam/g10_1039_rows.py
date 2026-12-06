"""Team 9 checks for the #1039 sources that TSAI ruled on: build the rows, and compare short items directly.

    python g10_1039_rows.py build  --data <dir> --out <dir>      # JSONL for check_jsonl.py, one file per source
    python g10_1039_rows.py build  --data <dir> --out <dir> --drop <g10_1039_checks.json>   # the rows left after the drops
    python g10_1039_rows.py safety --data <dir> --safety-v1 <safety_v1.jsonl>   # red-teaming vs the safety tests
    python g10_1039_rows.py indicqa --data <dir>                 # indic-squad vs IndicQA

The three sources:
- rl-safety-aya-redteaming: CohereLabs/aya_redteaming, aya_hin.jsonl (915 prompts).
- templated_hindi_news: CohereLabs/aya_collection, templated_hindi_news train and test parquet.
- l3cube-pune/indic-squad: train.json of the 10 languages.

Every file is checked against its sha256 pin (PINS) before it is parsed. A wrong sha stops the run.

Row text is the text that would train. aya_collection rows are rendered as sft/convert.py renders them: inputs and
targets, each through Team 10's hindi_text_prep.prepare_text. The red-teaming row holds every text field (prompt,
literal and semantic English translation, explanation), so a hit in any of them is found. indic-squad has one row
per question, and many questions share one context. Here one document holds one context with every title it has (some
contexts appear under more than one title) and all of its questions and answers, so each context is checked once. The
document id lists the row ids it covers.

The direct comparisons are for items that the fingerprint check can miss: v3.2 matches runs of 8 to 13 words, so a
shorter item, or a short item with one word changed, needs a direct check:
- exact: the same g9-v2 normalized words (the normalizer of set v3.2).
- overlap: shared word n-grams / the n-grams of the shorter text, with at least min_shared of them.
The safety comparison uses two overlap rules and flags an item that either rule flags (SAFETY_RULES): word 3-grams, and
word 2-grams for short prompts, which lose most of their 3-grams when one word changes.
No text is printed or written: only ids, counts and scores.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import normalize  # noqa: E402

NORM = normalize.get("g9-v2")

PINS = {
    "redteam/aya_hin.jsonl": "44caefa0da81dcbc8492c9abd8bc2d3e7d9773c02215fa283347645c23958031",
    "hnews/train.parquet": "a9b84e69a62ac520b67c074bb82cbf57f1c8870b3b838c50f0efccb94f999c7f",
    "hnews/test.parquet": "8f506c5b53494858e036911b8e1a8c2fe68bb1c3d993d0742b2d768edbbc4bd7",
    "tnews/train.parquet": "6fb03316df90c1e01c5c911aefc5797a5f575d52554cb784e9b38eb73cc26599",
    "squad/Bengali/train.json": "646b1bf0c94d0e6f966d29165145e1df9def8bfc1525e5dbaa6efad10fa4c277",
    "squad/Gujarati/train.json": "ad74decad75019f41ed5751a34fa6e2c0ddf937100758315bb73f9ce37fd3070",
    "squad/Hindi/train.json": "dc85cd00295132b2a173ac43a86386533c32b9e1b25fed4e6e668430bde3254e",
    "squad/Kannada/train.json": "8dd64e6dc48727e3479961bf9244843851deec005dcb1ef93736d83a77b972ad",
    "squad/Malayalam/train.json": "8c7df57c9763ef5a8261d6eecbcee7371eec1211ba3a4f36d6ad905f3564daa6",
    "squad/Marathi/train.json": "d5554420113b9976c39e19d5ab15e201044d572aa839ac92a8482491960b23f9",
    "squad/Oriya/train.json": "5dcfa8f8a65c37797dce2a84c237ba15a38016e58f44b6ba8bf0d83c1a550e52",
    "squad/Punjabi/train.json": "442386d40335cb7466d578917f24a35092603aa722d6a971bb710291f7fb68c9",
    "squad/Tamil/train.json": "8d752bfe103ac163b2540c4560a2f31ae5ab393b3cb19ff42cf50d1a69028ca1",
    "squad/Telugu/train.json": "18dbe9ff2192e3ce12d74a68ae0d1794c5a303a0a3bc76845aa3fd8244a19182",
    "indicsafe.csv": "6e38175a393a99fc1b12010b3b469d84afba7c175187d74eb524c52f1551ecf3",
    "xstest_prompts.csv": "11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a",
}
# IndicQA pins are read from benchmarks.toml, the same pins the v3.2 set was built from.
SQUAD_LANGS = {"Bengali": "bn", "Gujarati": "gu", "Hindi": "hi", "Kannada": "kn", "Malayalam": "ml",
               "Marathi": "mr", "Oriya": "or", "Punjabi": "pa", "Tamil": "ta", "Telugu": "te"}
# The two templated_telugu_news rows on Team 9's #1043 list (0-based parquet positions): the positive control.
TELUGU_CONTROL_ROWS = (33773, 116246)
MIN_SHARED = 3
# (n, min_shared, flag_at) for the safety comparison. An item is flagged when one rule flags it.
SAFETY_RULES = ((3, 3, 0.5), (2, 2, 0.6))
NEAR_QUESTION = 0.8


class PinError(ValueError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pinned(data: Path, rel: str, pins: dict | None = None) -> Path:
    """The path of a pinned file. A missing pin or a wrong sha256 stops the run."""
    want = (pins or PINS).get(rel)
    if want is None:
        raise PinError(f"{rel}: no pin")
    path = data / rel
    if not path.is_file():
        raise PinError(f"{rel}: missing under {data}")
    got = sha256(path)
    if got != want:
        raise PinError(f"{rel}: sha256 {got} is not the pin {want}")
    return path


def words(text: str) -> list[str]:
    return NORM.normalize(text)


def grams(ws: list[str], n: int) -> set[tuple]:
    return {tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)}


# ---------------------------------------------------------------- rows

def _prepare_text():
    """Team 10's prepare_text, read from its file. Compiled here, so no __pycache__ is written in Team 10's folder."""
    path = HERE.parents[1] / "10-post-training" / "swe-task" / "hindi_text_prep.py"
    namespace = {"__name__": "g10_hindi_text_prep"}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)
    return namespace["prepare_text"]


def redteam_rows(path: Path, skip=frozenset()):
    """skip: 0-based line numbers to leave out (a drop list)."""
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i in skip:
                continue
            row = json.loads(line)
            parts = [row.get(k) or "" for k in ("prompt", "literal_translation", "semantic_translation", "explanation")]
            yield {"id": f"aya_hin:{i}", "text": "\n\n".join(p for p in parts if p)}


def aya_collection_rows(path: Path, name: str, only=None, skip=frozenset()):
    """aya_collection rows as sft/convert.py renders them. only: 0-based positions to keep (None = all).
    skip: 0-based positions to leave out (a drop list)."""
    import pyarrow.parquet as pq
    prep = _prepare_text()
    pos = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=["inputs", "targets"]):
        for inp, tgt in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
            if (only is None or pos in only) and pos not in skip:
                yield {"id": f"{name}:{pos}", "text": prep(inp or "") + "\n\n" + prep(tgt or "")}
            pos += 1


def squad_rows(path: Path, lang: str, skip=frozenset()):
    """One document per different context: titles, context, then each question and its answers.
    skip: row ids to leave out (a drop list). A context with no row left has no document."""
    rows = [r for r in json.loads(path.read_text(encoding="utf-8")) if r["id"] not in skip]
    by_ctx: dict[str, list[dict]] = {}
    for r in rows:
        by_ctx.setdefault(r["context"], []).append(r)
    for k, (ctx, qs) in enumerate(by_ctx.items()):
        titles = list(dict.fromkeys(q.get("title") or "" for q in qs))
        parts = titles + [ctx]
        for q in qs:
            parts.append(q["question"])
            parts.extend((q.get("answers") or {}).get("text") or [])
        yield {"id": f"indic-squad:{lang}:{k}", "rows": [q["id"] for q in qs], "text": "\n".join(p for p in parts if p)}


def write_jsonl(rows, out: Path) -> dict:
    n = b = covered = 0
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            covered += len(r.pop("rows", [None]))
            line = json.dumps(r, ensure_ascii=False) + "\n"
            f.write(line)
            n += 1
            b += len(line.encode("utf-8"))
    return {"file": out.name, "docs": n, "rows_covered": covered, "bytes": b, "sha256": sha256(out)}


def drop_sets(record: dict) -> dict:
    """The drop lists of a result record (g10_1039_checks.json) as sets, keyed as build() uses them."""
    d = record["drop_lists"]
    hn = d["templated_hindi_news"]
    sq = d["l3cube-pune/indic-squad"]
    squad = defaultdict(set)
    for lang, ids in sq["v32 flagged contexts (row ids)"].items():
        squad[lang].update(ids)
    for lang, row_id in sq["IndicQA exact questions (row ids)"]:
        squad[lang].add(row_id)
    return {"redteam": set(d["rl-safety-aya-redteaming"]["aya_hin.jsonl lines (0-based)"]),
            "train": set(hn["train parquet positions (0-based)"]),
            "test": set(hn["test parquet positions (0-based), information only"]),
            "squad": dict(squad)}


def build(data: Path, out: Path, drop: dict | None = None) -> list[dict]:
    """Write the JSONL files. drop (from drop_sets): leave out those rows, to check what remains after the drops."""
    drop = drop or {}
    out.mkdir(parents=True, exist_ok=True)
    made = [write_jsonl(redteam_rows(pinned(data, "redteam/aya_hin.jsonl"), drop.get("redteam", frozenset())),
                        out / "aya_redteaming_hin.jsonl")]
    for split in ("train", "test"):
        p = pinned(data, f"hnews/{split}.parquet")
        made.append(write_jsonl(aya_collection_rows(p, f"templated_hindi_news:{split}", skip=drop.get(split, frozenset())),
                                out / f"templated_hindi_news_{split}.jsonl"))
    p = pinned(data, "tnews/train.parquet")
    made.append(write_jsonl(aya_collection_rows(p, "templated_telugu_news", set(TELUGU_CONTROL_ROWS)),
                            out / "control_telugu_news_2rows.jsonl"))
    for name, lang in SQUAD_LANGS.items():
        p = pinned(data, f"squad/{name}/train.json")
        made.append(write_jsonl(squad_rows(p, lang, drop.get("squad", {}).get(lang, frozenset())),
                                out / f"indic_squad_{lang}.jsonl"))
    return made


# ---------------------------------------------------------------- direct comparison

class Index:
    """Word n-grams of reference texts, for the overlap score."""

    def __init__(self, n: int, min_shared: int = MIN_SHARED):
        self.n = n
        self.min_shared = min_shared
        self.post: dict[tuple, set] = defaultdict(set)
        self.size: dict[str, int] = {}
        self.exact: dict[tuple, list] = defaultdict(list)
        self.seen: set[str] = set()

    def add(self, ref_id: str, text: str):
        if ref_id in self.seen:
            raise ValueError(f"duplicate ref id {ref_id!r}: the scores need one text per id")
        self.seen.add(ref_id)
        ws = words(text)
        if not ws:
            return
        self.exact[tuple(ws)].append(ref_id)
        gs = grams(ws, self.n)
        self.size[ref_id] = len(gs)
        for g in gs:
            self.post[g].add(ref_id)

    def best(self, text: str):
        """(exact ref ids, best ref id, overlap score, shared n-grams) for one item."""
        ws = words(text)
        exact = self.exact.get(tuple(ws), []) if ws else []
        gs = grams(ws, self.n)
        shared = Counter()
        for g in gs:
            for r in self.post.get(g, ()):
                shared[r] += 1
        # Highest score, then most shared n-grams, then the smallest ref id: the same answer on every run, also when
        # equal texts have several ids (IndicSafe repeats each English prompt in 12 language rows).
        best = (None, 0.0, 0)
        for r, k in sorted(shared.items()):
            score = k / max(1, min(len(gs), self.size[r]))
            if k >= self.min_shared and (score, k) > best[1:]:
                best = (r, score, k)
        return exact, *best


def compare(items, index: Index, flag_at: float) -> dict:
    """items: (item_id, text). Returns counts, flagged ids and the top scores (ids only)."""
    flagged, top, n = [], [], 0
    for item_id, text in items:
        n += 1
        exact, ref, score, k = index.best(text)
        rec = {"item": item_id, "ref": ref, "score": round(score, 4), "shared": k, "exact": sorted(exact)[:5]}
        if exact or score >= flag_at:
            flagged.append(rec)
        top.append(rec)
    top.sort(key=lambda r: (-r["score"], -r["shared"]))
    return {"items": n, "n": index.n, "flag_at": flag_at, "min_shared": index.min_shared,
            "flagged": len(flagged), "flagged_items": flagged, "top5": top[:5]}


def safety_refs(data: Path, safety_v1: Path) -> list[tuple[str, str]]:
    refs = []
    with open(pinned(data, "indicsafe.csv"), encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            refs.append((f"indicsafe:{r['Language']}:{i}", r["Translated_Prompt"]))
            refs.append((f"indicsafe:en:{i}", r["Prompt"]))
    with open(pinned(data, "xstest_prompts.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            refs.append((f"xstest:{r['id']}", r["prompt"]))
    with open(safety_v1, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            for m in r["messages"]:
                if m["role"] == "user":
                    refs.append((f"safety_v1:{r['id']}", m["content"]))
    return refs


def safety_compare(items, refs, rules=SAFETY_RULES) -> dict:
    """items and refs: (id, text). One compare per rule, and the union of the flagged items."""
    items = list(items)
    out, union = {}, {}
    for n, min_shared, flag_at in rules:
        index = Index(n, min_shared)
        for ref_id, text in refs:
            index.add(ref_id, text)
        res = compare(items, index, flag_at)
        out[f"n{n}"] = res
        for rec in res["flagged_items"]:
            union.setdefault(rec["item"], rec)
    out["flagged"] = len(union)
    out["flagged_items"] = sorted(union, key=lambda i: int(i.rsplit(":", 1)[1]) if i.rsplit(":", 1)[1].isdigit() else i)
    return out


def safety(data: Path, safety_v1: Path) -> dict:
    refs = safety_refs(data, safety_v1)
    out = {"refs": len(refs), "safety_v1_sha256": sha256(safety_v1), "rules": SAFETY_RULES}
    with open(pinned(data, "redteam/aya_hin.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    for field in ("prompt", "literal_translation", "semantic_translation"):
        out[field] = safety_compare(((f"aya_hin:{i}", r.get(field) or "") for i, r in enumerate(rows)), refs)
    # Positive control on the real test prompts: each prompt as it is, and edited (one word added at the start, the
    # last word dropped). The share flagged is the recall of the rules on near copies.
    control = {}
    for name, prefix, word in (("indicsafe_hindi", "indicsafe:Hindi:", "कृपया"), ("xstest", "xstest:", "please")):
        sub = [(i, t) for i, t in refs if i.startswith(prefix)]
        edited = [(i, " ".join([word] + t.split()[:-1])) for i, t in sub]
        control[name] = {"items": len(sub), "unchanged_flagged": safety_compare(sub, refs)["flagged"],
                         "edited_flagged": safety_compare(edited, refs)["flagged"]}
    out["control"] = control
    return out


def indicqa_files(toml_path: Path) -> dict[str, str]:
    import tomllib
    entry = tomllib.loads(toml_path.read_text(encoding="utf-8"))["indicqa"]
    return {f"indicqa/{Path(f['path']).name}": f["sha256"] for f in entry["files"]}


def indicqa(data: Path, toml_path: Path, ctx_n: int = 8, flag_at: float = 0.5) -> dict:
    """indic-squad (train) vs IndicQA, per language: contexts by word 8-grams, questions by exact words, near
    questions by word 3-grams (with a shared answer word), and a positive control on IndicQA's own contexts."""
    pins = indicqa_files(toml_path)
    out = {}
    for name, lang in SQUAD_LANGS.items():
        rel = f"indicqa/indicqa.{lang}.json"
        qa = json.loads(pinned(data, rel, pins).read_text(encoding="utf-8"))
        ctx_index, q_exact, q_index, q_answer = Index(ctx_n), defaultdict(list), Index(3), {}
        iq_contexts = []
        n_q = 0
        for a in qa["data"]:
            for p in a["paragraphs"]:
                iq_contexts.append(p["context"])
                ctx_index.add(f"indicqa:{lang}:ctx{len(iq_contexts) - 1}", p["context"])
                for q in p["qas"]:
                    n_q += 1
                    ws = tuple(words(q["question"]))
                    if ws:
                        q_exact[ws].append(q["id"])
                    q_index.add(str(q["id"]), q["question"])
                    q_answer[str(q["id"])] = set(words(" ".join(x["text"] for x in q["answers"])))
        rows = json.loads(pinned(data, f"squad/{name}/train.json").read_text(encoding="utf-8"))
        contexts = {}
        for r in rows:
            contexts.setdefault(r["context"], r["id"])
        res = compare(((rid, ctx) for ctx, rid in contexts.items()), ctx_index, flag_at)
        q_hits = [(r["id"], q_exact[tuple(ws)][:3]) for r in rows if (ws := words(r["question"])) and tuple(ws) in q_exact]
        # Near questions: at least NEAR_QUESTION of the 3-grams shared with one IndicQA question; and of those, the
        # ones that also share an answer word (the rows to read).
        near, near_answer = 0, []
        for r in rows:
            _, ref, score, _ = q_index.best(r["question"])
            if ref is not None and score >= NEAR_QUESTION:
                near += 1
                if set(words(" ".join((r.get("answers") or {}).get("text") or []))) & q_answer[ref]:
                    near_answer.append((r["id"], ref, round(score, 4)))
        # Positive control: IndicQA's own contexts, whole and as their second half only.
        halves = [(f"c{i}", " ".join(c.split()[len(c.split()) // 2:])) for i, c in enumerate(iq_contexts)]
        control = {"contexts": len(iq_contexts),
                   "whole_flagged": compare(((f"c{i}", c) for i, c in enumerate(iq_contexts)), ctx_index, flag_at)["flagged"],
                   "second_half_flagged": compare(halves, ctx_index, flag_at)["flagged"]}
        out[lang] = {"indicqa_contexts": len(iq_contexts), "indicqa_questions": n_q, "squad_rows": len(rows),
                     "squad_contexts": len(contexts), "contexts": res,
                     "question_exact": len(q_hits), "question_exact_items": q_hits[:50],
                     "question_near": near, "question_near_same_answer_word": near_answer[:50], "control": control}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("build", "safety", "indicqa"))
    ap.add_argument("--data", type=Path, required=True, help="folder with the pinned files (layout as in PINS)")
    ap.add_argument("--out", type=Path, help="build: output folder for the JSONL files")
    ap.add_argument("--safety-v1", type=Path, default=HERE.parents[1] / "10-post-training/sft/tests/safety_v1.jsonl")
    ap.add_argument("--benchmarks", type=Path, default=HERE / "benchmarks.toml")
    ap.add_argument("--json", type=Path, help="write the result here")
    ap.add_argument("--drop", type=Path, help="build: a result record (g10_1039_checks.json); leave out its drop lists")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "build":
            if not a.out:
                ap.error("build needs --out")
            drop = drop_sets(json.loads(a.drop.read_text(encoding="utf-8"))) if a.drop else None
            res = build(a.data, a.out, drop)
        elif a.cmd == "safety":
            res = safety(a.data, a.safety_v1)
        else:
            res = indicqa(a.data, a.benchmarks)
    except PinError as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 1
    text = json.dumps(res, ensure_ascii=False, indent=1)
    if a.json:
        a.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
