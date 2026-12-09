"""Length-bucketed SFT slice of the firewalled OCR-2 pack for a 2,048-token Team 5 model, in two forms of the same rows.

    python capstone/sft_slice_v1.py --packs <shard-00000>/pack.firewalled.jsonl ... --tokenizer tokenizer.json \
        --byte-table raw_table_P32.npz --max-tokens 2048 --out DIR                      (LEGACY route)
    python capstone/sft_slice_v1.py --packs ... --dictionary-dir D --encoder E --expect-dictionary-sha S --expect-encoder-sha S2 \
        --firewall-record R --max-tokens 2048 --out DIR                                (NATIVE route: rows are sft-record-v1 records)

Input: firewalled OCR-2 pack shards (`sft/eval_firewall.py apply` output; the training pack TSAI stores from the pack
job). Each file's sha256 must equal the measured value in `sft/results/ocr2_eval_firewall_v1.json` (`applied_locally`),
so only shards whose firewalled bytes were measured (0-3) are accepted, and any other file is refused before it is read.

For each row (pack fields `id`, `text`, `train_spans`, `input_ids`, `loss_mask`, `effort`):
* length first, from the raw line (count of ids, no JSON parse): rows over --max-tokens are counted and dropped, never
  cut. Only rows that fit are parsed (about one in five), which is what keeps a 600 MB shard to seconds;
* the row is re-tokenised with the run's tokenizer and KE2 table (`sft_rows.Retok`): the ids and the mask must equal
  the pack's, else the row is dropped as `retok_mismatch` (a different tokenizer or table shows up here, not in training);
* A4 form: the assistant's reasoning block (`<|think|>` ... `<|/think|>` and the newline after it) is deleted, the rest of
  the text is unchanged (a deletion of admitted text, the E9 A4 rule), the mask is rebuilt by `convert.train_spans`. A row
  with no reasoning block or no code fence after it is dropped from BOTH forms, so the two arms train on the same rows;
* split: dev if sha256("g10-q3-dev-v1" NUL statement)[0] % 20 == 0, where statement = the user turn's text. The system
  turn is left out because it names the effort tier, which differs between completions of one problem; so every
  completion of a problem lands on the same side. Near-duplicate statements across problems are not clustered here
  (the pack's own held-out split is separate and is not read);
* bucket: (0, 512], (512, 1024], (1024, max] by the A2 row's token count. Nothing is resampled: the slice keeps the
  pack's own length mix inside the limit and reports it per bucket.

Writes `a2_train.jsonl` (full reasoning traces), `a4_train.jsonl` (same rows, reasoning deleted), `dev.jsonl` (A2 form,
split "eval", at most --dev-rows, chosen by digest order) and `slice.json` (counts, tokens, buckets, sha256; no row text).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAM10 = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TEAM10 / "sft"))
FIREWALL_RECORD = TEAM10 / "sft" / "results" / "ocr2_eval_firewall_v1.json"
DEV_SALT = b"g10-q3-dev-v1\0"
BUCKETS = (512, 1024)
ROLES = ("train", "eval")        # the roles a receipt can bind a file to
SLICE_BATCH_ROWS = 64          # rows per encoder call (one call per batch and form: a2, then a4)
# This route is a bounded pilot: it holds the accepted rows of both forms in memory to sort them and writes each file once. A larger source is
# prepared as shards with an index and a bounded shuffle, which this capstone does not wire; the gate says so instead of growing without bound.
MAX_SLICE_ROWS = 100_000
from sft_limits import MAX_FILE_BYTES, MAX_RECORD_BYTES, MAX_RETAINED_TOKENS, SHARD_ROUTE, stream_sha256  # noqa: E402  (bytes and tokens bound the pilot as rows do)


def expected_pack_hashes(record: Path = FIREWALL_RECORD) -> dict[str, str]:
    """sha256 -> shard id for every firewalled shard whose bytes were measured."""
    d = json.loads(record.read_text(encoding="utf-8"))
    return {v["firewalled_pack_sha256"]: k for k, v in d["applied_locally"].items()}


def sha256_file(path: Path) -> str:
    return stream_sha256(path)


def n_ids_raw(line: str) -> int:
    """Number of input ids from the raw JSON line without parsing it (ids are ints: commas + 1)."""
    a = line.index('"input_ids": [') + 14
    b = line.index("]", a)
    return 0 if b == a else line.count(",", a, b) + 1


def bucket_of(n: int) -> str:
    lo = 0
    for hi in BUCKETS:
        if n <= hi:
            return f"{lo + 1}-{hi}"
        lo = hi
    return f"{lo + 1}-max"


def user_turn(text: str, T: dict) -> str:
    head = T["im_start"] + "user\n"
    a = text.index(head) + len(head)
    return text[a: text.index(T["im_end"], a)]


def dev_digest(statement: str) -> bytes:
    return hashlib.sha256(DEV_SALT + statement.encode("utf-8")).digest()


def strip_reasoning(text: str, T: dict) -> str | None:
    """Delete the first <|think|> ... <|/think|> block (and one newline after it); None if absent or no code after."""
    a, b = text.find(T["think"]), text.find(T["think_end"])
    if a < 0 or b < a:
        return None
    end = b + len(T["think_end"])
    if text[end:end + 1] == "\n":
        end += 1
    new = text[:a] + text[end:]
    return new if "```" in new[a:] else None


def route_fields(retok) -> dict:
    """The route of a slice: legacy (tokenizer file and KE2 table) or native (the codec's dictionary and encoder pins)."""
    if getattr(retok, "route", None) == "native":
        prov = retok.codec.provenance
        return {"route": "native", "codec": {k: prov[k] for k in ("dictionary_sha256", "encoder_sha256")}}
    return {"route": "legacy-tokenizer"}


def build(packs: list[Path], tokenizer: Path | None, table: Path | None, max_tokens: int, out: Path, dev_rows: int = 256,
          check_hashes: bool = True, record: Path = FIREWALL_RECORD, retok=None) -> dict:
    """`retok` is a row maker with `.row(r)`: the legacy `sft_rows.Retok(tokenizer, table)` when None, or `sft_rows.NativeRetok(codec)`."""
    import sft_rows  # noqa: PLC0415
    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    known = expected_pack_hashes(record) if check_hashes else {}
    inputs = []
    for p in packs:
        h = sha256_file(p)
        if check_hashes and h not in known:
            raise ValueError(f"{p.name}: sha256 {h} is not a measured firewalled shard in {record.name}")
        if p.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(f"{p.name}: {p.stat().st_size} bytes is over the {MAX_FILE_BYTES}-byte limit of this bounded pilot; {SHARD_ROUTE}")
        inputs.append({"file": p.name, "shard": known.get(h), "sha256": h, "bytes": p.stat().st_size})
    t_hash = time.perf_counter() - t0
    rt = retok if retok is not None else sft_rows.Retok(tokenizer, table)
    T = rt.convert.render.T
    stats: dict[str, int] = {}
    train, dev = [], []
    retained = [0]

    def count(key: str) -> None:
        stats[key] = stats.get(key, 0) + 1

    def flush(batch: list[dict]) -> None:
        """The a2 form of every row of the batch with one encoder call, then the a4 form of the survivors with one more."""
        survivors = []
        for r, (row, why) in zip(batch, rt.rows(batch)):
            if row is None or row["input_ids"] != r["input_ids"] or row["loss_mask"] != r["loss_mask"]:
                count("retok_mismatch" if row is not None else why)
                continue
            short = strip_reasoning(r["text"], T)
            if short is None:
                count("no_reasoning_block_or_code")
                continue
            survivors.append((r, row, short))
        a4s = rt.rows([{"id": r["id"], "text": short, "train_spans": rt.convert.train_spans(short)} for r, _, short in survivors])
        for (r, row, short), (a4, why4) in zip(survivors, a4s):
            if a4 is None:
                count("a4_" + why4)
                continue
            d = dev_digest(user_turn(r["text"], T))
            rec = {"a2": row, "a4": a4, "digest": d.hex(), "effort": r.get("effort"), "bucket": bucket_of(row["n_tokens"])}
            (dev if d[0] % 20 == 0 else train).append(rec)
            retained[0] += row["n_tokens"] + a4["n_tokens"]
            if retained[0] > MAX_RETAINED_TOKENS:
                raise ValueError(f"more than {MAX_RETAINED_TOKENS} retained tokens: this slice route holds the accepted rows of both forms in memory; "
                                 + SHARD_ROUTE)
            if len(train) + len(dev) > MAX_SLICE_ROWS:
                raise ValueError(f"more than {MAX_SLICE_ROWS} accepted rows: this slice route is a bounded pilot (it sorts the accepted rows in memory); "
                                 "a larger source needs shard files with an index and a bounded shuffle")

    pending: list[dict] = []
    for p in packs:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                count("rows_read")
                if n_ids_raw(line) > max_tokens:
                    count("over_max_tokens")
                    continue
                pending.append(json.loads(line))
                if len(pending) >= SLICE_BATCH_ROWS:
                    flush(pending)
                    pending = []
    if pending:
        flush(pending)
    t_scan = time.perf_counter() - t0 - t_hash
    train.sort(key=lambda x: x["a2"]["id"])
    dev.sort(key=lambda x: x["digest"])
    dev_dropped = max(0, len(dev) - dev_rows)
    dev = dev[:dev_rows]

    def write(name: str, rows: list[dict], form: str, split: str) -> dict:
        h, size = hashlib.sha256(), 0
        with open(out / name, "wb") as fh:                       # streamed row by row: no joined copy of the whole file
            for x in rows:
                b = (json.dumps({**x[form], "split": split}) + "\n").encode("utf-8")
                fh.write(b)
                h.update(b)
                size += len(b)
        return {"split": split, "rows": len(rows), "bytes": size, "sha256": h.hexdigest(),
                "tokens": sum(x[form]["n_tokens"] for x in rows), "trained_tokens": sum(x[form]["n_trained"] for x in rows)}

    files = {"a2_train.jsonl": write("a2_train.jsonl", train, "a2", "train"),
             "a4_train.jsonl": write("a4_train.jsonl", train, "a4", "train"),
             "dev.jsonl": write("dev.jsonl", dev, "a2", "eval")}

    def by(rows, key):
        c: dict[str, int] = {}
        for x in rows:
            c[str(x[key])] = c.get(str(x[key]), 0) + 1
        return dict(sorted(c.items()))

    def tok_q(rows, form):
        v = sorted(x[form]["n_tokens"] for x in rows)
        return [v[int(q * (len(v) - 1))] for q in (0.5, 0.9, 0.99)] if v else []

    summary = {"schema": "g10-sft-slice/1", "max_tokens": max_tokens, "inputs": inputs, "stats": stats,
               "train_rows": len(train), "dev_rows": len(dev), "dev_rows_not_used": dev_dropped,
               "train_buckets": by(train, "bucket"), "dev_buckets": by(dev, "bucket"), "train_effort": by(train, "effort"),
               "tokens_p50_p90_p99": {"a2": tok_q(train, "a2"), "a4": tok_q(train, "a4")}, "files": files,
               "tokenizer_sha256": sha256_file(tokenizer) if tokenizer else None, **route_fields(retok),
               "firewall_record_sha256": sha256_file(record) if check_hashes else None,
               "seconds": {"hash_inputs": round(t_hash, 1), "scan": round(t_scan, 1),
                           "total": round(time.perf_counter() - t0, 1)}}
    (out / "slice.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def write_native_receipt(files: dict, codec: dict, max_tokens: int, out: Path) -> dict:
    """The receipt of native rows that did not come from the OCR2 slice: any validated sft-record-v1 files (chat, selected-turn, Indic, math, tool-call
    data), keyed by split name ({"train": path, "eval": path}). Every row is validated against the pinned codec (`codec`: dictionary_sha256 and
    encoder_sha256), must have a trained assistant turn and fit `max_tokens` (a row over it is a refusal naming the counts, never a silent crop or
    drop). The receipt binds each file by sha256 and reports kept rows, rejected rows and trained targets per source (the record's `set`), which is
    what sft_g5.py's `--slice-receipt` checks. The OCR2 A2/A4 comparison above stays its own named experiment."""
    import native_route  # noqa: PLC0415
    nc = native_route.native_codec_module()
    expect = dict(codec)
    sources: dict = {}
    entries: dict = {}
    rejected: dict = {}
    retained = 0
    for role in files:
        if role not in ROLES:
            raise ValueError(f"role {role!r} must be one of {ROLES}: the receipt binds each file to the role it is prepared for")
    names = [Path(p).name for p in files.values()]
    if len(set(names)) != len(names):
        raise ValueError(f"ambiguous basenames {names}: the receipt names files by basename, so two roles cannot share one")
    digests = {role: stream_sha256(p) for role, p in files.items()}
    if len(set(digests.values())) != len(digests):
        raise ValueError("the same content is given for both roles: a file cannot be the training and the evaluation population")
    for split, path in files.items():
        path = Path(path)
        n, tokens, targets = 0, 0, 0
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            raise ValueError(f"{path.name}: {size} bytes is over the {MAX_FILE_BYTES}-byte limit of this bounded pilot; {SHARD_ROUTE}")
        digest, nbytes = hashlib.sha256(), 0
        with open(path, "rb") as fh:                              # one pass: the rows are validated and the file hashed as they stream by
            for raw in fh:
                digest.update(raw)
                nbytes += len(raw)
                if not raw.strip():
                    continue
                if len(raw) > MAX_RECORD_BYTES:
                    raise ValueError(f"{path.name}: a record of {len(raw)} bytes is over the {MAX_RECORD_BYTES}-byte record limit")
                r = json.loads(raw)
                src = str(r.get("set") or str(r.get("id", "")).split("/")[0])
                cell = sources.setdefault(src, {}).setdefault(split, {"kept": 0, "rejected": 0, "targets": 0})
                try:
                    nc.validate_record(r, expect_codec=expect)
                except ValueError as exc:
                    raise ValueError(f"{path.name}: row {r.get('id')}: {exc}") from None
                if not any(t["train"] for t in r["turns"]):
                    raise ValueError(f"{path.name}: row {r.get('id')}: no trained assistant turn, so no supervised target")
                if len(r["input_ids"]) > max_tokens:
                    cell["rejected"] += 1
                    rejected[src] = rejected.get(src, 0) + 1
                    continue
                cell["kept"] += 1
                cell["targets"] += int(sum(r["loss_mask"]))
                n += 1
                tokens += len(r["input_ids"])
                targets += int(sum(r["loss_mask"]))
                retained += len(r["input_ids"])
                if retained > MAX_RETAINED_TOKENS:
                    raise ValueError(f"more than {MAX_RETAINED_TOKENS} retained tokens: the consumer holds every row in memory; {SHARD_ROUTE}")
        entries[path.name] = {"split": split, "rows": n, "bytes": nbytes, "sha256": digest.hexdigest(), "tokens": tokens, "trained_tokens": targets}
    if rejected:
        raise ValueError(f"rows exceed max_tokens {max_tokens} (rejected rows by source: {rejected}): re-render them with a larger profile or "
                         "remove them; a row is never cropped")
    rec = {"schema": "g10-sft-slice/1", "kind": "native-files", "route": "native", "codec": expect, "max_tokens": max_tokens,
           "roles": {role: Path(p).name for role, p in files.items()}, "files": entries, "sources": sources, "firewall_record_sha256": None}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def main_native_files(argv) -> int:
    p = argparse.ArgumentParser(prog="sft_slice_v1.py native-files", description="receipt for native sft-record-v1 files of any source (not the OCR2 slice)")
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--eval", type=Path, required=True)
    p.add_argument("--expect-dictionary-sha", required=True)
    p.add_argument("--expect-encoder-sha", required=True)
    p.add_argument("--max-tokens", type=int, required=True)
    p.add_argument("--out", type=Path, required=True, help="the slice.json that sft_g5.py --slice-receipt takes")
    a = p.parse_args(argv)
    try:
        rec = write_native_receipt({"train": a.train, "eval": a.eval}, {"dictionary_sha256": a.expect_dictionary_sha, "encoder_sha256": a.expect_encoder_sha},
                                   a.max_tokens, a.out)
    except ValueError as exc:
        p.error(str(exc))
    print(json.dumps({"files": {k: {x: v[x] for x in ("rows", "trained_tokens")} for k, v in rec["files"].items()}, "sources": rec["sources"]}))
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "native-files":
        return main_native_files(argv[1:])
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--packs", type=Path, nargs="+", required=True)
    p.add_argument("--tokenizer", type=Path, help="LEGACY route: tokenizer.json (with --byte-table)")
    p.add_argument("--byte-table", type=Path, help="LEGACY route: the KE2 raw table")
    for flag in ("dictionary-dir", "encoder", "expect-dictionary-sha", "expect-encoder-sha"):
        p.add_argument(f"--{flag}", help="NATIVE route: the final dictionary folder, its encoder, and their pinned sha256 (all four)")
    p.add_argument("--firewall-record", type=Path, default=FIREWALL_RECORD,
                   help="the firewall record listing the measured shards (a native pack needs the record written for ITS firewalled bytes)")
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--dev-rows", type=int, default=256)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    native = [a.dictionary_dir, a.encoder, a.expect_dictionary_sha, a.expect_encoder_sha]
    if any(native) and not all(native):
        p.error("the native route needs --dictionary-dir, --encoder, --expect-dictionary-sha and --expect-encoder-sha together")
    if any(native) == bool(a.tokenizer or a.byte_table):
        p.error("give one route: the native flags, or the legacy --tokenizer and --byte-table")
    retok = None
    if any(native):
        import native_route  # noqa: PLC0415
        import sft_rows  # noqa: PLC0415
        try:
            retok = sft_rows.NativeRetok(native_route.open_codec({"dictionary_dir": a.dictionary_dir, "encoder": a.encoder,
                                                                   "dictionary_sha256": a.expect_dictionary_sha, "encoder_sha256": a.expect_encoder_sha}))
        except (native_route.NativeRouteError, RuntimeError, OSError) as exc:
            p.error(f"native route refused: {exc}")
    elif not (a.tokenizer and a.byte_table):
        p.error("the legacy route needs both --tokenizer and --byte-table")
    s = build(a.packs, a.tokenizer, a.byte_table, a.max_tokens, a.out, a.dev_rows, record=a.firewall_record, retok=retok)
    print(json.dumps({k: s[k] for k in ("train_rows", "dev_rows", "stats", "train_buckets", "seconds")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
