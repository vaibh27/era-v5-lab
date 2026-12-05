"""Per-document drop list for the mixture loader: documents named by a dedup remove list are left out of the doc
tables at start-up, so the doc orders, supplies, shares, caps and batches are computed without them.

Input: Team 1's `drop_list.csv` from `global_dedup.py` (#1298, teams/01-data-a/dedup/README_global_dedup.md), or
the older `remove_list.csv` from `dedup.py`; both start with pack_id, split, part, row_in_part, doc_id. The other
columns are ignored, except `reason` (H1 / H2 / licence), counted for the log. A row names a document by
(pack_id, split, part, doc_id). `row_in_part` does not locate the document: it counts rows of the cleaned part,
while a shard's docs.parquet `input_row` counts rows of the final part (after F2), so the two differ. It only counts
copies: the number of distinct row_in_part values of one (pack, split, part, doc_id) is how many copies the list
removes (a repeated line counts once).

Shards: each shard's `docs.parquet` (shard_format_v1.md; manifest `sample_metadata_uri`, else
`<shard_id>.docs.parquet`) gives per document, in shard order, `doc_id` and `input_part` (`<split>/<part>`, the
same split and part the remove list names). Team 1's doc_id is sha256(original text)[:16]
(dedup_design_v1.md), so documents of one part with one doc_id are copies of one text: when a part holds d copies
and the list names r of them, the first min(r, d) in shard order are dropped and the rest are kept (`copies_kept`;
which copies go does not change the text read). r > d leaves r - d rows `unmatched`. The one case this gets wrong is
two different texts with the same 64-bit id in one part (a hash collision).

Rows that cannot be in this run are counted, not matched: a pack with no shard in the run (`not_in_shards`; one
list covers every pack) or another split than the run's (`other_split`; pipeline split `train` is shard split
`train`, `heldout` is `validation`). Rows of the run's packs and split that match no document are `unmatched`: an
error by default (`unmatched: warn` to allow). A pack left with no document is an error.

The sha256 of the kept-document masks of the packs that lose documents goes into the loader's config
fingerprint, so a resume with another drop list is refused; a list that drops nothing changes nothing.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from dataio.mixture.shards import DocTable, _sha256_file, cache_key, load_cached, mapped

DROP_KEYS = {"file", "unmatched"}
UNMATCHED = ("error", "warn")
NEED = ("pack_id", "split", "part", "doc_id")
PIPELINE_SPLIT = {"train": "train", "validation": "heldout"}   # shard split -> remove list / input_part split


def read_drop_list(path: Path) -> tuple:
    """({pack_id: {split: {part: {doc_id: copies}}}}, {"name", "sha256", "rows", "rows_by_reason"}) from a
    drop_list.csv (global_dedup.py, #1298) or a remove_list.csv (dedup.py), UTF-8 as Team 1 writes it. copies is
    the number of distinct row_in_part values listed for that document (each line once, without the column). `rows`
    and rows_by_reason (the `reason` column: H1 exact, H2 near, licence; None without the column) count every line
    of the whole list, a repeated line too."""
    path = Path(path)
    out: dict = {}
    rows, reasons = 0, Counter()
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in NEED if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: drop list needs columns {list(NEED)}; missing {missing}")
        has_reason, has_row = "reason" in reader.fieldnames, "row_in_part" in reader.fieldnames
        for i, r in enumerate(reader, start=2):
            vals = [str(r[c] or "").strip() for c in NEED]
            if not all(vals):
                raise ValueError(f"{path} line {i}: empty {[c for c, v in zip(NEED, vals) if not v]}")
            pack, split, part, doc_id = vals
            row = str(r["row_in_part"] or "").strip() if has_row else ""
            out.setdefault(pack, {}).setdefault(split, {}).setdefault(part, {}).setdefault(doc_id, set()).add(
                row or f"line {i}")
            rows += 1
            if has_reason:
                reasons[str(r["reason"] or "").strip() or "none"] += 1
    out = {pk: {sp: {pt: {d: len(r) for d, r in ids.items()} for pt, ids in parts.items()}
                for sp, parts in by_split.items()} for pk, by_split in out.items()}
    return out, {"name": path.name, "sha256": _sha256_file(path), "rows": rows,
                 "rows_by_reason": dict(sorted(reasons.items())) if has_reason else None}


def _meta_path(shard) -> Path:
    uri = shard.manifest.get("sample_metadata_uri") or f"{shard.shard_id}.docs.parquet"
    p = shard.idx_path.parent / Path(uri).name
    if not p.exists():
        raise ValueError(f"shard {shard.shard_id}: drop list needs {p.name} (doc_id, input_part per document); "
                         "it is not next to the manifest")
    return p


def _meta_key(shard):
    """What identifies a shard's docs.parquet in the cache key: the manifest's sha256 of it, else the file's
    size, mtime, ctime and inode (any rewrite changes them)."""
    p = _meta_path(shard)
    want = shard.manifest.get("sample_metadata_sha256")
    if want:
        return want
    st = p.stat()
    return [str(p.resolve()), st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino]


def _docs_meta(shard):
    """The shard's docs.parquet columns doc_id and input_part as string arrays (document order); sha256 checked when
    the manifest gives one, row count checked against doc_count, a missing value refused (that document could not
    be matched, so it would be kept silently)."""
    import pyarrow as pa
    import pyarrow.parquet as pq                       # only needed when a drop list is used

    p = _meta_path(shard)
    want = shard.manifest.get("sample_metadata_sha256")
    if want and _sha256_file(p) != want:
        raise ValueError(f"shard {shard.shard_id}: {p.name} sha256 differs from sample_metadata_sha256")
    t = pq.read_table(p, columns=["doc_id", "input_part"])
    if t.num_rows != shard.doc_count:
        raise ValueError(f"shard {shard.shard_id}: {p.name} has {t.num_rows} rows, doc_count is {shard.doc_count}")
    cols = [t.column(c).combine_chunks().cast(pa.string()) for c in ("doc_id", "input_part")]
    for name, col in zip(("doc_id", "input_part"), cols):
        if col.null_count:
            raise ValueError(f"shard {shard.shard_id}: {p.name} has {col.null_count} document(s) with no {name}")
    return cols[0], cols[1]


def _keep_mask(table: DocTable, wanted: dict) -> tuple:
    """(keep mask over the table's docs, rows matched, copies kept). wanted: {input_part: {doc_id: copies listed}}.
    The candidates are found per shard in pyarrow (one lookup set per part); then, per (part, doc_id), the first
    min(listed, present) documents in table order are dropped. A part can span shards, so this is decided after all
    of the pack's shards are read."""
    import pyarrow as pa
    import pyarrow.compute as pc

    ids = {part: pa.array(sorted(d), type=pa.string()) for part, d in wanted.items()}
    found = []                                        # (index in the table, part, doc_id) of every candidate
    at = 0
    for s in table.shards:
        doc_ids, parts = _docs_meta(s)
        for part in pc.unique(parts).to_pylist():
            if part not in ids:
                continue
            hit = pc.and_(pc.equal(parts, part), pc.is_in(doc_ids, value_set=ids[part]))
            ix = np.flatnonzero(hit.to_numpy(zero_copy_only=False))
            if len(ix):
                found += zip((at + ix).tolist(), [part] * len(ix), pc.take(doc_ids, pa.array(ix)).to_pylist())
        at += s.doc_count
    if at != table.docs:
        raise ValueError(f"pack {table.pack_id}: shards hold {at} docs, its doc table {table.docs}")
    keep = np.ones(table.docs, dtype=bool)
    dropped, kept = Counter(), 0
    for i, part, doc_id in sorted(found):
        if dropped[part, doc_id] < wanted[part][doc_id]:
            keep[i] = False
            dropped[part, doc_id] += 1
        else:
            kept += 1                                 # a copy of a listed text beyond the copies the list removes
    return keep, sum(dropped.values()), kept


def _kept_table(t: DocTable, keep: np.ndarray, cache: Path | None) -> tuple:
    """(doc table of the kept documents, sha256 of the keep mask). The table's key is the base table's key plus
    that sha256, so every cache named by it (its own arrays here, the epoch orders in the loader) follows exactly
    which documents are kept. With an index cache its arrays are saved once and memory-mapped, shared by the ranks
    of a node as the base tables are. The mask sha256 alone (no code hash) is what goes into the fingerprint."""
    kept_sha = hashlib.sha256(np.packbits(keep).tobytes()).hexdigest()
    key = cache_key(t.key, "drop", kept_sha)
    n_kept = int(keep.sum())
    tokens = t.tokens - int(t.length[~keep].sum())
    files = {n: Path(cache) / "tables" / f"{t.pack_id}-{key}.{n}.npy" for n in ("shard", "start", "length")} \
        if cache is not None else None

    def ok(a):
        return (a["shard"].dtype == np.int32 and a["start"].dtype == a["length"].dtype == np.int64
                and a["shard"].shape == a["start"].shape == a["length"].shape == (n_kept,)
                and int(a["length"].sum()) == tokens and int(a["length"].min()) > 0
                and 0 <= int(a["shard"].min()) and int(a["shard"].max()) < len(t.shards))

    arrays = load_cached(files, ok) if files else None
    if arrays is None:
        arrays = {"shard": np.ascontiguousarray(t.shard[keep]), "start": np.ascontiguousarray(t.start[keep]),
                  "length": np.ascontiguousarray(t.length[keep])}
        if files:
            arrays = mapped(files, arrays)
    return replace(t, shard=arrays["shard"], start=arrays["start"], length=arrays["length"], key=key), kept_sha


def apply_drop_list(tables: dict, cfg, base, cache: Path | None = None, resolve=None) -> tuple:
    """(tables without the listed docs, sha256 of the packs' keep masks for the fingerprint or None when nothing is
    dropped, report for the log header, notes).

    cfg: {"file": path, "unmatched": "error" | "warn"}. With an index cache, each pack's keep mask is saved once
    (keyed by the doc table, its docs.parquet files and the pack's rows), so later starts and the other ranks of a
    node skip the parquet."""
    if not isinstance(cfg, dict) or "file" not in cfg or set(cfg) - DROP_KEYS:
        raise ValueError(f"drop_list: {{file, unmatched}} (unmatched optional), got {cfg!r}")
    unmatched_rule = cfg.get("unmatched", "error")
    if unmatched_rule not in UNMATCHED:
        raise ValueError(f"drop_list.unmatched={unmatched_rule!r}: one of {UNMATCHED}")
    path = resolve(cfg["file"], base, "drop_list.file") if resolve else Path(cfg["file"])
    rows, info = read_drop_list(path)

    out, per_pack, fingerprint = dict(tables), {}, []
    unmatched, not_in_shards, other_split = {}, 0, 0
    for pack, by_split in sorted(rows.items()):
        n_rows = sum(sum(ids.values()) for parts in by_split.values() for ids in parts.values())
        if pack not in tables:
            not_in_shards += n_rows
            continue
        t = tables[pack]
        split = PIPELINE_SPLIT.get(t.shards[0].split, t.shards[0].split)
        parts = by_split.get(split, {})
        other_split += n_rows - sum(sum(ids.values()) for ids in parts.values())
        if not parts:
            continue
        wanted = {f"{split}/{part}": ids for part, ids in parts.items()}
        n_want = sum(sum(ids.values()) for ids in wanted.values())
        rows_sha = hashlib.sha256(json.dumps(sorted((k, sorted(v.items())) for k, v in wanted.items())).encode()
                                  ).hexdigest()
        files = None
        if cache is not None:
            key = cache_key("drop", t.key, [_meta_key(s) for s in t.shards], rows_sha)
            files = {n: Path(cache) / "drops" / f"{pack}-{key}.{n}.npy" for n in ("keep", "counts")}

        def ok(a, n=t.docs, n_want=n_want):
            return (a["keep"].dtype == np.bool_ and a["keep"].shape == (n,) and a["counts"].dtype == np.int64
                    and a["counts"].shape == (2,) and 0 <= int(a["counts"][0]) <= n_want
                    and int(a["counts"][0]) == n - int(a["keep"].sum()) and int(a["counts"][1]) >= 0)

        arrays = load_cached(files, ok) if files else None
        if arrays is None:
            keep, matched, copies_kept = _keep_mask(t, wanted)
            arrays = {"keep": keep, "counts": np.array([matched, copies_kept], dtype=np.int64)}
            if files:
                arrays = mapped(files, arrays)
        keep, matched, copies_kept = np.asarray(arrays["keep"]), int(arrays["counts"][0]), int(arrays["counts"][1])
        dropped = int(t.docs - keep.sum())
        if dropped == t.docs:
            raise ValueError(f"drop list {info['name']} removes every document of pack {pack}")
        if n_want - matched:
            unmatched[pack] = n_want - matched
        if dropped:
            out[pack], kept_sha = _kept_table(t, keep, cache)
            fingerprint.append((pack, kept_sha))
        per_pack[pack] = {"rows": n_want, "docs_dropped": dropped, "tokens_dropped": int(t.tokens - out[pack].tokens),
                          "copies_kept": copies_kept, "unmatched": n_want - matched}

    total_unmatched = sum(unmatched.values())
    if total_unmatched and unmatched_rule == "error":
        raise ValueError(f"drop list {info['name']}: {total_unmatched} row(s) of packs in this run match no document "
                         f"({unmatched}); check the list is for these shards, or set drop_list.unmatched: warn")
    report = {**info, "unmatched_rule": unmatched_rule, "packs": per_pack,
              "docs_dropped": sum(v["docs_dropped"] for v in per_pack.values()),
              "tokens_dropped": sum(v["tokens_dropped"] for v in per_pack.values()),
              "copies_kept": sum(v["copies_kept"] for v in per_pack.values()),
              "unmatched": total_unmatched, "not_in_shards": not_in_shards, "other_split": other_split}
    notes = [f"drop list {info['name']}: {report['docs_dropped']} docs ({report['tokens_dropped']} tokens) dropped "
             f"from {sum(1 for v in per_pack.values() if v['docs_dropped'])} pack(s); {not_in_shards} row(s) for "
             f"packs not in this run, {other_split} for another split; {total_unmatched} unmatched; "
             f"{report['copies_kept']} kept copies of listed texts"
             + (f"; list rows by reason {info['rows_by_reason']}" if info["rows_by_reason"] else "")]
    if total_unmatched:
        notes.append(f"drop list {info['name']}: unmatched rows per pack {unmatched} (unmatched: warn)")
    summary = hashlib.sha256(json.dumps(fingerprint).encode()).hexdigest() if fingerprint else None
    return out, summary, report, notes
