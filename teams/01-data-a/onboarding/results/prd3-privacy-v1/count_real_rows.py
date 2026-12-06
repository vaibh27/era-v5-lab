"""PRD-3 item 3, part B, real-data pass: phone, address and Indian-mobile counts on real rows of the open packs.

  python3 -I -B teams/01-data-a/onboarding/results/prd3-privacy-v1/count_real_rows.py --out out/prd3-real-rows
  python3 -I -B teams/01-data-a/onboarding/results/prd3-privacy-v1/count_real_rows.py --out DIR --from-rows out/prd3-real-rows
  python3 -I -B teams/01-data-a/onboarding/results/prd3-privacy-v1/count_real_rows.py --out DIR \
      --include-gated bigcode/starcoderdata bigcode/the-stack-github-issues --reuse-rows out/prd3-real-rows

Reads the rows that price_real_reads.py priced, with B2's own RangeFile and sample_reader (seed 974; three assets and two
row groups per pack, or six groups from a pack's one file; up to 500 rows per group). Gated sources
(bigcode/starcoderdata, bigcode/the-stack-github-issues, nvidia/Nemotron-CC-v2) are read only when --include-gated names
them, with the saved Hub login, once their terms have been accepted on the Hub; no terms are accepted here. Dolma has no
Hub file, and the jupyter-scripts packs have no sampling design yet. With --reuse-rows, packs an earlier read already
holds are taken from its saved rows; with --from-rows, every pack is, and nothing is read from the network.

For each row, the prose is what the route leaves to its prose rule. candidate_privacy's markup splitter separates code,
math and tags with each markup pack's own route syntax (integration_proposal.EXPERIMENT_PACKS: HTML tags with their
attributes, literate-Haskell bird tracks, and so on), and with Markdown for the issue and notebook packs, whose prose
route would be Markdown's; the login spans those routes protect (URL authorities, commands, git remotes, file names,
prompts) are left out too. English packs are prose throughout. In the notebook
packs only markdown cells are prose: the text cells of StarCoder's structured notebooks (<jupyter_text>), and in
scripts the comment lines of jupytext [markdown] cells; each notebook pack is counted a second time with every script
comment line as prose, as an upper bound. The three jupyter-scripts packs are read by read_jupyter_languages.py. Those spans, and the
placeholders the upstream data already holds (<EMAIL>, <NAME>, <KEY> and so on), are replaced by a private-use character
of the same length, as candidate_privacy protects them, so offsets hold and no rule sees them. On the prose only:
  prose F1        the pinned cleaner's _f1_prose, as on today's markup route
  DA-F1-005       the pinned English F1, as on the English packs and in the markup test
  Indic mobile    the pinned _f1_indic rule (what it would mask) and its _F1I_MOBILE pattern (every candidate)
Masked spans are found by aligning each output with its input. Two flags on DA-F1-005: a phone match that is digits
and spaces only with no phone word on its line, and a phone-pattern candidate DA-F1-005 keeps with one of its
organisation words within six lines. Both patterns are read from the pinned cleaner, not copied.

Committed, beside this script: real_row_counts.csv (counts per pack; no text) and real_rows_evidence.json (picks,
bytes, rows, hashes). Local only, under --out, which gets its own .gitignore: the rows read, and the reading sheets,
one copy per reader. Indian address forms are not counted until their pattern is agreed; the saved rows let that count
run later without new reads.
"""
import sys
sys.dont_write_bytecode = True  # importing the onboarding modules must not leave a __pycache__

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import price_real_reads as price  # noqa: E402  (puts B2 on sys.path)
from adapters import RangeFile, TransferBudget, hub_token, hub_url  # noqa: E402
from candidate_privacy import _b2_login_spans, _b2_markup_spans  # noqa: E402
from cleaning_trial import PIN, load_cleaner  # noqa: E402
from integration_proposal import CLEAN, EXPERIMENT_PACKS, MARKUP_SYNTAXES  # noqa: E402
from output_safety import protect_raw_directory  # noqa: E402
from stratified_sampling import rng_for, sample_reader, spread  # noqa: E402

ASSET_MIB, PACK_MIB, TOTAL_MIB = 32, 32, 400  # one-file packs read all six groups from one asset (rmarkdown: 26 MB)
PLACEHOLDER = re.compile(r"<(PHONE|EMAIL|ADDRESS|KEY|NAME|PASSWORD|IP_ADDRESS)>")
PHONE_WORD = re.compile(r"(?i)\b(?:phone|telephone|tel|mobile|cell|fax|whatsapp|call|contact|ph)\b")
GATED_SOURCES = {"bigcode/starcoderdata", "bigcode/the-stack-github-issues", "nvidia/Nemotron-CC-v2"}
# One asset routed per record by its lang label; a seeded sample would hold almost no Julia or R rows (B2's record).
NO_DESIGN = {"b2-starcoderdata-jupyter-jupyter-scripts-dedup-filtered": "no sampling design: records are split by lang"}
PU = "\U000F0000"  # a private-use character: no rule matches it
# B2 splits the one jupyter-scripts source asset into three packs by `lang`; read_jupyter_languages.py reads them.
JUPYTER_SCRIPTS = "b2-starcoderdata-jupyter-jupyter-scripts-dedup-filtered"
LANG_PACKS = [f"{JUPYTER_SCRIPTS}-{suffix}" for suffix in ("julia", "python", "r")]
# Notebook packs: only markdown cells are prose (TEJASKUMAR-REDDY-J's point 3, 3 Dec). StarCoder's structured notebooks
# mark cells with these tokens; scripts carry markdown cells as `#` comments, marked as jupytext cells only sometimes.
NOTEBOOK_PACKS = {"b2-starcoderdata-jupyter-jupyter-structured-clean-dedup",
                  "b2-starcoder2data-extras-issues-kaggle-kaggle", *LANG_PACKS}
CELL_TOKEN = re.compile(r"<(jupyter_start|jupyter_text|jupyter_code|jupyter_output|jupyter_script|empty_output)>")
JUPYTEXT_MARKDOWN = re.compile(r"#\s*(?:%%|\+).*\[markdown\]")
CELL_MARKER = re.compile(r"#\s*(?:%%|\+|-\s*$|In\s*\[)")
COMMENT = re.compile(r"[ \t]*#(?!!)")
STRICT, LOOSE = "markdown cells", "markdown cells and all comments"


def script_prose(text, start, end, mode):
    """Prose spans in the script text[start:end]: STRICT takes the comment lines of jupytext [markdown] cells,
    LOOSE every comment line (a markdown cell or a code comment; a script does not say which)."""
    spans, in_markdown, pos = [], False, start
    for line in text[start:end].splitlines(keepends=True):
        a, pos = pos, pos + len(line)
        body = line.rstrip("\r\n")
        if JUPYTEXT_MARKDOWN.match(body):
            in_markdown = True
            continue
        if CELL_MARKER.match(body):
            in_markdown = False
            continue
        comment = bool(COMMENT.match(body))
        if comment and (mode == LOOSE or in_markdown):
            spans.append((a, pos))
        elif body.strip() and not comment:
            in_markdown = False  # a code line ends a markdown cell
    return spans


def notebook_fixed(text, mode):
    """Everything in a notebook row except its markdown cells: code, output and script cells, and the cell tokens."""
    tokens = list(CELL_TOKEN.finditer(text))
    if not tokens:
        prose = script_prose(text, 0, len(text), mode)
    else:
        prose = []
        for i, m in enumerate(tokens):
            end = tokens[i + 1].start() if i + 1 < len(tokens) else len(text)
            if m.group(1) == "jupyter_text":
                prose.append((m.end(), end))
            elif m.group(1) == "jupyter_script":
                prose.extend(script_prose(text, m.end(), end, mode))
    fixed, cursor = [], 0
    for a, b in sorted(prose):
        if a > cursor:
            fixed.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < len(text):
        fixed.append((cursor, len(text)))
    return fixed


def pack_syntax(pack_id, group):
    """The markup syntax a pack's prose is split by: a markup pack's own route syntax; Markdown for issues and notebooks."""
    if group != "markup":
        return "markdown"
    syntax = EXPERIMENT_PACKS.get(pack_id)
    if syntax not in MARKUP_SYNTAXES:
        raise SystemExit(f"no markup route syntax recorded for {pack_id}")
    return syntax


def route_spans(text, group, pack_id, mode="prose"):
    """(fixed, login): the spans the pack's route keeps from its prose rule. fixed: the markup spans of the pack's
    syntax (and, in notebooks, everything but markdown cells); login: the login spans the route protects."""
    if group == "english":
        return [], []
    fixed = [(a, b) for a, b, *_ in _b2_markup_spans(text, pack_syntax(pack_id, group))]
    if pack_id in NOTEBOOK_PACKS:
        fixed += notebook_fixed(text, mode)
    return fixed, _b2_login_spans(text)


def fixed_spans(text, group, pack_id, mode="prose"):
    """Every span no prose rule sees on the pack's route."""
    fixed, login = route_spans(text, group, pack_id, mode)
    return fixed + login


def closure_patterns(fn):
    """name -> compiled pattern for every pattern in fn's closures, nested functions included."""
    found, stack, seen = {}, [fn], set()
    while stack:
        f = stack.pop()
        if id(f) in seen or not getattr(f, "__closure__", None):
            continue
        seen.add(id(f))
        for name, cell in zip(f.__code__.co_freevars, f.__closure__):
            value = cell.cell_contents
            if isinstance(value, re.Pattern):
                found.setdefault(name, value)
            elif callable(value):
                stack.append(value)
    return found


def masked_spans(original, output):
    """[(start, end, kind)] in original for each placeholder output adds, or None if output is not original with
    non-empty spans replaced."""
    if PLACEHOLDER.search(original):
        return None
    pieces = PLACEHOLDER.split(output)
    texts, kinds = pieces[0::2], pieces[1::2]
    if not kinds:
        return [] if output == original else None
    if len(kinds) > 200:
        return None
    # The output's literal pieces, in order, with one non-empty gap per placeholder, must rebuild the input exactly.
    pattern = "".join(re.escape(t) + ("(.+?)" if i < len(kinds) else "") for i, t in enumerate(texts))
    m = re.fullmatch(pattern, original, re.S)
    return [(m.start(i + 1), m.end(i + 1), k) for i, k in enumerate(kinds)] if m else None


def protect(text, fixed):
    """text with the fixed spans and upstream placeholders replaced by PU, newlines kept, same length."""
    chars = list(text)
    for a, b in fixed + [m.span() for m in PLACEHOLDER.finditer(text)]:
        chars[a:b] = [c if c == "\n" else PU for c in text[a:b]]
    return "".join(chars)


def overlaps(span, others):
    return any(span[0] < b and a < span[1] for a, b, _ in others)


def line_of(text, start, end):
    a = text.rfind("\n", 0, start) + 1
    b = text.find("\n", end)
    return text[a:b if b >= 0 else len(text)]


def window(text, start, end, lines):
    """The lines holding text[start:end], with `lines` more on each side."""
    first, last = text.count("\n", 0, start), text.count("\n", 0, end)
    parts = text.split("\n")
    return "\n".join(parts[max(0, first - lines):last + lines + 1])


def as_text(out):
    return out if isinstance(out, str) else (None if out[0] == "drop" else out[1])


class Counters:
    def __init__(self, cleaner):
        da = cleaner._english_f1_005()
        self.rules = (("prose_f1", lambda t: as_text(cleaner._f1_prose(t))),
                      ("da_f1_005", lambda t: as_text(da({"doc_id": "count", "pack_id": "en-dclm", "text": t,
                                                          "lang_label": "en"}))),
                      ("indic", lambda t: as_text(cleaner._f1_indic(t))))
        self.indic_pattern = cleaner._F1I_MOBILE
        patterns = closure_patterns(da)
        missing = {"PHONE", "ORGANISATION"} - set(patterns)
        if missing:
            raise SystemExit(f"DA-F1-005 patterns not found in the pinned cleaner: {sorted(missing)}")
        self.phone, self.org = patterns["PHONE"], patterns["ORGANISATION"]


def earlier_evidence(source_dir):
    """pack_id -> read evidence of an earlier read."""
    path = source_dir / "read_evidence.json"
    if path.exists():
        packs = json.loads(path.read_text(encoding="utf-8"))
    else:  # the first read (3 Dec) kept its read evidence only in the committed summary; it is read before rewriting
        packs = json.loads((HERE / "real_rows_evidence.json").read_text(encoding="utf-8"))["packs"]
    return {e["pack_id"]: e for e in packs}


def load_saved(source_dir, e):
    """The rows an earlier read saved for one pack, checked against that read's evidence."""
    path = source_dir / "rows" / f"{e['pack_id']}.jsonl"
    if e.get("rows_file_sha256") and hashlib.sha256(path.read_bytes()).hexdigest() != e["rows_file_sha256"]:
        raise SystemExit(f"saved rows changed since the read: {e['pack_id']}")
    with open(path, encoding="utf-8") as stream:
        rows = [(r["key"], r["text"]) for r in map(json.loads, stream)]
    if len(rows) != e["rows"]:
        raise SystemExit(f"saved rows count differs from the read: {e['pack_id']}")
    return rows


def save_rows(out, pack_id, rows):
    path = out / "rows" / f"{pack_id}.jsonl"
    with open(path, "w", encoding="utf-8") as stream:
        for key, text in rows:
            stream.write(json.dumps({"key": key, "text": text}, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_packs(targets, out, include_gated=(), reuse=None):
    """Read each pack from the Hub, or take its rows from the earlier read in `reuse` when that read has them; save
    every pack's rows under out/rows; yield (group, pack_id, rows, evidence). Gated sources are read only when named
    in include_gated, with the saved Hub login; no terms are accepted here."""
    catalog, recorded = price.catalog_entries(), price.recorded_picks()
    earlier = earlier_evidence(reuse) if reuse else {}
    total = TransferBudget(TOTAL_MIB * 1024 * 1024)
    import pyarrow.parquet as pq
    for group, pack_id in targets:
        source, pack, catalog_name = catalog.get(pack_id, ({}, {}, ""))
        gated = source.get("hub_id") in GATED_SOURCES
        reason = ("not in a catalog" if not source else NO_DESIGN.get(pack_id)
                  or ("gated source, access pending" if gated and source["hub_id"] not in include_gated else None)
                  or (None if pack.get("asset_paths") or pack.get("asset_path") else "no Hub file"))
        if reason:
            yield group, pack_id, None, {"pack_id": pack_id, "group": group, "read": False, "reason": reason}
            continue
        if earlier.get(pack_id, {}).get("read"):
            rows = load_saved(reuse, earlier[pack_id])
            yield group, pack_id, rows, dict(earlier[pack_id], reused_from_earlier_read=True,
                                             rows_file_sha256=save_rows(out, pack_id, rows))
            continue
        token = hub_token() if gated else None
        paths, listing = price.asset_list(pack)
        chosen = spread(paths, min(price.ASSETS, len(paths)),
                        rng_for(price.SEED, source["hub_id"] + source["revision"] + pack_id))
        per_asset = -(-price.GROUPS_PER_PACK // len(chosen))
        fields = pack["text_mapping"]["fields"]
        budget = TransferBudget(PACK_MIB * 1024 * 1024)
        rows, read_bytes, selections = [], 0, {}
        for path in chosen:
            identity = source["hub_id"] + source["revision"] + path
            with RangeFile(hub_url(source["hub_id"], source["revision"], path), ASSET_MIB * 1024 * 1024, budget,
                           token=token) as raw:
                with pq.ParquetFile(raw) as reader:
                    sampled, ordinals, selection = sample_reader(
                        reader, fields=fields, rows_per_group=price.ROWS_PER_GROUP, groups_per_asset=per_asset,
                        seed=price.SEED, identity=identity)
                read_bytes += raw.transferred
            total.reserve(raw.transferred)
            selections[path] = [s["row_group"] for s in selection]
            for record, ordinal in zip(sampled, ordinals):
                text = "\n\n".join(str(record[f]) for f in fields if record.get(f))
                rows.append((hashlib.sha256(f"{identity}:{ordinal}".encode()).hexdigest()[:16], text))
        matches = None
        if pack_id in recorded:
            assets_b2, groups_b2 = recorded[pack_id]
            matches = sorted(assets_b2) == sorted(chosen) and all(groups_b2.get(a) == g for a, g in selections.items())
        yield group, pack_id, rows, {
            "pack_id": pack_id, "group": group, "read": True, "hub_id": source["hub_id"],
            "revision": source["revision"], "catalog": catalog_name, "listing": listing, "row_groups": selections,
            "matches_b2_record": matches, "rows": len(rows), "remote_bytes_read": read_bytes,
            "rows_file_sha256": save_rows(out, pack_id, rows)}


def saved_evidence(source_dirs):
    """pack_id -> (folder, evidence) over earlier reads; a later folder's read of a pack replaces an earlier one's."""
    found = {}
    for source_dir in source_dirs:
        for pack_id, e in earlier_evidence(source_dir).items():
            if e["read"] or pack_id not in found:
                found[pack_id] = (source_dir, e)
    return found


def saved_packs(targets, source_dirs):
    """The rows earlier reads saved, checked against their evidence; yield (group, pack_id, rows, evidence)."""
    earlier = saved_evidence(source_dirs)
    for group, pack_id in targets:
        source_dir, e = earlier.get(pack_id, (None, {"pack_id": pack_id, "group": group, "read": False,
                                                     "reason": "not in the saved reads"}))
        if not e["read"]:
            yield group, pack_id, None, e
            continue
        yield group, pack_id, load_saved(source_dir, e), dict(e, recounted_from_saved_rows=True)


def count_pack(group, pack_id, rows, count, sheets, mode="prose"):
    c = Counter(rows=len(rows))
    for key, text in rows:
        fixed, login = route_spans(text, group, pack_id, mode)
        c["rows_with_code_spans"] += bool(fixed)
        c["rows_with_login_spans"] += bool(login)
        c["rows_with_upstream_placeholders"] += bool(PLACEHOLDER.search(text))
        masked = protect(text, fixed + login)
        c["prose_chars"] += len(masked) - masked.count(PU)
        results = {}
        for name, rule in count.rules:
            out = rule(masked)
            spans = "drop" if out is None else masked_spans(masked, out)
            results[name] = spans if isinstance(spans, list) else []
            if not isinstance(spans, list):
                c[f"{name}_{'drop' if spans == 'drop' else 'unaligned'}"] += 1
            for _, _, kind in results[name]:
                c[f"{name}_{kind.lower()}"] += 1
        prose_spans, da_spans, indic_spans = results["prose_f1"], results["da_f1_005"], results["indic"]
        for span in da_spans:
            if span[2] in ("PHONE", "ADDRESS") and not overlaps(span, prose_spans):
                c[f"da_only_{span[2].lower()}"] += 1
            if span[2] == "PHONE" and re.fullmatch(r"[\d ]+", text[span[0]:span[1]]) \
                    and not PHONE_WORD.search(line_of(masked, span[0], span[1])):
                c["da_phone_digit_groups_no_phone_word"] += 1
        phone_candidates = [(m.start(), m.end(), "PHONE") for m in count.phone.finditer(masked)]
        c["phone_pattern_candidates"] += len(phone_candidates)
        for span in phone_candidates:
            if not overlaps(span, da_spans):
                c["phone_pattern_kept_by_da_org_word_within_6_lines"
                  if count.org.search(window(masked, span[0], span[1], 6)) else "phone_pattern_kept_by_da_other"] += 1
        indic_candidates = [(m.start(), m.end(), "PHONE") for m in count.indic_pattern.finditer(masked)]
        c["indic_mobile_pattern_candidates"] += len(indic_candidates)

        if group in sheets:  # the readers' items: point 2 reads DA-F1-005's extra matches; point 3 every candidate
            if group == "markup":
                picked = [s for s in da_spans if s[2] in ("PHONE", "ADDRESS") and not overlaps(s, prose_spans)]
            else:
                picked = [s for s in prose_spans + da_spans + phone_candidates + indic_candidates
                          if s[2] in ("PHONE", "ADDRESS")]
            done = []
            for span in sorted(picked):
                if overlaps(span, done):
                    continue
                done.append(span)
                sheets[group].append({
                    "pack_id": pack_id, "row_key": key, "kind": span[2].lower(),
                    "matched_by": " ".join(n for n, s in (("prose_f1", prose_spans), ("da_f1_005", da_spans),
                                                         ("phone_pattern", phone_candidates), ("indic_rule", indic_spans),
                                                         ("indic_pattern", indic_candidates)) if overlaps(span, s)),
                    "value": text[span[0]:span[1]], "line": line_of(text, span[0], span[1])[:400],
                    "context": window(text, span[0], span[1], 2)[:1200]})
    return {"group": group, "pack_id": pack_id, "prose": mode, **c}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--from-rows", type=Path, nargs="+",
                        help="count the rows earlier reads saved in these folders; no network read")
    parser.add_argument("--include-gated", nargs="*", default=[], choices=sorted(GATED_SOURCES),
                        help="gated sources to read with the saved Hub login (access must already be granted)")
    parser.add_argument("--reuse-rows", type=Path, help="in a read, take each pack's rows from this earlier read")
    args = parser.parse_args()
    if args.from_rows and (args.include_gated or args.reuse_rows):
        raise SystemExit("--from-rows makes no network read; --include-gated and --reuse-rows belong to a read")
    if args.out.exists():
        raise SystemExit("use a fresh --out directory")
    protect_raw_directory(args.out)
    count = Counters(load_cleaner(CLEAN, PIN))
    with open(price.DECISIONS, encoding="utf-8", newline="") as stream:
        english = [r["pack_id"] for r in csv.DictReader(stream) if r["proposed_profile"] == "english-shared-v1"]
    issues = [p for p in price.ISSUES_NOTEBOOKS if p != JUPYTER_SCRIPTS] + (LANG_PACKS if args.from_rows else [JUPYTER_SCRIPTS])
    targets = [("markup", p) for p in price.MARKUP] + [("issues-notebooks", p) for p in issues] + \
        [("english", p) for p in english]
    if args.from_rows:
        packs = saved_packs(targets, args.from_rows)
    else:
        (args.out / "rows").mkdir()
        packs = read_packs(targets, args.out, args.include_gated, args.reuse_rows)
    counts, evidence, sheets = [], [], {"markup": [], "issues-notebooks": []}
    for group, pack_id, rows, e in packs:
        evidence.append(e)
        if rows is None:
            continue
        if pack_id in NOTEBOOK_PACKS:  # markdown cells only (the readers' items), then every comment line as a bound
            counts.append(count_pack(group, pack_id, rows, count, sheets, STRICT))
            counts.append(count_pack(group, pack_id, rows, count, {}, LOOSE))
        else:
            counts.append(count_pack(group, pack_id, rows, count, sheets))
    if not args.from_rows:
        (args.out / "read_evidence.json").write_text(json.dumps(evidence, indent=1) + "\n", encoding="utf-8")

    keys = ["group", "pack_id", "prose"] + sorted({k for r in counts for k in r} - {"group", "pack_id", "prose"})
    with open(HERE / "real_row_counts.csv", "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, restval=0, lineterminator="\n")
        writer.writeheader()
        writer.writerows(counts)
    for group, items in sheets.items():
        for reader in ("reader_1", "reader_2"):
            with open(args.out / f"reading_sheet_{group}_{reader}.csv", "w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["item", "pack_id", "row_key", "kind", "matched_by", "value",
                                                            "line", "context", "label", "notes"], lineterminator="\n")
                writer.writeheader()
                writer.writerows({"item": i + 1, **row, "label": "", "notes": ""} for i, row in enumerate(items))
    summary = {"seed": price.SEED, "rows_per_group": price.ROWS_PER_GROUP, "cleaner_sha256": PIN,
               "caps_mib": {"asset": ASSET_MIB, "pack": PACK_MIB, "total": TOTAL_MIB},
               "remote_bytes_read": sum(e.get("remote_bytes_read", 0) for e in evidence),
               "packs_read": sum(e["read"] for e in evidence),
               "rows": sum(r["rows"] for r in counts if r["prose"] != LOOSE),
               "reading_sheet_items": {g: len(v) for g, v in sheets.items()},
               "labels": "private contact / public or business contact / not contact data", "packs": evidence}
    (HERE / "real_rows_evidence.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "packs"}, indent=1))
    print(json.dumps({r["pack_id"]: {k: v for k, v in r.items() if k not in ("group", "pack_id")} for r in counts},
                     indent=1))


if __name__ == "__main__":
    main()
