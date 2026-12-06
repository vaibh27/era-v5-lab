#!/usr/bin/env python3
"""new_langs_v1.py - a source list for the Indic languages that corpus v1 does not have (TSAI's request in G2, 2 Dec).

TSAI asks for packs in the scripts the p1536 tokenizer covers (Devanagari, Bengali, Gurmukhi, Gujarati, Odia, Tamil,
Telugu, Kannada, Malayalam): Punjabi and Assamese first, then Nepali, Maithili, Konkani, Dogri, Bodo, Manipuri (Bengali
script) and any other language written in those scripts. For each source: Hub id, licence, stored size, token estimate
and a pack_table row. No bulk download before TSAI approves the files by name and size.

So this script reads only what the Hugging Face Hub shows without a download:
  - the dataset's revision (commit sha) and the licence on its card          (Hub API /api/datasets/<id>)
  - the stored size: the bytes of the source's files at that revision        (Hub API /tree, file sizes only)
  - the documents in the source's split                                      (dataset viewer /size)
  - a sample of 100 documents at up to 3 offsets (0, 1/3, 2/3 of the split)  (dataset viewer /rows)
    The viewer serves only the start of a large split: then the 3 windows are taken from the start. It serves no
    rows of IndicCorpV2's .txt files: then the sample is 3 byte ranges of 100 kB of the file, cut to whole lines.
    It serves no rows of a split whose row groups pass its scan limit (Sangraha verified): then the text bytes are
    the split's bytes in memory (/size; all columns, an upper bound) and tokens per byte are the language's
    FineWeb-2 sample's.
From the sample it counts, and keeps, only numbers: UTF-8 bytes, p1536 tokens (no EOS), words (split on white space)
and letters per Unicode script (the first word of each letter's Unicode name, e.g. DEVANAGARI). The text is never
written anywhere.

    token estimate = text bytes x sample tokens per byte
    text bytes     = the .txt file's size (IndicCorpV2), or documents x sample bytes per document (parquet sources)

A FineWeb-2 folder whose sample the viewer cannot serve at all gets a rougher estimate from its stored bytes (TSAI on
#1223: every source needs one, marked as an estimate): see estimate_from_stored().

Usage:
    python3 -I new_langs_v1.py --tokenizer <p1536 tokenizer.json> \
        --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b --out new_langs_v1.csv
Needs the tokenizers package and network access to huggingface.co.
    python3 -I new_langs_v1.py --fill-missing new_langs_v1.csv --out new_langs_v1.csv
No network: adds the stored-bytes estimates to a CSV this script wrote, and writes its pack table again.
"""
import argparse
import csv
import hashlib
import json
import re
import statistics
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter

HUB = "https://huggingface.co/api/datasets"
VIEWER = "https://datasets-server.huggingface.co"
FW2, SANG, ICORP = "HuggingFaceFW/fineweb-2", "ai4bharat/sangraha", "ai4bharat/IndicCorpV2"
# The first word of the Unicode name of a letter in each script the tokenizer covers
SCRIPT_WORD = {"Deva": "DEVANAGARI", "Beng": "BENGALI", "Guru": "GURMUKHI", "Gujr": "GUJARATI", "Orya": "ORIYA",
               "Taml": "TAMIL", "Telu": "TELUGU", "Knda": "KANNADA", "Mlym": "MALAYALAM"}

# (language, script, Sangraha folder, FineWeb-2 folder = IndicCorpV2 viewer split, IndicCorpV2 file data/<x>.txt)
P1 = [("pa", "Guru", "pan", "pan_Guru", "pa"), ("as", "Beng", "asm", "asm_Beng", "as")]
P2 = [("ne", "Deva", "nep", "npi_Deva", "ne"), ("mai", "Deva", "mai", "mai_Deva", "mai"),
      ("gom", "Deva", "gom", "gom_Deva", "gom"), ("doi", "Deva", "doi", "doi_Deva", "dg"),
      ("brx", "Deva", "brx", "brx_Deva", "bd"), ("mni", "Beng", "mni", "mni_Beng", None)]
UNVERIFIED = {"pa", "as", "ne"}                 # Sangraha has an unverified split for these three only
SYNTHETIC = {"pa": "pan_Guru", "as": "asm_Beng", "ne": "npi_Deva"}  # translated from English, like ind-*-sangraha-s
# FineWeb-2 folders of other languages in the covered scripts (Hub listing of data/, 2 Dec); und_* left out
P3 = ["anp_Deva", "awa_Deva", "bho_Deva", "bpy_Beng", "dty_Deva", "fmu_Deva", "grt_Beng", "hne_Deva", "jun_Orya",
      "kas_Deva", "kff_Telu", "kle_Deva", "kru_Deva", "lif_Deva", "mag_Deva", "mup_Deva", "new_Deva", "nwx_Deva",
      "rav_Deva", "rjs_Deva", "sck_Deva", "snd_Deva", "suz_Deva", "syl_Beng", "taj_Deva", "tcy_Knda", "thl_Deva",
      "wsg_Telu", "xsr_Deva"]


def candidates():
    """Every source to look at, as dicts with the fields of one CSV row that are known before any request."""
    out = []
    for prio, langs in ((1, P1), (2, P2)):
        for lang, script, sang, fw2, icorp in langs:
            out.append(dict(priority=prio, language=lang, script=script, pack_id=f"ind-{lang}-fw2", dataset=FW2,
                            config=fw2, split="train", path=f"data/{fw2}/train"))
            out.append(dict(priority=prio, language=lang, script=script, pack_id=f"ind-{lang}-sangraha-v",
                            dataset=SANG, config="verified", split=sang, path=f"verified/{sang}"))
            if lang in UNVERIFIED:
                out.append(dict(priority=prio, language=lang, script=script, pack_id=f"ind-{lang}-sangraha-u",
                                dataset=SANG, config="unverified", split=sang, path=f"unverified/{sang}"))
            if lang in SYNTHETIC:
                out.append(dict(priority=prio, language=lang, script=script, pack_id=f"ind-{lang}-sangraha-s",
                                dataset=SANG, config="synthetic", split=SYNTHETIC[lang],
                                path=f"synthetic/{SYNTHETIC[lang]}"))
            if icorp:
                out.append(dict(priority=prio, language=lang, script=script, pack_id=f"ind-{lang}-indiccorp",
                                dataset=ICORP, config="indiccorp_v2", split=fw2, path=f"data/{icorp}.txt"))
    for folder in P3:
        lang, script = folder.split("_")
        out.append(dict(priority=3, language=lang, script=script, pack_id=f"ind-{lang}-fw2", dataset=FW2,
                        config=folder, split="train", path=f"data/{folder}/train"))
    return out


def get(url, tries=6):
    """JSON from url, and the Link header (the Hub pages long listings). One request per second at most; on HTTP 429
    (too many requests) and 5xx it waits 20, 40, 60 ... s and tries again."""
    for attempt in range(tries):
        time.sleep(1)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "era-v5-data-b-source-list"})
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.loads(r.read().decode("utf-8")), r.headers.get("Link", "")
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
            time.sleep(20 * (attempt + 1))


def stored_bytes(dataset, revision, path):
    """Bytes and number of the files under the folder `path`, or of the one .txt file `path`, at revision, from the
    Hub's file listing (sizes only; the listing comes in pages, linked by the Link header)."""
    one_file = path.endswith(".txt")
    folder = path.rsplit("/", 1)[0] if one_file else path
    url = f"{HUB}/{dataset}/tree/{revision}/{urllib.parse.quote(folder)}?recursive=true"
    total = files = 0
    while url:
        items, link = get(url)
        for it in items:
            if it["type"] == "file" and (not one_file or it["path"] == path):
                total, files = total + it["size"], files + 1
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return total, files


def split_size(dataset, config, split, cache={}):
    """(documents, bytes of all columns in memory) of the split, from the viewer's /size (one request per dataset and
    config); (None, None) when the viewer does not know the split."""
    if (dataset, config) not in cache:
        d, _ = get(f"{VIEWER}/size?dataset={dataset}&config={config}")
        cache[(dataset, config)] = {s["split"]: s for s in d["size"]["splits"]}
    s = cache[(dataset, config)].get(split)
    if s is None:
        return None, None
    rows = s["num_rows"] if s.get("num_rows") is not None else s.get("estimated_num_rows")
    return rows, s.get("num_bytes_memory")


def sample(dataset, config, split, rows, windows):
    """Up to `windows` x 100 documents' text, at offsets 0, rows/3 and 2*rows/3 of the split (for 3 windows); in a
    small split the windows are shorter, so they never overlap. The viewer serves only the first part of a large
    split (HTTP 422 past it); then the windows are taken one after another from the start. Returns (texts, how)."""
    texts, how = [], "spread"
    length = min(100, max(1, rows // windows))
    for k in range(windows):
        q = dict(dataset=dataset, config=config, split=split, offset=rows * k // windows, length=length)
        try:
            d, _ = get(f"{VIEWER}/rows?{urllib.parse.urlencode(q)}")
        except urllib.error.HTTPError as e:
            if e.code != 422:
                raise
            q["offset"], how = k * length, "from the start"
            d, _ = get(f"{VIEWER}/rows?{urllib.parse.urlencode(q)}")
        texts += [r["row"].get("text") or "" for r in d["rows"]]
    return texts, how


def sample_txt(dataset, revision, path, size, windows, span=100_000):
    """For a .txt file the viewer cannot serve (HTTP 501): `windows` byte ranges of `span` bytes at 0, 1/3 and 2/3 of
    the file, cut to whole lines (the partial first and last lines of each range are dropped). Returns (texts, how)."""
    texts = []
    for k in range(windows):
        start = size * k // windows
        req = urllib.request.Request(f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{path}",
                                     headers={"User-Agent": "era-v5-data-b-source-list",
                                              "Range": f"bytes={start}-{start + span - 1}"})
        with urllib.request.urlopen(req, timeout=90) as r:
            lines = r.read().decode("utf-8", errors="ignore").split("\n")
        texts += [t for t in (lines[1:-1] if start else lines[:-1]) if t.strip()]
    return texts, f"{windows} byte ranges of {span} bytes"


def script_counts(texts):
    """Letters per script: the first word of each letter's Unicode name (DEVANAGARI, BENGALI, LATIN, ARABIC, ...)."""
    c = Counter()
    for t in texts:
        for ch in t:
            if ch.isalpha():
                c[unicodedata.name(ch, "UNKNOWN").split(" ")[0]] += 1
    return c


def measure(texts, tok):
    """Bytes, p1536 tokens (no EOS) and words of the sample; tokens are counted per document."""
    n_bytes = sum(len(t.encode("utf-8")) for t in texts)
    n_tokens = sum(len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False)) if texts else 0
    n_words = sum(len(t.split()) for t in texts)
    return n_bytes, n_tokens, n_words


def row_for(c, tok, revisions, fallback=None):
    """Fill one source's row. `fallback` is the same language's FineWeb-2 row: when the viewer cannot serve any of
    the source's rows (HTTP 422, a row group larger than its scan limit), the text bytes are the split's bytes in
    memory (all columns, so an upper bound) and the tokens per byte are the FineWeb-2 sample's."""
    rev = revisions[c["dataset"]]
    c["revision"] = rev
    c["stored_bytes"], c["files"] = stored_bytes(c["dataset"], rev, c["path"])
    c["docs"], memory = split_size(c["dataset"], c["config"], c["split"])
    if not c["docs"]:
        c.update(note="no documents in the viewer for this split")
        return c
    windows = 3 if c["priority"] < 3 else 1
    try:
        texts, c["sample_how"] = sample(c["dataset"], c["config"], c["split"], c["docs"], windows)
    except urllib.error.HTTPError as e:
        if e.code == 422 and fallback and fallback.get("sample_bytes") and memory:
            c.update(sample_how=f"none (viewer scan limit); tokens per byte of {fallback['pack_id']}",
                     bytes_per_token=fallback["bytes_per_token"], tokens_per_word=fallback["tokens_per_word"],
                     text_bytes_est=memory,
                     tokens_est=round(memory * fallback["sample_tokens"] / fallback["sample_bytes"]))
            return c
        if e.code != 501 or not c["path"].endswith(".txt"):
            raise
        texts, c["sample_how"] = sample_txt(c["dataset"], rev, c["path"], c["stored_bytes"], windows)
    b, t, w = measure(texts, tok)
    sc = script_counts(texts)
    letters = sum(sc.values()) or 1
    want = SCRIPT_WORD[c["script"]]
    top, top_n = sc.most_common(1)[0] if sc else ("", 0)
    text_bytes = c["stored_bytes"] if c["path"].endswith(".txt") else round(c["docs"] * b / max(len(texts), 1))
    c.update(sample_docs=len(texts), sample_bytes=b, sample_tokens=t, sample_words=w,
             bytes_per_token=round(b / t, 3) if t else "", tokens_per_word=round(t / w, 3) if w else "",
             own_script_share=round(sc[want] / letters, 4), top_script=top, top_script_share=round(top_n / letters, 4),
             latin_share=round(sc["LATIN"] / letters, 4), text_bytes_est=text_bytes,
             tokens_est=round(text_bytes * t / b) if b else 0)
    return c


def num(x):
    """A CSV cell or a number as a float; an empty cell is 0."""
    return float(x) if x not in ("", None) else 0.0


def estimate_from_stored(rows):
    """For each FineWeb-2 folder that has stored files but no token estimate (the viewer served no sample of it):
    tokens = stored bytes x the median tokens per stored byte of the FineWeb-2 folders that were sampled in the same
    script, or in all scripts when none of that script was. FineWeb-2 stores every folder with the same columns, so
    the rate stays near that of other folders of the script; the text inside is not measured, so this is rougher
    than a sample (new_langs_v1.md says how rough). Returns how many rows it filled; sample_how and note say which
    rows these are."""
    sampled = [r for r in rows if r["dataset"] == FW2 and num(r.get("sample_tokens")) and num(r.get("stored_bytes"))]
    filled = 0
    for r in rows:
        if r["dataset"] != FW2 or num(r.get("tokens_est")) or not num(r.get("stored_bytes")) or not sampled:
            continue
        same = [s for s in sampled if s["script"] == r["script"]]
        pool, where = (same, f"{r['script']} script") if same else (sampled, "all scripts: none sampled in "
                                                                                  f"{r['script']}")
        rate = statistics.median(num(s["tokens_est"]) / num(s["stored_bytes"]) for s in pool)
        code = re.search(r"HTTP Error (\d+)", r.get("note") or "")
        r.update(tokens_est=round(num(r["stored_bytes"]) * rate),
                 sample_how=f"none; estimate = stored bytes x {rate:.3f} tokens per stored byte (median of "
                            f"{len(pool)} sampled FineWeb-2 folders, {where})",
                 note="token estimate from stored bytes, no sample"
                      + (f" (the viewer answered HTTP {code.group(1)})" if code else ""))
        filled += 1
    return filled


# Licence strings as Team 10's licence_table.md writes them for the same datasets' existing packs
LICENCE = {FW2: "ODC-By v1.0 (commercial use permitted with attribution)",
           SANG: "CC-BY-4.0 (commercial use permitted with attribution)",
           ICORP: "CC-BY-4.0 (commercial use permitted with attribution)"}
LICENCE_NOTE = {FW2: "card license: odc-by", SANG: "card license: cc-by-4.0",
                ICORP: "card has no license field and its README says CC-0; licence_table.md has CC-BY-4.0 for "
                       "ind-hi-indiccorp, the stricter of the two, kept here"}


def pack_table(rows):
    """pack_table.json rows (teams/01-data-a/shards/pack_table.py: language, script, domain, lane, license,
    license_source) for every source that has files on the Hub (TSAI on #1223: also the folders the viewer cannot
    count)."""
    packs = {}
    for r in rows:
        if num(r.get("files")):
            ds = r["dataset"]
            packs[r["pack_id"]] = {
                "language": r["language"], "script": r["script"], "domain": "indic", "lane": "indic",
                "license": LICENCE[ds],
                "license_source": f"https://huggingface.co/datasets/{ds}@{r['revision']} ({LICENCE_NOTE[ds]}); "
                                  "same dataset as the existing packs in "
                                  "teams/10-post-training/licences/licence_table.md"}
    return packs


FIELDS = ["priority", "language", "script", "pack_id", "dataset", "revision", "config", "split", "path", "licence",
          "files", "stored_bytes", "docs", "sample_how", "sample_docs", "sample_bytes", "sample_tokens", "sample_words",
          "bytes_per_token", "tokens_per_word", "own_script_share", "top_script", "top_script_share", "latin_share",
          "text_bytes_est", "tokens_est", "note"]


def write_outputs(rows, out):
    """The CSV and, next to it, the proposed pack_table rows. Returns the pack table's file name."""
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    table = out.replace(".csv", "_pack_table.json")
    with open(table, "w", encoding="utf-8") as f:
        json.dump({"_note": "proposed rows for teams/01-data-a/shards/pack_table.json; not approved by TSAI",
                   "packs": pack_table(rows)}, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return table


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer")
    ap.add_argument("--tokenizer-sha256")
    ap.add_argument("--fill-missing", metavar="CSV", help="no network: add the stored-bytes estimates to a CSV this "
                                                          "script wrote; write it to --out with its pack table")
    ap.add_argument("--out", default="new_langs_v1.csv")
    a = ap.parse_args(argv)
    if a.fill_missing:
        with open(a.fill_missing, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        n = estimate_from_stored(rows)
        table = write_outputs(rows, a.out)
        print(f"estimated {n} sources from stored bytes; wrote {a.out} and {table}: {len(rows)} sources, "
              f"{len(pack_table(rows))} pack rows")
        return
    if not (a.tokenizer and a.tokenizer_sha256):
        ap.error("--tokenizer and --tokenizer-sha256 are required (or --fill-missing)")
    with open(a.tokenizer, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    if sha != a.tokenizer_sha256:
        sys.exit(f"tokenizer sha256 is {sha}, expected {a.tokenizer_sha256}")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    revisions, licences = {}, {}
    for ds in (FW2, SANG, ICORP):
        info, _ = get(f"{HUB}/{ds}")
        revisions[ds], licences[ds] = info["sha"], (info.get("cardData") or {}).get("license") or "none on the card"
    rows, fw2_rows = [], {}
    for c in candidates():  # each language's FineWeb-2 row comes first, so it can stand in for tokens per byte
        c["licence"] = licences[c["dataset"]]
        try:
            rows.append(row_for(c, tok, revisions, fw2_rows.get(c["language"])))
            if c["dataset"] == FW2:
                fw2_rows[c["language"]] = c
        except Exception as e:  # one source failing must not hide the others; the CSV says what failed
            c["note"] = f"error: {type(e).__name__}: {e}"[:200]
            rows.append(c)
        print(f"{c['pack_id']:24} docs {c.get('docs')} stored {c.get('stored_bytes')} tokens {c.get('tokens_est')}"
              f" {c.get('note', '')}", flush=True)
    n = estimate_from_stored(rows)
    table = write_outputs(rows, a.out)
    revs = ", ".join(f"{d} {r[:8]}" for d, r in revisions.items())
    print(f"wrote {a.out} and {table}: {len(rows)} sources ({n} estimated from stored bytes); revisions {revs}")


if __name__ == "__main__":
    main()
