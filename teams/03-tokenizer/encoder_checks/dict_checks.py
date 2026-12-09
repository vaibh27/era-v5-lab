"""T03, Lab 6 briefing section 7: round trip, determinism and special-token checks on encoder v2 WITH the final dictionary.
CPU only. Needs: tokenizers, numpy.

The final dictionary (TSAI, 6 Dec; recipe in draft #1510): v5p-top1m-indic3-forced6-2026-12-06, dictionary_sha256
12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584, V = 1,287,967 (the head pads it to 1,288,064):
  ids 0..131,071             p1536, unchanged (EOS 130,822; the 356 specials keep their ids)
  ids 131,072..1,131,071     1,000,000 learned units (KE2's own byte strings from merge rounds, not groups of p1536 ids)
  ids 1,131,072..1,131,083   12 forced rows: <EMAIL> <PHONE> <ADDRESS> <NAME> <ID> <SECRET>, then the same six with one
                             leading space; matched first, leftmost, optional single leading space, never merged
  ids 1,131,084..1,287,966   156,883 extra Indic rows (variant_rule.json: Devanagari 40,000, Bengali-Assamese 20,000, ...)
Encoder v2 (sha256 f88045b1…1b44) reads it unchanged. The package (#1510's make_dictionary_manifest.py): MANIFEST.json,
tables/meta.json, tables/units_bytes.pkl (KE2's internal build file), the other encoder tables. Readers read the row
bytes from the plain byte table (TSAI, 6 Dec; #1510 export_byte_table.py): byte_table_lengths.u8, byte_table_bytes.bin,
byte_table_offsets.u32 (sha256 in #1510 docs/byte_table.sha256). 85,488 ids repeat the bytes of an earlier id, listed in
duplicate_rows.tsv (id, first id with the same bytes), so 1,202,479 row strings are distinct.

  D1 identity           dictionary_sha256 == manifest_digest(MANIFEST) recomputed (#1510 README, confirmed by TSAI: sha256
                        of the canonical JSON without dictionary_sha256 and built_with_encoder_sha256); it, the version and
                        built_with_encoder_sha256 are the pins; every file MANIFEST lists has its sha256 and size
  D2 rows               MANIFEST vocab_size == meta.json V == rows in units_bytes.pkl == 1,287,967; EOS id 130,822
  D3 p1536 rows         rows 0..131,071 are p1536's bytes, so EOS and the 356 specials did not move
  D5 byte table         (if both are given) every row of the plain byte table == units_bytes.pkl's
  D6 row length         every row above 131,071 is 1 to 32 bytes (KAS head MAX_POS; a build rule)
  D7 forced rows        rows 1,131,072..1,131,083 are the 12 forced strings in order, and MANIFEST and meta.json list them
  D8 extra Indic rows   rows 1,131,084..1,287,966 are 156,883 rows, each mostly one Indic script, counted per script by
                        KE2's own rule (dump_tables_indic3.script_of) == variant_rule.json's rows_added
  D9 plain byte table   the three files are consistent (offsets == running sum of lengths) and their sha256 == the pins
  D10 duplicate rows    (id, first id with the same bytes) computed from the rows == duplicate_rows.tsv; 85,488 of them,
                        1,202,479 distinct; the file's sha256 == the pin
  E1 round trip         per pack (sample-1pct shards, so every Indic pack in it), on #1470's fixture and #1510's golden docs:
                        bytes(encode(x)) == normalizer(x) as UTF-8; every id < V; no special id (this covers #1510's
                        reserved ids 130,725..131,071: all 347 are p1536 specials). With encoder v2 also
                        its own per-document byte count (n_bytes_nfc) and, with `check`, its own round-trip flag
  E3 determinism        encode twice, encode_batch, fresh process: one id-stream sha256
  E4 forced strings     every forced string in the text (with its optional leading space) is its one forced id, in order;
                        no forced id anywhere else
  E5 golden ids         (encoder v2 only) sha256 of the u32 ids for #1510's golden_in.jsonl, EOS off == golden_ids.sha256
  E6 serve check        (encoder v2 with `check`) #1510's golden_serve_check_in.jsonl: 20 docs, every round-trip flag 1,
                        sha256 of the u32 ids (EOS off) == golden_serve_check.json's ids_sha256
  N  positions          p1536 tokens / tokens per pack; duplicate row bytes (KE2: p1536/unit overlap is expected)

Encoder: --encoder-cmd runs encoder v2 as #1510's main.rs `serve` mode: `supertok_enc serve unit <tokenizer> <tables>
<threads> <EOS id, or -1 for none> <text field> [check]` (every word but `check` is required, and --eos and --field must be the
command's own EOS and field); it is run by Team 1's supertok_serve.ServeWorker. JSON lines in, a batch ended by an empty line; reply (little endian): magic u32
(0x53544b31, or 0x53544b32 with `check`), n_docs u32, then per document n_tokens u32, n_bytes_nfc u64, n_bytes_raw u64
(+ round-trip u32 with `check`), then all ids as u32. Without it, ReferenceEncoder stands in (forced strings first, then
p1536, then the longest run of p1536 tokens whose bytes are one row) so the checks run and are tested before the binary
is public; it cannot reproduce KE2's merges, so E5 runs only with encoder v2.

    python teams/03-tokenizer/encoder_checks/dict_checks.py --package <unpacked dictionary> --byte-table <byte table dir> \\
        --duplicates <duplicate_rows.tsv> \\
        [--encoder-cmd "supertok_enc serve unit ... 130822 text check" --eos 130822] [--encoder-bin <binary>] \\
        [--golden teams/04-ke2/dictionary_recipe/golden] [--sample-1pct <folder>]
    python teams/03-tokenizer/encoder_checks/dict_checks.py --build-stand-in <out dir> --sample-1pct <folder>
"""
import argparse
import hashlib
import importlib.util
import io
import json
import pickle
import platform
import re
import shlex
import struct
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "01-data-a" / "pipeline"))     # Team 1's shared serve worker (TSAI asked for it in the #1536 review)
from supertok_serve import ServeWorker  # noqa: E402
_spec = importlib.util.spec_from_file_location("t03_corpus_checks", HERE / "corpus_checks.py")
cc = importlib.util.module_from_spec(_spec)
sys.modules["t03_corpus_checks"] = cc
_spec.loader.exec_module(cc)
ec = cc.ec

BASE = ec.VOCAB
VERSION = "v5p-top1m-indic3-forced6-2026-12-06"                                    # TSAI, 6 Dec: pin only this one
DICT_SHA = "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584"
ENCODER_SHA = "f88045b11fb765172cebb7c0cab4eb6e5d8eb6fd4eb9b3b952010834359b1b44"   # #1510 README, built_with_encoder_sha256
GOLDEN_IDS_SHA = "5aeabfd2528340985b087838253fea76e52a5a604ecb9406e18255fb4e628b98"
SERVE_CHECK_IDS_SHA = "efdf967d960992551e16a37d23eeadb5f3e0433555be4c3738cc7debaa2b92be"   # #1510 golden_serve_check.json
BYTE_TABLE_SHA = {"byte_table_lengths.u8": "41559201fd0e91da9af44db4d5db00f737c4a5cc7e70eecbf099a2f0f2817fbd",  # #1510
                  "byte_table_bytes.bin": "fec73056a9c9f24f6d32f2d68570772af90bc113dffea8092b929eb95b7c5670",  # docs/
                  "byte_table_offsets.u32": "b3c8fc191bf43b953654e89b0789f3db1b1bfa0fff9c598a27eccaee5ff18b6a"}  # byte_table.sha256
DUPLICATES_SHA = "adf36a81e97edbc4fb9f19b8b68ba56eb6d3aee6f8f07ae40af43f7b9c678640"   # #1510 README, duplicate_rows.tsv
N_DUPLICATES, N_DISTINCT = 85_488, 1_202_479
MAX_ROW_BYTES = 32                                          # KAS head MAX_POS; a build rule of the dictionary (TSAI, 5 Dec)
HEAD_PAD = 128                                              # the head pads V to a multiple of 128: 1,288,064
FORCED = ["<EMAIL>", "<PHONE>", "<ADDRESS>", "<NAME>", "<ID>", "<SECRET>"]
FORCED_ROWS = FORCED + [" " + t for t in FORCED]
FORCED_RE = re.compile(" ?(?:" + "|".join(map(re.escape, FORCED)) + ")")      # leftmost, optional single leading space
# #1510 docs/variant_rule.json rows_added; script ranges as in its builder/dump_tables_indic3.py
EXTRA_BY_SCRIPT = {"Devanagari": 40_000, "Bengali/Assamese": 20_000, "Gurmukhi": 13_742, "Gujarati": 13_606, "Odia": 15_022,
                   "Tamil": 13_517, "Telugu": 14_607, "Kannada": 14_506, "Malayalam": 11_883}
SCRIPTS = [("Devanagari", 0x0900, 0x097F), ("Bengali/Assamese", 0x0980, 0x09FF), ("Gurmukhi", 0x0A00, 0x0A7F),
           ("Gujarati", 0x0A80, 0x0AFF), ("Odia", 0x0B00, 0x0B7F), ("Tamil", 0x0B80, 0x0BFF), ("Telugu", 0x0C00, 0x0C7F),
           ("Kannada", 0x0C80, 0x0CFF), ("Malayalam", 0x0D00, 0x0D7F)]


class Layout:
    """The id space; the defaults are the final dictionary's, tests pass small numbers."""

    def __init__(self, n_learned=1_000_000, extra_by_script=None):
        self.n_learned = n_learned
        self.extra_by_script = dict(EXTRA_BY_SCRIPT if extra_by_script is None else extra_by_script)
        self.forced_start = BASE + n_learned                                       # 1,131,072
        self.extra_start = self.forced_start + len(FORCED_ROWS)                    # 1,131,084
        self.rows = self.extra_start + sum(self.extra_by_script.values())          # 1,287,967


FINAL = Layout()


def script_of(s):
    """KE2's rule: the Indic script most of the string's Indic characters are in (None if it has none)."""
    c = Counter()
    for ch in s:
        o = ord(ch)
        for n, lo, hi in SCRIPTS:
            if lo <= o <= hi:
                c[n] += 1
                break
    return c.most_common(1)[0][0] if c else None


def split_forced(text):
    """[(piece, is_forced)]: the forced strings (with their leading space, if any) and the text between them."""
    out, at = [], 0
    for m in FORCED_RE.finditer(text):
        if m.start() > at:
            out.append((text[at:m.start()], False))
        out.append((m.group(), True))
        at = m.end()
    if at < len(text):
        out.append((text[at:], False))
    return out


class _BytesOnly(pickle.Unpickler):
    def find_class(self, module, name):                     # units_bytes.pkl is a list of bytes: no class is ever needed
        raise pickle.UnpicklingError(f"units_bytes.pkl asks for {module}.{name}; refused")


def load_pickle_rows(folder):
    """tables/units_bytes.pkl, read by an unpickler that refuses every class (so only a list of bytes loads), or None."""
    p = Path(folder) / "tables" / "units_bytes.pkl"
    if not p.is_file():
        return None
    rows = _BytesOnly(io.BytesIO(p.read_bytes())).load()
    if not isinstance(rows, list) or not all(isinstance(b, bytes) for b in rows):
        raise SystemExit(f"{p} is not a list of bytes")
    return rows


BYTE_TABLE_FILES = ("byte_table_lengths.u8", "byte_table_bytes.bin", "byte_table_offsets.u32")


def load_byte_table(folder):
    """The plain byte table as #1510's export_byte_table.load_byte_table reads it: one bytes object per id."""
    import numpy as np
    folder = Path(folder)
    ln = np.fromfile(folder / BYTE_TABLE_FILES[0], np.uint8)
    off = np.fromfile(folder / BYTE_TABLE_FILES[2], "<u4").astype(np.int64)
    data = (folder / BYTE_TABLE_FILES[1]).read_bytes()
    if len(off) != len(ln) + 1 or off[0] != 0 or int(off[-1]) != len(data) or not (np.diff(off) == ln).all():
        raise SystemExit(f"{folder}: the byte table is inconsistent (offsets are not the running sum of the lengths)")
    return [data[off[i]:off[i + 1]] for i in range(len(ln))]


def write_byte_table(folder, rows):
    import numpy as np
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    ln = np.array([len(b) for b in rows], np.uint8)
    off = np.zeros(len(rows) + 1, "<u4")
    off[1:] = np.cumsum(ln.astype(np.uint64)).astype("<u4")
    ln.tofile(folder / BYTE_TABLE_FILES[0])
    (folder / BYTE_TABLE_FILES[1]).write_bytes(b"".join(rows))
    off.tofile(folder / BYTE_TABLE_FILES[2])
    (folder / "byte_table.sha256").write_text(f"rows {len(rows)}\n" + "".join(f"{ec.sha_file(folder / n)}  {n}\n" for n in BYTE_TABLE_FILES))


def duplicate_rows(rows):
    """[(id, first id with the same bytes)] in id order, as #1510's duplicate_rows.tsv."""
    first, out = {}, []
    for i, b in enumerate(rows):
        if b in first:
            out.append((i, first[b]))
        else:
            first[b] = i
    return out


def write_duplicates(path, rows):
    Path(path).write_text("id\tfirst_id_with_same_bytes\n" + "".join(f"{i}\t{j}\n" for i, j in duplicate_rows(rows)))


def load_package(folder, byte_table=None):
    """(MANIFEST.json, tables/meta.json, rows) of an unpacked package; rows from the plain byte table when given (what
    readers use), else from units_bytes.pkl."""
    folder = Path(folder)
    man = json.loads((folder / "MANIFEST.json").read_text(encoding="utf-8"))
    meta = json.loads((folder / "tables" / "meta.json").read_text(encoding="utf-8"))
    rows = load_byte_table(byte_table) if byte_table else load_pickle_rows(folder)
    if rows is None:
        raise SystemExit(f"{folder}: no tables/units_bytes.pkl; give --byte-table")
    return man, meta, rows


def manifest_digest(man):
    """dictionary_sha256 as #1510 defines it (tokenize_stage.manifest_digest; confirmed by TSAI, 6 Dec)."""
    body = {k: v for k, v in man.items() if k not in ("dictionary_sha256", "built_with_encoder_sha256")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_package(folder, rows, version, encoder_sha=None, forced=FORCED_ROWS):
    """A package in #1510's layout with the files these checks read (the encoder tables are not written)."""
    folder = Path(folder)
    (folder / "tables").mkdir(parents=True, exist_ok=True)
    (folder / "tables" / "units_bytes.pkl").write_bytes(pickle.dumps(rows, protocol=4))
    (folder / "tables" / "meta.json").write_text(json.dumps({"V": len(rows), "forced": forced}, indent=1) + "\n")
    files = {rel: {"sha256": ec.sha_file(folder / rel), "bytes": (folder / rel).stat().st_size}
             for rel in ("tables/meta.json", "tables/units_bytes.pkl")}
    m = {"dictionary_version": version, "vocab_size": len(rows), "eos_token_id": ec.EOS, "forced_placeholders": forced,
         "id_space": "dictionary order", "files": files}
    m["dictionary_sha256"] = manifest_digest(m)
    if encoder_sha:
        m["built_with_encoder_sha256"] = encoder_sha
    (folder / "MANIFEST.json").write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
    write_byte_table(folder / "byte_table", rows)
    write_duplicates(folder / "byte_table" / "duplicate_rows.tsv", rows)
    return m["dictionary_sha256"]


class ReferenceEncoder:
    """Stand-in for encoder v2: forced strings first (one id each, never merged); on the text between them p1536 ids with
    special-token text taken as plain text (the encoder never writes a special id), then the longest run of at least
    two p1536 tokens whose joined bytes are one learned or extra row."""

    def __init__(self, base, rows, layout=FINAL):
        from tokenizers import Tokenizer
        self.base, self.normalize = base, base.normalize
        self.literal = Tokenizer.from_str(base.tok.to_str())
        self.literal.encode_special_tokens = True
        self.forced = {rows[i].decode("utf-8"): i for i in range(layout.forced_start, layout.extra_start)}
        self.row_id = {}
        for i in list(range(BASE, layout.forced_start)) + list(range(layout.extra_start, len(rows))):
            self.row_id.setdefault(rows[i], i)

    def merge(self, ids):
        tb, out, i, n = self.base.table, [], 0, len(ids)
        while i < n:
            best, acc = None, tb[ids[i]]
            for j in range(i + 1, n):
                acc += tb[ids[j]]
                if len(acc) > MAX_ROW_BYTES:
                    break
                if acc in self.row_id:
                    best = (j + 1, self.row_id[acc])
            if best:
                out.append(best[1])
                i = best[0]
            else:
                out.append(ids[i])
                i += 1
        return out

    def encode(self, text):
        return self.encode_batch([text])[0]

    def encode_batch(self, texts):
        parts = [split_forced(t) for t in texts]
        plain = iter(e.ids for e in self.literal.encode_batch([p for ps in parts for p, f in ps if not f], add_special_tokens=False))
        return [[i for p, f in ps for i in ([self.forced[p]] if f else self.merge(next(plain)))] for ps in parts]


STOP_TIMEOUT = 60                                           # seconds a finished serve worker has to stop; then it is killed and that is an error


class CmdEncoder:
    """Encoder v2 as the long-lived `serve` worker (see the module text). The subprocess and the reply protocol are Team 1's shared
    supertok_serve.ServeWorker (TSAI's review of #1536: one worker class for #1509, #1540 and the shard scripts); its errors are raised as
    SystemExit here, as before. cmd is the whole serve command, `... <threads> <EOS id or -1> <text field> [check]`, and eos and field must
    say what it says (a mismatch is refused before it starts). With eos the EOS is cut off each document; with eos None the command's EOS
    is -1 and the ids are as the worker wrote them. The reply's counts and round-trip flag are kept in `facts`."""

    def __init__(self, cmd, base, eos=None, field="text"):
        words = shlex.split(cmd)
        self.normalize, self.eos, self.field = base.normalize, eos, field
        self.worker = ServeWorker(words, field=field, eos_id=eos, check=words[-1] == "check", error=SystemExit)
        self.facts = []                                     # (n_bytes_nfc, round_trip) per document, in call order

    def encode_batch(self, texts):
        out = []
        for e in self.worker.encode_batch(texts):
            out.append(e.ids[:-1].tolist() if self.eos is not None else e.ids.tolist())
            self.facts.append((e.n_bytes_nfc, e.round_trip))
        return out

    def encode(self, text):
        return self.encode_batch([text])[0]

    def close(self):
        """End the worker; an exit status other than 0, or a worker that will not stop within STOP_TIMEOUT s, is an error."""
        self.worker.close(timeout=STOP_TIMEOUT)


def special_ids(base):
    return {a["id"] for a in base.json["added_tokens"] if a.get("special")}


def check_package(man, meta, rows, base, layout=FINAL, folder=None, encoder_sha=ENCODER_SHA, pickle_rows=None,
                  byte_table=None, duplicates=None, stand_in=False):
    res = {}

    def pin(ok):                                            # a pin of KE2's files is a note on our stand-in
        return None if stand_in else ok
    d = man.get("dictionary_sha256", "")
    res["D1 dictionary_sha256 == manifest_digest(MANIFEST), recomputed"] = (d == manifest_digest(man), f"{d[:16]}…")
    res["D1 dictionary_sha256 and version are the pins"] = (
        pin(d == DICT_SHA and man.get("dictionary_version") == VERSION),
        f"{d[:16]}…, {man.get('dictionary_version')}" + (" (ours, not KE2's)" if stand_in else ""))
    if encoder_sha:
        e = man.get("built_with_encoder_sha256", "")
        res["D1 built with encoder v2"] = (e == encoder_sha, f"{e[:8]}…{e[-4:]}" if e else "not recorded")
    if folder:
        bad = [rel for rel, f in man.get("files", {}).items()
               if not (Path(folder) / rel).is_file() or (Path(folder) / rel).stat().st_size != f["bytes"]
               or ec.sha_file(Path(folder) / rel) != f["sha256"]]
        res["D1 every file MANIFEST lists has its sha256 and size"] = (
            not bad, f"{len(man.get('files', {}))} files, {len(bad)} differ" + (f" ({bad[:3]})" if bad else ""))
    res[f"D2 vocab_size == meta V == rows == {layout.rows:,}; EOS {ec.EOS:,}"] = (
        man.get("vocab_size") == meta.get("V") == len(rows) == layout.rows and man.get("eos_token_id") == ec.EOS,
        f"MANIFEST {man.get('vocab_size'):,}, meta {meta.get('V'):,}, rows {len(rows):,}, EOS {man.get('eos_token_id')}; "
        f"the head pads to {-(-len(rows) // HEAD_PAD) * HEAD_PAD:,}")
    moved = [i for i in range(min(BASE, len(rows))) if rows[i] != base.table[i]]
    sp = special_ids(base)
    res["D3 rows 0..131,071 are p1536's (EOS and the 356 specials did not move)"] = (
        not moved and len(rows) >= BASE and len(sp) == 356,
        f"{len(moved)} rows differ" + (f" (first {moved[:5]})" if moved else "") + f"; {len(sp)} specials")
    long = [i for i in range(BASE, len(rows)) if not 1 <= len(rows[i]) <= MAX_ROW_BYTES]
    res[f"D6 every row above 131,071 is 1 to {MAX_ROW_BYTES} bytes (KAS MAX_POS)"] = (
        not long, f"longest {max(map(len, rows[BASE:]), default=0)} bytes; {len(long):,} rows empty or longer" +
        (f" (first {long[:5]})" if long else ""))
    got = [b.decode("utf-8", "replace") for b in rows[layout.forced_start:layout.extra_start]]
    res[f"D7 rows {layout.forced_start:,}..{layout.extra_start - 1:,} are the 12 forced strings, in order"] = (
        got == FORCED_ROWS and man.get("forced_placeholders") == FORCED_ROWS and meta.get("forced") == FORCED_ROWS,
        "rows, MANIFEST and meta.json match" if got == FORCED_ROWS else f"rows {got[:3]}…, want {FORCED_ROWS[:3]}…")
    extra = rows[layout.extra_start:]
    by = Counter(script_of(b.decode("utf-8", "surrogateescape")) for b in extra)
    want = {k: v for k, v in layout.extra_by_script.items() if v}
    res[f"D8 rows {layout.extra_start:,}.. are the extra Indic rows, per script as variant_rule.json"] = (
        dict(by) == want, f"{len(extra):,} rows; " + ", ".join(f"{k} {by.get(k, 0):,}/{v:,}" for k, v in want.items()) +
        (f"; not Indic {by[None]:,}" if by.get(None) else ""))
    dups = duplicate_rows(rows)
    if duplicates:
        listed = [tuple(map(int, line.split("\t"))) for line in Path(duplicates).read_text().splitlines()[1:] if line]
        res["D10 duplicate rows computed from the rows == duplicate_rows.tsv"] = (
            listed == dups, f"{len(dups):,} computed, {len(listed):,} listed" +
            ("" if listed == dups else f"; first difference at {next((a, b) for a, b in zip(dups + [None], listed + [None]) if a != b)}"))
        s = ec.sha_file(duplicates)
        res["D10 duplicate_rows.tsv sha256 == the pin"] = (pin(s == DUPLICATES_SHA), f"{s[:16]}…")
    res[f"D10 {N_DUPLICATES:,} duplicate ids, {N_DISTINCT:,} distinct row strings (TSAI)"] = (
        pin(len(dups) == N_DUPLICATES and len(rows) - len(dups) == N_DISTINCT),
        f"{len(dups):,} duplicate ids, {len(rows) - len(dups):,} distinct")
    if byte_table:
        sha = {n: ec.sha_file(Path(byte_table) / n) for n in BYTE_TABLE_FILES}
        res["D9 plain byte table: files consistent, sha256 == the pins"] = (
            pin(sha == BYTE_TABLE_SHA), "; ".join(f"{n} {h[:12]}…" for n, h in sha.items()))
    if pickle_rows is not None and byte_table:
        broken = [i for i in range(max(len(rows), len(pickle_rows)))
                  if i >= len(rows) or i >= len(pickle_rows) or rows[i] != pickle_rows[i]]
        res["D5 plain byte table row == units_bytes.pkl row"] = (
            not broken, f"{len(rows):,} vs {len(pickle_rows):,} rows, {len(broken)} differ" + (f" (first {broken[:5]})" if broken else ""))
    return res


def check_encoder(enc, base, rows, docs, layout=FINAL, child=None):
    """docs: {pack: [texts]}"""
    res, per = {}, {}
    sp, forced_ids = special_ids(base), set(range(layout.forced_start, layout.extra_start))
    forced_id = {rows[i].decode("utf-8"): i for i in forced_ids}
    bad_rt = bad_range = bad_sp = bad_forced = n_forced = 0
    first, streams = [], []
    for pack, texts in docs.items():
        ids = enc.encode_batch(texts)
        streams.append(ids)
        p_tok = n_tok = 0
        for x, d in zip(texts, ids):
            if any(not 0 <= i < len(rows) for i in d):
                bad_range += 1
                first.append(pack)
                continue
            bad_sp += any(i in sp for i in d)
            ok = b"".join(rows[i] for i in d) == enc.normalize(x).encode("utf-8")
            bad_rt += not ok
            if not ok:
                first.append(pack)
            want_forced = [forced_id[p] for p, f in split_forced(x) if f]
            n_forced += len(want_forced)
            bad_forced += [i for i in d if i in forced_ids] != want_forced
            p_tok, n_tok = p_tok + len(base.encode(x)), n_tok + len(d)
        per[pack] = {"docs": len(texts), "p1536_tokens": p_tok, "tokens": n_tok,
                     "ratio": round(p_tok / n_tok, 3) if n_tok else None}
    n = sum(len(t) for t in docs.values())
    res["E1 round trip: bytes(encode(x)) == normalizer(x); ids < V; no special id"] = (
        bad_rt == bad_range == bad_sp == 0, f"{n:,} docs in {len(docs)} packs: {bad_rt} round-trip, {bad_range} out-of-range, "
                                            f"{bad_sp} special" + (f"; first in {first[:3]}" if first else ""))
    if getattr(enc, "facts", None):
        texts = [x for t in docs.values() for x in t]
        facts = enc.facts[:len(texts)]
        nfc_bad = sum(nfc != len(enc.normalize(x).encode("utf-8")) for x, (nfc, _) in zip(texts, facts))
        rt_bad = sum(rt == 0 for _, rt in facts)
        res["E1 encoder v2's own counts: n_bytes_nfc == normalizer(x) bytes; its round-trip flag"] = (
            nfc_bad == rt_bad == 0, f"{nfc_bad} byte counts differ, {rt_bad} docs flagged" +
            ("" if any(rt is not None for _, rt in facts) else " (run serve with `check` for the flag)"))
    res["E4 each forced string is its one forced id, in order; no other forced id"] = (
        bad_forced == 0, f"{n_forced:,} forced strings in the text; {bad_forced} docs wrong")
    all_ids = [d for s in streams for d in s]
    s0 = ec.ids_sha(all_ids)
    again = ec.ids_sha([enc.encode(x) for texts in docs.values() for x in texts])
    other = child() if child else None
    res["E3 determinism: encode_batch == encode" + (" == fresh process" if child else "")] = (
        again == s0 and other in (None, s0), f"id stream sha256 {s0[:16]}…")
    tot_p, tot_n = sum(v["p1536_tokens"] for v in per.values()), sum(v["tokens"] for v in per.values())
    res["N2 NOTE: p1536 tokens / tokens"] = (None, f"{tot_p / tot_n:.3f}x overall (briefing: about 1.67x)" if tot_n else "no tokens")
    return res, per, s0


def golden_texts(golden, name="golden_in.jsonl"):
    lines = Path(golden).joinpath(name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["text"] for line in lines if line.strip()]


def check_golden(enc, golden):
    """E5: #1510's conformance test, the sha256 of the u32 ids of golden_in.jsonl (EOS off)."""
    texts = golden_texts(golden)
    want = Path(golden).joinpath("golden_ids.sha256").read_text().split()[0]
    flat = [i for d in enc.encode_batch(texts) for i in d]
    got = hashlib.sha256(struct.pack(f"<{len(flat)}I", *flat)).hexdigest()
    return {"E5 golden ids: sha256 of the ids of golden_in.jsonl == golden_ids.sha256": (
        got == want == GOLDEN_IDS_SHA, f"{len(texts)} docs, {got[:16]}… (want {want[:16]}…)")}


def check_serve_golden(enc, golden):
    """E6: #1510's golden test of `serve ... check`: every round-trip flag 1 and the ids' sha256 (EOS off) == the golden."""
    golden = Path(golden)
    if not golden.joinpath("golden_serve_check_in.jsonl").is_file():
        return {"E6 NOTE: serve check golden": (None, f"no golden_serve_check_in.jsonl in {golden.name}/")}
    texts = golden_texts(golden, "golden_serve_check_in.jsonl")
    want = json.loads(golden.joinpath("golden_serve_check.json").read_text())
    start = len(enc.facts)
    flat = [i for d in enc.encode_batch(texts) for i in d]
    flags = [rt for _, rt in enc.facts[start:]]
    got = hashlib.sha256(struct.pack(f"<{len(flat)}I", *flat)).hexdigest()
    ok = (flags == [1] * len(texts) and len(texts) == want["documents"] and len(flat) == want["ids"]
          and got == want["ids_sha256"] == SERVE_CHECK_IDS_SHA)
    return {"E6 serve check: every round-trip flag 1; ids sha256 == golden_serve_check.json": (
        ok, f"{len(texts)} docs, {len(flat)} ids, flags {sum(f == 1 for f in flags)}/{len(texts)} are 1"
            + ("" if None not in flags else " (run serve with `check`)") + f", {got[:16]}… (want {want['ids_sha256'][:16]}…)")}


def sample_docs(folder, limit=None):
    """{pack: [texts]} from sample-1pct shards, decoded with p1536 (the shard id names its pack)."""
    base = ec.Encoder(ec.RELEASE / "tokenizer.json")
    out = defaultdict(list)
    for sid, body, _ in cc.shard_docs(folder):
        pack = sid.rsplit("-", 2)[0]                                  # <pack>-<split>-<n>
        if limit is None or len(out[pack]) < limit:
            out[pack].append(base.decode_text(body))
    return dict(sorted(out.items()))


def stand_in_rows(base, docs, layout=FINAL):
    """Our own rows in the final layout (NOT KE2's): learned = the most frequent joined 2- and 3-token runs of p1536 in the
    docs, at most 32 bytes; the 12 forced rows; extra Indic rows by layout.extra_by_script from the next most frequent
    runs of each script, topped up with short strings of that script's letters when the docs have too few."""
    import numpy as np
    tb, sp = base.table, special_ids(base)
    cnt = Counter()
    for texts in docs.values():
        for ids in base.encode_batch(texts):
            for k in (2, 3):
                for j in range(len(ids) - k + 1):
                    w = ids[j:j + k]
                    if not sp.intersection(w):
                        b = b"".join(tb[i] for i in w)
                        if len(b) <= MAX_ROW_BYTES:
                            cnt[b] += 1
    ranked = [b for b, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))]
    if len(ranked) < layout.n_learned:
        raise SystemExit(f"only {len(ranked):,} runs in the docs, the layout needs {layout.n_learned:,}")
    learned = ranked[:layout.n_learned]
    by = defaultdict(list)
    for b in ranked[layout.n_learned:]:
        s = script_of(b.decode("utf-8", "surrogateescape"))
        if s:
            by[s].append(b)
    extra, seen = [], set(ranked)
    for name, lo, hi in SCRIPTS:
        need = layout.extra_by_script.get(name, 0)
        have = by[name][:need]
        letters = [chr(c) for c in range(lo, hi + 1) if chr(c).isalpha()]
        rng = np.random.default_rng(lo)
        while len(have) < need:
            b = "".join(rng.choice(letters, size=int(rng.integers(2, 10)))).encode("utf-8")
            if b not in seen and len(b) <= MAX_ROW_BYTES:
                seen.add(b)
                have.append(b)
        extra += have
    return list(tb) + learned + [t.encode() for t in FORCED_ROWS] + extra


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--package", type=Path, help="the unpacked dictionary package (MANIFEST.json, tables/)")
    ap.add_argument("--byte-table", type=Path, help="the plain byte table folder (byte_table_lengths.u8, _bytes.bin, _offsets.u32)")
    ap.add_argument("--duplicates", type=Path, help="duplicate_rows.tsv (#1510 docs/)")
    ap.add_argument("--encoder-cmd", help="encoder v2's serve command (see the module text)")
    ap.add_argument("--eos", type=int, help="the EOS id the serve command appends (removed before the checks); without it the command's EOS must be -1")
    ap.add_argument("--field", default="text", help="the serve command's text field")
    ap.add_argument("--encoder-bin", type=Path, help="the encoder v2 binary, for its sha256")
    ap.add_argument("--golden", type=Path, help="#1510's golden/ folder (golden_in.jsonl, golden_ids.sha256); encoder v2 only")
    ap.add_argument("--sample-1pct", type=Path)
    ap.add_argument("--per-pack", type=int, default=None, help="at most this many docs per pack")
    ap.add_argument("--stand-in", action="store_true", help="the package is our own stand-in: the D1 pins are notes")
    ap.add_argument("--build-stand-in", type=Path)
    ap.add_argument("--out", type=Path, default=HERE / "results_dict")
    ap.add_argument("--child-sha", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if ec.sha_file(ec.RELEASE / "tokenizer.json") != ec.pinned_sha():
        sys.exit("release/tokenizer.json is not the tokenizer pinned in release/SHA256SUMS")
    base = ec.Encoder(ec.RELEASE / "tokenizer.json")
    docs = {"fixture": [t for n, t in ec.FIXTURE if n != "specials_in_text"]}
    if a.sample_1pct:
        docs.update(sample_docs(a.sample_1pct, a.per_pack))
    if a.build_stand_in:
        print(write_package(a.build_stand_in, stand_in_rows(base, docs), "Team 3 stand-in"))
        return
    if a.golden:                                            # #1510's golden documents: 49 forced strings, e.g. <<EMAIL>>
        docs["golden"] = golden_texts(a.golden)
        if (a.golden / "golden_serve_check_in.jsonl").is_file():    # 20 more: empty doc, 400-char word, placeholders
            docs["golden"] += golden_texts(a.golden, "golden_serve_check_in.jsonl")
    man, meta, rows = load_package(a.package, a.byte_table)
    enc = CmdEncoder(a.encoder_cmd, base, a.eos, a.field) if a.encoder_cmd else ReferenceEncoder(base, rows)
    if a.child_sha:
        print(ec.ids_sha([d for texts in docs.values() for d in enc.encode_batch(texts)]))
        if a.encoder_cmd:
            enc.close()
        return

    def child():
        argv = [sys.executable, str(Path(__file__).resolve()), "--package", str(a.package), "--child-sha", "--field", a.field]
        argv += ["--byte-table", str(a.byte_table)] if a.byte_table else []
        argv += ["--sample-1pct", str(a.sample_1pct)] if a.sample_1pct else []
        argv += ["--per-pack", str(a.per_pack)] if a.per_pack else []
        argv += ["--golden", str(a.golden)] if a.golden else []
        argv += ["--encoder-cmd", a.encoder_cmd] if a.encoder_cmd else []
        argv += ["--eos", str(a.eos)] if a.eos is not None else []
        return subprocess.run(argv, capture_output=True, text=True, check=True).stdout.strip()

    t0 = time.time()
    res = check_package(man, meta, rows, base, folder=a.package, encoder_sha=None if a.stand_in else ENCODER_SHA,
                        pickle_rows=load_pickle_rows(a.package) if a.byte_table else None, byte_table=a.byte_table,
                        duplicates=a.duplicates, stand_in=a.stand_in)
    if a.encoder_bin:
        b = ec.sha_file(a.encoder_bin)
        res["D1 encoder binary sha256 == encoder v2's"] = (b == ENCODER_SHA, f"{b[:8]}…{b[-4:]}")
    r, per, s0 = check_encoder(enc, base, rows, docs, child=child)
    res.update(r)
    if a.golden and a.encoder_cmd:
        res.update(check_golden(enc, a.golden))
        res.update(check_serve_golden(enc, a.golden))
    else:
        res["E5 NOTE: golden ids"] = (None, "runs with encoder v2 only (--encoder-cmd and --golden)")
        res["E6 NOTE: serve check golden"] = (None, "runs with encoder v2 only (--encoder-cmd ... check and --golden)")
    if a.encoder_cmd:
        enc.close()                                         # a worker that exits non-zero or will not stop fails the run
    ok = all(v[0] is not False for v in res.values())
    for k, (p, d) in res.items():
        print(f"[{ec.lab(p)}] {k}: {d}")
    print(f"RESULT: {'PASS' if ok else 'FAIL'} ({sum(v[0] is False for v in res.values())} failed, "
          f"{sum(v[0] is None for v in res.values())} notes), {time.time() - t0:.0f} s")
    import tokenizers
    rep = {"task": "T03 Lab 6: checks on encoder v2 with the final dictionary", "pinned_dictionary_sha256": DICT_SHA,
           "pinned_version": VERSION, "package_dictionary_sha256": man.get("dictionary_sha256"), "stand_in": a.stand_in,
           "encoder": "encoder v2 (--encoder-cmd)" if a.encoder_cmd else "ReferenceEncoder (stand-in)",
           "tokenizer_sha256": ec.pinned_sha(), "tokenizers": tokenizers.__version__, "python": platform.python_version(),
           "result": "PASS" if ok else "FAIL", "id_stream_sha256": s0, "packs": per,
           "checks": {k: {"pass": p, "detail": d} for k, (p, d) in res.items()}}
    a.out.with_suffix(".json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = ["# Checks on encoder v2 with the final dictionary (Lab 6, Team 3)", "",
          f"**Result: {rep['result']}** on {'a stand-in package (ours, not KE2’s) and the reference encoder' if a.stand_in else 'the package below'}. "
          f"Pinned: `{VERSION}`, dictionary_sha256 `{DICT_SHA}`, encoder v2 `{ENCODER_SHA[:8]}…{ENCODER_SHA[-4:]}`. "
          f"Package dictionary_sha256 `{man.get('dictionary_sha256')}`; p1536 `{ec.pinned_sha()}`; tokenizers {tokenizers.__version__}, CPU.", "",
          "| check | result | detail |", "|---|---|---|"]
    md += [f"| {k} | {ec.lab(p)} | {d.replace('|', '&#124;')} |" for k, (p, d) in res.items()]
    if a.stand_in:
        md += ["", "The stand-in has the final layout (1,287,967 rows) with our own rows: learned = the 1,000,000 most frequent "
                   "joined 2- and 3-token runs of p1536 in sample-1pct of at most 32 bytes; TSAI's 12 forced rows; extra Indic "
                   "rows per script as variant_rule.json, from the next most frequent runs of each script and topped up with "
                   "short strings of that script's letters (sample-1pct has no Punjabi pack). It is built from the documents it is "
                   "tested on, so the ratios below are in-sample and say nothing about KE2's dictionary."]
    md += ["", "| pack | docs | p1536 tokens | tokens | p1536 / tokens |", "|---|---:|---:|---:|---:|"]
    md += [f"| {k} | {v['docs']:,} | {v['p1536_tokens']:,} | {v['tokens']:,} | {v['ratio']} |" for k, v in per.items()]
    a.out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
