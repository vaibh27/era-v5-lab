"""The production SFT codec (PT-001): the final dictionary's unit encoder with the structural splicer, persisted SFT records, and their reader.

convert.convert(..., codec=NativeCodec) encodes rendered chats through this instead of tokenizers.Tokenizer.from_file (the legacy path,
still available with --tokenizer and kept separate). A record holds, together, what training needs: input_ids, the loss mask, the turn
boundaries (token offsets, role, ORIGINAL source turn index, whether the turn is a target) and the codec provenance.
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent
SCHEMA = "sft-record-v1"
EXPECT_KEYS = ("dictionary_sha256", "encoder_sha256", "p1536_tokenizer_sha256", "vocab_size", "contract")
CONTRACT = "structural-segments-v1"      # chat-format/splice_encode.py: ids do not depend on which turns are targets


def _splicer_module():
    path = str(TEAM / "chat-format")
    if path not in sys.path:
        sys.path.insert(0, path)
    import splice_encode
    return splice_encode


class TurnMismatch(ValueError):
    """The rendered text has a different number of turns than the source messages plus render's own effort system turn."""
    skip_reason = "rendered turns do not match the source messages"


def _tokenize_stage():
    pipe = str(TEAM.parent / "01-data-a" / "pipeline")
    if pipe not in sys.path:
        sys.path.insert(0, pipe)
    import tokenize_stage   # ImportError when the pipeline is absent: the caller decides
    return tokenize_stage


def _verified_dictionary(dictionary_dir, expect_sha: str | None = None):
    """Dictionary(verify=True): the manifest digest, expect_sha, and the size and sha256 of every payload file. DictionaryError otherwise."""
    return _tokenize_stage().Dictionary(str(dictionary_dir), verify=True, expect_sha=expect_sha)


def verify_dictionary(dictionary_dir, expect_sha: str | None = None) -> dict:
    """Verify a dictionary folder end to end (PT-011) and return its identity. Run at publication and at process start, not per row."""
    dic = _verified_dictionary(dictionary_dir, expect_sha)
    return {"dictionary_sha256": dic.sha, "dictionary_version": dic.version, "vocab_size": dic.vocab_size, "files": len(dic.manifest["files"])}


@dataclass
class NativeEncoding:
    ids: list
    mask: list
    turns: list


class NativeCodec:
    def __init__(self, splicer, provenance: dict, vocab_size: int | None = None):
        if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or vocab_size <= 0:
            raise ValueError("vocab_size is required: the number of VALID token ids of the dictionary (not the padded head width)")
        self.splicer = splicer
        self.provenance = dict(provenance, contract=CONTRACT, vocab_size=vocab_size, markers={m: int(i) for m, i in splicer.markers.items()})
        self.markers = splicer.markers

    @classmethod
    def from_encoder(cls, encode_fn, markers: dict, decode_rows=None, provenance: dict | None = None, vocab_size: int | None = None) -> "NativeCodec":
        se = _splicer_module()
        return cls(se.ChatSplicer(encode_fn, markers, decode_rows), provenance or {}, vocab_size)

    def expectation(self) -> dict:
        """The identity a consumer pins: what a record's codec provenance must equal (validate_record(expect_codec=...))."""
        return {k: self.provenance[k] for k in EXPECT_KEYS if k in self.provenance}

    def seal(self, rec: dict) -> dict:
        """Make a converter row a valid sft-record-v1 record: schema, codec provenance, content hash; validated against this codec."""
        rec.update(schema=SCHEMA, provenance={"codec": self.provenance})
        rec["content_sha256"] = content_hash(rec)
        validate_record(rec, expect_codec=self.expectation())
        return rec

    @classmethod
    def from_dirs(cls, dictionary_dir: str, encoder: str, threads: int = 2, expect_sha: str | None = None) -> "NativeCodec":
        """The final dictionary folder and the encoder binary. The dictionary is verified FIRST (manifest digest, expect_sha when given, and
        every payload file's size and sha256), once, here: a codec only exists for a verified dictionary (PT-011). sha256 pins go into the
        provenance, with the valid vocabulary size."""
        dic = _verified_dictionary(dictionary_dir, expect_sha)
        if not Path(encoder).is_file():
            raise FileNotFoundError(f"encoder {encoder} not found")
        from tokenize_stage import UnitTokenizer
        d = Path(dictionary_dir)
        tok = UnitTokenizer(dic, threads=threads, binary=str(encoder), eos=False, rt_check=False)
        se = _splicer_module()
        markers = se.load_marker_ids(d / "tokenizer_p1536.json")
        prov = {"dictionary_sha256": dic.sha, "dictionary_version": dic.version,
                "encoder_sha256": hashlib.sha256(Path(encoder).read_bytes()).hexdigest(),
                "p1536_tokenizer_sha256": hashlib.sha256((d / "tokenizer_p1536.json").read_bytes()).hexdigest()}
        return cls(se.ChatSplicer(lambda ts: [x.ids for x in tok.encode_batch(list(ts))], markers, decode_rows=tok.decode), prov, dic.vocab_size)

    def count(self, text: str) -> int:
        return len(self.splicer.encode(text))

    def count_many(self, texts) -> list[int]:
        return [len(x) for x in self.splicer.encode_batch(list(texts))] if texts else []

    def encode(self, text: str, spans, messages) -> NativeEncoding:
        ids, mask, segs = self.splicer.encode_with_layout(text, spans)
        return NativeEncoding([int(i) for i in ids], [int(m) for m in mask], turn_table(segs, messages))

    def encode_many(self, items) -> list:
        """encode for many (text, spans, messages) with ONE encoder call (PT-009). Each result is a NativeEncoding, or the counted skip
        reason (str) of a row whose turns do not match (TurnMismatch); any other error is raised."""
        out = []
        for (text, spans, messages), (ids, mask, segs) in zip(items, self.splicer.encode_layouts([(t, s) for t, s, _ in items]) if items else []):
            try:
                out.append(NativeEncoding([int(i) for i in ids], [int(m) for m in mask], turn_table(segs, messages)))
            except ValueError as exc:
                reason = getattr(exc, "skip_reason", None)
                if reason is None:
                    raise
                out.append(reason)
        return out


def turn_table(segs, messages) -> list[dict]:
    """[{role, source_turn, train, start, end}] in token offsets, one per rendered turn (<|im_start|> .. <|im_end|>). A rendered turn
    that is not a source message (render's effort system turn, the adapter's tools turn) has source_turn None."""
    turns, cur = [], None
    for kind, p, _, _, a, b in segs:
        if kind == "marker" and p == "<|im_start|>":
            cur = {"start": a}
        elif cur is not None and "role" not in cur and kind == "text":
            cur["role"] = p.strip()
            cur["body"] = b                                  # first token after the role header: the loss mask starts here on a trained turn
        elif kind == "marker" and p == "<|im_end|>" and cur is not None:
            cur["end"] = b
            turns.append(cur)
            cur = None
    lead = 0 if messages and messages[0].get("role") == "system" else 1      # render() adds an effort system turn first otherwise
    if len(turns) != len(messages) + lead:
        raise TurnMismatch(f"rendered turns ({len(turns)}) do not match the source messages ({len(messages)}) plus the effort turn ({lead})")
    for k, t in enumerate(turns):
        m = messages[k - lead] if 0 <= k - lead < len(messages) else None
        t["source_turn"] = None if m is None else m.get("turn", k - lead)
        t["train"] = bool(m is not None and t["role"] == "assistant" and m.get("train", True))
    return turns


def build_record(rec_id: str, set_id: str, codec: NativeCodec, text: str, spans, messages, effort: str, source_id=None) -> dict:
    enc = codec.encode(text, spans, messages)
    rec = {"id": rec_id, "set": set_id, "effort": effort, "input_ids": enc.ids, "loss_mask": enc.mask, "turns": enc.turns,
           "train_turns": [t["source_turn"] for t in enc.turns if t["train"]]}
    if source_id is not None:
        rec["source_id"] = source_id
    return codec.seal(rec)


def content_hash(rec: dict) -> str:
    """sha256 of the ids, mask and turn table: detects any change to a record after it was sealed (a hash, not a signature)."""
    body = json.dumps([rec["input_ids"], rec["loss_mask"], rec["turns"]], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def validate_record(rec: dict, expect_codec: dict | None = None) -> None:
    """Refuse a record that is not exactly what the codec writes (PT-010). Checks, without re-tokenising: the schema, the codec provenance
    (against expect_codec when a consumer pins one), integer ids inside the VALID vocabulary, turn boundaries that start with the pinned
    <|im_start|> and end with <|im_end|>, a trained turn that is an assistant turn with a source turn, a loss mask that equals exactly
    'body of every trained turn' (no header, no marker that opens a turn, no user, system or tool text), the source-turn list, and the
    content hash. Raises ValueError with the first problem."""
    for key in ("schema", "id", "input_ids", "loss_mask", "turns", "provenance"):
        if key not in rec:
            raise ValueError(f"record has no {key}")
    if rec["schema"] != SCHEMA:
        raise ValueError(f"unknown record schema {rec['schema']!r}")
    codec = rec["provenance"].get("codec") if isinstance(rec["provenance"], dict) else None
    if not isinstance(codec, dict):
        raise ValueError("record has no codec provenance")
    if expect_codec is not None:
        if not expect_codec:
            raise ValueError("expect_codec is empty: pin the dictionary and encoder digests the consuming run uses")
        for k, v in expect_codec.items():
            if codec.get(k) != v:
                raise ValueError(f"record codec {k} is {codec.get(k)!r}, this run expects {v!r}")
    vocab, markers = codec.get("vocab_size"), codec.get("markers")
    if not _is_int(vocab) or vocab <= 0:
        raise ValueError(f"record codec vocab_size is {vocab!r}")
    if not isinstance(markers, dict) or not all(_is_int(markers.get(m)) for m in ("<|im_start|>", "<|im_end|>")):
        raise ValueError("record codec has no markers for <|im_start|> and <|im_end|>")
    if codec.get("contract") != CONTRACT:
        raise ValueError(f"record codec contract is {codec.get('contract')!r}, expected {CONTRACT!r}")
    ids, mask = rec["input_ids"], rec["loss_mask"]
    n = len(ids)
    if len(mask) != n:
        raise ValueError(f"input_ids and loss_mask differ in length ({n} vs {len(mask)})")
    for i, x in enumerate(ids):
        if not _is_int(x) or not 0 <= x < vocab:
            raise ValueError(f"input_ids[{i}] is {x!r}: not an integer inside the vocabulary [0, {vocab})")
    start_id, end_id = markers["<|im_start|>"], markers["<|im_end|>"]
    expected = [0] * n
    prev_end = 0
    for t in rec["turns"]:
        if not (_is_int(t.get("start")) and _is_int(t.get("body")) and _is_int(t.get("end")) and prev_end <= t["start"] < t["body"] <= t["end"] <= n):
            raise ValueError(f"turn boundaries {t.get('start')}..{t.get('body')}..{t.get('end')} are not ordered inside the {n} ids")
        if ids[t["start"]] != start_id:
            raise ValueError(f"turn at {t['start']} does not start with <|im_start|>")
        if ids[t["end"] - 1] != end_id:
            raise ValueError(f"turn ending at {t['end']} does not end with <|im_end|>")
        prev_end = t["end"]
        if t["train"]:
            if t.get("role") != "assistant":
                raise ValueError(f"turn at {t['start']} is trained but its role is {t.get('role')!r}, not an assistant")
            if not _is_int(t.get("source_turn")):
                raise ValueError(f"trained turn at {t['start']} has no source turn")
            for i in range(t["body"], t["end"]):
                expected[i] = 1
    for i, m in enumerate(mask):
        if not _is_int(m) or m not in (0, 1):
            raise ValueError(f"loss_mask[{i}] is {m!r}")
        if m != expected[i]:
            raise ValueError(f"loss_mask[{i}] is 1 outside every trained assistant turn body (header, marker or context)" if m else
                             f"loss_mask[{i}] is 0 inside a trained assistant turn body")
    if "train_turns" in rec:
        derived = [t["source_turn"] for t in rec["turns"] if t["train"]]
        if None not in rec["train_turns"] and rec["train_turns"] != derived:
            raise ValueError(f"source turn identity: train_turns {rec['train_turns']} but the turn table trains source turns {derived}")
    if rec.get("content_sha256") != content_hash(rec):
        raise ValueError("content_sha256 is missing or does not match the ids, mask and turns")


def write_records(path, records, expect_codec: dict | None = None) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            validate_record(r, expect_codec)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_records(path, expect_codec: dict | None = None) -> list[dict]:
    """Read and validate every record. A consumer passes expect_codec (the pinned dictionary and encoder identity, NativeCodec.expectation())."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            validate_record(r, expect_codec)
            out.append(r)
    return out
