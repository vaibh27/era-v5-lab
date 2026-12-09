"""Splice encoder: chat and FIM markers as single ids, everything else through the production unit encoder.

Why: the production encoder (supertok_enc with the final dictionary) reads every byte as plain text, so the string "<|im_start|>" comes out as
several unit ids, not as the marker id. The markers must be placed by code. This module cuts a text at the marker strings, encodes the pieces between
them with the encoder (no EOS), and puts the marker ids in between. Markers come from the dictionary's tokenizer_p1536.json (added_tokens); the
reserved strings (subagent_call, subagent_return) stay plain text, as special_tokens_v1.md says.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

# special_tokens_v1.md: the live markers (ids come from the tokenizer file, never written here)
LIVE_MARKERS = (
    "<|im_start|>", "<|im_end|>", "<|think|>", "<|/think|>", "<|tool_call|>", "<|/tool_call|>", "<|tool_result|>", "<|/tool_result|>",
    "<|endoftext|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|file_sep|>", "<|repo_name|>",
)
_HEADER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\n")   # the role line that follows <|im_start|>
RESERVED_PLAIN = ("<|subagent_call|>", "<|subagent_return|>")


def load_marker_ids(tokenizer_json: str | Path) -> dict[str, int]:
    """marker string -> id, from added_tokens of the frozen tokenizer file. Raises when a live marker is missing."""
    d = json.load(open(tokenizer_json, encoding="utf-8"))
    ids = {t["content"]: int(t["id"]) for t in d.get("added_tokens", [])}
    missing = [m for m in LIVE_MARKERS if m not in ids]
    if missing:
        raise ValueError(f"markers missing from the tokenizer file: {missing}")
    return {m: ids[m] for m in LIVE_MARKERS}


def payload_markers(messages: Sequence[dict]) -> list[tuple[int, str, str]]:
    """Marker spellings inside message PAYLOADS (content, reasoning, tool call name and arguments): [(message index, field, marker)].
    The splicer cuts the assembled text at every marker spelling, so a payload that holds one would become a control id.
    Callers must refuse (or escape) such a message before they render: render.py does (_reject_specials); this is the same
    check for any other path, and a test of it."""
    import json as _json
    found = []
    for i, m in enumerate(messages):
        fields = {k: m[k] for k in ("content", "reasoning", "think") if isinstance(m.get(k), str)}
        for j, call in enumerate(m.get("tool_calls") or []):
            fields[f"tool_calls[{j}]"] = _json.dumps(call, ensure_ascii=False)
        for field, text in fields.items():
            found += [(i, field, mk) for mk in LIVE_MARKERS if mk in text]
    return found


class ChatSplicer:
    """encode_fn: list[str] -> list of uint32 arrays, no EOS, each text alone (UnitTokenizer(eos=False).encode_batch(...) ids)."""

    def __init__(self, encode_fn: Callable[[Sequence[str]], list], markers: dict[str, int], decode_rows: Callable[[Sequence[int]], bytes] | None = None):
        self.encode_fn, self.markers, self.decode_rows = encode_fn, dict(markers), decode_rows
        self._by_id = {v: k for k, v in self.markers.items()}
        self._re = re.compile("(" + "|".join(re.escape(m) for m in sorted(self.markers, key=len, reverse=True)) + ")")

    def split(self, text: str) -> list[tuple[str, str]]:
        """[("marker", "<|im_start|>"), ("text", "user\\n"), ...]; empty pieces are dropped."""
        out = []
        for part in self._re.split(text):
            if not part:
                continue
            out.append(("marker", part) if part in self.markers else ("text", part))
        return out

    def segments(self, text: str) -> list[tuple[str, str]]:
        """The structural segmentation of a text: marker pieces, and text pieces cut at the end of every turn header.
        [("marker", "<|im_start|>"), ("text", "assistant\\n"), ("text", "body"), ("marker", "<|im_end|>"), ...].
        It depends on the text alone, never on which turns are loss targets (PT-003): the ids of a text are one fixed sequence and a
        mask is applied to them afterwards. The header cut is also the cut a rollout has (prompt ids, then sampled ids)."""
        out, after_start = [], False
        for kind, p in self.split(text):
            if kind == "text" and after_start:
                m = _HEADER.match(p)
                if m and m.end() < len(p):
                    out += [("text", p[: m.end()]), ("text", p[m.end():])]
                    after_start = False
                    continue
            out.append((kind, p))
            after_start = kind == "marker" and p == "<|im_start|>"
        return out

    def encode(self, text: str) -> np.ndarray:
        return self.encode_batch([text])[0]

    def encode_batch(self, texts: Sequence[str]) -> list[np.ndarray]:
        pieces = [self.segments(t) for t in texts]
        flat = [p for ps in pieces for kind, p in ps if kind == "text"]
        enc = iter(self.encode_fn(flat) if flat else [])
        out = []
        for ps in pieces:
            ids: list[np.ndarray] = []
            for kind, p in ps:
                ids.append(np.array([self.markers[p]], dtype=np.uint32) if kind == "marker" else np.asarray(next(enc), dtype=np.uint32))
            out.append(np.concatenate(ids) if ids else np.zeros(0, dtype=np.uint32))
        return out

    def decode(self, ids: Sequence[int]) -> str:
        """Marker ids give their strings, other ids their bytes (needs decode_rows). The inverse of encode, up to the encoder's normalisation."""
        if self.decode_rows is None:
            raise ValueError("decode needs decode_rows")
        out, run = [], []
        for i in map(int, ids):
            if i in self._by_id:
                if run:
                    out.append(self.decode_rows(run).decode("utf-8"))
                    run = []
                out.append(self._by_id[i])
            else:
                run.append(i)
        if run:
            out.append(self.decode_rows(run).decode("utf-8"))
        return "".join(out)

    def encode_with_layout(self, text: str, spans: Sequence[tuple[int, int]]):
        """encode_with_mask plus the layout: (ids, mask, segments) with segments = [(kind, text, char_start, char_end, tok_start, tok_end)],
        one per structural segment, so a caller can place turn boundaries in token positions."""
        return self.encode_layouts([(text, spans)])[0]

    def encode_layouts(self, items: Sequence[tuple[str, Sequence[tuple[int, int]]]]):
        """encode_with_layout for many (text, spans) at once: every text piece of every item goes through ONE encode_fn call (PT-009), and
        each item keeps its own layout and mask. The ids of an item are those of encode_with_layout alone (the encoder reads each text
        on its own, so batching changes the call pattern, not the ids)."""
        import bisect
        planned = []
        for text, spans in items:
            spans = sorted((int(a), int(b)) for a, b in spans)
            pieces, pos = [], 0
            for kind, p in self.segments(text):
                pieces.append((kind, p, pos, pos + len(p)))
                pos += len(p)
            edges = {a for _, _, a, _ in pieces} | {b for _, _, _, b in pieces}
            for a, b in spans:
                for e in (a, b):
                    if e not in edges:
                        raise ValueError(f"span edge {e} is not on a structural boundary of the text; selecting it would change the ids")
            planned.append((spans, pieces))
        flat = [p for _, pieces in planned for k, p, _, _ in pieces if k == "text"]
        enc = iter(self.encode_fn(flat) if flat else [])
        out = []
        for spans, pieces in planned:
            starts = [a for a, _ in spans]
            ids: list[int] = []
            mask: list[int] = []
            segs = []
            for kind, p, a, b in pieces:
                i = bisect.bisect_right(starts, a) - 1
                inside = int(i >= 0 and b <= spans[i][1])
                piece = [self.markers[p]] if kind == "marker" else [int(x) for x in np.asarray(next(enc))]
                segs.append((kind, p, a, b, len(ids), len(ids) + len(piece)))
                ids += piece
                mask += [inside] * len(piece)
            out.append((np.array(ids, dtype=np.uint32), np.array(mask, dtype=np.uint8), segs))
        return out

    def encode_with_mask(self, text: str, spans: Sequence[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
        """ids and a 0/1 mask. The ids are exactly encode(text): the segmentation is structural (segments), and the mask is applied
        afterwards. spans are character ranges of the train spans in text (convert.train_spans: an assistant body plus its <|im_end|>);
        both edges of every span must lie on a segment boundary, else ValueError (a span edge inside a segment would need a cut that
        changes the ids). A token is 1 only if its segment lies fully inside one span (the rule of convert.token_mask)."""
        ids, mask, _ = self.encode_with_layout(text, spans)
        return ids, mask
