"""The native prompt protocol of the G5 RL adapter (PT-002).

SFT encodes with sft/native_codec.NativeCodec: the final dictionary's unit encoder plus the structural splicer
(chat-format/splice_encode.ChatSplicer), which places the chat markers by code. RL must condition on exactly the same ids,
so the adapter's prompts go through the same codec object, not through tokenizer JSON (week2.artifacts.encode).

This object owns, in one place: the splicer, the dictionary / encoder / marker pins, the stop set and the VALID vocabulary size.
The model head is padded to a larger width than the dictionary (for example 1,288,064 columns for 1,287,967 ids); the padded-only
columns can never be a real token. restrict() cuts them off the logits before every softmax, argmax, multinomial and log-softmax,
for the sampler (actor) and for scoring (learner) alike, so both use the same distribution.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent  # teams/10-post-training


class NativeProtocolError(ValueError):
    """The native protocol is missing, unpinned or inconsistent with the model. The run is refused."""


def _sft_native_codec():
    p = str(TEAM / "sft")
    if p not in sys.path:
        sys.path.insert(0, p)
    import native_codec  # noqa: PLC0415  teams/10-post-training/sft/native_codec.py
    return native_codec


def _hex(v, what: str) -> str:
    if not (isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)):
        raise NativeProtocolError(f"{what} must be a lower-case hex sha256")
    return v


class NativeProtocol:
    def __init__(self, codec, valid_vocab_size: int, pins: dict):
        self.codec = codec
        self.splicer = codec.splicer
        self.markers = dict(codec.markers)
        if isinstance(valid_vocab_size, bool) or not isinstance(valid_vocab_size, int):
            raise NativeProtocolError(f"valid_vocab_size must be an exact integer, got {valid_vocab_size!r}")
        self.valid_vocab_size = valid_vocab_size
        if self.valid_vocab_size <= 0:
            raise NativeProtocolError("valid_vocab_size must be positive")
        if max(self.markers.values()) >= self.valid_vocab_size:
            raise NativeProtocolError("a marker id lies outside the valid vocabulary")
        loaded = (getattr(codec, "provenance", {}) or {}).get("vocab_size")
        if isinstance(loaded, bool) or not isinstance(loaded, int) or loaded <= 0:
            raise NativeProtocolError(f"the loaded codec declares no valid vocabulary size (vocab_size {loaded!r})")
        if self.valid_vocab_size != loaded:      # V3-PT-003: the bound is the verified dictionary's, never a free configuration value
            raise NativeProtocolError(f"valid_vocab_size {self.valid_vocab_size} is not the loaded dictionary's vocab_size {loaded} "
                                      "(the padded head width is a different number)")
        self.pins = {"dictionary_sha256": _hex(pins.get("dictionary_sha256"), "dictionary_sha256"),
                     "encoder_sha256": _hex(pins.get("encoder_sha256"), "encoder_sha256")}
        prov = getattr(codec, "provenance", {}) or {}
        for key, want in self.pins.items():  # the declared pin must be the pin of what was actually loaded
            if prov.get(key) != want:
                raise NativeProtocolError(f"{key}: declared {want}, loaded {prov.get(key)}")

    @classmethod
    def from_config(cls, ncfg: dict, base: Path) -> "NativeProtocol":
        """ncfg: {dictionary_dir, encoder, dictionary_sha256, encoder_sha256[, valid_vocab_size]}; valid_vocab_size is the loaded dictionary's and may be omitted. Loads the real dictionary and
        encoder through NativeCodec.from_dirs; needs the final assets (ImportError / missing files refuse the build)."""
        unknown = set(ncfg) - {"dictionary_dir", "encoder", "dictionary_sha256", "encoder_sha256", "valid_vocab_size", "threads"}
        if unknown:
            raise NativeProtocolError(f"unknown native keys {sorted(unknown)}")
        for key in ("dictionary_dir", "encoder", "dictionary_sha256", "encoder_sha256"):
            if ncfg.get(key) is None:
                raise NativeProtocolError(f"native.{key} is required")
        d, enc = (base / ncfg["dictionary_dir"]).resolve(), (base / ncfg["encoder"]).resolve()
        if not d.is_dir() or not enc.is_file():
            raise NativeProtocolError(f"native dictionary or encoder not present: {d} / {enc}")
        codec = _sft_native_codec().NativeCodec.from_dirs(str(d), str(enc), threads=int(ncfg.get("threads", 2)))
        # the bound comes from the loaded dictionary; a config that repeats it must repeat it exactly (no coercion)
        declared = codec.provenance.get("vocab_size") if ncfg.get("valid_vocab_size") is None else ncfg["valid_vocab_size"]
        return cls(codec, declared,
                   {"dictionary_sha256": ncfg["dictionary_sha256"], "encoder_sha256": ncfg["encoder_sha256"]})

    # prompts -----------------------------------------------------------------------------------
    def encode(self, text: str) -> list[int]:
        """Ids of a rendered prefix, exactly as SFT encodes the same text (same splicer, same dictionary)."""
        ids = [int(i) for i in self.splicer.encode(text)]
        if ids and (min(ids) < 0 or max(ids) >= self.valid_vocab_size):
            raise NativeProtocolError("the encoder produced an id outside the valid vocabulary")
        return ids

    # logits ------------------------------------------------------------------------------------
    def restrict(self, logits: torch.Tensor) -> torch.Tensor:
        return restrict_logits(logits, self.valid_vocab_size)

    def identity(self) -> dict:
        """Everything a saved RL state must agree on for the native route (goes into the resume identity)."""
        return {"contract": getattr(self.codec, "provenance", {}).get("contract"), **self.pins,
                "valid_vocab_size": self.valid_vocab_size,
                "markers_sha256": hashlib.sha256(json.dumps(sorted(self.markers.items())).encode()).hexdigest()}


def restrict_logits(logits: torch.Tensor, valid_vocab: int | None) -> torch.Tensor:
    """logits[..., :valid_vocab], a view (no copy). The padded-only columns leave the distribution entirely, so
    a padded column with the highest logit is never sampled and never enters a normaliser. valid_vocab None: unchanged."""
    if valid_vocab is None or valid_vocab >= logits.shape[-1]:
        return logits
    return logits[..., :valid_vocab]
