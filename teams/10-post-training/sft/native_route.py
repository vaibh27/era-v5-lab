"""The native SFT route for the wrappers (run_ocr2, sft_v1_records, the G5 job): one place that opens, verifies and pins the codec.

A wrapper's manifest names the route with a `native` block (the legacy route is the separate `tokenizer` block, never both):

    {"dictionary_dir": ..., "encoder": ..., "dictionary_sha256": <64 hex>, "encoder_sha256": <64 hex>}

check_block() verifies it without starting the encoder (the dictionary payload files, the dictionary digest, the encoder file's sha256;
an absent encoder is a refusal, never a fallback to the legacy tokenizer). open_codec() then builds the codec for the run.
native_args() gives the exact convert.py command line of the route. recheck_row() recomputes a persisted record from its text.
"""
from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEYS = ("dictionary_dir", "encoder", "dictionary_sha256", "encoder_sha256")
SHA = re.compile(r"[0-9a-f]{64}")
ROUTE = "native"
LEGACY_ROUTE = "legacy-tokenizer"


class NativeRouteError(ValueError):
    """The native route is not usable as declared; the message names what is missing or different."""


def native_codec_module():
    name = "g10_native_codec_for_routes"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / "native_codec.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def check_block(block, at=Path) -> dict:
    """Resolve and verify a native block. Raises NativeRouteError; starts no process."""
    if not isinstance(block, dict) or any(not isinstance(block.get(k), str) or not block[k] for k in KEYS):
        raise NativeRouteError(f"the native block needs {', '.join(KEYS)} (all set)")
    for k in ("dictionary_sha256", "encoder_sha256"):
        if not SHA.fullmatch(block[k]):
            raise NativeRouteError(f"native.{k} must be 64 lowercase hex characters")
    out = dict(block, dictionary_dir=str(at(block["dictionary_dir"])), encoder=str(at(block["encoder"])))
    enc = Path(out["encoder"])
    if not enc.is_file():
        raise NativeRouteError(f"encoder {enc} not found: the native route needs the encoder binary (there is no fallback to the legacy tokenizer)")
    if hashlib.sha256(enc.read_bytes()).hexdigest() != block["encoder_sha256"]:
        raise NativeRouteError(f"encoder {enc} is not the pinned encoder {block['encoder_sha256'][:12]}...")
    nc = native_codec_module()
    try:
        nc.verify_dictionary(out["dictionary_dir"], expect_sha=block["dictionary_sha256"])
    except ImportError as exc:
        raise NativeRouteError(f"the dictionary cannot be verified here: {exc}") from exc
    except (RuntimeError, OSError, ValueError, KeyError) as exc:      # RuntimeError: tokenize_stage.DictionaryError
        raise NativeRouteError(f"dictionary {out['dictionary_dir']} is not the pinned dictionary: {exc}") from exc
    return out


def approved(block: dict, pack_policy: dict) -> bool:
    """Is this dictionary and encoder pair listed in the policy's pack.approved_native_codec?"""
    return any(p.get("dictionary_sha256") == block["dictionary_sha256"] and p.get("encoder_sha256") == block["encoder_sha256"]
               for p in pack_policy.get("approved_native_codec", []))


def open_codec(block: dict, threads: int = 2):
    """The NativeCodec of a checked block (starts the encoder worker)."""
    block = check_block(block)
    codec = native_codec_module().NativeCodec.from_dirs(block["dictionary_dir"], block["encoder"], threads, expect_sha=block["dictionary_sha256"])
    if codec.provenance["encoder_sha256"] != block["encoder_sha256"]:
        raise NativeRouteError("the opened encoder is not the pinned encoder")
    return codec


def native_args(block: dict, heldout_families=None) -> list:
    """The convert.py arguments of the native route. Without a heldout registry file the opt-out is explicit."""
    args = ["--dictionary-dir", block["dictionary_dir"], "--encoder", block["encoder"], "--expect-dictionary-sha", block["dictionary_sha256"]]
    return args + (["--heldout-families", str(heldout_families)] if heldout_families else ["--no-heldout-registry"])


def recheck_row(row: dict, codec, enc=None) -> str | None:
    """None when a persisted record is exactly what the codec makes of its text and train spans; else the reason:
    'not_a_record' (no schema, ids or mask), 'invalid_record' (validate_record), 'mask_mismatch' (ids or mask differ from a re-encode).
    `enc` is (ids, mask) already computed for the row (a batched caller), else computed here."""
    nc = native_codec_module()
    text, spans = row.get("text"), row.get("train_spans")
    if row.get("schema") != nc.SCHEMA or not isinstance(row.get("input_ids"), list) or not isinstance(row.get("loss_mask"), list):
        return "not_a_record"
    try:
        nc.validate_record(row, expect_codec=codec.expectation())
    except (ValueError, KeyError, TypeError):
        return "invalid_record"
    if enc is None:
        ids, mask, _ = codec.splicer.encode_with_layout(text, spans)
        enc = ([int(i) for i in ids], [int(m) for m in mask])
    return None if (row["input_ids"], row["loss_mask"]) == enc else "mask_mismatch"


def encode_rows(codec, rows: list) -> list:
    """(ids, mask) of each row's text and train spans in one encoder call; None for a row that has no text or spans."""
    at = [i for i, r in enumerate(rows) if isinstance(r, dict) and isinstance(r.get("text"), str) and isinstance(r.get("train_spans"), list)]
    out = [None] * len(rows)
    if at:
        for i, (ids, mask, _) in zip(at, codec.splicer.encode_layouts([(rows[i]["text"], [tuple(s) for s in rows[i]["train_spans"]]) for i in at])):
            out[i] = ([int(x) for x in ids], [int(m) for m in mask])
    return out
