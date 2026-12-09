"""The pilot envelope of native SFT preparation and consumption, shared by the receipt writer (sft_slice_v1.py) and the consumer (sft_g5.py).

Rows alone do not bound memory: a CPU canary (2,000 records of 4,096 tokens) retained about 52 bytes per token in the consumer's row list and
took about 11 bytes per token on disk. 40 million retained tokens is therefore about 2 GiB, and a 512 MiB file is about 47 million tokens. A source
over these limits is refused before a model is built; it is not cropped or sampled.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

MAX_RETAINED_TOKENS = 40_000_000
MAX_FILE_BYTES = 512 * 2**20
MAX_RECORD_BYTES = 4 * 2**20
SHARD_ROUTE = ("a larger source needs immutable shard files, an index, a bounded shuffle and a durable cursor bound to the shard identities, "
               "which this capstone does not wire")


def stream_sha256(path) -> str:
    """sha256 of a file read in blocks: no second copy of the file in memory."""
    h = hashlib.sha256()
    with open(Path(path), "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()
