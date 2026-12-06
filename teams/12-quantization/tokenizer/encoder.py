#!/usr/bin/env python3
"""Inference encoder for tokenizer p1536: text -> the token ids the model was trained on (G12 with G3, plan of 5 Dec).

    from encoder import Encoder
    enc = Encoder()                          # teams/03-tokenizer/release/tokenizer.json, sha256 checked
    ids = enc.encode("भारत एक देश है")       # the ids training used for this text
    body = enc.completion_body("...", n_predict=64)   # llama-server /completion with the ids as the prompt

    python tokenizer/encoder.py --text "..."            # prints the ids as JSON

Why it exists: the GGUF format holds no normalizer, and llama.cpp's built-in split pattern for our tokenizer tells
capitals from lower case with ASCII ranges only. Text sent to llama.cpp is therefore cut differently from training on
some lines (results/gguf_roundtrip_p1536.md). Team 3's choice (5 Dec): the serving app encodes with this encoder and
sends ids; llama.cpp's own tokenizer is not used for prompts. Decoding through llama.cpp is exact for every id
(results/gguf_serving_ids_p1536.md), so generated ids can be turned into text by either side.

Nothing of the tokenizer is retyped here: the normalizer (NFC, then 15 plain Replace steps), the split pattern and the
merges are all read from the frozen tokenizer.json, which is refused unless it has the frozen sha256. The call is the
training data's own (teams/01-data-a/shards/shard_writer.py): encode with add_special_tokens=False, no BOS; a training
document ends with one <|endoftext|> (document()).

Special-token strings: like training, encode() turns a literal "<|im_start|>" in the text into the special id. Text from
a user should go through encode(text, parse_special=False), which tokenizes such strings as plain text, so a user cannot
inject a special token; the chat template's own specials are added by the caller.
"""
from __future__ import annotations

import argparse, hashlib, json, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DEFAULT_TOKENIZER = REPO / "teams" / "03-tokenizer" / "release" / "tokenizer.json"
P1536_SHA256 = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"   # frozen (TSAI, 15 Nov); #1292
EOS = "<|endoftext|>"


class Encoder:
    """The frozen tokenizer, checked by sha256. sha256=None accepts any file (tests only)."""

    def __init__(self, path: str | Path = DEFAULT_TOKENIZER, sha256: str | None = P1536_SHA256):
        from tokenizers import Tokenizer
        data = Path(path).read_bytes()
        self.sha256 = hashlib.sha256(data).hexdigest()
        if sha256 is not None and self.sha256 != sha256:
            raise ValueError(f"{path}: sha256 {self.sha256}, expected {sha256} (the frozen p1536 tokenizer.json)")
        text = data.decode("utf-8")
        self.tok = Tokenizer.from_str(text)
        self.literal = Tokenizer.from_str(text)      # the same, with special-token strings tokenized as plain text
        self.literal.encode_special_tokens = True
        eos = self.tok.token_to_id(EOS)
        if eos is None:
            raise ValueError(f"{path}: no {EOS} token")
        self.eos_id = eos

    def normalize(self, text: str) -> str:
        """The text as training saw it (tokenizer.json's own normalizer)."""
        return self.tok.normalizer.normalize_str(text) if self.tok.normalizer is not None else text

    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        return (self.tok if parse_special else self.literal).encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts: list[str], parse_special: bool = True) -> list[list[int]]:
        return [e.ids for e in (self.tok if parse_special else self.literal).encode_batch(texts, add_special_tokens=False)]

    def document(self, text: str) -> list[int]:
        """A document as in the training shards: its ids, then one EOS."""
        return self.encode(text) + [self.eos_id]

    def decode(self, ids: list[int]) -> str:
        """Ids to text, specials kept. Gives the normalized text: decode(encode(x)) == normalize(x)."""
        return self.tok.decode(ids, skip_special_tokens=False)

    def completion_body(self, text: str, parse_special: bool = False, **params) -> dict:
        """JSON body for llama-server's /completion: the prompt as a list of ids, so the server's tokenizer is not used.
        parse_special defaults to False here: a prompt usually holds user text."""
        return {"prompt": self.encode(text, parse_special=parse_special), **params}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    ap.add_argument("--text", required=True)
    ap.add_argument("--literal-specials", action="store_true", help="tokenize special-token strings as plain text")
    a = ap.parse_args(argv)
    print(json.dumps(Encoder(a.tokenizer).encode(a.text, parse_special=not a.literal_specials)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
