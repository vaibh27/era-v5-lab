#!/usr/bin/env python3
r"""The inference encoder on the held-out test lines, and every llama.cpp difference classed by its cause (G12 with G3).

    python tokenizer/encoder_check.py --gguf <GGUF made with p1536 by convert_frozen.py> --llama-cpp <llama.cpp b11669> \
        --work <gguf_roundtrip.py's --work> --out results [--tokenizer teams/03-tokenizer/release/tokenizer.json]

Same test lines as gguf_roundtrip.py (Team 3's held-out sources at pinned commits, cached in --work; nothing benchmark).
  1. encoder = training: encoder.py's ids equal the training shards' call (shard_writer.py: encode_batch_fast,
     add_special_tokens=False) on every line, decode(ids) is the normalized line (the shard writer's round-trip rule), and
     parse_special=False changes nothing on lines without a special-token string.
  2. ids through llama.cpp: llama.cpp's detokenize(encoder ids) equals decode(ids) on every line (the serving path).
  2b. --server: the same through a running llama-server on that GGUF (serving_ids_check.server_check: /detokenize of 20
     lines per set, /completion with an id prompt), the serving path the plan names.
  3. text into llama.cpp (not used for serving, measured for the record): every line whose llama.cpp ids differ from the
     encoder's is classed by a simulation. `sim` is tokenizer.json with two changes, the two things the GGUF lacks: no
     normalizer, and llama.cpp's split pattern for the type (read from src/llama-vocab.cpp) in place of tokenizer.json's.
     A line is "explained" when sim gives exactly llama.cpp's ids; its class is the change that matters on it:
       normalizer      the normalizer changes the line, the two split patterns cut it the same way
       case_rule       the split patterns cut it differently (llama.cpp's ASCII [^a-z] / [^A-Z] against \p{Lu} / \p{Ll}),
                       the normalizer does not change it
       both            both
     and "unexplained" when sim does not give llama.cpp's ids (target 0). The same for every vocabulary token whose own
     text llama.cpp cuts differently.
Reports hold counts, line indices, ids and hashes, never text. Exit 0 when checks 1 and 2 pass on every line and nothing
is unexplained in 3; 1 otherwise.
"""
from __future__ import annotations

import argparse, json, platform, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from encoder import DEFAULT_TOKENIZER, Encoder  # noqa: E402
from gguf_roundtrip import PRE_TYPES, byte_map, load_sets, sha256  # noqa: E402

CLASSES = ("normalizer", "case_rule", "both", "unexplained")
SPECIAL_MARK = "<|"


def llama_split_pattern(llama_cpp: Path, pre: str) -> str:
    """The split regex llama.cpp uses for this pre-tokenizer type, as written in src/llama-vocab.cpp."""
    src = (llama_cpp / "src" / "llama-vocab.cpp").read_text(encoding="utf-8")
    block = src[src.index("case " + PRE_TYPES[pre] + ":"):][:1500]
    return json.loads(next(l.strip().rstrip(",") for l in block.splitlines() if l.strip().startswith('"[^')))


def variants(tok_json: dict, llama_pat: str):
    """(plain, sim): tokenizer.json without its normalizer; and the same with llama.cpp's split pattern as well."""
    from tokenizers import Tokenizer
    plain = dict(tok_json, normalizer=None)
    sim = json.loads(json.dumps(plain))
    split = sim["pre_tokenizer"]["pretokenizers"][0]
    assert split["type"] == "Split" and "Regex" in split["pattern"], "expected a Split pre-tokenizer with a regex first"
    split["pattern"] = {"Regex": llama_pat}
    return Tokenizer.from_str(json.dumps(plain)), Tokenizer.from_str(json.dumps(sim))


def classify(gguf_ids: list, enc_ids: list, sim_ids: list, normalizer_changes: bool, plain_ids: list) -> str | None:
    """None when llama.cpp agrees with the encoder; else the cause. plain_ids: no normalizer, tokenizer.json's pattern."""
    if gguf_ids == enc_ids:
        return None
    if sim_ids != gguf_ids:
        return "unexplained"
    case = plain_ids != sim_ids          # the split patterns cut this text differently
    return "both" if case and normalizer_changes else "case_rule" if case else "normalizer" if normalizer_changes else "unexplained"


def check_lines(enc: Encoder, train_tok, llm, plain, sim, lines: list[str]) -> dict:
    t0 = time.time()
    ids = enc.encode_batch(lines)
    train = [e.ids for e in train_tok.encode_batch_fast(lines, add_special_tokens=False)]
    literal = enc.encode_batch(lines, parse_special=False)
    norm = [enc.normalize(x) for x in lines]
    p_ids = [e.ids for e in plain.encode_batch(lines, add_special_tokens=False)]
    s_ids = [e.ids for e in sim.encode_batch(lines, add_special_tokens=False)]
    r = {"lines": len(lines), "tokens": sum(map(len, ids)), "not_training_ids": [], "decode_not_normalized": [],
         "literal_differs": [], "llama_detokenize_err": [], "normalizer_changes": 0, **{c: [] for c in CLASSES}}
    for k, x in enumerate(lines):
        if ids[k] != train[k]:
            r["not_training_ids"].append(k)
        if enc.decode(ids[k]) != norm[k]:
            r["decode_not_normalized"].append(k)
        if SPECIAL_MARK not in x and literal[k] != ids[k]:
            r["literal_differs"].append(k)
        if llm.detokenize(ids[k], special=True) != enc.decode(ids[k]).encode("utf-8"):
            r["llama_detokenize_err"].append(k)
        changed = norm[k] != x
        r["normalizer_changes"] += changed
        g = llm.tokenize(x.encode("utf-8"), add_bos=False, special=True)
        c = classify(g, ids[k], s_ids[k], changed, p_ids[k])
        if c:
            r[c].append(k)
    r["seconds"] = round(time.time() - t0, 2)
    return r


def check_vocab(tok_json: dict, llm, plain, sim) -> dict:
    """Every vocabulary token that is whole UTF-8 text (specials excluded): llama.cpp's ids for its text against HF's
    (without the normalizer, as gguf_roundtrip.all_tokens does), differences classed as for the lines."""
    bm = byte_map()
    special = {a["id"] for a in tok_json["added_tokens"] if a["special"]}
    out = {"text_ids": 0, "differ": 0, **{c: [] for c in CLASSES}}
    for text, i in tok_json["model"]["vocab"].items():
        if i in special:
            continue
        try:
            s = bytes(bm[c] for c in text).decode("utf-8")
        except UnicodeDecodeError:
            continue
        out["text_ids"] += 1
        g = llm.tokenize(s.encode("utf-8"), add_bos=False, special=True)
        h = plain.encode(s, add_special_tokens=False).ids
        if g != h:
            out["differ"] += 1
            out[classify(g, h, sim.encode(s, add_special_tokens=False).ids, False, h)].append(i)
    for c in CLASSES:
        out[c].sort()
    return out


def report(info: dict, sets: dict, res: dict, vocab: dict, server: dict | None = None) -> str:
    tot = lambda key: sum(len(r[key]) if isinstance(r[key], list) else r[key] for r in res.values())
    n_lines = tot("lines")
    differ = sum(tot(c) for c in CLASSES)
    ok12 = not any(tot(k) for k in ("not_training_ids", "decode_not_normalized", "literal_differs", "llama_detokenize_err"))
    L = ["# Inference encoder: p1536 ids for serving, and llama.cpp's differences classed", "",
         f"Generated by `tokenizer/encoder_check.py` on {info['date']} ({info['hardware']}). Do not edit by hand; rerun the script.", "",
         f"Tokenizer `teams/03-tokenizer/release/tokenizer.json`, sha256 `{info['sha256']['tokenizer.json']}` (frozen p1536). "
         f"GGUF converted by `convert_frozen.py`, pre-tokenizer `{info['pre']}`, sha256 `{info['sha256']['GGUF (not committed)']}`. "
         f"Test lines: Team 3's held-out sources at pinned commits, the same {n_lines:,} lines in {len(res)} sets as "
         "`results/gguf_roundtrip_p1536.md` (hashes in the JSON). No text is written here.", "",
         "## Result", "",
         f"- **Encoder = training: {'yes' if not tot('not_training_ids') else 'NO'}.** `encoder.py` gives the training shards' ids "
         f"on {n_lines - tot('not_training_ids'):,} of {n_lines:,} lines ({tot('tokens'):,} tokens); `decode(ids)` is the normalized "
         f"line on {n_lines - tot('decode_not_normalized'):,}; `parse_special=False` changes {tot('literal_differs')} lines without a special-token string.",
         f"- **Ids through llama.cpp: {'exact' if not tot('llama_detokenize_err') else 'NOT exact'}.** llama.cpp's detokenize of the encoder's ids "
         f"equals the encoder's decode on {n_lines - tot('llama_detokenize_err'):,} of {n_lines:,} lines.",
         *([f"- **llama-server, ids as the prompt:** `/detokenize` differs on {server['text_differs']} of {server['lines']} lines; "
            f"`/completion` with a {server['prompt_ids']}-id prompt evaluated {server['tokens_evaluated']} tokens: "
            f"{'OK' if server['completion_ok'] else 'NOT OK'}."] if server else []),
         f"- **Text into llama.cpp (not the serving path):** {differ:,} of {n_lines:,} lines get other ids. Classed: "
         + ", ".join(f"{c.replace('_', ' ')} {tot(c):,}" for c in CLASSES) + ". "
         + (f"Every difference is explained by the two things the GGUF lacks." if not tot("unexplained") else "Some differences are NOT explained: see the table."),
         f"- **Vocabulary:** {vocab['differ']} of {vocab['text_ids']:,} tokens whose own text llama.cpp cuts differently; classed "
         + ", ".join(f"{c.replace('_', ' ')} {len(vocab[c])}" + (f" (ids {', '.join(map(str, vocab[c]))})" if vocab[c] and len(vocab[c]) <= 12 else "") for c in CLASSES if vocab[c] or c == "unexplained") + ".", "",
         f"**Verdict:** {'pass' if ok12 and not tot('unexplained') and not vocab['unexplained'] else 'FAIL'}. "
         "Serving sends the encoder's ids (Team 3's choice, 5 Dec), so the classed differences do not reach the model; they "
         "matter only to a client that sends text, which is not supported.", "",
         "**How a difference is classed.** `sim` = tokenizer.json without its normalizer and with llama.cpp's split pattern for "
         f"`{info['pre']}` (from `src/llama-vocab.cpp`). A line is explained when `sim` gives exactly llama.cpp's ids. "
         "*normalizer*: the normalizer (NFC, then 15 Replace steps) changes the line and the two patterns cut it alike; "
         "*case rule*: the patterns cut it differently (llama.cpp's ASCII `[^a-z]` / `[^A-Z]` against `\\p{Lu}` / `\\p{Ll}`: "
         "accented capitals next to ASCII capitals) and the normalizer does not change it; *both*: both. `sim` applies no "
         "normalization at all, not even NFC, so where it reproduces llama.cpp's ids on NFD lines, llama.cpp does not apply NFC either.", "",
         "## Per set", "",
         "| Set | Lines | Tokens | Encoder = training | decode = normalized | llama.cpp detokenize exact | Changed by normalizer | llama.cpp text differs | normalizer | case rule | both | unexplained |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in res.items():
        d = sum(len(r[c]) for c in CLASSES)
        L.append(f"| {n} | {r['lines']:,} | {r['tokens']:,} | {r['lines'] - len(r['not_training_ids']):,} | {r['lines'] - len(r['decode_not_normalized']):,} | "
                 f"{r['lines'] - len(r['llama_detokenize_err']):,} | {r['normalizer_changes']:,} | {d:,} | "
                 + " | ".join(f"{len(r[c]):,}" for c in CLASSES) + " |")
    L += ["", "Line indices per class are in the JSON (index into the set, as in gguf_roundtrip_p1536.json).", "",
          "## Use", "", "```python",
          "from encoder import Encoder            # teams/12-quantization/tokenizer/encoder.py",
          "enc = Encoder()                        # refuses a tokenizer.json without the frozen sha256",
          "ids = enc.encode(user_text, parse_special=False)   # user text: special-token strings stay plain text",
          "body = enc.completion_body(user_text, n_predict=64)  # POST to llama-server /completion",
          "```", "",
          "Versions: " + ", ".join(f"{k} {v}" for k, v in info["versions"].items()) + "."]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--llama-cpp", type=Path, required=True, help="llama.cpp b11669 checkout (src/llama-vocab.cpp)")
    ap.add_argument("--pre", default="granite-embed-multi-97m")
    ap.add_argument("--work", type=Path, required=True, help="gguf_roundtrip.py's --work (held-out lines cached in heldout/)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--server", help="URL of a llama-server running the same GGUF (optional)")
    a = ap.parse_args(argv)

    import llama_cpp, tokenizers
    from llama_cpp import Llama
    from tokenizers import Tokenizer
    enc = Encoder(a.tokenizer)
    tok_json = json.loads(Path(a.tokenizer).read_text(encoding="utf-8"))
    train_tok = Tokenizer.from_file(str(a.tokenizer))         # the shard writer's object, loaded on its own
    plain, sim = variants(tok_json, llama_split_pattern(a.llama_cpp, a.pre))
    llm = Llama(model_path=str(a.gguf), vocab_only=True, verbose=False)
    if llm.metadata.get("tokenizer.ggml.pre") != a.pre:
        sys.exit(f"GGUF has tokenizer.ggml.pre = {llm.metadata.get('tokenizer.ggml.pre')!r}, not {a.pre!r}")
    sets = load_sets(a.work)
    res = {}
    for n, s in sets.items():
        res[n] = check_lines(enc, train_tok, llm, plain, sim, s["lines"])
        print(n, {k: (len(v) if isinstance(v, list) else v) for k, v in res[n].items()}, flush=True)
    vocab = check_vocab(tok_json, llm, plain, sim)
    print("vocab", {k: (v if not isinstance(v, list) else v[:12]) for k, v in vocab.items()}, flush=True)
    server = None
    if a.server:
        from serving_ids_check import server_check
        server = server_check(a.server.rstrip("/"), enc.tok, sets)
        print("server", server, flush=True)
    from gguf_roundtrip import sha256_lines
    info = {"date": time.strftime("%Y-%m-%d"), "hardware": "CPU", "pre": a.pre,
            "sha256": {"tokenizer.json": enc.sha256, "GGUF (not committed)": sha256(a.gguf),
                       "llama.cpp src/llama-vocab.cpp": sha256(a.llama_cpp / "src" / "llama-vocab.cpp"),
                       **{f"lines of {n}, joined with newlines (text not committed)": sha256_lines(s["lines"]) for n, s in sets.items()}},
            "versions": {"Python": platform.python_version(), "tokenizers": tokenizers.__version__, "llama-cpp-python": llama_cpp.__version__}}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "encoder_check_p1536.md").write_text(report(info, sets, res, vocab, server), encoding="utf-8")
    (a.out / "encoder_check_p1536.json").write_text(json.dumps({"info": info, "sets": res, "vocab": vocab, "server": server}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    bad = any(r[k] for r in res.values() for k in ("not_training_ids", "decode_not_normalized", "literal_differs", "llama_detokenize_err", "unexplained"))
    bad = bad or bool(vocab["unexplained"]) or bool(server and (server["text_differs"] or not server["completion_ok"]))
    print("verdict", "FAIL" if bad else "pass")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
