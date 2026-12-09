"""Splice round trip on the real final dictionary and unit encoder (TSAI, #1571): three chats (Hindi + think, tool call + result, repo/FIM)
are encoded with ChatSplicer, decoded back, and their marker ids counted against the marker strings in the text. Prints ALL OK or FAIL.
  python3 splice_real_check.py --dict-dir DIR --encoder BIN
DIR is the dictionary folder (it holds tokenizer_p1536.json; #1571 ran it on top1m-v5p-top1m-indic3-forced6-2026-12-06) and BIN the
encoder binary. Both default to $V5_DICT_DIR and $V5_ENCODER, the names the repo tests use (tests/test_splice_structural.py)."""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPELINE = HERE.parents[1] / "01-data-a" / "pipeline"     # tokenize_stage (Dictionary, UnitTokenizer) in the same repo

CHATS = ["<|im_start|>user\nनमस्ते, 2+2 क्या है?<|im_end|>\n<|im_start|>assistant\n<|think|>2+2=4<|/think|>उत्तर 4 है।<|im_end|><|endoftext|>",
         "<|im_start|>assistant\n<|tool_call|>{\"name\":\"add\",\"a\":1}<|/tool_call|><|im_end|>\n<|im_start|>tool\n<|tool_result|>2<|/tool_result|><|im_end|>",
         "<|repo_name|>x<|file_sep|>a.py\n<|fim_prefix|>def f():\n<|fim_suffix|>\n<|fim_middle|>    return 1<|fim_pad|>"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dict-dir", default=os.environ.get("V5_DICT_DIR"), help="dictionary folder with tokenizer_p1536.json (default: $V5_DICT_DIR)")
    ap.add_argument("--encoder", default=os.environ.get("V5_ENCODER"), help="unit encoder binary (default: $V5_ENCODER)")
    a = ap.parse_args(argv)
    if not a.dict_dir:
        ap.error("no dictionary folder: pass --dict-dir or set V5_DICT_DIR")
    if not a.encoder:
        ap.error("no encoder binary: pass --encoder or set V5_ENCODER")
    if not os.path.isdir(a.dict_dir):
        ap.error(f"--dict-dir / V5_DICT_DIR is not a folder: {a.dict_dir}")
    if not os.path.isfile(a.encoder):
        ap.error(f"--encoder / V5_ENCODER is not a file: {a.encoder}")
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(PIPELINE))
    from tokenize_stage import Dictionary, UnitTokenizer  # noqa: PLC0415
    from splice_encode import ChatSplicer, load_marker_ids  # noqa: PLC0415
    D = a.dict_dir
    d = Dictionary(D, verify=False)
    tok = UnitTokenizer(d, threads=2, binary=a.encoder, eos=False, rt_check=True)
    mk = load_marker_ids(os.path.join(D, "tokenizer_p1536.json"))
    print({k: v for k, v in list(mk.items())[:6]})
    sp = ChatSplicer(lambda ts: [x.ids for x in tok.encode_batch(list(ts))], mk, decode_rows=tok.decode)
    ok = True
    for c in CHATS:
        ids = sp.encode(c); back = sp.decode(ids)
        n_mark = sum(1 for i in ids if int(i) in set(mk.values()))
        exp = sum(c.count(m) for m in mk)
        print(len(ids), n_mark, exp, back == c)
        ok &= (back == c and n_mark == exp)
    print("ALL OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
