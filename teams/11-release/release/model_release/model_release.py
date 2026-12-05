"""The model release checklist as a program: model card, tokenizer files, chat template, safetensors, checksums.

    python teams/11-release/release/model_release/model_release.py <model folder>              # check, write nothing
    python teams/11-release/release/model_release/model_release.py <model folder> --assemble   # add the frozen files
                                                                                  # and SHA256SUMS first, then check

Exit 0 only when every item passes. Needs Python only. Weights are read by their header, so size does not matter;
the checksums read every byte once.
"""
import argparse
import hashlib
import json
import os
import re
import struct
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 4))
TOK = "teams/03-tokenizer/release"
TEMPLATE = "teams/10-post-training/chat-format/chat_template.jinja"
FROZEN = ("tokenizer_config.json", "special_tokens_map.json", "generation_config.json")
CARD_KEYS = ("license", "language", "pipeline_tag", "tags")
OPEN_TEXT = re.compile(r"\[[^\[\]]*?\bwaiting\s+for\b[^\]]*\]|\b(?:TBD|TODO)\b")
BYTES = {"F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4, "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
         "I8": 1, "U8": 1, "BOOL": 1}
PICKLE = (".bin", ".pt", ".pth", ".pkl", ".ckpt")


def lf(path):
    """The bytes of a text file with the line endings of the repository."""
    with open(path, "rb") as h:
        return h.read().replace(b"\r\n", b"\n")


def sha(path):
    d = hashlib.sha256()
    with open(path, "rb") as h:
        for block in iter(lambda: h.read(1 << 22), b""):
            d.update(block)
    return d.hexdigest()


def frozen_hashes(repo):
    rows = lf(os.path.join(repo, TOK, "SHA256SUMS")).decode().split("\n")
    return {r.split()[1].lstrip("*").split("release/")[1]: r.split()[0] for r in rows if "release/" in r}


def check_card(folder):
    path = os.path.join(folder, "README.md")
    if not os.path.exists(path):
        return ["README.md is missing"]
    text = lf(path).decode("utf-8")
    m = re.match(r"---\n(.*?)\n---\n", text, re.S)
    out = [] if m else ["no metadata header"]
    for key in CARD_KEYS if m else ():
        hit = re.search(rf"^{key}:(.*(?:\n(?:[ -].*))*)", m.group(1), re.M)
        if not hit or not hit.group(1).strip():
            out.append(f"the header has no value for {key}")
    n = len(OPEN_TEXT.findall(text))
    return out + ([f"{n} open place(s): waiting for, TBD or TODO"] if n else [])


def check_tokenizer(folder, repo):
    want, out = frozen_hashes(repo), []
    for f in ("tokenizer.json",) + FROZEN:
        p = os.path.join(folder, f)
        if not os.path.exists(p):
            out.append(f"{f} is missing")
        elif sha(p) != want[f]:
            out.append(f"{f} is not the frozen file")
    return out


def check_template(folder, repo):
    ref, out = lf(os.path.join(repo, TEMPLATE)).decode("utf-8"), []
    p = os.path.join(folder, "chat_template.jinja")
    if not os.path.exists(p):
        out.append("chat_template.jinja is missing")
    elif lf(p).decode("utf-8") != ref:
        out.append("chat_template.jinja is not the template of Post-training")
    p = os.path.join(folder, "tokenizer_config.json")
    got = json.loads(lf(p)).get("chat_template") if os.path.exists(p) else None
    if got != ref:
        out.append("tokenizer_config.json does not hold the same template" if got else "tokenizer_config.json has no chat template")
    return out


def read_header(path):
    """({tensor: entry}, problems) of one safetensors file."""
    size, out = os.path.getsize(path), []
    if size < 8:
        return {}, ["the file is too short"]
    with open(path, "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]
        if n > size - 8:
            return {}, ["the header is longer than the file"]
        try:
            head = json.loads(h.read(n))
        except ValueError:
            return {}, ["the header is not JSON"]
    head.pop("__metadata__", None)
    end = 0
    for name, t in sorted(head.items(), key=lambda kv: kv[1]["data_offsets"]):
        count = 1
        for d in t["shape"]:
            count *= d
        a, b = t["data_offsets"]
        if t["dtype"] not in BYTES:
            out.append(f"{name}: unknown dtype {t['dtype']}")
        elif b - a != count * BYTES[t["dtype"]]:
            out.append(f"{name}: {b - a} bytes do not fit its shape")
        if a != end:
            out.append(f"{name}: a gap or an overlap in the data")
        end = b
    if end != size - 8 - n:
        out.append(f"the data ends at {end}, the file holds {size - 8 - n}")
    return head, out


def check_weights(folder):
    """(problems, {dtype: tensors})"""
    files = sorted(f for f in os.listdir(folder) if f.endswith(".safetensors"))
    if not files:
        return ["no safetensors file"], {}
    out, where, dtypes, shapes = [], {}, {}, {}
    for f in files:
        head, bad = read_header(os.path.join(folder, f))
        out += [f"{f}: {b}" for b in bad]
        if not head and not bad:
            out.append(f"{f}: no tensor")
        for name, t in head.items():
            if name in where:
                out.append(f"{name} is in two files")
            where[name], shapes[name] = f, t["shape"]
            dtypes[t["dtype"]] = dtypes.get(t["dtype"], 0) + 1
    index = os.path.join(folder, "model.safetensors.index.json")
    if os.path.exists(index):
        if json.loads(lf(index))["weight_map"] != where:
            out.append("the index and the files do not agree")
    elif len(files) > 1:
        out.append("several files and no index")
    config = os.path.join(folder, "config.json")
    if not os.path.exists(config):
        return out + ["config.json is missing"], dtypes
    vocab = json.loads(lf(config)).get("vocab_size")
    rows = [(n, s[0]) for n, s in shapes.items() if n.endswith("embed_tokens.weight") or n == "lm_head.weight"]
    if not any(n.endswith("embed_tokens.weight") for n, _ in rows):
        out.append("no embed_tokens.weight")
    out += [f"{n} has {r} rows, config.json says {vocab}" for n, r in rows if r != vocab]
    p = os.path.join(folder, "tokenizer.json")
    if os.path.exists(p):
        tok = json.loads(lf(p))
        top = max([*tok["model"]["vocab"].values(), *[t["id"] for t in tok.get("added_tokens", [])]], default=-1)
        if vocab is None or top >= vocab:
            out.append(f"the tokenizer has id {top}, config.json has {vocab} ids")
    return out, dtypes


def content(folder):
    out = []
    for base, _, files in os.walk(folder):
        out += [os.path.relpath(os.path.join(base, f), folder).replace(os.sep, "/") for f in files]
    return sorted(f for f in out if f != "SHA256SUMS")


def check_sums(folder):
    out = [f"{f}: pickle files do not go out" for f in content(folder) if f.endswith(PICKLE)]
    p = os.path.join(folder, "SHA256SUMS")
    if not os.path.exists(p):
        return out + ["SHA256SUMS is missing"]
    want = dict(reversed(r.split("  ", 1)) for r in lf(p).decode("utf-8").split("\n") if r)
    have = content(folder)
    out += [f"{f} has no checksum" for f in have if f not in want]
    out += [f"{f} is listed and missing" for f in want if f not in have]
    return out + [f"{f}: the checksum differs" for f in have if f in want and sha(os.path.join(folder, f)) != want[f]]


def assemble(folder, repo):
    """Put the frozen tokenizer settings and the chat template in the folder, then write SHA256SUMS."""
    want = frozen_hashes(repo)
    for f in FROZEN:
        data = lf(os.path.join(repo, TOK, f))
        if hashlib.sha256(data).hexdigest() != want[f]:
            raise SystemExit(f"{f} on main is not the frozen file")
        with open(os.path.join(folder, f), "wb") as h:
            h.write(data)
    with open(os.path.join(folder, "chat_template.jinja"), "wb") as h:
        h.write(lf(os.path.join(repo, TEMPLATE)))
    with open(os.path.join(folder, "SHA256SUMS"), "w", encoding="utf-8", newline="\n") as h:
        h.writelines(f"{sha(os.path.join(folder, f))}  {f}\n" for f in content(folder))


def run(folder, repo=REPO):
    weights, dtypes = check_weights(folder)
    return [("model card", check_card(folder)), ("tokenizer files", check_tokenizer(folder, repo)),
            ("chat template", check_template(folder, repo)), ("safetensors export", weights),
            ("checksums", check_sums(folder))], dtypes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--assemble", action="store_true")
    a = ap.parse_args(argv)
    if a.assemble:
        assemble(a.folder, a.repo)
    items, dtypes = run(a.folder, a.repo)
    for name, bad in items:
        print(f"{'FAIL' if bad else 'pass'}  {name}")
        for b in bad[:10]:
            print("        " + b)
    print("tensors by dtype:", ", ".join(f"{k} {v}" for k, v in sorted(dtypes.items())) or "none")
    failed = sum(bool(b) for _, b in items)
    print(f"{len(items) - failed} of {len(items)} items pass")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
