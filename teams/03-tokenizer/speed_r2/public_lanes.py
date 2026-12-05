"""T03 R2: the five lanes built from public text at pinned commits, for when the tokenizer sample v0 is not at hand.

Every file is fetched from raw.githubusercontent.com at a fixed commit and checked against the sha256 below before use,
so anyone can rebuild the same 2 MB chunks. Nothing here is lab data; nothing private is read.

    code     CPython 3.12.8 standard library sources (Lib/*.py), whole files, in the order of CODE_FILES
    math     GSM8K train.jsonl (openai/grade-school-math): question + worked answer per document
    English  NLTK Gutenberg corpus (public-domain books): paragraphs, grouped to about 2 KB per document
    science  PubMed 20k RCT train.txt (Franck-Dernoncourt/pubmed-rct): one abstract per document
    Indic    Universal Dependencies treebanks, sentences from `# text =` lines, 10 per document, one document from each
             language in turn: hi, ta, te, or, ml, mr, gu, bn (Hindi fills in once the small treebanks run out)
"""
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

RAW = "https://raw.githubusercontent.com"
CPY = "python/cpython/2dc476bcb9142cd25d7e1d52392b73a3dcdf1756/Lib"        # tag v3.12.8
CODE_FILES = ["typing.py", "inspect.py", "argparse.py", "ast.py", "dataclasses.py", "enum.py", "functools.py",
              "pathlib.py", "subprocess.py", "tarfile.py", "shutil.py", "logging/__init__.py", "json/encoder.py",
              "json/decoder.py", "collections/__init__.py", "_pydatetime.py", "statistics.py", "fractions.py",
              "_pydecimal.py", "difflib.py", "textwrap.py", "tokenize.py", "random.py", "heapq.py", "csv.py",
              "configparser.py", "unittest/case.py", "asyncio/base_events.py", "email/message.py", "http/client.py",
              "urllib/parse.py", "os.py", "threading.py", "pickle.py", "socket.py", "ssl.py"]
GSM = "openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl"
PUBMED = "Franck-Dernoncourt/pubmed-rct/17ed2cb0590decfca0266add0c76f254f67232b4/PubMed_20k_RCT/train.txt"
GUTENBERG = "nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/gutenberg.zip"
UD = [("hi", "UD_Hindi-HDTB/a18f6decfaeaf02c09ebc15cc754b070360cd797", ["hi_hdtb-ud-train", "hi_hdtb-ud-dev", "hi_hdtb-ud-test"]),
      ("ta", "UD_Tamil-TTB/b90f9fdae61c1e7c0b041b7eef46846891f246a3", ["ta_ttb-ud-train", "ta_ttb-ud-dev", "ta_ttb-ud-test"]),
      ("te", "UD_Telugu-MTG/72b7063462be67d41861992b7a322830af69428e", ["te_mtg-ud-train", "te_mtg-ud-dev", "te_mtg-ud-test"]),
      ("or", "UD_Odia-ODTB/8c699f9af9137de4d5ee5ba6a90b0d09477f94f2", ["or_odtb-ud-test"]),
      ("ml", "UD_Malayalam-UFAL/b4ca7136d4f95553f885ed7f4b52b78427b4f1ff", ["ml_ufal-ud-test"]),
      ("mr", "UD_Marathi-UFAL/e43d344100cb1dc84e783b44a23f72ad842bbe4e", ["mr_ufal-ud-train", "mr_ufal-ud-dev", "mr_ufal-ud-test"]),
      ("gu", "UD_Gujarati-GujTB/5bfe84a32d671e6963529dc73226268ac8fd5fb4", ["gu_gujtb-ud-test"]),
      ("bn", "UD_Bengali-BRU/73f8e046a61f74ed0accb9edb9a95ca36cc6392c", ["bn_bru-ud-test"])]
SHA = json.loads((Path(__file__).with_name("public_lanes_sha256.json")).read_text(encoding="utf-8")) \
    if Path(__file__).with_name("public_lanes_sha256.json").exists() else {}


def _ud_paths():
    out = []
    for lang, repo, fs in UD:
        name, commit = repo.split("/")
        out += [(lang, f"UniversalDependencies/{name}/{commit}/{f}.conllu") for f in fs]
    return out


def fetch(rel, cache, pin=True):
    """Bytes of RAW/rel, cached under `cache`, checked against SHA[rel] (pin=False records the sha instead)."""
    p = Path(cache) / rel
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{RAW}/{rel}", timeout=120) as r:
            p.write_bytes(r.read())
    b = p.read_bytes()
    h = hashlib.sha256(b).hexdigest()
    if pin:
        if SHA.get(rel) != h:
            sys.exit(f"{rel}: sha256 {h} does not match the pinned {SHA.get(rel)}")
    else:
        SHA[rel] = h
    return b


def all_files():
    return [f"{CPY}/{f}" for f in CODE_FILES] + [GSM, PUBMED, GUTENBERG] + [r for _, r in _ud_paths()]


def lane_docs(lane, cache, pin=True):
    if lane == "code":
        for f in CODE_FILES:
            yield fetch(f"{CPY}/{f}", cache, pin).decode("utf-8")
    elif lane == "math":
        for line in fetch(GSM, cache, pin).decode("utf-8").splitlines():
            if line.strip():
                o = json.loads(line)
                yield o["question"] + "\n" + o["answer"]
    elif lane == "English":
        z = zipfile.ZipFile(io.BytesIO(fetch(GUTENBERG, cache, pin)))
        for n in sorted(z.namelist()):
            if not n.endswith(".txt") or "README" in n:
                continue
            paras = [q.strip() for q in z.read(n).decode("latin-1").replace("\r\n", "\n").split("\n\n") if q.strip()]
            buf = []
            for q in paras:
                buf.append(q)
                if sum(len(x) for x in buf) >= 2000:
                    yield "\n\n".join(buf)
                    buf = []
            if buf:
                yield "\n\n".join(buf)
    elif lane == "science":
        abstract = []
        for line in fetch(PUBMED, cache, pin).decode("utf-8").splitlines():
            if line.startswith("###"):
                if abstract:
                    yield " ".join(abstract)
                abstract = []
            elif "\t" in line:
                abstract.append(line.split("\t", 1)[1])
        if abstract:
            yield " ".join(abstract)
    elif lane == "Indic":
        def lang_docs(lang):
            sents = []
            for lg, rel in _ud_paths():
                if lg != lang:
                    continue
                for line in fetch(rel, cache, pin).decode("utf-8").splitlines():
                    if line.startswith("# text = "):
                        sents.append(line[9:].strip())
                        if len(sents) == 10:
                            yield " ".join(sents)
                            sents = []
            if sents:
                yield " ".join(sents)
        its = [lang_docs(lang) for lang, _, _ in UD]
        while its:
            for it in list(its):
                try:
                    yield next(it)
                except StopIteration:
                    its.remove(it)
    else:
        raise KeyError(lane)


if __name__ == "__main__":   # python public_lanes.py <cache>: fetch everything and write public_lanes_sha256.json
    cache = sys.argv[1]
    for rel in all_files():
        fetch(rel, cache, pin=False)
    Path(__file__).with_name("public_lanes_sha256.json").write_text(json.dumps(SHA, indent=1) + "\n", encoding="utf-8")
    print(f"pinned {len(SHA)} files")
