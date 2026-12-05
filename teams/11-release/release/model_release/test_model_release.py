"""CPU test of model_release.py on a tiny model folder that the test makes itself.

    python teams/11-release/release/model_release/test_model_release.py      # or: python -m pytest -q <this file>
"""
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_release as mr  # noqa: E402

CARD = "---\nlicense: x\nlanguage:\n- en\npipeline_tag: text-generation\ntags: [test]\n---\n# Card\n"


def put(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as h:
        h.write(data if isinstance(data, bytes) else data.encode("utf-8"))


def weights(shapes, dtype="F32", extra=b""):
    head, end = {}, 0
    for n, s in shapes.items():
        size = mr.BYTES[dtype]
        for d in s:
            size *= d
        head[n], end = {"dtype": dtype, "shape": s, "data_offsets": [end, end + size]}, end + size
    j = json.dumps(head).encode()
    return struct.pack("<Q", len(j)) + j + bytes(end) + extra


def make(d, ids=3, vocab=4):
    """A repository and a model folder that pass every item."""
    repo, model = os.path.join(d, "repo"), os.path.join(d, "model")
    tok = json.dumps({"model": {"vocab": {str(i): i for i in range(ids)}}, "added_tokens": []})
    files = {"tokenizer.json": tok, "special_tokens_map.json": "{}", "generation_config.json": "{}",
             "tokenizer_config.json": json.dumps({"chat_template": "T\n"})}
    for f, s in files.items():
        put(os.path.join(repo, mr.TOK, f), s)
    put(os.path.join(repo, mr.TOK, "SHA256SUMS"),
        "".join(f"{hashlib.sha256(s.encode()).hexdigest()}  release/{f}\n" for f, s in files.items()))
    put(os.path.join(repo, mr.TEMPLATE), "T\n")
    put(os.path.join(model, "tokenizer.json"), tok)
    put(os.path.join(model, "config.json"), json.dumps({"vocab_size": vocab}))
    put(os.path.join(model, "model.safetensors"), weights({"model.embed_tokens.weight": [vocab, 2]}))
    put(os.path.join(model, "README.md"), CARD)
    mr.assemble(model, repo)
    return repo, model


def failed(model, repo):
    return [n for n, bad in mr.run(model, repo)[0] if bad]


def test_a_good_folder_passes():
    with tempfile.TemporaryDirectory() as d:
        repo, model = make(d)
        assert failed(model, repo) == [] and mr.run(model, repo)[1] == {"F32": 1}


def test_card():
    with tempfile.TemporaryDirectory() as d:
        repo, model = make(d)
        p = os.path.join(model, "README.md")
        for text in ("# no header\n", CARD + "[text: waiting for TSAI]\n", CARD + "TBD\n", CARD.replace("license: x", "license:"), ""):
            put(p, text)
            assert mr.check_card(model), text
        put(p, CARD + "todo lists are fine\n")
        assert mr.check_card(model) == []


def test_tokenizer_and_template():
    with tempfile.TemporaryDirectory() as d:
        repo, model = make(d)
        put(os.path.join(model, "tokenizer_config.json"), "{}")
        os.remove(os.path.join(model, "chat_template.jinja"))
        assert failed(model, repo) == ["tokenizer files", "chat template", "checksums"]
        assert mr.check_template(model, repo) == ["chat_template.jinja is missing", "tokenizer_config.json has no chat template"]


def test_largest_token_id():
    for ids, ok in ((4, True), (5, False), (1, True), (0, True)):
        with tempfile.TemporaryDirectory() as d:
            repo, model = make(d, ids=ids, vocab=4)
            assert (mr.check_weights(model)[0] == []) is ok, ids


def test_broken_weights():
    cases = {"empty file": b"", "short": b"1234", "header too long": struct.pack("<Q", 99) + b"{}",
             "not JSON": struct.pack("<Q", 2) + b"xx", "no tensor": weights({}),
             "cut": weights({"model.embed_tokens.weight": [4, 2]})[:-1],
             "longer": weights({"model.embed_tokens.weight": [4, 2]}, extra=b"1"),
             "wrong rows": weights({"model.embed_tokens.weight": [3, 2]})}
    for name, data in cases.items():
        with tempfile.TemporaryDirectory() as d:
            _, model = make(d)
            put(os.path.join(model, "model.safetensors"), data)
            assert mr.check_weights(model)[0], name


def test_two_files_need_a_right_index():
    with tempfile.TemporaryDirectory() as d:
        _, model = make(d)
        put(os.path.join(model, "model-2.safetensors"), weights({"a": [1]}))
        assert "several files and no index" in mr.check_weights(model)[0]
        index = {"weight_map": {"model.embed_tokens.weight": "model.safetensors", "a": "model-2.safetensors"}}
        put(os.path.join(model, "model.safetensors.index.json"), json.dumps(index))
        assert mr.check_weights(model)[0] == []
        index["weight_map"]["a"] = "model.safetensors"
        put(os.path.join(model, "model.safetensors.index.json"), json.dumps(index))
        assert mr.check_weights(model)[0] == ["the index and the files do not agree"]


def test_checksums_and_pickle():
    with tempfile.TemporaryDirectory() as d:
        _, model = make(d)
        put(os.path.join(model, "config.json"), "{}")
        put(os.path.join(model, "x.pt"), "x")
        assert mr.check_sums(model) == ["x.pt: pickle files do not go out", "x.pt has no checksum", "config.json: the checksum differs"]


def test_a_second_process_gives_the_exit_code():
    with tempfile.TemporaryDirectory() as d:
        repo, model = make(d)
        cmd = [sys.executable, os.path.abspath(mr.__file__), model, "--repo", repo]
        assert subprocess.run(cmd, capture_output=True).returncode == 0
        os.remove(os.path.join(model, "README.md"))
        assert subprocess.run(cmd, capture_output=True).returncode == 1


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for n, f in tests:
        f()
        print("pass ", n)
    print(f"{len(tests)} passed")
