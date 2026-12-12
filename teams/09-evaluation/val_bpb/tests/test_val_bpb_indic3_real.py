"""val_bpb.py on the REAL final dictionary (indic3, V = 1,287,967): #1453's production-vocabulary check, rerun on the real files.

#1453, #1503 and #1512 tested a synthetic dictionary in indic3's layout. These tests take the real files instead: TSAI's
plain byte table and package (dictionary_sha256 12940dda...), the dictionary's tokenizer.json and duplicate_rows.tsv as
#1510's package/export_tokenizer_json.py writes them (tokenizer.json sha256 6d1970ef..., duplicate_rows.tsv adf36a81...),
and encoder v2. The shards are written by Team 1's own shard_writer.py in dictionary mode (encoder v2, the pinned byte table,
--rt-check) from held-out text in the repo (teams/05-architecture/heldout_v1: English, code, Hindi, Kannada) plus #1510's
golden documents (the forced strings). So every block of the dictionary is scored: p1536, learned, forced, extra Indic,
and ids that repeat an earlier row's bytes. The model is Team 5's lab model at V ids, random weights, with a uniform unigram
prior of V ids (no real indic3 counts are published): the bits are a plumbing check, the tokens and bytes are exact.

They run when these are set, and are skipped otherwise:
  ERA_BYTE_TABLE           the package's byte_table/ folder
  ERA_BYTE_TABLE_SHA256    its pin (sha256 of byte_table.sha256; Team 6's byte_table_pins.json)
  ERA_DICTIONARY           the package's dictionary/ folder (MANIFEST.json, tokenizer_p1536.json, tables/, golden/)
  ERA_DICTIONARY_SHA256    the dictionary's sha256 (MANIFEST.json)
  ERA_DICTIONARY_TOKENIZER the dictionary's tokenizer.json (1,202,479 strings; #1510 export_tokenizer_json.py)
  ERA_DUPLICATE_ROWS       #1510's docs/duplicate_rows.tsv (85,488 ids)
  ERA_ENCODER              encoder v2 (the package's Linux binary, or a build of #1510's encoder/ source elsewhere)

  python -m pytest -q teams/09-evaluation/val_bpb/tests/test_val_bpb_indic3_real.py

CPU only: about 3 minutes and 3 GiB (the byte table check over 1,287,967 rows, then a 1,287,967-wide head). They write no
document text anywhere but pytest's temporary folder. Log: logs/vocab_indic3_real_cpu.log.
"""
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pyarrow")
pytest.importorskip("tokenizers")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import shard_contract as sc  # noqa: E402
import val_bpb  # noqa: E402
from test_val_bpb import REPO, TINY  # noqa: E402

ENV = ("ERA_BYTE_TABLE", "ERA_BYTE_TABLE_SHA256", "ERA_DICTIONARY", "ERA_DICTIONARY_SHA256", "ERA_DICTIONARY_TOKENIZER",
       "ERA_DUPLICATE_ROWS", "ERA_ENCODER")
REAL = {k: os.environ.get(k) for k in ENV}
pytestmark = pytest.mark.skipif(not all(REAL.values()), reason="set " + ", ".join(ENV) + " for the real indic3 files")

V, EOS, POS = 1_287_967, 130_822, 32
LEARNED, FORCED, INDIC = 131_072, 1_131_072, 1_131_084        # the blocks: p1536 | learned | 12 forced | extra Indic
DISTINCT = 1_202_479                                           # strings in the dictionary's tokenizer.json (V - 85,488)
PLACEHOLDERS = ("<EMAIL>", "<PHONE>", "<ADDRESS>", "<NAME>", "<ID>", "<SECRET>")
BATCH = ["--max-batch-tokens", "64"]
# heldout_v1 slice -> a pack of the same lane and language in Team 1's pack table; two short docs each
PACKS = {"en": "en-dclm", "code": "code-python", "hi": "ind-hi-fw2", "kn": "ind-kn-fw2"}
PER_PACK, MAX_BYTES = 2, 1500


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def texts_by_pack() -> dict:
    hv = REPO / "teams/05-architecture/heldout_v1/data"
    src = {json.loads(l)["id"]: json.loads(l)["slice"] for l in open(hv / "heldout_v1_sources.jsonl", encoding="utf-8")}
    out = {p: [] for p in PACKS.values()}
    for line in open(hv / "heldout_v1.jsonl", encoding="utf-8"):
        r = json.loads(line)
        pack = PACKS.get(src[r["id"]])
        if pack and len(out[pack]) < PER_PACK and 0 < len(r["text"].encode("utf-8")) <= MAX_BYTES:
            out[pack].append((r["id"], r["text"]))
    golden = Path(REAL["ERA_DICTIONARY"]) / "golden/golden_in.jsonl"
    out["en-dclm"] += [(f"golden-{k:02d}", json.loads(l)["text"]) for k, l in enumerate(golden.read_text(encoding="utf-8").splitlines())
                       if l.strip() and json.loads(l)["text"]]
    return out


def write_shards(root: Path, texts: dict) -> Path:
    """Team 1's shard_writer.py in dictionary mode, one streamed heldout part per pack (Team 1's test layout of a streamed
    part: clean job and F2 records in their real formats). Returns a pinned manifest list."""
    sys.path.insert(0, str(REPO / "teams/01-data-a/shards/tests"))
    import synthetic_run  # noqa: F401  (puts Team 1's shards/ and pipeline/ on the path)
    import shard_writer as sw
    from test_streaming_provenance import stream_part

    table = json.loads((REPO / val_bpb.PACK_TABLE).read_text(encoding="utf-8"))["packs"]
    run = root / "run"
    (run / "cfg").mkdir(parents=True)
    cfg = run / "cfg/clean.json"
    cfg.write_text(json.dumps({"clean": "teams/01-data-a/spec_v1_3/clean.py", "clean_sha256": "c" * 64, "minhash": True}), encoding="utf-8")
    (run / "pipeline_manifest.json").write_text(json.dumps({"tool": "run_pipeline.py", "run_id": "indic3-real", "git_commit": None,
                                                            "stages": [{"stage": "clean"}], "checks": []}), encoding="utf-8")
    dic, shards = Path(REAL["ERA_DICTIONARY"]), root / "shards"
    for pack, docs in texts.items():
        t = table[pack]
        part = stream_part(root / "work" / pack, cfg, "heldout", f"{pack}/part-00000.parquet",
                           [{"doc_id": i, "text": x, "url": "", "lang_label": t["language"], "pack_id": pack} for i, x in docs])
        sw.main(["--input", str(part), "--manifest", str(run / "pipeline_manifest.json"), "--dictionary", str(dic),
                 "--encoder", REAL["ERA_ENCODER"], "--threads", "2", "--rt-check",
                 "--byte-table", REAL["ERA_BYTE_TABLE"], "--byte-table-sha256", REAL["ERA_BYTE_TABLE_SHA256"],
                 "--vocab-size", str(V), "--eos-id", str(EOS), "--tokenizer-sha256", REAL["ERA_DICTIONARY_SHA256"],
                 "--special-start", "130725", "--special-end", "131072", "--forced-rows", "12", "--forced-start", str(FORCED),
                 "--forced-placeholders", str(dic / "MANIFEST.json"), "--language", t["language"], "--script", t["script"],
                 "--lane", t["lane"], "--domain", t["domain"], "--dataset-version", "corpus-v1", "--out", str(shards)])
    pin = root / "manifest_list.json"
    pin.write_text(json.dumps([{"path": p.name, "sha256": sha(p)} for p in sorted(shards.glob("*-validation-*.json"))
                               if p.name.count(".") == 1]), encoding="utf-8")
    return pin


def model_config(root: Path, tok_sha: str) -> Path:
    """Team 5's tiny lab model at V ids, with a uniform unigram prior of V ids (model.kas_prior)."""
    specials = list(range(130725, 131072))
    counts = {"tokenizer_sha256": tok_sha, "vocab_size": V, "total": [1] * V, "eos_id": EOS, "special_ids": specials,
              "summary": {"tokens": V, "ids_seen": V, "ids_zero": 0, "special_ids_seen": len(specials), "docs": 1},
              "sources": {"uniform": {"sha256": "0" * 64, "bytes": 0, "docs": 1, "tokens": V}}}
    path = root / "counts.json"
    path.write_text(json.dumps(counts), encoding="utf-8", newline="\n")
    config = root / "config.json"
    prior = {"path": str(path), "sha256": sha(path), "tokenizer_sha256": tok_sha}
    config.write_text(json.dumps({"config": {"model": {**TINY, "vocab_size": V, "kas_prior": prior}}}), encoding="utf-8")
    return config


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    pytest.importorskip("torch")
    root = tmp_path_factory.mktemp("indic3_real")
    tok = Path(REAL["ERA_DICTIONARY_TOKENIZER"])
    texts = texts_by_pack()
    r = SimpleNamespace(root=root, texts=texts, tokenizer=tok, tokenizer_sha=sha(tok),
                        shard_tokenizer_sha=sha(Path(REAL["ERA_DICTIONARY"]) / "tokenizer_p1536.json"),
                        encoder_sha=sha(REAL["ERA_ENCODER"]), pin=write_shards(root, texts))
    r.shards, r.config = root / "shards", model_config(root, r.tokenizer_sha)
    a = SimpleNamespace(tokenizer=tok, byte_table=Path(REAL["ERA_BYTE_TABLE"]), tokenizer_sha256=r.tokenizer_sha,
                        duplicate_rows=Path(REAL["ERA_DUPLICATE_ROWS"]), pos_dim=POS)
    r.art = val_bpb.load_artifacts(val_bpb.Team5(REPO), a, {"vocab_size": V})   # Team 5 checks every row against tokenizer.json
    return r


def native_flags(real, **change):
    pins = {"--dictionary-sha256": REAL["ERA_DICTIONARY_SHA256"], "--encoder-sha256": real.encoder_sha,
            "--shard-tokenizer-sha256": real.shard_tokenizer_sha, **change}
    return [w for k, v in pins.items() if v is not None for w in (k, v)]


RANDOM = ("--random-init", "--legacy-eval-profile")    # random weights have no checkpoint, so no eval profile (#1795): labeled legacy


def score(tmp_path, real, monkeypatch, *args, flags=None):
    monkeypatch.setattr(val_bpb, "load_artifacts", lambda t5, a, m: real.art)    # loaded once, by the real path, in the fixture
    out = tmp_path / f"out{len(list(tmp_path.glob('out*')))}"
    budget = [] if "--max-batch-tokens" in args else BATCH
    val_bpb.main([*budget, *args, "--shards", str(real.shards), "--manifest-list", str(real.pin),
                  *(native_flags(real) if flags is None else flags), "--repo", str(REPO), "--model-config", str(real.config),
                  "--tokenizer", str(real.tokenizer), "--tokenizer-sha256", real.tokenizer_sha,
                  "--byte-table", REAL["ERA_BYTE_TABLE"], "--duplicate-rows", REAL["ERA_DUPLICATE_ROWS"], "--pos-dim", str(POS),
                  *RANDOM, "--out", str(out)])
    return json.loads((out / "val_bpb.json").read_text(encoding="utf-8"))


def shard_ids(real) -> dict:
    """{pack: [text ids of each doc]} read from the shard files themselves (not by val_bpb)."""
    out = {}
    for row in json.loads(real.pin.read_text(encoding="utf-8")):
        j = json.loads((real.shards / row["path"]).read_text(encoding="utf-8"))
        toks = np.frombuffer((real.shards / j["payload_uri"]).read_bytes()[1024:], "<u4").astype(np.int64)
        idx = np.load(real.shards / j["index_uri"])
        out[j["pack_id"]] = [toks[idx[i]:idx[i + 1] - 1] for i in range(len(idx) - 1)]
    return out


def test_team5_loads_the_real_dictionary_and_its_forced_rows_are_vocab_pieces(real):
    """#1512's open question for the real file: no forced row is an added token. A forced row with bytes of its own is a
    ByteLevel vocab piece at its id (form A, as #1510 exports it: " <PHONE>" is "Ġ<PHONE>", 8 bytes in Team 5's row check,
    not 10); a forced row whose bytes repeat an earlier learned row is a duplicate row, and its string is that row's piece.
    On the real file that is 8 and 4: <EMAIL>, <NAME> and their leading-space forms repeat learned rows."""
    art = real.art
    assert len(art.lengths) == V and art.pos_dim == POS and art.eos_id == EOS
    assert art.tokenizer.get_vocab_size(with_added_tokens=True) == DISTINCT
    assert art.table_file_sha == REAL["ERA_BYTE_TABLE_SHA256"]
    strings = list(PLACEHOLDERS) + [" " + p for p in PLACEHOLDERS]
    assert [art.bytes[i, : int(art.lengths[i])].tobytes() for i in range(FORCED, INDIC)] == [s.encode() for s in strings]
    lines = Path(REAL["ERA_DUPLICATE_ROWS"]).read_text(encoding="utf-8").splitlines()[1:]
    first = {int(a): int(b) for a, b in (l.split("\t") for l in lines if l.strip())}
    added = {t.content for t in art.tokenizer.get_added_tokens_decoder().values()}
    vocab = art.tokenizer.get_vocab(with_added_tokens=False)
    own = []
    for k, s in enumerate(strings):
        piece, i = s.replace(" ", "Ġ"), FORCED + k
        assert piece not in added and s not in added
        assert vocab.get(piece) == first.get(i, i)                   # its own id, or the earlier row it repeats
        assert i not in first or LEARNED <= first[i] < FORCED        # a repeat is of a learned row
        own += [i] if i not in first else []
    assert len(own) == 8 and sum(s.startswith(" ") for s in (strings[i - FORCED] for i in own)) == 4


def test_real_shards_are_refused_until_the_run_names_the_shards_own_tokenizer(tmp_path, real, monkeypatch):
    """Team 1's writer records the dictionary's tokenizer_p1536.json as tokenizer_sha256; the scorers load the dictionary's
    tokenizer.json. Before --shard-tokenizer-sha256 both readers refused every real shard on that difference."""
    assert real.shard_tokenizer_sha != real.tokenizer_sha
    with pytest.raises(sc.ShardContractError, match="--shard-tokenizer-sha256"):
        score(tmp_path, real, monkeypatch, flags=native_flags(real, **{"--shard-tokenizer-sha256": None}))
    sys.path.insert(0, str(HERE.parents[1] / "harness_lab"))
    import verify_bpb_scorer as v
    with pytest.raises(sc.ShardContractError, match="--shard-tokenizer-sha256"):
        v._load_shard_ids(real.shards, real.art, manifest_list=real.pin, dictionary_sha=REAL["ERA_DICTIONARY_SHA256"],
                          encoder_sha=real.encoder_sha, legacy_profile=True)


@pytest.mark.parametrize("what,change", [("dictionary", {"--dictionary-sha256": "d" * 64}),
                                         ("encoder", {"--encoder-sha256": "e" * 64}),
                                         ("pinned for this run", {"--shard-tokenizer-sha256": "f" * 64})])
def test_a_wrong_pin_stops_the_run(tmp_path, real, monkeypatch, what, change):
    with pytest.raises(sc.ShardContractError, match=what):
        score(tmp_path, real, monkeypatch, flags=native_flags(real, **change))


def test_real_shards_score_every_block_with_the_stored_bytes(tmp_path, real, monkeypatch):
    doc = score(tmp_path, real, monkeypatch)
    ids = shard_ids(real)
    h = doc["header"]
    assert h["vocab_size"] == V and h["shard_catalog"]["profile"]["shard_tokenizer_sha256"] == real.shard_tokenizer_sha
    for row in doc["result"]["packs"]:
        pack, docs = row["pack"], ids[row["pack"]]
        assert row["utf8_bytes"] == sum(len(t.encode("utf-8")) for _, t in real.texts[pack])     # the text as stored
        assert row["scored_tokens"] == sum(len(d) + 1 for d in docs)                            # every text id + one EOS
        assert row["ids_above_p1536"] == sum(int((d >= LEARNED).sum()) for d in docs) > 0
        assert np.isfinite(row["bpb"]) and row["bpb"] > 0
    every = np.concatenate([d for docs in ids.values() for d in docs])
    assert ((every >= LEARNED) & (every < FORCED)).any() and ((every >= FORCED) & (every < INDIC)).any()
    assert all((np.concatenate(ids[p]) >= INDIC).any() for p in ("ind-hi-fw2", "ind-kn-fw2"))   # extra Indic rows in both scripts


def test_verify_bpb_scorer_reads_the_same_real_ids(real):
    sys.path.insert(0, str(HERE.parents[1] / "harness_lab"))
    import verify_bpb_scorer as v
    records, _, catalog = v._load_shard_ids(real.shards, real.art, manifest_list=real.pin, dictionary_sha=REAL["ERA_DICTIONARY_SHA256"],
                                            encoder_sha=real.encoder_sha, shard_tokenizer_sha=real.shard_tokenizer_sha, legacy_profile=True)
    ids = [list(map(int, d)) for docs in shard_ids(real).values() for d in docs]
    assert sorted(r[1] for r in records) == sorted(ids)
    assert catalog["profile"]["native"] and catalog["profile"]["shard_tokenizer_sha256"] == real.shard_tokenizer_sha


def test_lab_rule_scores_one_token_fewer_per_doc_on_the_same_bytes(tmp_path, real, monkeypatch):
    prod = score(tmp_path, real, monkeypatch)
    lab = score(tmp_path, real, monkeypatch, "--rule", "lab")
    for p, l in zip(prod["result"]["packs"], lab["result"]["packs"]):
        assert (l["utf8_bytes"], l["ids_above_p1536"]) == (p["utf8_bytes"], p["ids_above_p1536"])
        assert l["scored_tokens"] == p["scored_tokens"] - p["docs"]


def test_batch_size_does_not_change_the_bits(tmp_path, real, monkeypatch):
    small = score(tmp_path, real, monkeypatch, "--max-batch-tokens", "16")
    large = score(tmp_path, real, monkeypatch, "--max-batch-tokens", "256")
    for s, l in zip(small["result"]["packs"], large["result"]["packs"]):
        assert s["scored_tokens"] == l["scored_tokens"]
        assert s["bits"] == pytest.approx(l["bits"], rel=1e-6)
