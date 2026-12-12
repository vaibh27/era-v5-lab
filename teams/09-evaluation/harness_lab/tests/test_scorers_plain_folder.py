"""Team 9's scorers on a plain byte table folder (the final dictionary's format, #1510), read by Team 5's Artifacts (#1528).

The dictionary is the small one of ../../val_bpb/tests/plain_table_fixture.py: p1536, learned units, the 12 forced rows
(four repeat an earlier row, as in indic3) and extra rows, in #1510's form A. Every test loads it with Team 5's real
Artifacts; only the benchmark items (they need the staged Hugging Face cache) and Team 5's YAML loader (the tiny config
is not an arm file) are replaced.

- minibench_lab.py (and minibench_gguf.py, which shares its parser and class): --duplicate-rows and --pos-dim reach
  Artifacts; the manifest's table pin is Team 5's table_file_sha256; a folder's evidence names the table and its
  duplicate_rows.tsv, an npz's evidence keeps its fields.
- lm_eval_lab.py: the same flags; the run manifest's duplicate_rows_sha256 is checked, or listed as not checked.
- rollout_scorer.py: the flags go on to minibench_lab.py only when given.
- verify_bpb_scorer.py: the independent scorer gives val_bpb.py's bits on the folder; its provenance names the table
  by Team 5's table_file_sha256 and keeps local paths out of the command. A forced row that is a vocab piece and not an
  added token (indic3: the string <EMAIL> is the learned piece 915243, and its forced row has no entry) is not scored
  from the tokenizer.json, and is scored from the production encoder's ids (TSAI's follow-up on #1514).
- in_run_eval/lab_factory.py: the dictionary from the environment.

CPU only, about a minute.

    python -m pytest -q teams/09-evaluation/harness_lab/tests/test_scorers_plain_folder.py
"""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("pyarrow")

HERE = Path(__file__).resolve().parent
HARNESS = HERE.parent
TEAM = HARNESS.parent
VAL_BPB_TESTS = TEAM / "val_bpb" / "tests"
for folder in (HARNESS, VAL_BPB_TESTS.parent, VAL_BPB_TESTS, TEAM / "in_run_eval"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import val_bpb  # noqa: E402
from plain_table_fixture import (  # noqa: E402
    POS, REPEATED_FORCED, TEXTS_PLAIN, TOKENIZER, ForcedFirst, counts_prior, dictionary_rows, export, listing_sha256,
    sha256_bytes, write_config)
from test_val_bpb import REPO, TINY, write_shards  # noqa: E402

ALL_TEXTS = [text for texts in TEXTS_PLAIN.values() for text in texts]


@pytest.fixture(scope="module")
def dic(tmp_path_factory):
    """The small dictionary, its config, shards and held-out text from the stand-in production encoder, a checkpoint."""
    root = tmp_path_factory.mktemp("dictionary")
    rows, forced = dictionary_rows()
    tok, dups = export(root / "table", rows)
    sha = sha256_bytes(tok.read_bytes())
    config = write_config(root / "manifest.json", vocab_size=len(rows), kas_prior=counts_prior(root, len(rows), sha))
    encoder = ForcedFirst(rows, forced, sha)
    shards = root / "shards"
    write_shards(shards, encoder, texts_by_pack=TEXTS_PLAIN)
    heldout = root / "heldout.jsonl"
    heldout.write_text("".join(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in ALL_TEXTS), encoding="utf-8")
    table = root / "table"
    d = SimpleNamespace(root=root, rows=rows, forced=forced, dups=dups, tok=tok, sha=sha, config=config, table=table,
                        duplicates=table / "duplicate_rows.tsv", encoder=encoder, shards=shards, heldout=heldout,
                        model=val_bpb.load_model_config(config))
    t5 = val_bpb.Team5(REPO)
    art = t5.Artifacts(tok, table, expected_tokenizer_sha=sha, expected_vocab=len(rows), duplicate_rows=d.duplicates,
                       pos_dim=POS)
    torch.manual_seed(0)
    d.checkpoint = root / "checkpoint.pt"
    torch.save({"model": t5.LanguageModel(d.model, art.bytes, art.lengths).state_dict(), "step": 0}, d.checkpoint)
    return d


def table_flags(d, pos=POS):
    return ["--byte-table", str(d.table), "--duplicate-rows", str(d.duplicates), "--pos-dim", str(pos)]


# --- minibench_lab.py --------------------------------------------------------------------------------------------------

def minibench(d, monkeypatch, *flags, batch_required=True):
    import minibench_lab as ml

    monkeypatch.setattr(ml, "load_items", lambda cfg, profile, cache, spec: {})  # items need the staged cache
    args = ml.scorer_parser(batch_required=batch_required).parse_args(
        ["--model-config", str(d.config), "--tokenizer", str(d.tok), "--tokenizer-sha256", d.sha, "--profile", "smoke",
         "--cache", str(d.root), *flags, *(["--max-batch-tokens", "64"] if batch_required else [])])
    return ml.MiniBenchmark(args)


def test_minibench_reads_the_folder_through_team5_artifacts(dic, monkeypatch):
    bench = minibench(dic, monkeypatch, *table_flags(dic))
    assert len(bench.art.lengths) == len(dic.rows) and bench.art.pos_dim == POS
    assert bench.art.table_file_sha == listing_sha256(dic.table)
    assert bench.art.duplicate_rows_sha == sha256_bytes(dic.duplicates.read_bytes())
    ident = bench.evidence_identity()
    assert ident["table_file_sha256"] == listing_sha256(dic.table)
    assert ident["duplicate_rows_sha256"] == bench.art.duplicate_rows_sha


def test_minibench_gguf_parser_takes_the_flags_too(dic, monkeypatch):
    """minibench_gguf.py (and Team 12's minibench_vllm.py) use scorer_parser() without --max-batch-tokens."""
    bench = minibench(dic, monkeypatch, *table_flags(dic), batch_required=False)
    assert bench.art.duplicate_rows_sha == sha256_bytes(dic.duplicates.read_bytes())


def test_minibench_checks_the_manifest_pins_against_team5s_identity(dic, monkeypatch):
    bench = minibench(dic, monkeypatch, *table_flags(dic))
    good = {"tokenizer_sha256": dic.sha, "table_file_sha256": listing_sha256(dic.table),
            "duplicate_rows_sha256": sha256_bytes(dic.duplicates.read_bytes())}
    bench.check({"artifacts": good, "config": {"model": bench.m}})
    with pytest.raises(ValueError, match="byte table checksum mismatch"):
        bench.check({"artifacts": {**good, "table_file_sha256": sha256_bytes((dic.table / "byte_table_bytes.bin").read_bytes())}})
    with pytest.raises(ValueError, match=r"duplicate_rows.tsv checksum mismatch"):
        bench.check({"artifacts": {**good, "duplicate_rows_sha256": "0" * 64}})


def test_minibench_npz_keeps_its_evidence_and_pin(dic, monkeypatch):
    import minibench_lab as ml

    monkeypatch.setattr(ml, "load_items", lambda cfg, profile, cache, spec: {})
    args = ml.scorer_parser(batch_required=True).parse_args(
        ["--model-config", str(write_config(dic.root / "p1536.json")), "--tokenizer", str(TOKENIZER), "--tokenizer-sha256",
         val_bpb.P1536_SHA256, "--byte-table", str(REPO / val_bpb.BYTE_TABLE), "--profile", "smoke", "--cache",
         str(dic.root), "--max-batch-tokens", "64"])
    bench = ml.MiniBenchmark(args)
    assert not {"table_file_sha256", "duplicate_rows_sha256"} & set(bench.evidence_identity())
    bench.check({"artifacts": {"table_file_sha256": sha256_bytes((REPO / val_bpb.BYTE_TABLE).read_bytes())}})


@pytest.mark.parametrize("flags, message", [
    (["--pos-dim", str(POS)], "A plain byte table needs duplicate_rows"),
    (["--duplicate-rows", "x.tsv"], "A plain byte table needs duplicate_rows"),
])
def test_minibench_folder_without_both_flags_stops(dic, monkeypatch, flags, message):
    with pytest.raises(ValueError, match=message):
        minibench(dic, monkeypatch, "--byte-table", str(dic.table), *flags)


def test_minibench_npz_with_a_flag_stops(dic, monkeypatch):
    with pytest.raises(ValueError, match="duplicate_rows and pos_dim are inputs of a plain byte table folder"):
        minibench(dic, monkeypatch, "--byte-table", str(REPO / val_bpb.BYTE_TABLE), "--pos-dim", str(POS))


def test_minibench_pos_dim_must_be_the_models(dic, monkeypatch):
    with pytest.raises(ValueError, match="dimensions disagree with the checkpoint model"):
        minibench(dic, monkeypatch, *table_flags(dic, POS + 8))


# --- lm_eval_lab.py ----------------------------------------------------------------------------------------------------

def lm_eval(d, *flags):
    import lm_eval_lab

    return lm_eval_lab.team5(["--model-config", str(d.config), "--tokenizer", str(d.tok), "--tokenizer-sha256", d.sha,
                              "--max-batch-tokens", "64", *flags])


def test_lm_eval_reads_the_folder_and_checks_duplicate_rows(dic, capsys):
    scorer = lm_eval(dic, *table_flags(dic))
    ident = scorer.art.identity()
    assert ident["table_file_sha256"] == listing_sha256(dic.table)
    run = json.loads(dic.config.read_text(encoding="utf-8"))
    scorer.check({**run, "artifacts": ident})
    assert not any("duplicate_rows" in note for note in scorer.unchecked)
    scorer.check({**run, "artifacts": {k: v for k, v in ident.items() if k != "duplicate_rows_sha256"}})
    assert any(note.startswith("duplicate_rows.tsv not checked") for note in scorer.unchecked)
    with pytest.raises(SystemExit, match="artifacts.duplicate_rows_sha256"):
        scorer.check({**run, "artifacts": {**ident, "duplicate_rows_sha256": "0" * 64}})


def test_lm_eval_folder_without_both_flags_stops(dic):
    with pytest.raises(ValueError, match="A plain byte table needs duplicate_rows"):
        lm_eval(dic, "--byte-table", str(dic.table), "--pos-dim", str(POS))


def test_lm_eval_pos_dim_must_be_the_models(dic):
    with pytest.raises(SystemExit, match=f"byte table P {POS + 8} differs from the model's ke_max_pos {POS}"):
        lm_eval(dic, *table_flags(dic, POS + 8))


# --- rollout_scorer.py ---------------------------------------------------------------------------------------------------

def test_rollout_scorer_passes_the_flags_on_only_when_given(tmp_path):
    import rollout_scorer as rs

    base = ["--check-dir", str(tmp_path), "--tokenizer", "t.json", "--tokenizer-sha256", "ab" * 32, "--cache", "c",
            "--max-batch-tokens", "64"]
    job = rs.Job(check_dir=tmp_path, order=0, step=10, role="learner", step_dir=tmp_path, model_config=tmp_path / "m.json",
                 weights=tmp_path / "w.safetensors", sha256="cd" * 32, out=tmp_path / "learner.score.json")
    npz = rs.minibench_argv(job, rs.parser().parse_args([*base, "--byte-table", "table.npz"]))
    assert "--duplicate-rows" not in npz and "--pos-dim" not in npz
    folder = rs.minibench_argv(job, rs.parser().parse_args(
        [*base, "--byte-table", "byte_table", "--duplicate-rows", "dup.tsv", "--pos-dim", "32"]))
    k = folder.index("--duplicate-rows")
    assert folder[k: k + 4] == ["--duplicate-rows", "dup.tsv", "--pos-dim", "32"]
    assert folder[:k] + folder[k + 4:] == [("byte_table" if x == "table.npz" else x) for x in npz]  # nothing else moves


# --- verify_bpb_scorer.py -----------------------------------------------------------------------------------------------

def test_the_independent_scorer_gives_val_bpbs_bits_on_the_folder(tmp_path, dic, monkeypatch):
    import verify_bpb_scorer
    import week2.config

    monkeypatch.setattr(week2.config, "load_runtime", lambda path: {"model": dic.model})
    monkeypatch.setattr(sys, "path", list(sys.path))  # the scorer inserts into sys.path; undo that after the test
    ids = [dic.encoder.encode(t) for t in ALL_TEXTS]
    assert {dic.forced[r] for r in REPEATED_FORCED} <= {i for doc in ids for i in doc}  # repeated forced ids scored
    mine = verify_bpb_scorer.independent_bpb(dic.checkpoint, dic.heldout, None, block_size=TINY["block_size"],
                                             config_path="tiny", tokenizer_path=dic.tok, table_path=dic.table,
                                             encode=dic.encoder.encode, duplicate_rows=dic.duplicates, pos_dim=POS)
    out = tmp_path / "val_bpb"
    val_bpb.main(["--shards", str(dic.shards), "--allow-flat-shards", "--rule", "lab", "--max-batch-tokens", "64", "--repo", str(REPO),
                  "--model-config", str(dic.config), "--tokenizer", str(dic.tok), "--tokenizer-sha256", dic.sha,
                  *table_flags(dic), "--checkpoint", str(dic.checkpoint), "--out", str(out)])
    theirs = json.loads((out / "val_bpb.json").read_text(encoding="utf-8"))["result"]["all"]
    assert mine["scored_tokens"] == theirs["scored_tokens"] == sum(len(doc) for doc in ids)
    assert mine["raw_utf8_bytes"] == theirs["utf8_bytes"] == sum(len(t.encode("utf-8")) for t in ALL_TEXTS)
    assert mine["vocab_size"] == len(dic.rows)
    assert mine["nll_nats"] / math.log(2) == pytest.approx(theirs["bits"], rel=1e-6)


def test_the_independent_scorer_folder_needs_both_keywords(dic, monkeypatch):
    import verify_bpb_scorer
    import week2.config

    monkeypatch.setattr(week2.config, "load_runtime", lambda path: {"model": dic.model})
    monkeypatch.setattr(sys, "path", list(sys.path))
    with pytest.raises(ValueError, match="A plain byte table needs duplicate_rows"):
        verify_bpb_scorer.independent_bpb(dic.checkpoint, dic.heldout, None, block_size=TINY["block_size"],
                                          config_path="tiny", tokenizer_path=dic.tok, table_path=dic.table,
                                          encode=dic.encoder.encode, pos_dim=POS)


def independent(d, monkeypatch, heldout, **kwargs):
    import verify_bpb_scorer
    import week2.config

    monkeypatch.setattr(week2.config, "load_runtime", lambda path: {"model": d.model})
    monkeypatch.setattr(sys, "path", list(sys.path))  # the scorer inserts into sys.path; undo that after the test
    return verify_bpb_scorer.independent_bpb(d.checkpoint, heldout, None, block_size=TINY["block_size"], config_path="tiny",
                                             tokenizer_path=d.tok, table_path=d.table, duplicate_rows=d.duplicates,
                                             pos_dim=POS, **kwargs)


def placeholder_only(d, name="placeholders.jsonl"):
    """Held-out text made only of the four placeholders whose forced row repeats a learned row."""
    path = d.root / name
    path.write_text("".join(json.dumps({"text": r.decode()}) + "\n" for r in REPEATED_FORCED), encoding="utf-8")
    return path


def test_the_fixture_has_indic3s_case_a_forced_string_that_is_a_learned_vocab_piece(dic):
    """What the next two tests stand on: no forced string is an added token, and the string of a repeated forced row is
    the vocab piece of a lower, learned id, so the tokenizer.json has no entry for the forced row itself."""
    spec = json.loads(dic.tok.read_text(encoding="utf-8"))
    vocab, added = spec["model"]["vocab"], {t["content"] for t in spec["added_tokens"]}
    by_id = set(vocab.values())
    for raw, forced_id in dic.forced.items():
        piece = raw.decode().replace(" ", "\u0120")
        assert raw.decode() not in added and piece not in added
        if raw in REPEATED_FORCED:
            assert val_bpb.P1536_VOCAB <= vocab[piece] == dic.dups[forced_id] < min(dic.forced.values())
            assert forced_id not in by_id
        else:
            assert vocab[piece] == forced_id and forced_id not in dic.dups


@pytest.mark.parametrize("texts", ["placeholders only", "all texts"])
def test_a_forced_row_that_is_a_vocab_piece_is_not_scored_from_the_tokenizer_json(dic, monkeypatch, texts):
    """The tokenizer.json splits a placeholder into p1536 pieces and never gives its vocab piece. It does give a learned
    piece that is a whole pre-token (p1536's file sets ignore_merges), so "some id above p1536" does not show production
    ids: with all the texts #1514's rule scored them. Above p1536 the tokenizer.json is refused, whatever it gives."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(dic.tok))
    added = set(tok.get_added_tokens_decoder())
    for raw in dic.forced:
        assert max(tok.encode(raw.decode(), add_special_tokens=False).ids) < val_bpb.P1536_VOCAB
    heldout = placeholder_only(dic) if texts == "placeholders only" else dic.heldout
    docs = [json.loads(line)["text"] for line in heldout.read_text(encoding="utf-8").splitlines()]
    reached = {i for t in docs for i in tok.encode(t, add_special_tokens=False).ids if i >= val_bpb.P1536_VOCAB}
    assert not reached & added and not reached & set(dic.forced.values()) and not reached & set(dic.dups)
    assert bool(reached) == (texts == "all texts")  # e.g. " monsoon": a learned piece and a whole pre-token
    with pytest.raises(SystemExit, match="does not encode text as the production encoder does"):
        independent(dic, monkeypatch, heldout)


def test_a_document_of_forced_rows_alone_is_scored_from_the_production_ids(dic, monkeypatch):
    """With added tokens (#1503's form) a forced id did not count as a dictionary id. Here it is a row like any other, so
    production-encoded text of placeholders alone is scored: one id per placeholder, the forced id, never the learned
    id with the same bytes."""
    heldout = placeholder_only(dic, "placeholders_production.jsonl")
    ids = [dic.encoder.encode(r.decode()) for r in REPEATED_FORCED]
    assert ids == [[dic.forced[r]] for r in REPEATED_FORCED]
    assert not {dic.dups[dic.forced[r]] for r in REPEATED_FORCED} & {i for doc in ids for i in doc}
    mine = independent(dic, monkeypatch, heldout, encode=dic.encoder.encode)
    assert mine["scored_tokens"] == mine["ids_above_p1536"] == len(REPEATED_FORCED)
    assert mine["raw_utf8_bytes"] == sum(len(r) for r in REPEATED_FORCED)
    assert math.isfinite(mine["bpb"]) and mine["bpb"] > 0


def test_verify_provenance_names_the_table_as_team5_does(dic, monkeypatch):
    import verify_bpb_scorer

    monkeypatch.setattr(sys, "path", list(sys.path))
    assert verify_bpb_scorer._table_sha256(dic.table) == listing_sha256(dic.table)
    npz = REPO / val_bpb.BYTE_TABLE
    assert verify_bpb_scorer._table_sha256(npz) == sha256_bytes(npz.read_bytes())
    # fixed strings, so the result is the same on every OS: an absolute path keeps only its file name, a relative one
    # becomes <value>, and the folder never appears
    monkeypatch.setattr(sys, "argv", ["verify_bpb_scorer.py", "--table", "/data/dictionary/byte_table", "--duplicate-rows",
                                      "/data/dictionary/docs/duplicate_rows.tsv", "--pos-dim", str(POS)])
    command = verify_bpb_scorer._sanitise_command()
    assert "/data/dictionary" not in command
    assert "--table <byte_table> --duplicate-rows <duplicate_rows.tsv> --pos-dim 32" in command
    monkeypatch.setattr(sys, "argv", ["verify_bpb_scorer.py", "--duplicate-rows", "docs/duplicate_rows.tsv"])
    assert verify_bpb_scorer._sanitise_command() == "verify_bpb_scorer.py --duplicate-rows <value>"


def test_verify_cli_accepts_shards_and_ids_for_gate_a(tmp_path, dic, monkeypatch):
    """Gate A CLI: verify_bpb_scorer.py stops on >p1536 without production ids, and accepts --shards or --ids."""
    import hashlib
    import shutil
    import verify_bpb_scorer
    import week2.config
    import week2.scoring

    monkeypatch.setattr(week2.config, "load_runtime", lambda path: {"model": dic.model})
    monkeypatch.setattr(week2.scoring, "INDIC", ("kn",))
    monkeypatch.setattr(sys, "path", list(sys.path))

    # Build heldout.jsonl and sources.jsonl with doc_ids matching dic.shards ({pack}-{k})
    slice_for_pack = {"en-dclm": "en", "code-python": "code", "ind-kn-sangraha-v": "kn"}
    heldout = tmp_path / "heldout.jsonl"
    sources = tmp_path / "sources.jsonl"
    ids_jsonl = tmp_path / "ids.jsonl"
    h_lines, s_lines, i_lines = [], [], []
    for pack, texts in sorted(TEXTS_PLAIN.items()):
        for k, text in enumerate(texts):
            doc_id = f"{pack}-{k}"
            h_lines.append(json.dumps({"id": doc_id, "text": text}, ensure_ascii=False))
            s_lines.append(json.dumps({
                "id": doc_id,
                "slice": slice_for_pack[pack],
                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            }))
            i_lines.append(json.dumps({"id": doc_id, "ids": dic.encoder.encode(text)}))
    heldout.write_text("\n".join(h_lines) + "\n", encoding="utf-8")
    sources.write_text("\n".join(s_lines) + "\n", encoding="utf-8")
    ids_jsonl.write_text("\n".join(i_lines) + "\n", encoding="utf-8")

    # Compute exact reference metrics from independent_bpb(encode=...) to populate the trainer run folder
    ref = verify_bpb_scorer.independent_bpb(
        dic.checkpoint, heldout, sources, block_size=TINY["block_size"], config_path="tiny",
        tokenizer_path=dic.tok, table_path=dic.table, duplicate_rows=dic.duplicates, pos_dim=POS,
        encode=dic.encoder.encode)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    shutil.copy2(dic.checkpoint, run_dir / "checkpoint.pt")
    (run_dir / "metrics.jsonl").write_text(json.dumps({
        "step": 0,
        "val/bpb": ref["bpb"],
        "val/nll_nats": ref["nll_nats"],
        "val/utf8_bytes": ref["raw_utf8_bytes"],
        "val/scored_tokens": ref["scored_tokens"],
        **ref["groups"],
    }) + "\n", encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps({"final_model_sha256": ref["final_model_sha256"]}), encoding="utf-8")

    base_argv = [
        "verify_bpb_scorer.py", "--run", str(run_dir), "--config", str(dic.config),
        "--tokenizer", str(dic.tok), "--table", str(dic.table),
        "--duplicate-rows", str(dic.duplicates), "--pos-dim", str(POS),
        "--heldout", str(heldout), "--sources", str(sources),
    ]

    # 1. Without --shards or --ids, CLI refuses above p1536
    monkeypatch.setattr(sys, "argv", base_argv)
    with pytest.raises(SystemExit, match="does not encode text as the production encoder does"):
        verify_bpb_scorer.main()

    # 2. With --shards, CLI passes Gate A and records shards_sha256
    out_shards = tmp_path / "proof_shards.json"
    monkeypatch.setattr(sys, "argv", [*base_argv, "--shards", str(dic.shards), "--allow-flat-shards", "--out", str(out_shards)])
    assert verify_bpb_scorer.main() == 0
    proof_s = json.loads(out_shards.read_text(encoding="utf-8"))
    assert proof_s["match"] is True and proof_s["groups_match"] is True
    assert proof_s["independent"]["scored_tokens"] == ref["scored_tokens"]
    assert proof_s["independent"]["ids_above_p1536"] == ref["ids_above_p1536"]
    assert "shards_sha256" in proof_s["provenance"]
    expected_shards = "<shards>" if str(dic.shards).startswith("/") else "<value>"
    assert f"--shards {expected_shards}" in proof_s["provenance"]["command"]
    assert str(tmp_path) not in proof_s["provenance"]["command"]

    # 3. With --ids, CLI passes Gate A with identical bpb and records ids_sha256
    out_ids = tmp_path / "proof_ids.json"
    monkeypatch.setattr(sys, "argv", [*base_argv, "--ids", str(ids_jsonl), "--out", str(out_ids)])
    assert verify_bpb_scorer.main() == 0
    proof_i = json.loads(out_ids.read_text(encoding="utf-8"))
    assert proof_i["match"] is True and proof_i["groups_match"] is True
    assert proof_i["independent"]["bpb"] == pytest.approx(proof_s["independent"]["bpb"], rel=1e-12)
    assert "ids_sha256" in proof_i["provenance"]
    expected_ids = "<ids.jsonl>" if str(ids_jsonl).startswith("/") else "<value>"
    assert f"--ids {expected_ids}" in proof_i["provenance"]["command"]
    assert str(tmp_path) not in proof_i["provenance"]["command"]


# --- in_run_eval/lab_factory.py ------------------------------------------------------------------------------------------

def test_lab_factory_reads_the_dictionary_from_the_environment(dic, monkeypatch):
    import lab_factory

    monkeypatch.setattr(sys, "path", list(sys.path))
    for key, value in {"MODEL_CONFIG": dic.config, "TOKENIZER": dic.tok, "TOKENIZER_SHA256": dic.sha,
                       "BYTE_TABLE": dic.table, "DUPLICATE_ROWS": dic.duplicates, "POS_DIM": POS}.items():
        monkeypatch.setenv(key, str(value))
    monkeypatch.delenv("WEIGHTS_SHA256", raising=False)
    score = lab_factory.score_fn_for("random-init", "cpu")
    forced = sorted(dic.forced.values())
    inp = torch.tensor([[1, 2, 3, forced[0]], [forced[3], 5, 6, 7]]).numpy()
    tgt = torch.tensor([[2, 3, forced[0], 9], [5, 6, 7, forced[-1]]]).numpy()
    valid = torch.ones(2, 4, dtype=torch.bool).numpy()
    valid[1, 3] = False
    out = score(inp, tgt, valid)
    assert out.shape == (2, 4) and (out[~valid] == 0).all() and all(math.isfinite(x) for x in out[valid])
    monkeypatch.setenv("POS_DIM", str(POS + 8))
    with pytest.raises(SystemExit, match=f"POS_DIM {POS + 8} differs from the model config's ke_max_pos {POS}"):
        lab_factory.score_fn_for("random-init", "cpu")


# ---- V8-PA-003: the verified shard record is the authority for identity and the byte denominator ----------------
def shard_docs():
    return [(f"{pack}-{k}", text) for pack, texts in TEXTS_PLAIN.items() for k, text in enumerate(texts)]


def write_heldout(d, rows, name):
    p = d.root / name
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return p


def by_shards(d, monkeypatch, heldout=None, **kw):
    return independent(d, monkeypatch, heldout, shards_path=d.shards, allow_flat_shards=True, **kw)


def test_v8_pa003_scoring_directly_from_the_shards_and_with_a_matching_id_file_agree(dic, monkeypatch):
    direct = by_shards(dic, monkeypatch)
    rows = [{"id": i, "text": t} for i, t in shard_docs()]
    joined = by_shards(dic, monkeypatch, write_heldout(dic, rows, "ok.jsonl"))
    reordered = by_shards(dic, monkeypatch, write_heldout(dic, rows[::-1], "reordered.jsonl"))
    for r in (joined, reordered):
        assert (r["scored_tokens"], r["raw_utf8_bytes"]) == (direct["scored_tokens"], direct["raw_utf8_bytes"])
        assert r["nll_nats"] == pytest.approx(direct["nll_nats"], rel=1e-9)
    assert direct["heldout_join"] == "shards-only" and joined["heldout_join"] == "by-id"


def test_v8_pa003_unrelated_ids_of_the_same_count_are_refused_before_any_scoring(dic, monkeypatch):
    rows = [{"id": f"unrelated-{k}", "text": "x" * 200} for k, _ in enumerate(shard_docs())]
    with pytest.raises(SystemExit, match="not in the shards"):
        by_shards(dic, monkeypatch, write_heldout(dic, rows, "unrelated.jsonl"))


def test_v8_pa003_the_same_id_with_other_text_is_refused_because_its_bytes_differ(dic, monkeypatch):
    rows = [{"id": i, "text": t} for i, t in shard_docs()]
    rows[0] = {"id": rows[0]["id"], "text": rows[0]["text"] + "x" * 198}                # the same id, a longer text: a different denominator
    with pytest.raises(SystemExit, match="bytes but the shard records"):
        by_shards(dic, monkeypatch, write_heldout(dic, rows, "changed.jsonl"))


def test_v8_pa003_missing_extra_and_duplicate_ids_follow_an_explicit_policy(dic, monkeypatch):
    rows = [{"id": i, "text": t} for i, t in shard_docs()]
    with pytest.raises(SystemExit, match="not in the held-out file"):
        by_shards(dic, monkeypatch, write_heldout(dic, rows[1:], "missing.jsonl"))
    subset = by_shards(dic, monkeypatch, write_heldout(dic, rows[1:], "subset.jsonl"), heldout_subset=True)
    assert subset["heldout_join"] == "by-id-subset" and subset["documents"] == len(rows) - 1
    with pytest.raises(SystemExit, match="appears twice"):
        by_shards(dic, monkeypatch, write_heldout(dic, rows + rows[:1], "dup.jsonl"), heldout_subset=True)
    with pytest.raises(SystemExit, match="not in the shards"):
        by_shards(dic, monkeypatch, write_heldout(dic, rows + [{"id": "extra-1", "text": "e"}], "extra.jsonl"), heldout_subset=True)


def test_v9_pa003_the_held_out_id_set_is_built_once_not_once_per_shard_document(dic, monkeypatch):
    """V9-PA-003: before, the completeness check built set(ext_ids) for every shard document (N full sets for N documents). The set is now built
    once and the ordered ids stay separate. Counts every set(...) of at least the number of documents built while joining."""
    import verify_bpb_scorer as vbs
    rows = [{"id": i, "text": t} for i, t in shard_docs()]
    big = []

    def counting_set(*a):
        out = set(*a)
        if len(out) >= len(rows):
            big.append(len(out))
        return out
    monkeypatch.setattr(vbs, "set", counting_set, raising=False)
    joined = by_shards(dic, monkeypatch, write_heldout(dic, rows, "ok.jsonl"))
    assert joined["heldout_join"] == "by-id"
    assert len(big) <= 2, big                      # one set of the held-out ids (and at most one more), independent of the document count


def test_v8_pa003_positional_pairing_is_only_a_labeled_fixture_mode(dic, monkeypatch):
    with pytest.raises(SystemExit, match="positional pairing is a fixture mode"):
        by_shards(dic, monkeypatch, dic.heldout)                                              # a held-out file with no ids
    fx = by_shards(dic, monkeypatch, dic.heldout, positional_fixture=True)
    assert fx["heldout_join"] == "positional-fixture"
