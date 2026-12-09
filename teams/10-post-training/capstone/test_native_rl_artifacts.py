"""V3-PT-002: the capstone's adapter config for the final assets is derived from verified artifacts (plain byte table folder, duplicate rows,
valid vocabulary, padded head) and passes the adapter's own artifact load without manual repair; prompt lengths come from the same native codec
the trainer encodes with."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

HERE = Path(__file__).resolve().parent
TEAM10 = HERE.parent
REPO = HERE.parents[2]
sys.path[:0] = [str(HERE), str(TEAM10 / "rl-loop"), str(REPO / "teams" / "09-evaluation" / "val_bpb" / "tests"),
                str(REPO / "teams" / "09-evaluation" / "val_bpb")]
pytest.importorskip("torch")
pytest.importorskip("tokenizers")
import make_adapter_config as mac  # noqa: E402
import team5_adapter as ta  # noqa: E402

pf = pytest.importorskip("plain_table_fixture")
PAD = 97                                        # padded-only head columns, as 1,288,064 - 1,287,967


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    d = tmp_path_factory.mktemp("native_assets")
    rows, _ = pf.dictionary_rows()
    tok, dups = pf.export(d / "table", rows)
    run = d / "run"
    run.mkdir()
    (run / "manifest.json").write_text("{}")
    (run / "checkpoint.pt").write_bytes(b"x")
    return {"dir": d, "table": d / "table", "tok": tok, "run": run, "rows": len(rows), "dups": d / "table" / "duplicate_rows.tsv"}


def _write(assets, tmp_path, native=None, **kw):
    return mac.write_config(tmp_path / "adapter.yaml", REPO, assets["run"], assets["tok"], assets["table"], TEAM10, "g10_rehearsal", False,
                            source_commit="a" * 40, native=native, duplicate_rows=assets["dups"], pos_dim=pf.POS, **kw)


def _native(assets, valid=None):
    return {"dictionary_dir": "d", "encoder": "e", "dictionary_sha256": "1" * 64, "encoder_sha256": "2" * 64,
            "valid_vocab_size": assets["rows"] if valid is None else valid}


def test_the_writer_derives_vocabulary_and_hashes_from_the_verified_plain_table(assets, tmp_path):
    cfg = yaml.safe_load(_write(assets, tmp_path, _native(assets)).read_text())
    k = cfg["ke2"]
    assert k["vocab_size"] == assets["rows"] != 131072 and k["pos_dim"] == pf.POS
    assert k["duplicate_rows"] == str(assets["dups"].resolve()) and Path(k["table"]).is_dir()
    assert k["table_file_sha256"] == pf.listing_sha256(assets["table"]) and len(k["table_content_sha256"]) == 64
    assert cfg["native"]["valid_vocab_size"] == k["vocab_size"]


def test_the_generated_config_passes_the_adapters_artifact_load_without_repair(assets, tmp_path):
    cfg = yaml.safe_load(_write(assets, tmp_path, _native(assets)).read_text())
    base = Path("/")
    g5src = ta._load_g5(cfg["g5"], base)
    tok = ta._load_tokenizer(cfg["tokenizer"], base)
    art = ta._load_ke2(cfg["ke2"], base, tok, g5src)
    assert len(art.lengths) == assets["rows"] and art.pos_dim == pf.POS


def test_a_valid_vocabulary_that_is_not_the_table_row_count_is_refused_before_anything_is_written(assets, tmp_path):
    for bad in (assets["rows"] - 1, assets["rows"] + 1, assets["rows"] + PAD):
        with pytest.raises(ValueError, match="valid_vocab_size"):
            _write(assets, tmp_path, _native(assets, bad))
        assert not (tmp_path / "adapter.yaml").exists()


def test_a_plain_table_folder_needs_its_duplicate_rows_and_pos_dim(assets, tmp_path):
    with pytest.raises(ValueError, match="duplicate_rows"):
        mac.write_config(tmp_path / "a.yaml", REPO, assets["run"], assets["tok"], assets["table"], TEAM10, "g10_rehearsal", False, source_commit="a" * 40)


def test_the_adapter_refuses_a_folder_config_without_duplicate_rows(assets, tmp_path):
    cfg = yaml.safe_load(_write(assets, tmp_path, _native(assets)).read_text())
    del cfg["ke2"]["duplicate_rows"]
    base = Path("/")
    with pytest.raises(ta.ArtifactError, match="duplicate_rows"):
        ta._load_ke2(cfg["ke2"], base, ta._load_tokenizer(cfg["tokenizer"], base), ta._load_g5(cfg["g5"], base))


class _Art:
    def __init__(self, rows):
        self.lengths = [1] * rows


@pytest.mark.parametrize("head,rows,valid,ok", [(1000 + PAD, 1000, 1000, True), (1000, 1000, 1000, True), (999, 1000, 1000, False),
                                                  (1000 + PAD, 1000, 1001, False), (1000 + PAD, 1000, 999, False)])
def test_model_head_table_rows_and_valid_vocabulary_must_agree(head, rows, valid, ok):
    cfg = {"native": {"valid_vocab_size": valid}}
    call = lambda: ta._check_vocabulary({"vocab_size": head}, _Art(rows), {"vocab_size": rows}, cfg)  # noqa: E731
    if ok:
        call()
    else:
        with pytest.raises(ta.ArtifactError, match="vocabulary"):
            call()


def test_without_a_native_block_the_old_exact_vocabulary_rule_stays():
    ta._check_vocabulary({"vocab_size": 1000}, _Art(1000), {"vocab_size": 1000}, {})
    with pytest.raises(ta.ArtifactError, match="vocabulary"):
        ta._check_vocabulary({"vocab_size": 1000 + PAD}, _Art(1000), {"vocab_size": 1000}, {})


# ---------------------------------------------------------------- prompt lengths use the trainer's codec
class _Proto:
    valid_vocab_size = 1000

    def encode(self, text):
        return [ord(c) % 997 for c in text]


def test_prompt_lengths_with_a_native_protocol_equal_the_ids_the_trainer_encodes(tmp_path):
    import rl_job_v1 as job
    tasks = tmp_path / "t.jsonl"
    tasks.write_text("".join(json.dumps({"id": f"p{i}", "statement": "x" * (10 * i + 3)}) + "\n" for i in range(4)))
    got = job.prompt_lengths(None, tasks, ["p0", "p1", "p2", "p3"], native=_Proto())
    import importlib.util
    spec = importlib.util.spec_from_file_location("g10_tpl_v3", TEAM10 / "chat-format" / "template_env.py")
    env = importlib.util.module_from_spec(spec); spec.loader.exec_module(env)
    tpl = env.compile_template((TEAM10 / "chat-format" / "chat_template.jinja").read_text(encoding="utf-8"))
    for i in range(4):
        text = env.render_template(tpl, [{"role": "user", "content": "x" * (10 * i + 3)}], effort="4k", add_generation_prompt=True)
        assert got[f"p{i}"] == len(_Proto().encode(text))


def test_the_boundary_prompt_just_fitting_the_context_is_admitted_and_the_next_one_is_refused_whole(tmp_path):
    import rl_job_v1 as job
    tasks = tmp_path / "t.jsonl"
    tasks.write_text("".join(json.dumps({"id": f"p{i}", "statement": "y" * n}) + "\n" for i, n in enumerate((20, 21))))
    lens = job.prompt_lengths(None, tasks, ["p0", "p1"], native=_Proto())
    assert lens["p1"] == lens["p0"] + 1
    budget = lens["p0"]
    assert [i for i in ("p0", "p1") if lens[i] <= budget] == ["p0"]


def test_the_native_protocol_is_built_and_bound_to_the_table_before_the_model_is_allocated(monkeypatch):
    import native_protocol as npr

    class P:
        valid_vocab_size = 1000

    monkeypatch.setattr(npr.NativeProtocol, "from_config", classmethod(lambda cls, ncfg, base: P()))
    assert ta._native_preflight({"native": {}}, Path("/"), _Art(1000)).valid_vocab_size == 1000
    with pytest.raises(ta.ArtifactError, match="vocabulary"):
        ta._native_preflight({"native": {}}, Path("/"), _Art(1001))
    assert ta._native_preflight({}, Path("/"), _Art(1000)) is None

    def refuse(cls, ncfg, base):
        raise npr.NativeProtocolError("dictionary_sha256: declared a, loaded b")
    monkeypatch.setattr(npr.NativeProtocol, "from_config", classmethod(refuse))
    with pytest.raises(ta.ArtifactError, match="native protocol refused"):
        ta._native_preflight({"native": {}}, Path("/"), _Art(1000))


# ---------------------------------------------------------------- the job's own steps accept the final form of the byte table (found on a GPU run)
def _job_args(assets, tmp_path, *extra):
    import rl_job_v1 as job
    native = tmp_path / "native.yaml"
    native.write_text(yaml.safe_dump(_native(assets)))
    return job.parse_args(["--g5-root", str(REPO), "--run-folder", str(assets["run"]), "--tokenizer", str(assets["tok"]), "--byte-table", str(assets["table"]),
                           "--rl-tasks", "cc.jsonl", "--train-pool", "tp", "--heldout-pool", "hp", "--device", "cpu", "--out", str(tmp_path / "out"),
                           "--origin", "g10_rehearsal", "--no-git", "--native-config", str(native), *extra])


def test_the_pins_step_reads_a_plain_byte_table_folder(assets):
    import day_one_probe as dop
    res = dop.check_pins(assets["run"], assets["tok"], assets["table"])          # np.load on a folder raised IsADirectoryError
    assert res["checks"]["table_file_sha256"]["given"] == pf.listing_sha256(assets["table"])
    assert "table_content_sha256" in res["not_recorded"]                            # the content hash is the adapter load's (it reads every row)


def test_the_job_writes_the_adapter_config_for_a_plain_byte_table_folder_without_manual_repair(assets, tmp_path):
    import rl_job_v1 as job
    a = _job_args(assets, tmp_path, "--duplicate-rows", str(assets["dups"]), "--pos-dim", str(pf.POS))
    (tmp_path / "out").mkdir()
    job.write_adapter_config(a, tmp_path / "out")
    cfg = yaml.safe_load((tmp_path / "out" / "adapter.yaml").read_text())
    assert cfg["ke2"]["vocab_size"] == assets["rows"] and cfg["ke2"]["duplicate_rows"] == str(assets["dups"].resolve())
    assert cfg["native"]["valid_vocab_size"] == assets["rows"] and cfg["ke2"]["pos_dim"] == pf.POS


def test_a_plain_byte_table_folder_without_its_duplicate_rows_is_refused_by_name(assets, tmp_path):
    import rl_job_v1 as job
    a = _job_args(assets, tmp_path)
    (tmp_path / "out").mkdir()
    with pytest.raises(ValueError, match="duplicate_rows"):
        job.write_adapter_config(a, tmp_path / "out")


def test_the_pins_step_does_not_fail_a_plain_byte_table_folder_on_the_content_hash_it_leaves_to_the_adapter_load(assets, tmp_path):
    import day_one_probe as dop
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({"artifacts": {"table_content_sha256": "c" * 64}}))
    res = dop.check_pins(run, assets["tok"], assets["table"])        # recorded content hash, folder given: not compared here (ValueError before)
    assert res["checks"]["table_content_sha256"]["match"] is None


def test_writing_the_adapter_config_does_not_let_g5s_train_py_shadow_the_trainer(assets, tmp_path):
    """The job writes the config, then imports rl-loop/train.py by name. make_adapter_config put G5's harness at sys.path[0], and G5 has its own
    train.py: `import train` then loaded G5's file (ModuleNotFoundError: kronecker_embeddings) on the first run with the final assets."""
    import importlib
    saved_path, saved_train = list(sys.path), sys.modules.pop("train", None)
    try:
        sys.path[:] = [p for p in sys.path if "05-architecture" not in p]
        sys.path.insert(0, str(TEAM10 / "rl-loop"))                        # as rl_job_v1 does at import
        _write(assets, tmp_path, _native(assets))
        assert Path(importlib.import_module("train").__file__).resolve().parent == (TEAM10 / "rl-loop").resolve()
    finally:
        sys.path[:] = saved_path
        sys.modules.pop("train", None)
        if saved_train is not None:
            sys.modules["train"] = saved_train
