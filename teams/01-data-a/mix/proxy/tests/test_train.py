import contextlib
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import eval_proxy
import train_proxy
from common import REPO, sha256_file
from conftest import write_synthetic_shards

WEIGHTS = Path(__file__).resolve().parents[2] / "weights" / "B0.yaml"
TINY = ["--n-layer", "1", "--d-model", "32", "--n-head", "2", "--ffn-hidden", "64"]
PACKS = {"en-a": ("english", 60, 40), "code-a": ("code", 60, 40), "cadj-a": ("code-adjacent", 40, 40), "math-a": ("math", 40, 40),
         "sci-a": ("science", 40, 40), "ind-a": ("indic", 40, 40)}


@pytest.fixture(scope="module")
def shards(tmp_path_factory):
    d = tmp_path_factory.mktemp("trainshards")
    write_synthetic_shards(d, PACKS, "train", seed=2)
    return d


def run(shards, out, tok, seed=1, steps=6, extra=()):
    argv = ["--weights", str(WEIGHTS), "--shards", str(shards), "--seed", str(seed), "--tokens", str(steps * 4 * 64), "--seq-len", "64",
            "--rows", "4", "--device", "cpu", "--out", str(out), "--tokenizer", str(tok), "--allow-other-tokenizer", *TINY, *extra]
    return train_proxy.main(argv)


def losses(out):
    return [json.loads(x)["loss"] for x in (Path(out) / "metrics.jsonl").read_text().splitlines()]


def test_run_writes_metrics_manifest_weights(tmp_path, shards, synth_tokenizer):
    out = tmp_path / "r"
    man = run(shards, out, synth_tokenizer, steps=6)
    rows = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == list(range(1, 7))
    for k in ("loss", "lr_muon", "lr_adamw", "tokens_per_s", "optimizer_share", "peak_mem_gb"):
        assert k in rows[0] and np.isfinite(rows[0][k])
    assert 0 < rows[0]["optimizer_share"] < 1
    assert rows[0]["loss"] == pytest.approx(np.log(131072), abs=0.6)  # embedding std 0.02: ~11.8, not ~486
    comp = [json.loads(x) for x in (out / "composition.jsonl").read_text().splitlines()]
    assert len(comp) == 6 and all(sum(c["lane_tokens"].values()) == 4 * 64 for c in comp)
    assert all(abs(c["lane_tokens"]["indic"] - 0.08 * 256) <= 1 for c in comp)
    m = json.loads((out / "run_manifest.json").read_text())
    assert m["steps"] == 6 and m["total_tokens"] == 6 * 256 and m["seed"] == 1 and m["arm"] == "B0"
    assert m["weights_sha256"] == sha256_file(WEIGHTS)
    assert len(m["train_shard_manifests_sha256"]) == len(list(shards.glob("*.json"))) and m["train_shard_set_sha256"]
    assert m["git"]["commit"] and m["torch"] == torch.__version__ and m["device"] == "cpu" and m["optimizer"]["name"] == "muon"
    assert m["model_sha256"] == sha256_file(out / "model.pt") and m["tokenizer_sha256"]
    ck = torch.load(out / "model.pt", weights_only=False)
    assert ck["config"]["vocab_size"] == 131072 and "embed.weight" in ck["state_dict"]
    assert man["steps"] == 6


def test_same_seed_same_run_different_seed_different_run(tmp_path, shards, synth_tokenizer):
    run(shards, tmp_path / "a", synth_tokenizer, seed=1, steps=4)
    run(shards, tmp_path / "b", synth_tokenizer, seed=1, steps=4)
    run(shards, tmp_path / "c", synth_tokenizer, seed=2, steps=4)
    assert losses(tmp_path / "a") == losses(tmp_path / "b") and losses(tmp_path / "a") != losses(tmp_path / "c")


def test_same_number_of_steps_for_every_arm(tmp_path, shards, synth_tokenizer):
    m1 = run(shards, tmp_path / "a", synth_tokenizer, steps=5)
    # another arm (a different mix file) with the same --tokens takes the same steps
    other = tmp_path / "Cup.yaml"
    other.write_text((WEIGHTS.parent / "Cup.yaml").read_text())
    argv = ["--weights", str(other), "--shards", str(shards), "--seed", "1", "--tokens", str(5 * 4 * 64), "--seq-len", "64", "--rows", "4",
            "--device", "cpu", "--out", str(tmp_path / "b"), "--tokenizer", str(synth_tokenizer), "--allow-other-tokenizer", *TINY]
    m2 = train_proxy.main(argv)
    assert m1["steps"] == m2["steps"] == 5 and m2["arm"] == "Cup"


def test_out_inside_repo_is_refused(tmp_path, shards, synth_tokenizer):
    with pytest.raises(SystemExit, match="inside the repository"):
        run(shards, REPO / "out" / "never", synth_tokenizer, steps=1)
    assert not (REPO / "out" / "never").exists()


def test_micro_rows_same_updates_as_full_batch(tmp_path, shards, synth_tokenizer):
    run(shards, tmp_path / "full", synth_tokenizer, steps=3)
    run(shards, tmp_path / "micro", synth_tokenizer, steps=3, extra=["--micro-rows", "2"])
    assert losses(tmp_path / "full") == pytest.approx(losses(tmp_path / "micro"), rel=1e-4)


def test_checkpoint_scores_with_eval(tmp_path, shards, synth_tokenizer):
    run(shards, tmp_path / "r", synth_tokenizer, steps=3)
    model, ck = eval_proxy.load_checkpoint(tmp_path / "r" / "model.pt", "cpu")
    assert ck["weights_name"] == "B0"
    bits, _ = eval_proxy.bits_per_doc(model, [[5, 6, 7, 8]], 64, 130725, "cpu", contextlib.nullcontext)
    assert bits[0] > 0 and np.isfinite(bits[0])


def test_manifest_records_code_and_weights_hashes_and_composition_has_new_fields(tmp_path, shards, synth_tokenizer):
    from common import HERE
    out = tmp_path / "p"
    run(shards, out, synth_tokenizer, steps=3)
    m = json.loads((out / "run_manifest.json").read_text())
    from common import TEAMS
    files = sorted(p.name for p in HERE.glob("*.py"))
    others = sorted(["teams/05-architecture/harness/week2/__init__.py", "teams/05-architecture/harness/week2/optim.py"]
                    + [f"teams/06-performance/dataio/{p.name}" for p in (TEAMS / "06-performance/dataio").glob("*.py")])
    assert sorted(m["code_files_sha256"]) == sorted(files + others)
    assert {"train_proxy.py", "mixture.py", "analyze.py", "modal_app.py"} <= set(files) and "teams/06-performance/dataio/loader.py" in others
    assert all(m["code_files_sha256"][f] == sha256_file(HERE / f) for f in files)
    assert all(m["code_files_sha256"][o] == sha256_file(TEAMS.parent / o) for o in others)
    assert m["weights_file_sha256"] == {"B0.yaml": sha256_file(WEIGHTS)}
    c = [json.loads(x) for x in (out / "composition.jsonl").read_text().splitlines()]
    for k in ("pack_epochs", "lane_seg_mean_len", "lane_mean_ctx", "lane_segments", "ready_tokens"):
        assert k in c[0], k
    assert set(c[0]["pack_epochs"]) == set(PACKS) and c[0]["lane_mean_ctx"]["indic"] > 0


def test_code_provenance_hashes_other_team_files_under_any_repo_root_and_marks_missing_ones(tmp_path, monkeypatch):
    """The Modal container has the repo at /root/repo: the same keys, hashed from wherever TEAMS points."""
    import common
    fake = tmp_path / "repo" / "teams"
    (fake / "05-architecture/harness/week2").mkdir(parents=True)
    (fake / "06-performance/dataio").mkdir(parents=True)
    (fake / "05-architecture/harness/week2/optim.py").write_text("opt")
    (fake / "06-performance/dataio/loader.py").write_text("loader")
    monkeypatch.setattr(common, "TEAMS", fake)
    c = common.code_provenance()["code_files_sha256"]
    assert c["teams/05-architecture/harness/week2/optim.py"] == hashlib.sha256(b"opt").hexdigest()
    assert c["teams/06-performance/dataio/loader.py"] == hashlib.sha256(b"loader").hexdigest()
    assert c["teams/05-architecture/harness/week2/__init__.py"] == "missing" and "mixture.py" in c


def test_doc_weights_run_records_the_file_the_counts_and_the_arm(tmp_path, shards, synth_tokenizer, capsys):
    f = tmp_path / "d5_drop.csv"
    f.write_text("doc_id,weight\n" + "".join(f"en-a-{i},{0 if i % 3 == 0 else 1}\n" for i in range(60)) + "ghost-1,0\n")
    out = tmp_path / "r"
    man = run(shards, out, synth_tokenizer, steps=4, extra=["--doc-weights", str(f), "--allow-unmatched-doc-ids"])
    dw = man["doc_weights"]
    assert dw["sha256"] == sha256_file(f) and dw["rows"] == 61 and dw["weight_0"] == 21 and dw["weight_1"] == 40 and dw["doc_ids_unmatched"] == 1
    assert man["arm"] == f"B0+d5_drop-{sha256_file(f)[:8]}" and man["mix_name"] == "B0" and man["args"]["doc_weights"] == str(f)
    assert dw["report"]["packs"]["en-a"]["docs_dropped"] == 20
    summ = json.loads((out / "sampler_summary.json").read_text())
    assert summ["doc_weights"]["packs"]["en-a"]["docs_full"] == 40
    text = capsys.readouterr().out
    assert "doc weights" in text and "lane english" in text and "pack en-a" in text
    assert torch.load(out / "model.pt", weights_only=False)["weights_name"] == man["arm"]
    plain = run(shards, tmp_path / "plain", synth_tokenizer, steps=4)
    assert plain["doc_weights"] is None and plain["arm"] == "B0"


def test_doc_weights_refusals_in_a_run(tmp_path, shards, synth_tokenizer):
    f = tmp_path / "up.csv"
    f.write_text("doc_id,weight\nen-a-1,2.0\n")
    with pytest.raises(ValueError, match="above 1"):
        run(shards, tmp_path / "a", synth_tokenizer, steps=2, extra=["--doc-weights", str(f)])
    f.write_text("doc_id,weight\n" + "".join(f"nope-{i},0\n" for i in range(50)))
    with pytest.raises(ValueError, match="match no document"):
        run(shards, tmp_path / "b", synth_tokenizer, steps=2, extra=["--doc-weights", str(f)])


def test_a_changed_weight_file_of_the_same_name_is_another_arm(tmp_path, shards, synth_tokenizer):
    f = tmp_path / "d5.csv"
    f.write_text("doc_id,weight\n" + "".join(f"en-a-{i},0\n" for i in range(5)))
    a = run(shards, tmp_path / "a", synth_tokenizer, steps=2, extra=["--doc-weights", str(f)])
    f.write_text("doc_id,weight\n" + "".join(f"en-a-{i},0\n" for i in range(6)))
    b = run(shards, tmp_path / "b", synth_tokenizer, steps=2, extra=["--doc-weights", str(f)])
    assert a["arm"] != b["arm"] and a["arm"].startswith("B0+d5-") and b["arm"].startswith("B0+d5-") and a["mix_name"] == b["mix_name"] == "B0"


def test_allow_unmatched_without_a_file_warns(tmp_path, shards, synth_tokenizer, capsys):
    man = run(shards, tmp_path / "r", synth_tokenizer, steps=2, extra=["--allow-unmatched-doc-ids"])
    assert man["arm"] == "B0" and "--allow-unmatched-doc-ids has no effect without --doc-weights" in capsys.readouterr().err
