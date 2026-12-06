"""Reuse of a finished run (reuse.py): the identity of a run recorded in its manifest and eval summaries against the identity of the run asked
for. A real run of train_proxy.py (tiny, cpu) and the real eval_proxy.main (its H1 scorer stubbed) write the records, so the field names
the check reads are the ones the code writes. No network, no Modal. One test reads the 16 real D6 runs and skips without them."""
import copy
import json
import os
from pathlib import Path

import pytest
import torch

import eval_proxy
import reuse
import train_proxy
from common import HERE, P1536_SHA256, TEAMS, discover_shards, sha256_file, shard_set_sha256
from conftest import write_synthetic_shards

WEIGHTS = HERE.parent / "weights" / "B0.yaml"
TINY = ["--n-layer", "1", "--d-model", "32", "--n-head", "2", "--ffn-hidden", "64"]
PACKS = {"en-a": ("english", 60, 40), "code-a": ("code", 60, 40), "cadj-a": ("code-adjacent", 40, 40), "math-a": ("math", 40, 40),
         "sci-a": ("science", 40, 40), "ind-a": ("indic", 40, 40)}
VAL_PACKS = {"en-a": ("english", 12, 20), "ind-x": ("indic", 8, 20)}
STEPS, SEQ, ROWS, SEED = 3, 64, 4, 7


class StubHeldout:
    """eval_proxy.HeldoutScorer without the tokenizer and the real heldout_v1: one document, the file's real sha256."""
    resets, totals_checked = 0, False

    def __init__(self, heldout_dir, tok, seq_len=1024, check_totals=True):
        self.sha = sha256_file(Path(heldout_dir) / "heldout_v1.jsonl")

    def score(self, model, device, ctx):
        import pandas as pd
        return pd.DataFrame({"doc_id": ["x"], "slice": ["en"], "bits": [10.0], "bytes": [5], "tokens": [3]})


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """(manifest, h1, h2, expected, parts): a finished tiny run, its eval summaries, and the identity of the same request."""
    root = tmp_path_factory.mktemp("reuse")
    train_dir, val_dir, held = root / "train", root / "val", root / "heldout"
    write_synthetic_shards(train_dir, PACKS, "train", seed=2)
    write_synthetic_shards(val_dir, VAL_PACKS, "validation", seed=3)
    held.mkdir()
    (held / "heldout_v1.jsonl").write_text('{"id": "x", "text": "hello"}\n')
    tok = root / "tokenizer_synth.json"
    tok.write_text(json.dumps({"model": {"vocab": {"a": 0}}, "added_tokens": [
        {"id": 130725, "content": "<|begin_of_text|>"}, {"id": 130822, "content": "<|endoftext|>"}, {"id": 131071, "content": "<|last|>"}]}))
    out = root / "run"
    train_proxy.main(["--weights", str(WEIGHTS), "--shards", str(train_dir), "--seed", str(SEED), "--tokens", str(STEPS * ROWS * SEQ),
                      "--seq-len", str(SEQ), "--rows", str(ROWS), "--device", "cpu", "--out", str(out), "--tokenizer", str(tok),
                      "--allow-other-tokenizer", *TINY])
    saved = eval_proxy.HeldoutScorer
    eval_proxy.HeldoutScorer = StubHeldout
    try:
        eval_proxy.main(["--checkpoint", str(out / "model.pt"), "--out", str(out / "eval"), "--device", "cpu", "--heldout", str(held),
                         "--val-shards", str(val_dir), "--seq-len", str(SEQ), "--tokenizer", str(tok), "--allow-other-tokenizer"])
    finally:
        eval_proxy.HeldoutScorer = saved
    manifest = json.loads((out / "run_manifest.json").read_text())
    h1, h2 = (json.loads((out / "eval" / f"h{n}_summary.json").read_text()) for n in (1, 2))
    train = {s.shard_id: s.manifest_sha256 for s in discover_shards(train_dir, "train", tokenizer_sha=None)}
    val = {s.shard_id: s.manifest_sha256 for s in discover_shards(val_dir, "validation", tokenizer_sha=None)}
    expected = reuse.expected_identity(
        code=reuse.local_code_sha256(), args={"seed": SEED, "tokens": STEPS * ROWS * SEQ, "seq_len": SEQ, "rows": ROWS, "device": "cpu",
                                              "n_layer": 1, "d_model": 32, "n_head": 2, "ffn_hidden": 64, "allow_other_tokenizer": True},
        mix=reuse.mix_identity(WEIGHTS), doc_weights_sha256=None, train_shards=train, tokenizer_sha256=sha256_file(tok),
        torch_version=torch.__version__, h1_file_sha256=sha256_file(held / "heldout_v1.jsonl"), h2_val_shards=val)
    return manifest, h1, h2, expected


def diff_keys(run, mutate=None, **kw):
    """Keys that differ after `mutate(manifest, h1, h2, expected)` changed (copies of) the records."""
    manifest, h1, h2, expected = (copy.deepcopy(x) for x in run)
    if mutate:
        mutate(manifest, h1, h2, expected)
    return [k for k, _, _ in reuse.reuse_differences(manifest, expected, h1, h2, **kw)]


# ------------------------------------------------------------------------------------------------ identical -> reuse
def test_identical_run_is_reused(run):
    manifest, h1, h2, expected = run
    assert reuse.reuse_differences(manifest, expected, h1, h2) == []
    assert len(expected) > 60 and any(k.startswith("shards.train_shard_manifests_sha256.") for k in expected)


def test_the_files_that_only_orchestrate_or_analyse_do_not_matter(run):
    def mutate(m, h1, h2, e):
        m["code_files_sha256"]["modal_app.py"] = "1" * 64
        m["code_files_sha256"]["analyze.py"] = "2" * 64
        m["code_files_sha256"]["reuse.py"] = "3" * 64
        m["code_files_sha256"]["teams/06-performance/dataio/prepare_fineweb.py"] = "4" * 64
        m["git"] = {"commit": "other", "dirty": True}
        m["args"]["out"], m["args"]["shards"], m["args"]["weights"] = "/elsewhere/out", "/elsewhere/shards", "/elsewhere/B0.yaml"
        m["args"]["eval_every"], m["args"]["log_every"], m["args"]["no_prefetch"] = 500, 10, True
        m["device_name"], m["wall_s"], m["final"] = "another gpu", 1.0, {}
    assert diff_keys(run, mutate) == []
    assert set(run[3]) >= {f"code.{f}" for f in reuse.CODE_FILES} and "code.modal_app.py" not in run[3]


# ------------------------------------------------------------------------------------------------ each category refused, key named
@pytest.mark.parametrize("name", reuse.CODE_FILES + reuse.OTHER_TEAM_CODE)
def test_a_changed_code_file_is_refused(run, name):
    assert diff_keys(run, lambda m, h1, h2, e: m["code_files_sha256"].__setitem__(name, "0" * 64)) == [f"code.{name}"]
    assert diff_keys(run, lambda m, h1, h2, e: e.__setitem__(f"code.{name}", "0" * 64)) == [f"code.{name}"]  # the local file changed instead


def test_a_code_file_not_recorded_is_a_difference(run):
    assert diff_keys(run, lambda m, h1, h2, e: m["code_files_sha256"].pop("model.py")) == ["code.model.py"]
    m = copy.deepcopy(run[0])
    m["code_files_sha256"].pop("model.py")
    assert reuse.reuse_differences(m, run[3], run[1], run[2]) == [("code.model.py", reuse.MISSING, run[3]["code.model.py"])]


@pytest.mark.parametrize("field,value,key", [
    ("autocast", "bf16", "config.autocast"), ("micro_rows", 2, "config.micro_rows"), ("head_chunk", 1024, "config.head_chunk"),
    ("device", "cuda", "config.device"), ("n_layer", 2, "config.n_layer"), ("d_model", 64, "config.d_model"),
    ("n_head", 4, "config.n_head"), ("ffn_hidden", 128, "config.ffn_hidden"), ("allow_other_tokenizer", False, "config.allow_other_tokenizer")])
def test_a_changed_config_field_is_refused(run, field, value, key):
    assert diff_keys(run, lambda m, h1, h2, e: m["args"].__setitem__(field, value)) == [key]


def test_seed_optimizer_clip_tokenizer_and_torch_are_part_of_the_config(run):
    assert diff_keys(run, lambda m, h1, h2, e: e.__setitem__("config.seed", SEED + 1)) == ["config.seed"]
    assert diff_keys(run, lambda m, h1, h2, e: m["optim_config"].__setitem__("muon_lr", 0.02)) == ["config.optim.muon_lr"]
    assert diff_keys(run, lambda m, h1, h2, e: m["optim_config"].__setitem__("betas", [0.9, 0.99])) == ["config.optim.betas"]
    assert diff_keys(run, lambda m, h1, h2, e: m.__setitem__("grad_clip", 0.5)) == ["config.grad_clip"]
    assert diff_keys(run, lambda m, h1, h2, e: m.__setitem__("tokenizer_sha256", "5" * 64)) == ["config.tokenizer_sha256"]
    assert diff_keys(run, lambda m, h1, h2, e: m.__setitem__("torch", "9.9.9+cu999")) == ["config.torch"]
    assert diff_keys(run, lambda m, h1, h2, e: m.__setitem__("torch", torch.__version__.split("+")[0] + "+cu999")) == []  # the CUDA build is not pinned


def test_a_changed_token_budget_is_refused(run):
    def mutate(m, h1, h2, e):
        e["config.tokens"] += ROWS * SEQ
        e["config.steps"] += 1
        e["config.total_tokens"] += ROWS * SEQ
    assert diff_keys(run, mutate) == ["config.steps", "config.tokens", "config.total_tokens"]
    # a budget that rounds down to the same steps still differs in `tokens`
    assert diff_keys(run, lambda m, h1, h2, e: e.__setitem__("config.tokens", e["config.tokens"] + 1)) == ["config.tokens"]
    assert diff_keys(run, lambda m, h1, h2, e: (e.__setitem__("config.seq_len", 128), e.__setitem__("eval.seq_len", 128))) == ["config.seq_len", "eval.seq_len"]


def test_a_changed_mix_is_refused(run):
    assert diff_keys(run, lambda m, h1, h2, e: m["lane_weights"].__setitem__("english", 0.4)) == ["mix.lane_weights.english"]
    assert diff_keys(run, lambda m, h1, h2, e: m.__setitem__("weights_sha256", "6" * 64)) == ["mix.weights_sha256"]
    assert diff_keys(run, lambda m, h1, h2, e: m.__setitem__("exclude_packs", ["en-a"])) == ["mix.exclude_packs"]
    assert diff_keys(run, lambda m, h1, h2, e: m.__setitem__("indic_split_sha256", "7" * 64)) == ["mix.indic_split_sha256"]
    assert {k: v for k, v in run[3].items() if k.startswith("mix.lane_weights.")} == {f"mix.lane_weights.{k}": v for k, v in run[0]["lane_weights"].items()}


def test_changed_doc_weights_are_refused(run):
    sha = "ab" * 32
    assert run[0]["doc_weights"] is None  # new manifests say so
    assert diff_keys(run, lambda m, h1, h2, e: m.__setitem__("doc_weights", {"path": "/x/d5.csv", "sha256": sha})) == ["doc_weights.sha256"]
    assert diff_keys(run, lambda m, h1, h2, e: e.__setitem__("doc_weights.sha256", sha)) == ["doc_weights.sha256"]  # asked for now, none before
    both = lambda m, h1, h2, e: (m.__setitem__("doc_weights", {"sha256": sha}), e.__setitem__("doc_weights.sha256", sha))  # noqa: E731
    assert diff_keys(run, both) == []  # the same file: reused
    other = lambda m, h1, h2, e: (m.__setitem__("doc_weights", {"sha256": sha}), e.__setitem__("doc_weights.sha256", "cd" * 32))  # noqa: E731
    assert diff_keys(run, other) == ["doc_weights.sha256"]  # the file under the same name was replaced


def test_a_changed_shard_is_refused(run):
    sid = sorted(k for k in run[3] if k.startswith("shards.train_shard_manifests_sha256."))[0]
    assert diff_keys(run, lambda m, h1, h2, e: e.__setitem__(sid, "f" * 64)) == [sid]  # one shard's hash differs (set hash edited in below)
    # the request is built from a different shard set: the per-shard key, the count and the set hash all differ
    manifest, h1, h2, expected = (copy.deepcopy(x) for x in run)
    train = {k.rsplit(".", 1)[1]: v for k, v in expected.items() if k.startswith("shards.train_shard_manifests_sha256.")}
    train[sid.rsplit(".", 1)[1]] = "f" * 64
    changed = reuse.expected_identity(code=reuse.local_code_sha256(), args={"seed": SEED, "tokens": STEPS * ROWS * SEQ, "seq_len": SEQ, "rows": ROWS,
                                      "device": "cpu", "n_layer": 1, "d_model": 32, "n_head": 2, "ffn_hidden": 64, "allow_other_tokenizer": True},
                                      mix=reuse.mix_identity(WEIGHTS), doc_weights_sha256=None, train_shards=train,
                                      tokenizer_sha256=expected["config.tokenizer_sha256"], torch_version=torch.__version__,
                                      h1_file_sha256=expected["eval.h1_file_sha256"], h2_val_shards=None)
    keys = [k for k, _, _ in reuse.reuse_differences(manifest, changed, h1, h2, eval_parts=("h1",))]
    assert keys == [sid, "shards.train_shard_set_sha256"]
    # a shard missing from / extra in the request
    train.pop(sid.rsplit(".", 1)[1])
    train["new-train-000000"] = "e" * 64
    smaller = dict(changed, **{"shards.train_shards": len(train), "shards.train_shard_set_sha256": reuse.set_sha256(train)})
    smaller = {k: v for k, v in smaller.items() if not k.startswith("shards.train_shard_manifests_sha256.")}
    smaller.update({f"shards.train_shard_manifests_sha256.{k}": v for k, v in train.items()})
    keys = [k for k, _, _ in reuse.reuse_differences(manifest, smaller, h1, h2, eval_parts=("h1",))]
    assert sid in keys and "shards.train_shard_manifests_sha256.new-train-000000" in keys and "shards.train_shard_set_sha256" in keys


def test_changed_eval_inputs_are_refused(run):
    assert diff_keys(run, lambda m, h1, h2, e: h1.__setitem__("eval_file_sha256", "8" * 64)) == ["eval.h1_file_sha256"]
    assert diff_keys(run, lambda m, h1, h2, e: h2.__setitem__("val_shard_set_sha256", "9" * 64)) == ["eval.h2_val_shard_set_sha256"]
    assert diff_keys(run, lambda m, h1, h2, e: h2.__setitem__("val_shards", 99)) == ["eval.h2_val_shards"]
    assert diff_keys(run, lambda m, h1, h2, e: h1.__setitem__("checkpoint_sha256", "a" * 64)) == ["eval.h1_checkpoint_sha256"]  # eval of another model
    assert diff_keys(run, lambda m, h1, h2, e: h2.__setitem__("checkpoint_sha256", "a" * 64)) == ["eval.h2_checkpoint_sha256"]


def test_eval_parts_not_asked_for_are_not_compared(run):
    def broken(m, h1, h2, e):
        h2.__setitem__("val_shard_set_sha256", "9" * 64)
        h1.__setitem__("eval_file_sha256", "8" * 64)
    assert diff_keys(run, broken, eval_parts=("h1",)) == ["eval.h1_file_sha256"]  # --no-h2: H2 is not required
    assert diff_keys(run, broken, eval_parts=()) == []  # eval still to run: only training identity is compared


# ------------------------------------------------------------------------------------------------ not recorded in the old manifest
def test_a_key_missing_in_the_old_manifest_is_a_difference(run):
    def mutate(m, h1, h2, e):
        m.pop("tokenizer_sha256")
        m.pop("train_shard_set_sha256")
        h2.pop("val_shard_set_sha256")
        h1.pop("eval_file_sha256")
    assert diff_keys(run, mutate) == ["config.tokenizer_sha256", "eval.h1_file_sha256", "eval.h2_val_shard_set_sha256", "shards.train_shard_set_sha256"]
    manifest, h1, h2, expected = run
    assert dict((k, o) for k, o, _ in reuse.reuse_differences({k: v for k, v in manifest.items() if k != "weights_sha256"}, expected, h1, h2)) \
        == {"mix.weights_sha256": reuse.MISSING}
    assert reuse.reuse_differences(manifest, expected, None, None) and not reuse.reuse_differences(manifest, expected, None, None, eval_parts=())


def test_options_that_did_not_exist_in_the_16_original_runs_count_as_none(run):
    """The original manifests have no `doc_weights` and no `indic_split_sha256`: absent means none, but only when none is asked for."""
    def legacy(m, h1, h2, e):
        m.pop("doc_weights")
        m.pop("indic_split_sha256")
        m.pop("mix_name")
    assert diff_keys(run, legacy) == []
    sha = "ab" * 32
    assert diff_keys(run, lambda m, h1, h2, e: (legacy(m, h1, h2, e), e.__setitem__("doc_weights.sha256", sha))) == ["doc_weights.sha256"]
    assert diff_keys(run, lambda m, h1, h2, e: (legacy(m, h1, h2, e), e.__setitem__("mix.indic_split_sha256", sha))) == ["mix.indic_split_sha256"]
    assert reuse.NONE_IF_ABSENT == {"doc_weights.sha256", "mix.indic_split_sha256"}


def test_the_h2_shard_list_is_recorded_from_now_on(run):
    h2 = run[2]
    assert h2["val_shards"] == 2 and len(h2["val_shard_set_sha256"]) == 64
    assert set(h2["val_shard_manifests_sha256"]) == {"en-a-validation-000000", "ind-x-validation-000000"}
    assert h2["val_shard_set_sha256"] == reuse.set_sha256(h2["val_shard_manifests_sha256"])
    assert run[1]["eval_file_sha256"] == run[3]["eval.h1_file_sha256"] and run[0]["indic_split_sha256"] is None


# ------------------------------------------------------------------------------------------------ the pieces
def test_set_hash_is_the_one_of_common_and_defaults_are_the_trainers(run, tmp_path):
    train = {k.rsplit(".", 1)[1]: v for k, v in run[3].items() if k.startswith("shards.train_shard_manifests_sha256.")}
    from types import SimpleNamespace
    assert reuse.set_sha256(train) == shard_set_sha256([SimpleNamespace(shard_id=k, manifest_sha256=v) for k, v in train.items()]) \
        == run[0]["train_shard_set_sha256"]
    a = train_proxy.parse_args(["--weights", "w", "--shards", "s", "--seed", "1", "--tokens", "1", "--device", "cpu", "--out", "o"])
    assert {k: getattr(a, k) for k in reuse.TRAIN_DEFAULTS} == reuse.TRAIN_DEFAULTS
    assert reuse.OPTIM_CONFIG == train_proxy.OPTIM and reuse.GRAD_CLIP == train_proxy.GRAD_CLIP
    assert set(reuse.CONFIG_ARGS) <= set(vars(a))


def test_indic_split_sha256_follows_the_csv(tmp_path):
    csv_ = tmp_path / "split.csv"
    csv_.write_text("pack,weight\nind-a,1\n")
    y = tmp_path / "m.yaml"
    y.write_text("name: m\nlanes: {english: 1.0}\nindic_split: split.csv\n")
    first = reuse.mix_identity(y)
    assert first["indic_split_sha256"] == sha256_file(csv_) and first["weights_sha256"] == sha256_file(y)
    csv_.write_text("pack,weight\nind-a,2\n")
    assert reuse.mix_identity(y)["indic_split_sha256"] != first["indic_split_sha256"]
    assert reuse.mix_identity(WEIGHTS)["indic_split_sha256"] is None and reuse.mix_identity(WEIGHTS)["lane_weights"]["english"] == 0.5


def test_format_differences_shortens_hashes_and_counts_shards():
    h = "0123456789abcdef" * 4
    lines = reuse.format_differences([("code.model.py", h, "f" * 64), ("config.seed", 1, 2)]
                                     + [(f"shards.train_shard_manifests_sha256.s{i}", h, reuse.MISSING) for i in range(9)])
    assert lines[0] == f"code.model.py: {h[:12]} -> {'f' * 12}" and lines[1] == "config.seed: 1 -> 2"
    assert sum(1 for x in lines if "shards.train_shard_manifests_sha256" in x) == 4 and lines[-1] == "... and 5 more shards"
    assert not any(h in x for x in lines)


# ------------------------------------------------------------------------------------------------ the 16 real runs
REAL_RUNS = Path(os.environ.get("D6_REAL_RUNS", "~/Workspace/era-v5-data/d6-runs")).expanduser()
REAL = sorted(REAL_RUNS.glob("*/s*/run_manifest.json")) if REAL_RUNS.is_dir() else []


def _real_expected(manifest, h2_val_shards=None, code=None):
    """Identity of the request that would reproduce a real run, from the CURRENT arm yaml, the CURRENT defaults of train_proxy.py and the current
    heldout_v1 file; the seed, the token budget and the torch release are those the manifest records (the frozen settings), and so are the
    shard manifests, which are not on this machine (so the shard check for these runs is only that the recorded set hashes to the recorded
    per-shard hashes)."""
    args = train_proxy.parse_args(["--weights", "w", "--shards", "s", "--seed", str(manifest["seed"]), "--tokens", str(manifest["args"]["tokens"]),
                                   "--device", manifest["args"]["device"], "--out", "o"])
    held = TEAMS / "05-architecture" / "heldout_v1" / "data" / "heldout_v1.jsonl"
    return reuse.expected_identity(
        code=code or reuse.local_code_sha256(), args={k: getattr(args, k) for k in ("seed", "tokens", *reuse.TRAIN_DEFAULTS, "device")},
        mix=reuse.mix_identity(HERE.parent / "weights" / f"{manifest['arm']}.yaml"), doc_weights_sha256=None,
        train_shards=manifest["train_shard_manifests_sha256"], tokenizer_sha256=P1536_SHA256, torch_version=manifest["torch"],
        h1_file_sha256=sha256_file(held) if held.is_file() else None, h2_val_shards=h2_val_shards)


@pytest.mark.skipif(len(REAL) != 16, reason="needs the 16 real D6 runs (D6_REAL_RUNS=<runs dir>, <arm>/s<seed>/run_manifest.json + eval/)")
def test_the_16_real_runs_against_the_current_code():
    """Settings, mixes, defaults, tokenizer, heldout_v1 and shards of the 16 real runs equal what the current files give; code is the only part
    that may differ (C2 edited train_proxy.py, mixture.py and common.py for --doc-weights), and the old runs have no H2 shard list."""
    assert len(REAL) == 16
    for mp in REAL:
        m = json.loads(mp.read_text())
        h1, h2 = (json.loads((mp.parent / "eval" / f"h{n}_summary.json").read_text()) for n in (1, 2))
        assert m["args"]["tokens"] == 100_000_000 and m["steps"] == 6103 and m["train_shard_set_sha256"] == reuse.set_sha256(m["train_shard_manifests_sha256"])
        # 1. everything but code, H1 only
        diffs = reuse.reuse_differences(m, _real_expected(m), h1, h2, eval_parts=("h1",))
        assert [k for k, _, _ in diffs if not k.startswith("code.")] == [], (mp, diffs)
        # 2. code: the keys that differ are exactly the identity files whose current bytes are not the recorded ones
        now = reuse.local_code_sha256()
        should = {f"code.{f}" for f in now if now[f] != m["code_files_sha256"].get(f)}
        assert {k for k, _, _ in diffs if k.startswith("code.")} == should, mp
        # 3. with the recorded code hashes (the frozen code) as the request, the whole record matches
        frozen = {f: m["code_files_sha256"][f] for f in now}
        assert reuse.reuse_differences(m, _real_expected(m, code=frozen), h1, h2, eval_parts=("h1",)) == [], mp
        # 4. H2: only a validation shard COUNT was recorded, no list: that is a difference ("not recorded"), whatever the request says
        val = {f"v{i}": "0" * 64 for i in range(h2["val_shards"])}
        d2 = reuse.reuse_differences(m, _real_expected(m, h2_val_shards=val, code=frozen), h1, h2)
        assert d2 == [("eval.h2_val_shard_set_sha256", reuse.MISSING, reuse.set_sha256(val))], (mp, d2)
