import ast
import io
import json
import math
import os
import re
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import minibench_lab
from minibench_compare import compare
from minibench_gguf import FixedTokensLM
from minibench_items import (LATEX_ENVIRONMENTS, Item, arithmetic_items, item_identity, latex_items, load_items,
                             mmlu_pro_science_items, sha256, snapshot_dir, verified_files)
from minibench_lab import (HELDOUT, SUITE, heldout_inputs, primary_score, score_items, summarize, task_notes)
from minibench_stage import plan, stage

TEAM = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load(SUITE.read_text(encoding="utf-8"))
# Real-data checks run when the staged eval caches are named (os.pathsep-separated), as for the scorer's --cache.
CACHES = [Path(p) for p in os.environ.get("MINIBENCH_CACHE", "").split(os.pathsep) if p]
needs_cache = pytest.mark.skipif(not CACHES, reason="set MINIBENCH_CACHE to the staged eval cache(s)")


@pytest.mark.parametrize("kind", ("add2", "sub2", "add3", "mul2x1", "add2_deva"))
def test_arithmetic_profiles_balance_answer_position_and_numerical_rank(kind):
    items = arithmetic_items(kind, 50, 42)
    assert items[:20] == arithmetic_items(kind, 20, 42)
    assert [sum(item.answer == i for item in items[:20]) for i in range(4)] == [5] * 4
    assert len({item.prompt for item in items}) == 50
    ranks = []
    for item in items:
        choices = [choice.strip() for choice in item.choices]
        assert len(set(choices)) == 4
        assert len({len(choice) for choice in choices}) == 1
        values = list(map(int, choices))
        left, op, right, _ = item.prompt.split()
        a, b = int(left), int(right)
        assert values[item.answer] == {"+": a + b, "-": a - b, "×": a * b}[op]
        ordered = sorted(values)
        assert len({b - a for a, b in zip(ordered, ordered[1:])}) == 1
        if kind == "mul2x1":
            multiplier = int(item.prompt.split()[-2])
            assert all(value % multiplier == 0 and 10 <= value // multiplier <= 99 for value in values)
        ranks.append(sum(option < values[item.answer] for option in values))
    assert [ranks[:20].count(i) for i in range(4)] == [5] * 4
    assert sorted(ranks.count(i) for i in range(4)) == [12, 12, 13, 13]


@pytest.mark.parametrize("kind", ("frac", "power"))
def test_latex_numeric_items_are_correct_and_balanced(kind):
    items = latex_items(kind, 50, 42)
    assert items[:20] == latex_items(kind, 20, 42)
    assert len({item.prompt for item in items}) == 50
    assert [sum(item.answer == i for item in items[:20]) for i in range(4)] == [5] * 4
    ranks = []
    for item in items:
        numbers = list(map(int, re.findall(r"\d+", item.prompt)))
        if kind == "frac":
            assert re.fullmatch(r"\$\\frac\{\d+\}\{\d\} \+ \d+ =", item.prompt)
            top, bottom, c = numbers
            assert top % bottom == 0
            gold = top // bottom + c
        else:
            assert re.fullmatch(r"\$\d+\^\{2\} \+ \\sqrt\{\d+\} =", item.prompt)
            x, _, y = numbers
            gold = x * x + math.isqrt(y)
            assert math.isqrt(y) ** 2 == y
        values = [int(choice) for choice in item.choices]
        assert values[item.answer] == gold
        assert len(set(values)) == 4 and len({len(choice) for choice in item.choices}) == 1
        ordered = sorted(values)
        assert len({b - a for a, b in zip(ordered, ordered[1:])}) == 1
        ranks.append(sum(value < gold for value in values))
    assert [ranks[:20].count(i) for i in range(4)] == [5] * 4


def test_latex_environment_items_close_the_open_environment_and_balance_the_gold_name():
    items = latex_items("env", 50, 42)
    assert items[:20] == latex_items("env", 20, 42)
    assert [sum(item.answer == i for item in items[:20]) for i in range(4)] == [5] * 4
    golds = []
    for item in items:
        opened = re.match(r"\\begin\{(\w+)\}", item.prompt).group(1)
        assert item.choices[item.answer] == f"\\end{{{opened}}}"
        assert len(set(item.choices)) == 4
        assert all(re.fullmatch(r"\\end\{\w+\}", choice) for choice in item.choices)
        # The body never names an environment, so only the \begin line tells which one is open.
        assert not any(name in item.prompt.split("\n", 1)[1] for name in LATEX_ENVIRONMENTS)
        golds.append(opened)
    # Each name is gold once per block of eight: a rule that always prefers one name scores chance.
    for start in range(0, 48, 8):
        assert sorted(golds[start:start + 8]) == sorted(LATEX_ENVIRONMENTS)
    with pytest.raises(ValueError, match="Unknown LaTeX kind"):
        latex_items("matrix", 1, 42)


def test_full_heldout_keeps_reference_bytes_and_quick_keeps_every_slice():
    cfg = yaml.safe_load(SUITE.read_text(encoding="utf-8"))["heldout"]
    text, sources, full_counts = heldout_inputs(cfg, "full", HELDOUT)
    quick, quick_sources, quick_counts = heldout_inputs(cfg, "quick", HELDOUT)
    assert text == (HELDOUT / "heldout_v1.jsonl").read_bytes()
    assert len(full_counts) == len(quick_counts) == 15
    assert sum(full_counts.values()) == 1059
    assert set(quick_counts.values()) == {cfg["quick_documents_per_slice"]}
    assert len(quick) < len(text) and len(quick_sources) < len(sources)
    originals = {doc["id"]: doc["text"] for doc in map(json.loads, text.splitlines())}
    for doc_line, source_line in zip(quick.splitlines(), quick_sources.splitlines(), strict=True):
        doc, source = json.loads(doc_line), json.loads(source_line)
        prefix = doc["text"].encode("utf-8")
        original = originals[doc["id"]].encode("utf-8")
        assert 0 < len(prefix) <= cfg["quick_max_bytes_per_document"]
        assert original.startswith(prefix)
        assert source["id"] == doc["id"] and source["text_sha256"] == sha256(prefix)
        assert source["original_text_sha256"] == sha256(original)


def test_task_scores_use_bytes_and_outputs_exclude_item_text():
    class Model:
        def loglikelihood(self, requests):
            assert len(requests) == 2
            return [(-4.0, False), (-3.0, False)]

    rows = score_items(Model(), {"task": [Item("1", "prompt\n", (" abc", " d"), 0)]})["task"]
    assert rows == [{"id": "1", "correct": True, "gold_nll_nats": 4.0, "utf8_bytes": 5}]
    assert summarize(rows)["accuracy_points"] == 100
    assert summarize(rows)["stderr_points"] is None


def test_reference_code_scores_exact_continuation_and_leaves_prompt_whitespace_in_context():
    class Model:
        art = SimpleNamespace(encode=lambda text: {"def f():\n": [1, 2], "    return 'é'": [3, 4]}[text])

        def loglikelihood_tokens(self, pairs, *, allow_truncation):
            assert list(pairs) == [([1, 2], [3, 4])]
            assert allow_truncation is False
            return [(-4.0, False)]

    choice = "    return 'é'"
    rows = score_items(Model(), {"code": [Item("1", "def f():\n", (choice,), 0)]})["code"]
    assert rows == [{"id": "1", "gold_nll_nats": 4.0, "utf8_bytes": len(choice.encode("utf-8"))}]


def test_records_carry_the_diagnostic_and_internal_only_labels():
    diagnostic = "diagnostic, not cleared for contamination"
    assert diagnostic not in task_notes("mmlu_cloze", "full")
    assert diagnostic not in task_notes("arith_v1_add2", "quick")
    # TSAI approved ARC-Easy, HumanEval and MBPP on #929: label-only diagnostics, no pending-approval note.
    for task in ("arc_challenge_cloze", "arc_easy_cloze", "humaneval_gold", "mbpp_gold"):
        assert task_notes(task, "quick") == ["Byte-normalized likelihood of choice text, zero shot", diagnostic]
    assert task_notes("hellaswag_cloze", "full")[-1] == "internal only, TSAI decides public tables"
    assert task_notes("mmlu_cloze", "smoke")[-1] == "Smoke profile: execution evidence only"


def test_pair_comparison_requires_matching_inputs():
    identity = dict.fromkeys(("suite_sha256", "items_sha256", "heldout_sha256", "heldout_sources_sha256",
                             "tokenizer_sha256"), "sha")
    left = {**identity, "schema_version": "minibench_cont_v1", "profile": "quick", "suite": "minibench_v1",
            "items": {"task": [{"id": "1", "correct": True, "gold_nll_nats": 4.0, "utf8_bytes": 5}]},
            "heldout": {"val/bpb": 2.5}}
    assert compare(left, left)["tasks"]["task"]["accuracy_ci95_points"] == [0, 0]
    assert compare(left, left)["heldout_bpb_delta"] == {"val/bpb": 0.0}
    with pytest.raises(ValueError, match="items_sha256"):
        compare(left, {**left, "items_sha256": "other"})


def test_pair_comparison_requires_the_same_device():
    identity = dict.fromkeys(("suite_sha256", "items_sha256", "heldout_sha256", "heldout_sources_sha256",
                             "tokenizer_sha256"), "sha")
    native = {**identity, "schema_version": "minibench_cont_v1", "profile": "quick", "suite": "minibench_v1",
              "items": {"task": [{"id": "1", "gold_nll_nats": 4.0, "utf8_bytes": 5}]}, "heldout": {"val/bpb": 2.5},
              "device": "cpu", "hardware": "cpu-a", "format": "fp32", "dtype": "float32"}
    gpu = {**native, "device": "cuda", "hardware": "gpu-a", "format": "bf16", "dtype": "bfloat16"}
    with pytest.raises(ValueError, match="same device"):
        compare(native, gpu)
    with pytest.raises(ValueError, match="same device"):
        compare(native, {**native, "hardware": "cpu-b"})
    assert compare(native, gpu, allow_device_change=True)["device_change"] is True
    # A GGUF sidecar has no device field: n_gpu_layers 0 is the CPU it names, offload is a GPU.
    gguf = {key: val for key, val in native.items() if key not in ("device", "dtype")}
    assert compare(native, {**gguf, "format": "bf16", "n_gpu_layers": 0})["device_change"] is False
    with pytest.raises(ValueError, match="same device"):
        compare(native, {**gguf, "format": "bf16", "n_gpu_layers": 99})


def test_gguf_window_scores_each_target_from_its_preceding_logit_row():
    logits = np.array([[1.0, -2.0, 4.0], [2.0, 3.0, -1.0], [0.0, 8.0, 0.0]])
    llm = SimpleNamespace(n_vocab=lambda: 3, token_bos=lambda: 0, scores=logits)
    seen = []
    backend = SimpleNamespace(llm=llm, _eval_reuse_prefix=lambda tokens: seen.append(tokens))
    artifacts = SimpleNamespace(lengths=[0, 1, 1], bos_id=0)
    lm = FixedTokensLM(backend, artifacts, 3)
    score = lm.sequence_logp([0, 2, 1], [1, 1])
    expected = sum(row[1] - np.logaddexp.reduce(row) for row in logits[1:])
    assert score == pytest.approx(expected)
    assert seen == [[0, 2, 1]]
    assert lm.loglikelihood_tokens([([2], [1, 1])], allow_truncation=False)[0][0] == pytest.approx(
        sum(row[1] - np.logaddexp.reduce(row) for row in logits[1:])
    )
    with pytest.raises(ValueError, match="context window"):
        lm.loglikelihood_tokens([([2, 1], [1, 1])], allow_truncation=False)


# ---- R2: science beyond ARC, the Indic generation slot, and their scoring ---------------------------------------


def science_row(category, qid, src="stemez-Physics", options=10, answer=3):
    return {"category": category, "question_id": qid, "question": f"Q{qid}?", "src": src,
            "options": [f"option {i}" for i in range(options)], "answer_index": answer}


def test_mmlu_pro_science_keeps_non_mmlu_ten_option_rows_in_file_order():
    rows = [science_row("physics", 1, src="ori_mmlu-high_school_physics"), science_row("physics", 2, options=9),
            {**science_row("physics", 3), "options": ["same"] * 10}, science_row("physics", 4),
            science_row("biology", 5, src="stemez-Biology"), science_row("law", 6), science_row("physics", 7),
            science_row("physics", 8), science_row("biology", 9, src="scibench-x")]
    tasks = mmlu_pro_science_items(rows, ["physics", "biology"], 2)
    assert list(tasks) == ["science_mmlu_pro_physics_cloze", "science_mmlu_pro_biology_cloze"]
    assert [item.identity for item in tasks["science_mmlu_pro_physics_cloze"]] == ["physics/4", "physics/7"]
    item = tasks["science_mmlu_pro_biology_cloze"][0]
    assert item.prompt == "Question: Q5?\nAnswer:" and len(item.choices) == 10 and item.answer == 3
    with pytest.raises(ValueError, match="Too few MMLU-Pro science rows for physics"):
        mmlu_pro_science_items(rows, ["physics"], 4)


def test_pinned_files_are_checked_before_use(tmp_path):
    pin = {"repo": "org/set", "revision": "abc", "files": {"data/test.parquet": sha256(b"rows")}}
    assert snapshot_dir(pin) == Path("datasets--org--set/snapshots/abc")
    assert snapshot_dir({**pin, "layout": "github"}) == Path("github--org--set/abc")
    with pytest.raises(FileNotFoundError, match="minibench_stage.py"):
        verified_files([tmp_path], pin)
    path = tmp_path / snapshot_dir(pin) / "data/test.parquet"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"other rows")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verified_files([tmp_path], pin)
    path.write_bytes(b"rows")
    assert verified_files([tmp_path / "empty", tmp_path], pin) == [path]


def test_suite_pins_and_slots_agree_with_the_scorer_and_the_f2_registry():
    registry = tomllib.loads((TEAM / "decontam" / "benchmarks.toml").read_text(encoding="utf-8"))
    registered = {f["path"]: f["sha256"] for key in ("indicgenbench_xquad", "indicgenbench_crosssum")
                  for f in registry[key]["files"]}
    igb = CFG["datasets"]["indicgenbench"]
    assert len(igb["files"]) == 8 and all(registered[path] == sha for path, sha in igb["files"].items())
    assert igb["revision"] in next(f["url"] for f in registry["indicgenbench_xquad"]["files"])
    mmlu_pro = CFG["datasets"]["mmlu_pro"]
    assert {f["path"]: f["sha256"] for f in registry["mmlu_pro"]["files"]} == mmlu_pro["files"]
    assert registry["mmlu_pro"]["revision"] == mmlu_pro["revision"]
    slot = CFG["indic_generation"]
    assert minibench_lab.INDIC_GENERATION_TASKS == {f"igb_{task}_{lang}_gen" for task in slot["tasks"]
                                                    for lang in slot["languages"]}
    assert {path.split("/")[0].split("_")[0] for path in igb["files"]} == set(slot["tasks"])
    assert minibench_lab.SCIENCE_TASKS == {f"science_mmlu_pro_{c}_cloze" for c in CFG["science"]["categories"]}
    assert all(set(counts) == set(CFG["profiles"]["full"]) for counts in CFG["profiles"].values())


def test_no_diagnostic_task_matches_team10s_deciding_prefixes():
    # Team 10's rollout gate decides on every compared task whose name starts with one of its DECIDING prefixes.
    source = (TEAM.parent / "10-post-training" / "rl-loop" / "rollout_check.py").read_text(encoding="utf-8")
    deciding = next(ast.literal_eval(node.value) for node in ast.parse(source).body
                    if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "DECIDING")
    assert not [name for name in minibench_lab.UNCLEARED if name.startswith(deciding)]


class GoldTextModel:
    art = SimpleNamespace(encode=lambda text: pytest.fail("gold text must not use the strict byte-table encode"))

    def __init__(self, scores):
        self.scores, self.seen = scores, None

    def token_ids(self, texts):
        return [[len(text)] for text in texts]

    def loglikelihood_tokens(self, pairs, *, allow_truncation):
        assert allow_truncation is False
        self.seen = list(pairs)
        return self.scores


def test_gold_text_scores_separately_encoded_answers_and_greedy_match_only_for_short_answers():
    answer = " উত্তর"
    tasks = {"igb_xquad_bn_gen": [Item("bn/1", "Context\nQuestion: q\nAnswer:", (answer,), 0),
                                  Item("bn/2", "C\nQuestion: q\nAnswer:", (" x",), 0)],
             "igb_crosssum_bn_gen": [Item("bn/0", "Article\nSummary in Bengali:", (" সারাংশ",), 0)]}
    model = GoldTextModel([(-4.0, True), (-1.0, False)])
    rows = score_items(model, {"igb_xquad_bn_gen": tasks["igb_xquad_bn_gen"]})["igb_xquad_bn_gen"]
    assert model.seen == [([len("Context\nQuestion: q\nAnswer:")], [len(answer)]), ([21], [2])]
    assert rows == [
        {"id": "bn/1", "gold_nll_nats": 4.0, "utf8_bytes": len(answer.encode("utf-8")), "greedy_match": True},
        {"id": "bn/2", "gold_nll_nats": 1.0, "utf8_bytes": 2, "greedy_match": False}]
    summary = summarize(rows)
    assert summary["exact_match_points"] == 50 and "accuracy_points" not in summary
    assert primary_score(summary) == ("exact_match", 50, summary["exact_match_stderr_points"])
    rows = score_items(GoldTextModel([(-2.0, True)]), {"igb_crosssum_bn_gen": tasks["igb_crosssum_bn_gen"]})
    assert "greedy_match" not in rows["igb_crosssum_bn_gen"][0]
    assert primary_score(summarize(rows["igb_crosssum_bn_gen"])) is None
    choice_rows = [{"id": "1", "correct": True, "gold_nll_nats": 1.0, "utf8_bytes": 2},
                   {"id": "2", "correct": False, "gold_nll_nats": 1.0, "utf8_bytes": 2}]
    assert primary_score(summarize(choice_rows))[0] == "acc_norm"


def test_r2_tasks_carry_their_labels():
    diagnostic = "diagnostic, not cleared for contamination"
    awaiting = "awaiting TSAI approval for lab checkpoints"
    for task in ("latex_v1_frac", "latex_v1_power", "latex_v1_env"):
        assert task_notes(task, "full") == ["Byte-normalized likelihood of choice text, zero shot"]
    for task in minibench_lab.SCIENCE_TASKS:
        assert task_notes(task, "quick") == ["Byte-normalized likelihood of choice text, zero shot", diagnostic]
    assert task_notes("igb_xquad_hi_gen", "full") == ["Greedy exact match of the reference answer, zero shot",
                                                      diagnostic, awaiting]
    assert task_notes("igb_crosssum_te_gen", "full")[1:] == [diagnostic, awaiting]


def test_gguf_greedy_flag_matches_the_native_rule():
    logits = np.array([[1.0, -2.0, 4.0], [2.0, 3.0, -1.0], [0.0, 8.0, 0.0]])
    llm = SimpleNamespace(n_vocab=lambda: 3, token_bos=lambda: 0, scores=logits)
    backend = SimpleNamespace(llm=llm, _eval_reuse_prefix=lambda tokens: None)
    lm = FixedTokensLM(backend, SimpleNamespace(lengths=[0, 1, 1], bos_id=0), 8)
    assert lm.sequence_scores([0, 2, 1], [1, 1])[1] is True      # both targets are their row's argmax
    assert lm.sequence_scores([0, 2, 1], [1, 2])[1] is False     # row 2's argmax is 1, not 2
    assert lm.loglikelihood_tokens([([2], [1, 1])], allow_truncation=False)[0][1] is True
    assert lm.loglikelihood_tokens([(np.array([2]), np.array([1, 1]))], allow_truncation=False)[0][1] is True


def test_pair_comparison_reports_exact_match_deltas():
    identity = dict.fromkeys(("suite_sha256", "items_sha256", "heldout_sha256", "heldout_sources_sha256",
                             "tokenizer_sha256"), "sha")
    rows = [{"id": str(i), "gold_nll_nats": 4.0, "utf8_bytes": 5, "greedy_match": i < 2} for i in range(4)]
    left = {**identity, "schema_version": "minibench_cont_v1", "profile": "quick", "suite": "minibench_v1",
            "items": {"igb_xquad_hi_gen": rows}, "heldout": {"val/bpb": 2.5}}
    right = {**left, "items": {"igb_xquad_hi_gen": [{**row, "greedy_match": True} for row in rows]}}
    result = compare(left, right)["tasks"]["igb_xquad_hi_gen"]
    assert result["exact_match_delta_points"] == 50 and "accuracy_delta_points" not in result
    assert 0 <= result["exact_match_ci95_points"][0] <= result["exact_match_ci95_points"][1] <= 100


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def test_staging_keeps_only_files_with_the_pinned_sha256(tmp_path, capsys):
    cfg = {"datasets": {"arc": {"repo": "a/b", "revision": "r"},
                        "set": {"repo": "org/set", "revision": "abc", "files": {"data/x.parquet": sha256(b"good")}},
                        "gh": {"repo": "org/gh", "revision": "c0", "layout": "github",
                               "files": {"t/y.json": sha256(b"{}")}}}}
    urls = [row[4] for row in plan(cfg, tmp_path)]
    assert urls == ["https://huggingface.co/datasets/org/set/resolve/abc/data/x.parquet",
                    "https://raw.githubusercontent.com/org/gh/c0/t/y.json"]
    assert stage(cfg, tmp_path, dry_run=True, opener=lambda url: pytest.fail("dry run fetched")) == 0
    assert not any(tmp_path.rglob("*.*"))
    bodies = {urls[0]: b"bad", urls[1]: b"{}"}
    with pytest.raises(ValueError, match="pinned"):
        stage(cfg, tmp_path, opener=lambda url: FakeResponse(bodies[url]))
    assert not any(tmp_path.rglob("*.parquet")) and not any(p.is_file() for p in tmp_path.rglob("*"))
    bodies[urls[0]] = b"good"
    assert stage(cfg, tmp_path, opener=lambda url: FakeResponse(bodies[url])) == 0
    assert (tmp_path / "datasets--org--set/snapshots/abc/data/x.parquet").read_bytes() == b"good"
    assert (tmp_path / "github--org--gh/c0/t/y.json").read_bytes() == b"{}"
    (tmp_path / "github--org--gh/c0/t/y.json").write_bytes(b"[]")
    assert stage(cfg, tmp_path, opener=lambda url: pytest.fail("refetched")) == 1
    assert "MISMATCH" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="arc"):
        plan(cfg, tmp_path, only=["arc"])


@needs_cache
@pytest.mark.parametrize("profile", ("full", "quick"))
def test_revision_2_keeps_every_revision_1_item_and_labels_every_task(profile):
    tasks = load_items(CFG, profile, CACHES, minibench_lab.MILU_SPEC)
    old = {name: tasks[name] for name in minibench_lab.REVISION_1_TASKS}
    assert item_identity(old) == minibench_lab.REVISION_1_ITEM_PINS[profile]
    assert item_identity(tasks) == minibench_lab.ITEM_PINS[profile]
    for name in tasks:
        assert name.startswith(minibench_lab.CLEARED_PREFIXES) != (name in minibench_lab.UNCLEARED), name


@pytest.mark.skipif(not (CACHES and os.environ.get("MINIBENCH_TOKENIZER")),
                    reason="set MINIBENCH_CACHE and MINIBENCH_TOKENIZER (p1536 tokenizer.json)")
def test_r2_items_fit_a_1024_token_window():
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(os.environ["MINIBENCH_TOKENIZER"])
    tasks = load_items(CFG, "full", CACHES, minibench_lab.MILU_SPEC)
    longest = 0
    for name, items in tasks.items():
        if name in minibench_lab.REVISION_1_TASKS:
            continue
        texts = [item.prompt + choice for item in items for choice in item.choices]
        longest = max(longest, *(len(e.ids) for e in tokenizer.encode_batch(texts, add_special_tokens=False)))
    assert longest + 1 <= 1024      # plus the start token


# ---- stage values (TSAI, 6 Dec): the batch has no default where Team 5's model is scored ----------------------------------

SCORER_ARGS = ["--model-config", "m", "--tokenizer", "t", "--tokenizer-sha256", "s", "--byte-table", "b",
               "--profile", "quick", "--cache", "c"]


def test_the_scorer_needs_a_batch(capsys, monkeypatch):
    with pytest.raises(SystemExit) as e:
        minibench_lab.scorer_parser(batch_required=True).parse_args(SCORER_ARGS)
    assert e.value.code == 2 and "--max-batch-tokens" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        minibench_lab.team5(SCORER_ARGS)          # run_lab_ckpt.py --scorer minibench_lab:team5
    assert e.value.code == 2 and "--max-batch-tokens" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", ["minibench_lab.py", *SCORER_ARGS, "--init-only", "--out", "o"])
    with pytest.raises(SystemExit) as e:          # minibench_lab.py on its own
        minibench_lab.main()
    assert e.value.code == 2 and "--max-batch-tokens" in capsys.readouterr().err


def test_the_gguf_and_vllm_parsers_need_no_batch():
    # minibench_gguf.py and Team 12's minibench_vllm.py share the parser and never run Team 5's evaluate()
    assert minibench_lab.scorer_parser().parse_args(SCORER_ARGS).max_batch_tokens is None


def test_the_given_batch_is_used():
    args = minibench_lab.scorer_parser(batch_required=True).parse_args([*SCORER_ARGS, "--max-batch-tokens", "8192"])
    assert args.max_batch_tokens == 8192
