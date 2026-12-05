"""CPU tests for the Team 9 evaluation data plan. No download, no GPU, no benchmark data."""
import copy
import json
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import eval_data_plan as edp  # noqa: E402


@pytest.fixture()
def plan():
    return edp.load_plan()


def src(plan, key):
    return next(s for _, s in edp.sources(plan) if s["key"] == key)


def failures(plan):
    errors, _ = edp.check(plan)
    return errors


def test_plan_passes_every_check(plan):
    assert failures(plan) == []


def test_four_lanes_each_with_its_own_prefix_manifest_and_packs(plan):
    lay = edp.layout(plan)
    assert tuple(lay) == edp.LANES
    assert len({v["prefix"] for v in lay.values()}) == 4
    assert len({v["manifest"] for v in lay.values()}) == 4
    packs = [p for v in lay.values() for p in v["packs"]]
    assert len(packs) == len(set(packs))
    for lane, v in lay.items():
        assert all(p.startswith(edp.LANE_PREFIX[lane] + "-") for p in v["packs"])
        assert all(re.fullmatch(r"[a-z0-9-]+-(full|test|heldout|validation)-000000", s) for s in v["shard_names"])


def test_corpus_v1_validation_is_referenced_not_rewritten(plan):
    lay = edp.layout(plan)
    assert lay["pretrain_checks"]["referenced_shard_sets"] == ["corpus_v1_validation"]
    assert not any("corpus" in p for p in lay["pretrain_checks"]["packs"])


def test_revision_that_differs_from_the_registry_fails(plan):
    bad = copy.deepcopy(plan)
    src(bad, "mmlu")["revision"] = "0" * 40
    assert any("revision" in e and "mmlu" in e for e in failures(bad))


def test_licence_that_differs_from_the_registry_fails(plan):
    bad = copy.deepcopy(plan)
    src(bad, "mbpp")["licence"] = "MIT"
    assert any("mbpp" in e and "licence" in e for e in failures(bad))


def test_licence_check_compares_the_whole_licence_not_a_prefix(plan):
    assert edp.registry_licence_ok("CC-BY-4.0 (gated)", "CC-BY-4.0 (gated)")
    assert not edp.registry_licence_ok("CC-BY-4.0", "CC-BY-4.0-SA")
    bad = copy.deepcopy(plan)
    src(bad, "indicgenbench_crosssum")["licence"] = "CC-BY-SA-4.0"
    assert any("indicgenbench_crosssum" in e and "licence" in e for e in failures(bad))


def test_derived_source_needs_its_parent_in_the_lane_and_a_sha256(plan):
    bad = copy.deepcopy(plan)
    src(bad, "heldout_v1_quick")["derived_from"] = "heldout_v2"
    assert any("heldout_v1_quick" in e and "derived" in e for e in failures(bad))
    bad = copy.deepcopy(plan)
    del src(bad, "heldout_v1_quick")["text_sha256"]
    assert any("heldout_v1_quick" in e for e in failures(bad))


def test_lane_with_a_missing_field_is_named_not_a_crash(plan):
    bad = copy.deepcopy(plan)
    del bad["lanes"][1]["split"]
    assert failures(bad) == ["lane 'mini_benchmarks' has no split"]


def test_every_rendered_task_name_maps_to_a_plan_source(plan):
    keys = {s["key"] for _, s in edp.sources(plan)}
    rows = json.loads(edp.MEASURED.read_text(encoding="utf-8"))["mini_benchmarks_rows"]["tasks"]
    names = list(rows) + ["igb_xquad_hi_gen", "igb_crosssum_te_gen"]
    assert {edp.task_source(n) for n in names} <= keys
    with pytest.raises(KeyError):
        edp.task_source("unknown_task")


def test_no_person_names_in_the_plan_files():
    # Lab rule 3: no person names in the lab repo; owners are teams.
    for path in (edp.PLAN, edp.MEASURED, edp.HERE / "README.md"):
        assert not re.search(r"Sourav|Rahul|Sagar|Raghav|Shishir|Mahesh", path.read_text(encoding="utf-8")), path.name


def test_item_count_that_differs_from_minibench_yaml_fails(plan):
    bad = copy.deepcopy(plan)
    src(bad, "arc")["items"]["full"] = 199
    assert any("mini_benchmarks/arc" in e for e in failures(bad))


def test_item_count_that_differs_from_the_eval_mini_spec_fails(plan):
    bad = copy.deepcopy(plan)
    src(bad, "pt_belebele")["items"]["full"] = 299
    assert any("pt_belebele" in e for e in failures(bad))


def test_source_in_two_lanes_fails(plan):
    bad = copy.deepcopy(plan)
    bad["lanes"][2]["sources"].append(copy.deepcopy(src(bad, "arc")))
    assert any("more than one lane" in e for e in failures(bad))


def test_copy_must_name_a_lane(plan):
    bad = copy.deepcopy(plan)
    src(bad, "rl_rollout_check")["copy_of"] = "mini_benchmark"
    assert any("copy_of" in e for e in failures(bad))


def test_lanes_must_be_the_four_tsai_named(plan):
    bad = copy.deepcopy(plan)
    bad["lanes"] = bad["lanes"][:3]
    assert any(e.startswith("lanes are") for e in failures(bad))


def test_heldout_pin_must_match_minibench_yaml(plan):
    bad = copy.deepcopy(plan)
    src(bad, "heldout_v1")["files"][0]["sha256"] = "0" * 64
    errs = failures(bad)
    assert any("heldout_v1 sha256 differs from minibench_v1.yaml" in e for e in errs)
    assert any("sha256 differs from the plan" in e for e in errs)


def test_minibench_dataset_missing_from_the_lane_fails(plan):
    bad = copy.deepcopy(plan)
    lane = next(lane for lane in bad["lanes"] if lane["lane"] == "mini_benchmarks")
    lane["sources"] = [s for s in lane["sources"] if s["key"] != "humaneval"]
    assert any("openai/openai_humaneval" in e for e in failures(bad))


def test_disputed_and_non_commercial_sets_are_not_redistributed(plan):
    for key in ("hellaswag", "pt_hellaswag", "indicgenbench_crosssum"):
        assert src(plan, key).get("redistribute") is False, key


def test_every_lane_is_private_to_evaluation(plan):
    for lane in plan["lanes"]:
        assert lane["prefix"].startswith("corpus/private/eval/")
        assert "eval" in lane["access"].lower()


def test_measured_file_covers_every_source_and_holds_no_local_paths(plan):
    raw = edp.MEASURED.read_text(encoding="utf-8")
    measured = json.loads(raw)
    assert set(measured["sources"]) == {s["key"] for _, s in edp.sources(plan)}
    for lane, s in edp.sources(plan):
        m = measured["sources"][s["key"]]
        assert m["lane"] == lane
        if s["kind"] in ("hf", "github", "repo_file"):
            assert m["source_bytes"] > 0, s["key"]
        if s["kind"] == "github":
            assert m["sha256_checked"] is True
        if s["kind"] == "derived":
            assert m["text_sha256_checked"] is True and m["docs"] == s["items"]["quick"]
    assert measured["tokenizer_sha256"] == plan["tokenizer_sha256"]
    assert not re.search(r"[A-Za-z]:[\\/]|/Users/|/home/|g9lab", raw)


def test_measured_minibench_rows_are_the_pinned_revision_2_items():
    rows = json.loads(edp.MEASURED.read_text(encoding="utf-8"))["mini_benchmarks_rows"]
    assert rows["suite_revision"] == 2
    assert rows["items_sha256"] == "5d833ac99267328b4362d51b185a7ee18c8826a7837eea0b404ee99e9745f3e9"
    assert sum(t["items"] for t in rows["tasks"].values()) == 1521  # 1,021 revision-1 + 300 LaTeX and science + 200 IndicGenBench


def test_table_has_one_row_per_source(plan):
    text = edp.table(plan, json.loads(edp.MEASURED.read_text(encoding="utf-8")))
    assert [line[4:] for line in text.splitlines() if line.startswith("### ")] == list(edp.LANES)
    rows = [line for line in text.splitlines() if line.startswith("| `")]
    assert len(rows) == sum(1 for _ in edp.sources(plan))


def test_readme_tables_are_the_generated_ones(plan):
    readme = (edp.HERE / "README.md").read_text(encoding="utf-8")
    start, end = "<!-- tables:start -->", "<!-- tables:end -->"
    section = readme[readme.index(start) + len(start):readme.index(end)].strip()
    assert section == edp.table(plan, json.loads(edp.MEASURED.read_text(encoding="utf-8"))).strip()


def test_cli_check_exit_code(capsys):
    assert edp.main(["check"]) == 0
    assert "all checks pass" in capsys.readouterr().out
