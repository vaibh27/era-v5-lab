"""CPU tests of stage_minibench_cache.py (no network): python -m pytest teams/12-quantization/scripts/test_stage_minibench_cache.py -v"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage_minibench_cache as sm  # noqa: E402

PINS = {k: {"repo": f"org/{k}", "revision": f"{i:040x}"} for i, k in enumerate(sm.PATTERNS)}


def fake_download(calls, skip=None):
    def download(repo_id, repo_type, revision, allow_patterns, cache_dir, token):
        calls.append(dict(repo_id=repo_id, repo_type=repo_type, revision=revision, allow_patterns=allow_patterns, token=token))
        snap = Path(cache_dir) / ("datasets--" + repo_id.replace("/", "--")) / "snapshots" / revision
        for pattern in allow_patterns:
            if skip and pattern == skip:
                continue
            p = snap / pattern.replace("*", "0000")
            p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b"x")
    return download


def test_every_dataset_is_staged_at_its_pinned_revision_in_the_layout_the_loader_reads(tmp_path):
    calls = []
    out = sm.stage(tmp_path, PINS, "tok", fake_download(calls))
    assert [c["repo_id"] for c in calls] == [f"org/{k}" for k in sm.PATTERNS] and all(c["repo_type"] == "dataset" for c in calls)
    assert [c["revision"] for c in calls] == [p["revision"] for p in PINS.values()]
    for name, snap in out.items():
        assert snap == tmp_path / f"datasets--org--{name}" / "snapshots" / PINS[name]["revision"] and snap.is_dir()


def test_only_the_files_the_loader_reads_are_requested():
    assert sm.PATTERNS["milu"] == [f"{lang}/test-*.parquet" for lang in ("Hindi", "Telugu", "Tamil", "Bengali")]
    assert sm.PATTERNS["arc"] == ["ARC-Easy/test-*.parquet", "ARC-Challenge/test-*.parquet"] and sm.PATTERNS["hellaswag"] == ["data/validation-*.parquet"]


def test_a_missing_token_stops_before_any_download_because_milu_is_gated(tmp_path):
    calls = []
    with pytest.raises(SystemExit, match="gated"):
        sm.stage(tmp_path, PINS, None, fake_download(calls))
    assert calls == []


def test_a_pattern_that_matches_nothing_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="no file matching Tamil/test"):
        sm.stage(tmp_path, PINS, "tok", fake_download([], skip="Tamil/test-*.parquet"))


def test_a_yaml_without_a_pin_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="mbpp"):
        sm.stage(tmp_path, {k: v for k, v in PINS.items() if k != "mbpp"}, "tok", fake_download([]))


def test_the_pins_of_the_real_minibench_yaml_are_all_named():
    yaml = pytest.importorskip("yaml")
    path = Path(__file__).resolve().parents[2] / "09-evaluation/harness_lab/minibench_v1.yaml"
    if not path.exists():
        pytest.skip("no Team 9 folder in this checkout")
    pins = yaml.safe_load(path.read_text(encoding="utf-8"))["datasets"]
    assert set(sm.PATTERNS) <= set(pins) and all(len(pins[k]["revision"]) == 40 for k in sm.PATTERNS)
