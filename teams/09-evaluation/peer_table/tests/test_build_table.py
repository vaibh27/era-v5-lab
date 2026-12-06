"""build_table.py on records made from the repo's own eval_mini_v1.json rows (no new scores needed)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import build_table  # noqa: E402

EARLIER = HERE.parents[1] / "results" / "eval_mini_v1.json"


def fake_run(folder: Path, model: str, value: float, check=None, items: bool = True) -> Path:
    """A run_peer.py-shaped file: Qwen2.5-1.5B's Tier A/B records from eval_mini_v1.json, renamed, with set values,
    plus per-item rows (alternating right/wrong, so every task scores 50%) and a run_info note."""
    recs = []
    for r in json.loads(EARLIER.read_text())["records"]:
        lab_items = r["item_set"] in ("limit:10", "limit:500", "limit:400") or r["item_set"].startswith("spec:")
        if r["model"] == "Qwen/Qwen2.5-1.5B" and r["primary"] and lab_items and \
                r["task"] in build_table.TIER_A + build_table.TIER_B:
            recs.append(dict(r, model=model, value=value, format="fp32", backend="hf",
                            hardware="GPU-X, 15360 MiB + GPU-X, 15360 MiB"))
    if check:
        recs.append(dict(recs[0], task=check[0], value=check[1], num_fewshot=0, item_set="full", profile="check",
                         metric="acc_norm", n_items=10042, stderr=0.42))
    info = {"load_s": 41.1, "seconds": {"mmlu": 12.5, "arc_challenge": 3.0}, "truncated": None}
    path = folder / f"{model.split('/')[-1]}.json"
    path.write_text(json.dumps({"notes": ["run_info: " + json.dumps(info)], "records": recs}))
    if items:
        with open(path.with_name(path.name + ".items.jsonl"), "w") as fh:
            for r in recs:
                for i in range(r["n_items"]):
                    fh.write(json.dumps({"task": r["task"], "doc_id": f"{r['task']}/{i}", "filter": "none",
                                         r["metric"]: float(i % 2)}) + "\n")
    return path


def test_public_table(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    fake_run(runs, "HuggingFaceTB/SmolLM3-3B-Base", 50.0, check=("hellaswag", 75.0))
    fake_run(runs, "sarvamai/sarvam-1", 30.0, items=False)
    log = tmp_path / "peer_out" / "logs" / "canary_scan.log"
    log.parent.mkdir(parents=True)
    log.write_text("canaries 1 from era-v5-lab\ndocs 9 with_canary 0 hits 0\n")
    out = tmp_path / "table.md"
    assert build_table.main(["--runs", str(runs), "--out", str(out), "--canary-log", str(log)]) == 0
    text = out.read_text()
    t1 = text.split("### 1b.")[0]
    smol = next(line for line in t1.splitlines() if line.startswith("| SmolLM3-3B-Base"))
    assert "**50.0** ±1.6" in smol, smol                     # pooled over 970 items at 50%: 1.6 points
    assert smol.count("50.0") == 11 and "held (#909)" in smol, smol   # 10 tasks + pooled; HellaSwag held
    # published-only models get a labelled row
    assert "| Kolibri Base (not released) | published only, not run here (section 3) |" in t1
    assert "| sarvam-30b | published only" in t1                      # card model id, no run in this test
    # bootstrap intervals: items alternate right/wrong, so every interval sits around 50
    t1b = text.split("### 1b.")[1].split("### 1c.")[0]
    srow = next(line for line in t1b.splitlines() if line.startswith("| SmolLM3-3B-Base"))
    cells = [c.strip() for c in srow.split("|")[3:-1]]
    pooled_lo, pooled_hi = map(float, cells[5].split("–"))
    assert 46 < pooled_lo < 50 < pooled_hi < 54, cells[5]        # ±1.96 x 1.6 points around 50
    assert "held (#909)" in srow
    sarvam = next(line for line in t1b.splitlines() if line.startswith("| sarvam-1"))
    assert sarvam.count("–") == 11                               # no item rows: 11 empty cells + HellaSwag held
    # runs table and the canary summary
    assert "| `SmolLM3-3B-Base.json` | HuggingFaceTB/SmolLM3-3B-Base |" in text and "| 2 x 16 GB GPU |" in text
    assert "MMLU 12.5, ARC-C 3.0" in text
    assert "docs 9 with_canary 0 hits 0" in text
    # publishers' HellaSwag numbers are held too (#909): not compared, and no value printed
    t2 = text.split("## 2.")[1].split("## 3.")[0]
    assert "HellaSwag" not in t2
    t3 = text.split("## 3.")[1].split("## 5.")[0]
    assert "| SmolLM3-3B-Base | HellaSwag | held (#909) |" in t3
    assert "| Kolibri Base (not released) | HellaSwag (EN) | held (#909) |" in t3
    assert "| Qwen3-30B-A3B-Base | MMLU | 81.38 | 5-shot |" in t3      # matched setting, but not run in this test
    assert "| Kolibri Base (not released) | MMLU (EN) | 81.0 |" in t3
    # table 5: Team 9's earlier rows are read from the repo file, HellaSwag held there too
    assert "| gemma-2-2b | bfloat16 |" in text and "| Qwen2.5-0.5B | bfloat16 |" in text
    t5 = text.split("## 5.")[1]
    assert "held (#909)" in next(line for line in t5.splitlines() if line.startswith("| Qwen2.5-0.5B"))
    for model in ("Llama-3.2-3B", "Qwen2.5-1.5B", "gemma-2-2b"):
        assert f"| {model} | bfloat16 | Laptop GPU |" in t5
    assert "| Qwen2.5-1.5B | bfloat16 | 32 GB Apple-silicon laptop |" in t5



def test_hardware_type():
    """The tables name the hardware type only; the record files keep the device string."""
    assert build_table.hardware_type("GPU-X, 15360 MiB + GPU-X, 15360 MiB") == "2 x 16 GB GPU"
    assert build_table.hardware_type("GPU-X, 8192 MiB") == "8 GB GPU"
    assert build_table.hardware_type("NVIDIA Some Laptop GPU") == "Laptop GPU"
    assert build_table.hardware_type("Some chip, 32 GB unified memory (mps)") == "32 GB Apple-silicon laptop"
    assert build_table.hardware_type("arm") == "arm" and build_table.hardware_type(None) == "–"

def test_internal_table_shows_our_hellaswag(tmp_path):
    """--internal (for the Team 9 lead) shows our HellaSwag scores; the publishers' values are not in the repo at all."""
    runs = tmp_path / "runs"
    runs.mkdir()
    fake_run(runs, "HuggingFaceTB/SmolLM3-3B-Base", 50.0)
    out = tmp_path / "table.md"
    assert build_table.main(["--runs", str(runs), "--out", str(out), "--internal"]) == 0
    t1 = out.read_text().split("### 1b.")[0]
    row = next(line for line in t1.splitlines() if line.startswith("| SmolLM3-3B-Base"))
    assert "held" not in row and row.count("50.0") == 12, row     # 11 tasks + pooled


def test_published_comparison_and_its_2_point_bar(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    fake_run(runs, "HuggingFaceTB/SmolLM3-3B-Base", 50.0, check=("piqa", 80.0))
    out = tmp_path / "t.md"
    assert build_table.main(["--runs", str(runs), "--out", str(out)]) == 0
    row = next(l for l in out.read_text().split("## 2.")[1].splitlines() if "| PIQA |" in l)
    assert "80.00" in row and "+1.11" in row and row.endswith("| yes |"), row
    fake_run(runs, "HuggingFaceTB/SmolLM3-3B-Base", 50.0, check=("piqa", 81.0))
    assert build_table.main(["--runs", str(runs), "--out", str(out)]) == 0
    row = next(l for l in out.read_text().split("## 2.")[1].splitlines() if "| PIQA |" in l)
    assert "+2.11" in row and row.endswith("| no |"), row
    fake_run(runs, "HuggingFaceTB/SmolLM3-3B-Base", 50.0, check=("piqa", 76.0))   # more than 2 below counts too
    assert build_table.main(["--runs", str(runs), "--out", str(out)]) == 0
    row = next(l for l in out.read_text().split("## 2.")[1].splitlines() if "| PIQA |" in l)
    assert "-2.89" in row and row.endswith("| no |"), row


def test_backend_check_row(tmp_path):
    """One task where the second backend gets 10 more items right: values, sign, agreement and the two counts."""
    runs = tmp_path / "runs"
    runs.mkdir()
    a = fake_run(runs, "sarvamai/sarvam-1", 40.0)
    b = fake_run(runs, "sarvamai/sarvam-1-copy", 41.0)
    items = b.with_name(b.name + ".items.jsonl")
    rows = [json.loads(l) for l in items.read_text().splitlines()]
    flipped = 0
    for r in rows:   # 10 MMLU items wrong in a, right in b
        if r["task"] == "mmlu" and r["acc"] == 0.0 and flipped < 10:
            r["acc"] = 1.0; flipped += 1
    items.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out = tmp_path / "t.md"
    assert build_table.main(["--runs", str(runs), "--out", str(out), "--backend-check", str(a), str(b)]) == 0
    t4 = out.read_text().split("## 4.")[1].split("## 5.")[0]
    row = next(l for l in t4.splitlines() if l.startswith("| MMLU |"))
    assert row == "| MMLU | 40.00 | 41.00 | +1.00 | 98.2% of 570 | 0 | 10 |", row


def test_pooled_needs_every_tier_a_task():
    rows = {t: {"value": 25.0, "n_items": 100} for t in build_table.TIER_A[1:]}
    assert build_table.pooled(rows, build_table.TIER_A) is None
    rows["mmlu"] = {"value": 25.0, "n_items": 570}
    p, se, n = build_table.pooled(rows, build_table.TIER_A)
    assert (round(p, 2), round(se, 2), n) == (25.0, 1.39, 970)   # the guard's 1.39 (eval_lab_v1.yaml)


def test_bootstrap_is_seeded_and_stratified():
    a, b = [1.0] * 10 + [0.0] * 90, [1.0] * 50 + [0.0] * 50
    assert build_table.boot([a, b]) == build_table.boot([a, b])           # same seed, same interval
    lo, hi = build_table.boot([[1.0] * 30])
    assert lo == hi == 100.0                                              # no spread, no interval
    lo, hi = build_table.boot([a, b])
    assert lo < 30 < hi                                                   # pooled mean 60/200 = 30%


def test_bootstrap_resamples_each_task_on_its_own():
    """A pooled score keeps each task's item count: one task all wrong, one all right gives exactly 50 every time.
    Resampling the pooled items together would move it."""
    assert build_table.boot([[0.0] * 100, [1.0] * 100]) == (50.0, 50.0)


def test_held_task_stays_labelled_and_out_of_the_backend_check(tmp_path):
    """Committed files leave HellaSwag out (#909): table 1 still says it is held, and the backend check never prints
    its numbers, also when both files still have them."""
    runs = tmp_path / "runs"
    runs.mkdir()
    a = fake_run(runs, "sarvamai/sarvam-1", 40.0)
    b = fake_run(runs, "sarvamai/sarvam-1-gguf-copy", 41.0)
    for p in (a, b):   # what the PR folder holds: the same file without its HellaSwag records and item rows
        doc = json.loads(p.read_text())
        doc["records"] = [r for r in doc["records"] if r["task"] != "hellaswag"]
        stripped = runs.parent / "stripped"
        stripped.mkdir(exist_ok=True)
        (stripped / p.name).write_text(json.dumps(doc))
        items = p.with_name(p.name + ".items.jsonl").read_text().splitlines()
        (stripped / (p.name + ".items.jsonl")).write_text(
            "\n".join(l for l in items if json.loads(l)["task"] != "hellaswag") + "\n")
    out = tmp_path / "public.md"
    assert build_table.main(["--runs", str(tmp_path / "stripped"), "--out", str(out)]) == 0
    row = next(line for line in out.read_text().split("### 1b.")[0].splitlines() if line.startswith("| sarvam-1 "))
    assert "held (#909)" in row, row
    out2 = tmp_path / "check.md"   # full files, backend check: HellaSwag is held there too
    assert build_table.main(["--runs", str(runs), "--out", str(out2), "--backend-check", str(a), str(b)]) == 0
    t4 = out2.read_text().split("## 4.")[1].split("## 5.")[0]
    hs = next(line for line in t4.splitlines() if line.startswith("| HellaSwag"))
    assert "held (#909)" in hs and "40.00" not in hs and "41.00" not in hs, hs


def test_run_as_repo_replaces_the_published_only_row(tmp_path):
    """Sarvam publishes its GGUF under another repo: a run of sarvamai/sarvam-30b-gguf is the sarvam-30b row."""
    runs = tmp_path / "runs"
    runs.mkdir()
    fake_run(runs, "sarvamai/sarvam-30b-gguf", 55.0)
    out = tmp_path / "table.md"
    assert build_table.main(["--runs", str(runs), "--out", str(out)]) == 0
    t1 = out.read_text().split("### 1b.")[0]
    assert "| sarvam-30b-gguf |" in t1 and "| sarvam-30b | published only" not in t1


def test_one_call_shares_one_time():
    """The 5-shot group (item_set spec:...) is one lm-eval call: its tasks share one time, shown once."""
    runs_info = {"mmlu": 12.5, "milu_Hindi": 300.0, "milu_Telugu": 250.0, "arc_challenge": 3.0, "hellaswag": 7.7}
    # build_table's helper is local to main(); check it through a run file
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        runs = Path(d) / "runs"
        runs.mkdir()
        p = fake_run(runs, "HuggingFaceTB/SmolLM3-3B-Base", 50.0, items=False)
        doc = json.loads(p.read_text())
        doc["notes"] = ["run_info: " + json.dumps({"load_s": 1.0, "seconds": runs_info, "truncated": None})]
        p.write_text(json.dumps(doc))
        out = Path(d) / "t.md"
        assert build_table.main(["--runs", str(runs), "--out", str(out)]) == 0
        text = out.read_text()
    t1c = text.split("### 1c.")[1].split("## 2.")[0]
    assert "MILU hi+MILU te 300.0" in t1c and "MMLU 12.5" in t1c and "ARC-C 3.0" in t1c, t1c   # the longest time
    assert "HellaSwag" not in t1c and "7.7" not in t1c, t1c                                    # held: no time either
