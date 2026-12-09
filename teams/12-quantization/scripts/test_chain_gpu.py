"""CPU tests of chain_gpu.py (no GPU, no llama.cpp, no weights): python -m pytest teams/12-quantization/scripts/test_chain_gpu.py -v"""
import csv, json, sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chain_gpu as cg  # noqa: E402

MACHINE = "SomeCPU 64GB, SomeOS 1.0, SomeGPU"


def inputs(tmp_path):
    for n in ("m.safetensors", "tok.json"):
        (tmp_path / n).write_text("{}")
    return ["--checkpoint", str(tmp_path / "m.safetensors"), "--tokenizer", str(tmp_path / "tok.json"),
            "--work", str(tmp_path / "w"), "--out", str(tmp_path / "out"), "--ctx", "2048"]


class Done:
    returncode = 0


def fake_quantize_eval(tmp_path):
    out = tmp_path / "out"; out.mkdir(exist_ok=True)
    fmts = [dict(format=f, file=f"/home/someone/work/m-{f}.gguf", sha256=f"{i:064x}", size_gb=1.0 + i, score=0.5, gen_tok_s=100.0 + i, machine=MACHINE)
            for i, f in enumerate(cg.FORMATS)]
    (out / "scores.json").write_text(json.dumps(dict(machine=MACHINE, checkpoint="/home/someone/in/m.safetensors", tokenizer_sha256="ab",
                                                      eval_set="eval_mini_v1", n_items=10, context=4096, formats=fmts)))
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["format", "machine"]); w.writeheader()
        w.writerows({"format": x["format"], "machine": MACHINE} for x in fmts)
    return Done()


def test_command_covers_every_gguf_format_on_all_gpu_layers(tmp_path):
    a = cg.argparse.Namespace(checkpoint="c", tokenizer="t", tokenizer_sha256=None, eval=None, work="w", out="o", formats=cg.FORMATS, ctx=2048, qe_args=[])
    (cmd,) = cg.commands(a)
    assert cmd[cmd.index("--formats") + 1] == "bf16,Q8_0,Q6_K,Q5_K_M,Q4_K_M,Q3_K_M,Q2_K" and cmd[cmd.index("--ngl") + 1] == "99" and cmd[cmd.index("--ctx") + 1] == "2048"
    assert "--eval" not in cmd                       # no --eval: quantize_eval.py builds its stand-in set
    a.eval = "items.json"
    assert cg.commands(a)[0][-2:] == ["--eval", "items.json"] or "items.json" in cg.commands(a)[0]


def test_the_default_is_not_a_results_file(tmp_path):
    assert not hasattr(cg, "DEFAULT_EVAL")           # eval_mini_v1.json holds scores, not questions: quantize_eval.py cannot read it


def test_dry_run_checks_inputs_and_runs_nothing(tmp_path, capsys):
    assert cg.main(inputs(tmp_path) + ["--dry-run"], runner=lambda c: pytest.fail("ran")) == 0
    assert "dry run" in capsys.readouterr().out


def test_missing_input_is_exit_2(tmp_path):
    args = inputs(tmp_path); (tmp_path / "tok.json").unlink()
    assert cg.main(args + ["--dry-run"]) == 2


def test_no_gpu_means_needs_gpu_run_and_nothing_runs(tmp_path, capsys):
    assert cg.main(inputs(tmp_path), runner=lambda c: pytest.fail("ran"), gpu=lambda: None) == cg.NEEDS_GPU
    assert "needs GPU run" in capsys.readouterr().err


def test_full_run_writes_summary_with_hardware_type_only_and_no_paths(tmp_path, capsys):
    assert cg.main(inputs(tmp_path), runner=lambda c: fake_quantize_eval(tmp_path), gpu=lambda: "1 GPU, 15 GB") == 0
    out = tmp_path / "out"
    published = "".join((out / n).read_text() for n in ("chain_summary.md", "scores.json", "runs.csv"))
    assert "1 GPU, 15 GB" in published and MACHINE not in published and "/home/someone" not in published and "SomeGPU" not in published
    md = (out / "chain_summary.md").read_text()
    assert all(f"| {f} |" in md for f in cg.FORMATS) and "needs GPU run" in md and "| 104.0 |" in md


def test_a_failing_step_stops_with_its_exit_code(tmp_path):
    class Bad:
        returncode = 7
    assert cg.main(inputs(tmp_path), runner=lambda c: Bad(), gpu=lambda: "1 GPU, 15 GB") == 7
    assert not (tmp_path / "out" / "chain_summary.md").exists()


def test_gpu_type_reports_count_and_memory_without_a_name():
    class R:
        stdout = "16376\n8192\n"
    assert cg.gpu_type(run=lambda *a, **k: R, which=lambda x: "/bin/nvidia-smi") == "2 GPU, 16 GB"
    assert cg.gpu_type(which=lambda x: None) is None


def test_formats_must_start_with_bf16(tmp_path):
    assert cg.main(inputs(tmp_path) + ["--formats", "Q8_0,bf16", "--dry-run"]) == 2


def test_gpu_type_counts_only_the_visible_devices():
    class R:
        stdout = "15360\n15360\n"
    kw = dict(run=lambda *a, **k: R, which=lambda x: "/bin/nvidia-smi")
    assert cg.gpu_type(env={"CUDA_VISIBLE_DEVICES": "0"}, **kw) == "1 GPU, 15 GB"
    assert cg.gpu_type(env={"CUDA_VISIBLE_DEVICES": "0,1"}, **kw) == "2 GPU, 15 GB"
    assert cg.gpu_type(env={"CUDA_VISIBLE_DEVICES": ""}, **kw) is None


def ns(tmp_path, **kw):
    base = dict(checkpoint=str(tmp_path / "in" / "model.safetensors"), tokenizer=str(tmp_path / "tok.json"), tokenizer_sha256=None, eval=None,
                work=str(tmp_path / "w"), out=str(tmp_path / "out"), formats=cg.FORMATS, ctx=2048, qe_args=[], fold_texts=None, fold_tokens=8000, fold_device="cpu",
                gap_python=None, gap_device="cpu", mini_checkout=None, mini_python="py", mini_profile="quick", mini_config=None, mini_cache=[], mini_ngl=0)
    return cg.argparse.Namespace(**dict(base, **kw))


def make_ggufs(tmp_path, formats=cg.FORMATS, stem="m-10e2f017"):
    w = tmp_path / "w"; w.mkdir(exist_ok=True)
    for f in formats:
        (w / f"{stem}-{f}.gguf").write_bytes(f.encode())
    return w


def test_seven_formats_by_default_and_fold_flags_reach_quantize_eval(tmp_path):
    assert cg.FORMATS == ["bf16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"]
    (cmd,) = cg.commands(ns(tmp_path, fold_texts="texts", fold_tokens=1234, fold_device="cuda", qe_args=["--drop-router-bias"]))
    assert cmd[cmd.index("--fold-texts") + 1] == "texts" and cmd[cmd.index("--fold-tokens") + 1] == "1234" and "--fold-head-bias" in cmd
    assert cmd[cmd.index("--fold-device") + 1] == "cuda"
    assert cmd[-1] == "--drop-router-bias"
    (plain,) = cg.commands(ns(tmp_path))
    assert not [c for c in plain if c.startswith("--fold")]


def test_find_ggufs_needs_every_format_and_exactly_one_bf16(tmp_path):
    w = make_ggufs(tmp_path)
    assert set(cg.find_ggufs(w, cg.FORMATS)) == set(cg.FORMATS)
    (w / "m-10e2f017-Q2_K.gguf").unlink()
    with pytest.raises(SystemExit, match="Q2_K"):
        cg.find_ggufs(w, cg.FORMATS)
    (w / "other-bf16.gguf").write_bytes(b"x")
    with pytest.raises(SystemExit, match="found 2"):
        cg.find_ggufs(w, cg.FORMATS)


def test_gap_command_names_every_format_with_bf16_first_and_the_same_token_count(tmp_path):
    a = ns(tmp_path, fold_texts="texts", fold_tokens=555, gap_python="gp", gap_device="cuda")
    cmd = cg.gap_command(a, cg.find_ggufs(make_ggufs(tmp_path), a.formats))
    names = [cmd[i + 1].split("=")[0] for i, c in enumerate(cmd) if c == "--gguf"]
    assert names == cg.FORMATS and cmd[0] == "gp" and cmd[cmd.index("--tokens") + 1] == "555" and cmd[cmd.index("--device") + 1] == "cuda"
    assert cmd[cmd.index("--texts") + 1] == "texts"


def test_minibench_runs_only_the_five_formats_team_9_accepts_with_its_own_arguments(tmp_path):
    a = ns(tmp_path, mini_checkout=str(tmp_path / "main"), mini_cache=["c1", "c2"])
    (tmp_path / "tok.json").write_text("{}")            # the tokenizer sha256 is computed from the file when it is not given
    cmds = cg.mini_commands(a, cg.find_ggufs(make_ggufs(tmp_path), a.formats))
    fmts = [c[c.index("--format") + 1] for c in cmds]
    assert fmts == list(cg.MINI_FORMATS) and "Q3_K_M" not in fmts and "Q2_K" not in fmts
    c = cmds[1]
    assert c[1].endswith("teams/09-evaluation/harness_lab/minibench_gguf.py") and c[c.index("--profile") + 1] == "quick"
    assert c[c.index("--byte-table") + 1].endswith("teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz")
    assert [c[i + 1] for i, x in enumerate(c) if x == "--cache"] == ["c1", "c2"]
    assert len(c[c.index("--gguf-sha256") + 1]) == 64 and c[c.index("--model-config") + 1].endswith("in/manifest.json")


def test_gap_python_needs_fold_texts_and_mini_needs_a_cache(tmp_path):
    assert cg.main(inputs(tmp_path) + ["--gap-python", "gp"]) == 2
    (tmp_path / "main").mkdir()
    assert cg.main(inputs(tmp_path) + ["--mini-checkout", str(tmp_path / "main")]) == 2


def test_all_three_stages_run_in_order_and_the_summary_has_the_gap_table(tmp_path, capsys):
    (tmp_path / "texts").mkdir(); (tmp_path / "main").mkdir()
    make_ggufs(tmp_path)
    seen = []

    def runner(cmd):
        seen.append(Path(cmd[1]).name)
        if cmd[1].endswith("quantize_eval.py"):
            fake_quantize_eval(tmp_path)
        elif cmd[1].endswith("measure_gguf_gap.py"):
            p = {"tokens": 10, "bytes": 90, "native_bpb": 1.95, **{f: dict(bpb=2.0, gap_to_native=0.05, gap_to_baseline=0.01, top1_vs_native=0.9, mean_kl_nats=0.01) for f in cg.FORMATS}}
            (tmp_path / "out" / "gap.json").write_text(json.dumps(dict(baseline="bf16", pooled=p)))
        elif cmd[1].endswith("minibench_gguf.py"):
            out = Path(cmd[cmd.index("--out") + 1]); out.parent.mkdir(parents=True); out.write_text("{}")
        return Done()

    args = inputs(tmp_path) + ["--fold-texts", str(tmp_path / "texts"), "--gap-python", "gp", "--mini-checkout", str(tmp_path / "main"), "--mini-cache", "c"]
    assert cg.main(args, runner=runner, gpu=lambda: "1 GPU, 15 GB") == 0
    assert seen == ["quantize_eval.py", "measure_gguf_gap.py"] + ["minibench_gguf.py"] * 5
    md = (tmp_path / "out" / "chain_summary.md").read_text()
    assert "Gap to bf16 GGUF" in md and "| Q2_K | 2.0 | +0.0500 | +0.0100 |" in md and "mini/Q8_0/minibench.continuous.json" in md


def test_ctx_is_required(tmp_path, capsys):
    """TSAI's rule: no stage value has a default in code; the sequence length is passed in at run time."""
    args = [x for x in inputs(tmp_path) if x not in ("--ctx", "2048")]
    with pytest.raises(SystemExit) as e:
        cg.main(args + ["--dry-run"], runner=lambda c: pytest.fail("ran"))
    assert e.value.code == 2 and "--ctx" in capsys.readouterr().err

