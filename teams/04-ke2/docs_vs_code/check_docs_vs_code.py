"""T4 R2: check the KE2 docs against the production code (era-v5-review-team-04), on CPU.

Every statement the corrected docs make about the production KAS input, head and loss wrapper is checked here against
the production files themselves, so a doc that drifts from the code fails a test.

The production code is not in this repository. Point the script at a checkout of theschoolofai/era-v5-review-team-04:
    python teams/04-ke2/docs_vs_code/check_docs_vs_code.py --review /path/to/era-v5-review-team-04
or set KE2_V5_REVIEW. The KAS V2 fixture (teams/04-ke2/fixtures/kas_v2/) is read from this repository.

Checks (each prints PASS or FAIL; exit status 1 if any fails):
  C0  the checked files are the published release (sha256 over LF text = the pins below = the repo's MANIFEST.json)
  C1  default codec is onehot8192: G = I(256), Phi = I(32), D = 8,192, float64 (embedding_head.py onehot_codec, KAS)
  C2  the 2,048 codec of the #765 fixture is still exact in production (lab2048 parity): input E, head logits (no Phi on
      the output side) and the dropped-row logits of the fixture
  C3  shapes and init under onehot8192: projection and W_out are (d_model, 8192) with std 8192^-1/2
  C4  vocabulary dropout: default 0.05, inverted (kept rows x 1/0.95); training forward without begin_step() raises;
      ONE mask per optimizer step (two forwards in one step agree; a new step seed changes the logits); eval: no mask
  C5  dtypes: head logits are float32 with bf16 parameters; codec G, Phi and the head's 1/sqrt(L) scales stay float64
  C6  loss wrapper (head_ce.py, read as source: its CUDA kernels are not in the review repository): softcap 15 by
      default, ignore_index -100, and a training call without an open head step raises
  C7  the four corrected docs state the production rules and no longer give the per-forward mask as current
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent
FIXTURE = TEAM / "fixtures" / "kas_v2" / "kas_v2_fixture.npz"
DOCS = {
    "fixtures/kas_v2/README.md": TEAM / "fixtures" / "kas_v2" / "README.md",
    "trainer_adapter.md": TEAM / "trainer_adapter.md",
    "output_shape.md": TEAM / "output_shape.md",
    "gate3.md": TEAM / "gate3.md",
}
# theschoolofai/era-v5-review-team-04 f4af28c (3 Dec), also listed in its MANIFEST.json
PINNED = {
    "v5/model/embedding_head.py": "b12c6a20ef0554d8034e0eeaf0fd30eef1b9d18da97d5c56c0710e1accac1459",
    "v5/model/head_ce.py": "331295fa9fd9d80d7f80c778ff0346c0b9b2a295e9d0ef374534eda4cb8ad6e4",
}
STALE = ["fresh inverted 5% row mask applies only to", "Each accumulation microbatch\ngets a fresh mask",
         "The mask is per forward, so under gradient accumulation each microbatch gets its"]


def load_production(review: Path):
    if not (review / "v5" / "model" / "embedding_head.py").is_file():
        raise FileNotFoundError(f"{review} is not a checkout of era-v5-review-team-04 (v5/model/embedding_head.py missing)")
    if str(review) not in sys.path:
        sys.path.insert(0, str(review))
    from v5.model import embedding_head as eh
    return eh


def c0_release(review: Path):
    manifest = {f["file"]: f["sha256"] for f in json.loads((review / "MANIFEST.json").read_text(encoding="utf-8"))["files"]}
    out, ok = {}, True
    for name, pin in PINNED.items():
        sha = hashlib.sha256((review / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        out[name] = {"sha256": sha[:16], "equals_pin": sha == pin, "equals_manifest": sha == manifest.get(name)}
        ok = ok and sha == pin and sha == manifest.get(name)
    return ok, out


def _table(V=300, seed=0):
    rng = np.random.default_rng(seed)
    lens = rng.integers(1, 33, size=V)
    rows = np.zeros((V, 32), dtype=np.uint8)
    for i, n in enumerate(lens):
        rows[i, :n] = rng.integers(0, 256, size=n)
    return torch.from_numpy(rows), torch.from_numpy(lens)


def c1_default_codec(eh):
    rows, lens = _table()
    kas = eh.KAS(rows, lens, 64)
    G, Phi = kas.codec.G, kas.codec.Phi
    ok = (torch.equal(G, torch.eye(256, dtype=torch.float64)) and torch.equal(Phi, torch.eye(32, dtype=torch.float64))
          and kas.codec.D == 8192 and kas.input.D == 8192 and kas.head.D == 8192 and eh.MAX_POS == 32)
    return ok, {"G": list(G.shape), "Phi": list(Phi.shape), "D": kas.codec.D, "dtype": str(G.dtype)}


def c2_lab2048_parity(eh):
    z = np.load(FIXTURE)
    codec = eh.KASCodec(torch.from_numpy(z["G"]), torch.from_numpy(z["Phi"]))
    rows, lens = torch.from_numpy(z["bytes"]), torch.from_numpy(z["lengths"])
    V, width = len(rows), z["W_proj"].shape[1]
    inp = eh.KASInput(rows, lens, width, codec).double()
    head = eh.KASHead(rows, lens, width, codec)
    with torch.no_grad():
        inp.projection.weight.copy_(torch.from_numpy(z["W_proj"]).t())
        for name in ("W_out", "beta", "unigram", "tok_u", "tok_c"):
            getattr(head, name).copy_(torch.from_numpy(z[name]).float())
    inp.eval(); head.eval()
    with torch.no_grad():
        E = inp(torch.arange(V)).numpy()
        h = torch.from_numpy(z["h"]).float()
        logits = head(h).double().numpy()
        head.train()
        head._row_mask = torch.from_numpy(z["keep"].astype(np.float32) / 0.95).reshape(V, 1)   # the fixture's fixed mask
        dropped = head(h).double().numpy()
        head.end_step()

    def rel(a, b):
        return float(np.max(np.abs(a - b) / np.abs(b).max(axis=-1, keepdims=True)))

    out = {"codec_D": codec.D, "E_max_abs": float(np.abs(E - z["E"]).max()), "logits_row_rel": rel(logits, z["logits"]),
           "dropped_row_rel": rel(dropped, z["logits_dropped"]), "tolerance_row_rel": 1e-5}
    ok = codec.D == 2048 and out["E_max_abs"] < 1e-10 and out["logits_row_rel"] < 1e-5 and out["dropped_row_rel"] < 1e-5
    return ok, out


def c3_shapes_init(eh):
    torch.manual_seed(0)
    rows, lens = _table()
    kas = eh.KAS(rows, lens, 128)
    pw, wo = kas.input.projection.weight, kas.head.W_out
    target = 8192 ** -0.5
    out = {"projection": list(pw.shape), "W_out": list(wo.shape), "projection_std": float(pw.std()),
           "W_out_std": float(wo.std()), "target_std": target, "tok_u": list(kas.head.tok_u.shape),
           "tok_c": list(kas.head.tok_c.shape), "beta": list(kas.head.beta.shape)}
    ok = (out["projection"] == [128, 8192] and out["W_out"] == [128, 8192] and out["tok_u"] == [300, 64]
          and out["tok_c"] == [64, 128] and out["beta"] == [33]
          and abs(out["projection_std"] / target - 1) < 0.01 and abs(out["W_out_std"] / target - 1) < 0.01)
    return ok, out


def c4_dropout(eh):
    torch.manual_seed(0)
    rows, lens = _table()
    head = eh.KASHead(rows, lens, 64, eh.KASCodec.onehot8192())
    h = torch.randn(16, 64)
    head.train()
    try:
        head(h)
        raised = False
    except RuntimeError:
        raised = True
    with head.step(torch.Generator().manual_seed(1)):
        a, b = head(h), head(h)
        values = sorted({round(float(x), 6) for x in head._row_mask.unique()})
    with head.step(torch.Generator().manual_seed(2)):
        c = head(h)
    head.eval()
    head.begin_step(torch.Generator().manual_seed(1))
    eval_mask = head._row_mask
    head.end_step()
    out = {"default_tok_dropout": head.tok_dropout, "train_without_begin_step_raises": raised,
           "same_step_same_logits": bool(torch.equal(a, b)), "new_step_seed_changes_logits": not bool(torch.equal(a, c)),
           "mask_values": values, "eval_mask_is_none": eval_mask is None}
    ok = (head.tok_dropout == 0.05 and raised and out["same_step_same_logits"] and out["new_step_seed_changes_logits"]
          and values == [0.0, round(1 / 0.95, 6)] and out["eval_mask_is_none"])
    return ok, out


def c5_dtypes(eh):
    torch.manual_seed(0)
    rows, lens = _table()
    kas = eh.KAS(rows, lens, 64).to(torch.bfloat16)
    kas.eval()
    with torch.no_grad():
        logits = kas.head(torch.randn(4, 64, dtype=torch.bfloat16))
    out = {"logits": str(logits.dtype), "W_out": str(kas.head.W_out.dtype), "codec_G": str(kas.codec.G.dtype),
           "codec_Phi": str(kas.codec.Phi.dtype), "head_scales": str(kas.head.scales.dtype)}
    ok = (logits.dtype == torch.float32 and kas.head.W_out.dtype == torch.bfloat16 and kas.codec.G.dtype == torch.float64
          and kas.codec.Phi.dtype == torch.float64 and kas.head.scales.dtype == torch.float64)
    return ok, out


def c6_loss_wrapper(review: Path):
    src = (review / "v5" / "model" / "head_ce.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    ignore = next(ast.literal_eval(n.value) for n in tree.body
                  if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "IGNORE_INDEX" for t in n.targets))

    def default(fn, arg):
        f = funcs[fn]
        names = [a.arg for a in f.args.args]
        return ast.literal_eval(f.args.defaults[names.index(arg) - (len(names) - len(f.args.defaults))])

    keep_src = ast.get_source_segment(src, funcs["_keep"])
    out = {"IGNORE_INDEX": ignore, "fused_kas_ce_softcap": default("fused_kas_ce", "softcap"),
           "fused_kas_ce_multi_softcap": default("fused_kas_ce_multi", "softcap"),
           "raises_without_open_step": "raise RuntimeError" in keep_src and "_row_mask is None" in keep_src}
    ok = ignore == -100 and out["fused_kas_ce_softcap"] == 15.0 and out["fused_kas_ce_multi_softcap"] == 15.0 and out["raises_without_open_step"]
    return ok, out


def c7_docs():
    out, ok = {}, True
    for name, path in DOCS.items():
        text = path.read_text(encoding="utf-8")
        has = all(s in text for s in ("onehot8192", "one mask per optimizer step", "begin_step"))
        stale = [s for s in STALE if s in text]
        out[name] = {"states_production_rules": has, "stale_current_rules": stale}
        ok = ok and has and not stale
    return ok, out


def run(review: Path) -> dict:
    eh = load_production(review)
    checks = {
        "C0 published release": lambda: c0_release(review),
        "C1 default codec onehot8192": lambda: c1_default_codec(eh),
        "C2 lab2048 fixture parity": lambda: c2_lab2048_parity(eh),
        "C3 shapes and init": lambda: c3_shapes_init(eh),
        "C4 one dropout mask per step": lambda: c4_dropout(eh),
        "C5 dtypes": lambda: c5_dtypes(eh),
        "C6 loss wrapper": lambda: c6_loss_wrapper(review),
        "C7 docs": c7_docs,
    }
    return {name: dict(zip(("pass", "detail"), fn())) for name, fn in checks.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--review", default=os.environ.get("KE2_V5_REVIEW"), help="checkout of era-v5-review-team-04")
    ap.add_argument("--json", help="also write the results here")
    args = ap.parse_args()
    if not args.review:
        ap.error("pass --review or set KE2_V5_REVIEW")
    torch.set_num_threads(1)
    res = run(Path(args.review).resolve())
    for name, r in res.items():
        print(f"{'PASS' if r['pass'] else 'FAIL'}  {name}  {json.dumps(r['detail'])}")
    failed = [n for n, r in res.items() if not r["pass"]]
    print("DOCS_VS_CODE_PASS" if not failed else f"DOCS_VS_CODE_FAIL ({len(failed)} of {len(res)})")
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
