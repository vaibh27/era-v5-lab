"""Check Team 6's KAS v2 head (teams/06-performance/models/kas_v2.py) against Team 4's KAS V2 fixture (#765).

Fixture: teams/04-ke2/fixtures/kas_v2 (kas_v2_fixture.npz + .json); tolerances come from its JSON.

  F1 codec constants     G and Phi equal the fixture; G's bit columns decode every byte; Phi is orthonormal
  F2 byte grid           KASCodec.positions on the 48 fixture tokens vs M_pos              float64, 1e-10 abs
  F3 codes               KASCodec.codes vs K                                               float64, 1e-10 abs
  F4 logits, float64     KASHead (eval) vs logits                                          1e-10 abs
  F5 logits, float32     KASHead (eval) in float32 vs logits                               1e-5 of each row's max |logit|
  F6 dropout arithmetic  KASHead (train) with the fixture's keep mask vs logits_dropped    1e-10 abs
                         plus: one RNG draw of shape (V, 1) per training forward, none in eval.
                         The fixture's keep drops none of its 48 rows, so F6 tests only the 1/0.95 rescaling.
  F6b dropped rows       KASHead (train) with a derived mask that drops 10 of the 48 rows (every fixture index
                         divisible by 5) vs the README equations          float64 1e-10 abs, float32 1e-5 of row max
  F6c passed mask        KASHead(h, keep=...) (Team 6's keep argument, #1123): the fixture's keep vs logits_dropped,
                         and the F6b mask vs the README equations, float64 1e-10 abs / float32 1e-5 of row max; no RNG
                         draw when a mask is passed; in eval a passed mask changes nothing (bit-equal)
  D1 gradients           the five parameter gradients and dL/dh vs autograd of the README equations, eval and train
                         (train uses the F6b mask). Derived: the fixture holds no reference gradients.
                         float64 1e-10, float32 1e-5 of each tensor's largest |gradient|
  T1 table (--table)     Team 6's load_kas_table(131072) equals Team 4's raw_table_P32.npz
  T2 codes (--table)     KASCodec.codes on all 131,072 ids: fp32 and bf16 sha256 equal the fixture JSON
  T3 head (--table)      the head's byte path on all 131,072 ids vs the README equations   float64 1e-10 abs,
                         float32 1e-5 of row max
  P  parameters          names, shapes and the optimizer group the 28 Nov shape rule gives each (information only)
  P0 pinned hash         Team 6's kas_v2.py equals PINNED_TEAM6_SHA256; if not, the run ends OVERALL STALE

Every row of the JSON report starts with a "reference" label saying what it is compared with; the F6b, D1 and T3
rows say "derived".

Usage, from the repository root:
  python -I teams/04-ke2/handoff/kas_v2_team6/check_team6_kas_head.py [--device cpu|cuda] [--table] [--out report.json]

The run ends with one OVERALL line and exit code:
  PASS   0  every check passes on the pinned kas_v2.py
  FAIL   1  a check fails (whether or not kas_v2.py is the pinned file)
  STALE  2  every check passes, but kas_v2.py is not the pinned file, so results/ describes another version

Text files are hashed with LF line endings (as Git stores them), so a CRLF checkout records the same sha256.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[4]
FIX = "teams/04-ke2/fixtures/kas_v2"
T6 = "teams/06-performance/models/kas_v2.py"
TABLE = "teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz"
PARAMS = ("W_out", "beta", "unigram", "tok_u", "tok_c")
GRAD_TOL = {"float64": 1e-10, "float32": 1e-5}
# sha256 (LF) of teams/06-performance/models/kas_v2.py that results/ was produced from. When Team 6 changes the file,
# this no longer matches and the run ends OVERALL STALE: rerun, then update this value and the README (README).
PINNED_TEAM6_SHA256 = "6a3b1f6cffbc64eb8fb5fb9926ca747102c9244c4cda814c38f2a7f56e128115"
EXIT_CODES = {"PASS": 0, "FAIL": 1, "STALE": 2}
# What each row of the report is compared with. F6b, F6c's derived-mask rows, D1 and T3 are derived: the fixture has
# no values for them.
REFERENCES = (
    ("P0_", "pin: PINNED_TEAM6_SHA256 in this script and the README"),
    (
        "F6c_passed_derived_keep_",
        "derived: the README equations in float64, with the F6b mask passed as keep",
    ),
    (
        "F6c_",
        "Team 6's KASHead without keep (the same head, mask drawn), or the fixture's logits_dropped",
    ),
    (
        "F6b_",
        "derived: the README equations in float64, with a mask that drops 10 of the 48 rows",
    ),
    (
        "D1_",
        "derived: autograd of the README equations in float64 (the fixture has no reference gradients)",
    ),
    (
        "T1_",
        "Team 4's raw table: teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz",
    ),
    ("T2_", "fixture: the full-table fp32 and bf16 sha256 in kas_v2_fixture.json"),
    ("T3_", "derived: the README equations in float64, on all 131,072 ids"),
    ("F", "fixture: the arrays in kas_v2_fixture.npz"),
)


def reference_of(name: str) -> str:
    return next(ref for prefix, ref in REFERENCES if name.startswith(prefix))


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_text(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def rel_row_max(a: np.ndarray, ref: np.ndarray) -> float:
    return float((np.abs(a - ref) / np.abs(ref).max(axis=1, keepdims=True)).max())


def rel_tensor_max(a: np.ndarray, ref: np.ndarray) -> float:
    scale = float(np.abs(ref).max())
    return (
        float(np.abs(a - ref).max() / scale)
        if scale > 0
        else float(np.abs(a - ref).max())
    )


def derived_keep(V: int) -> np.ndarray:
    """A fixed dropout mask that drops every fixture index divisible by 5 (10 of 48 rows)."""
    return np.array([v % 5 != 0 for v in range(V)], dtype=np.uint8)


def contract_logits(h, M, L, W_out, beta, unigram, tok_u, tok_c, keep=None, p=0.05):
    """The README equations in torch: logits = beta[L] * <M_pos, S> + unigram + (h tok_c^T) tok_u^T."""
    S = (h @ W_out).reshape(h.shape[0], M.shape[1], M.shape[2])
    byte_score = torch.einsum("vcp,ncp->nv", M, S)
    U = tok_u if keep is None else tok_u * keep[:, None] / (1.0 - p)
    return beta[L][None, :] * byte_score + unigram[None, :] + (h @ tok_c.T) @ U.T


class FixedKeep:
    """Stand-in for torch.rand inside correction_row_dropout: rows with keep = 1 draw 0.0 (< 0.95, kept)."""

    def __init__(self, keep: np.ndarray):
        self.keep = torch.from_numpy(np.asarray(keep).astype(bool)).view(-1, 1)
        self.calls: list[tuple] = []
        self.real = torch.rand

    def __call__(self, *size, device=None, generator=None, dtype=None, **kw):
        shape = (
            tuple(size[0])
            if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size))
            else tuple(size)
        )
        self.calls.append(shape)
        return torch.where(self.keep, 0.0, 0.999).to(
            device=device, dtype=dtype or torch.float32
        )

    def __enter__(self):
        torch.rand = self
        return self

    def __exit__(self, *exc):
        torch.rand = self.real


@dataclass
class Context:
    lab: Path
    dev: torch.device
    z: dict
    meta: dict
    checker: object
    t6: object
    codec: object


def load_context(lab: Path, device: str) -> Context:
    lab = Path(lab).resolve()
    meta = json.loads((lab / FIX / "kas_v2_fixture.json").read_text(encoding="utf-8"))
    npz = lab / FIX / "kas_v2_fixture.npz"
    if sha256_file(npz) != meta["npz_sha256"]:
        raise ValueError("kas_v2_fixture.npz does not match its JSON")
    with np.load(
        npz, allow_pickle=False
    ) as f:  # read every array once: npz access decompresses
        z = {k: f[k] for k in f.files}
    checker = load_module(lab / FIX / "check_kas_v2_fixture.py", "check_kas_v2_fixture")
    t6 = load_module(lab / T6, "team6_kas_v2")
    dev = torch.device(device)
    codec = t6.KASCodec().to(
        dev
    )  # not a submodule of the head: move it explicitly, as a model would
    return Context(lab, dev, z, meta, checker, t6, codec)


def make_head(ctx: Context, dtype, rows=None, lengths=None, values=None):
    """Team 6's KASHead with the fixture's parameters (or ``values``); float32 keeps Team 6's float64 buffers."""
    rows = torch.from_numpy(ctx.z["bytes"].copy()) if rows is None else rows
    lengths = torch.from_numpy(ctx.z["lengths"].copy()) if lengths is None else lengths
    head = ctx.t6.KASHead(rows, lengths, ctx.z["h"].shape[1], ctx.codec)
    if dtype == torch.float64:
        head = head.to(torch.float64)
    with torch.no_grad():
        for name in PARAMS:
            source = (values or {}).get(name, ctx.z.get(name))
            getattr(head, name).copy_(torch.as_tensor(source))
    return head.to(ctx.dev)


def git_head(lab: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(lab), "rev-parse", "--short=8", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def run(
    lab: Path, device: str = "cpu", table: bool = False, lab_commit: str = ""
) -> dict:
    t0 = time.time()
    torch.manual_seed(0)
    ctx = load_context(lab, device)
    z, meta, dev = ctx.z, ctx.meta, ctx.dev
    tol64 = meta["tolerances"]["float64_abs"]
    tol32 = meta["tolerances"]["float32_rel_to_row_max"]
    V = len(z["lengths"])
    rep = {
        "what": "Team 6 models/kas_v2.py against Team 4's KAS V2 fixture (#765)",
        "provenance": {
            "lab_commit": lab_commit or git_head(ctx.lab),
            "team6_kas_v2_py_sha256_lf": sha256_text(ctx.lab / T6),
            "team6_kas_v2_py_pinned_sha256": PINNED_TEAM6_SHA256,
            "fixture_npz_sha256": meta["npz_sha256"],
            "fixture_json_sha256_lf": sha256_text(
                ctx.lab / FIX / "kas_v2_fixture.json"
            ),
            "command": "python -I teams/04-ke2/handoff/kas_v2_team6/check_team6_kas_head.py --device %s%s%s"
            % (
                device,
                " --table" if table else "",
                # another checkout under test: name its commit, not its local path
                ""
                if Path(lab).resolve() == REPO
                else " --lab <checkout of %s>" % (lab_commit or git_head(ctx.lab)),
            ),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": device,
        },
        "tolerances": {
            "float64_abs": tol64,
            "float32_rel_to_row_max": tol32,
            "gradients_float64_rel_to_tensor_max": GRAD_TOL["float64"],
            "gradients_float32_rel_to_tensor_max": GRAD_TOL["float32"],
        },
        "checks": {},
    }
    C = rep["checks"]

    def record(name, value, limit, ok=None):
        ok = (value <= limit) if ok is None else ok
        C[name] = {"value": value, "limit": limit, "pass": bool(ok)}

    rows = torch.from_numpy(z["bytes"].copy())
    lengths = torch.from_numpy(z["lengths"].copy())

    # F1 codec constants
    G, Phi = ctx.codec.G.cpu().numpy(), ctx.codec.Phi.cpu().numpy()
    record("F1_G_equals_fixture", float(np.abs(G - z["G"]).max()), 0.0)
    record("F1_Phi_equals_fixture", float(np.abs(Phi - z["Phi"]).max()), 0.0)
    bits_ok = all(
        int((G[b, :8] < 0).astype(int) @ (1 << np.arange(8))) == b for b in range(256)
    )
    record("F1_G_bit_columns_decode_bytes", 0.0 if bits_ok else 1.0, 0.0, bits_ok)
    record("F1_Phi_orthonormal", float(np.abs(Phi @ Phi.T - np.eye(32)).max()), 1e-12)
    record(
        "F1_codec_dtype_float64",
        0.0 if ctx.codec.G.dtype == torch.float64 else 1.0,
        0.0,
    )

    # F2, F3 byte grid and codes
    M = ctx.codec.positions(rows.to(dev), lengths.to(dev)).cpu().numpy()
    record("F2_M_pos_abs", float(np.abs(M - z["M_pos"]).max()), tol64)
    K = ctx.codec.codes(rows, lengths).cpu().numpy()
    record("F3_K_abs", float(np.abs(K - z["K"]).max()), tol64)

    # F4, F5 logits
    h64 = torch.from_numpy(z["h"]).to(dev)
    head64 = make_head(ctx, torch.float64).eval()
    with torch.no_grad():
        lg64 = head64(h64).cpu().numpy()
    record("F4_logits_float64_abs", float(np.abs(lg64 - z["logits"]).max()), tol64)
    head32 = make_head(ctx, torch.float32).eval()
    with torch.no_grad():
        lg32 = head32(h64.float()).cpu().numpy().astype(np.float64)
    record("F5_logits_float32_rel_to_row_max", rel_row_max(lg32, z["logits"]), tol32)
    C["F5_logits_float32_vs_fixture_logits_f32_rel"] = {
        "value": rel_row_max(lg32, z["logits_f32"].astype(np.float64)),
        "info": "the reference's fused fp32 path",
    }

    # F6 dropout arithmetic and draw count
    with FixedKeep(z["keep"]) as fk:
        head64.train()
        with torch.no_grad():
            lgd = head64(h64).cpu().numpy()
            after_one = list(fk.calls)
            head64(h64)
            after_two = len(fk.calls)
            head64.eval()
            head64(h64)
            after_eval = len(fk.calls)
    record(
        "F6_logits_dropped_abs", float(np.abs(lgd - z["logits_dropped"]).max()), tol64
    )
    C["F6_fixture_keep_rows_dropped"] = {
        "value": int((z["keep"] == 0).sum()),
        "info": "0 means F6 tests only the 1/0.95 rescaling; F6b drops rows",
    }
    draws_ok = after_one == [(V, 1)] and after_two == 2 and after_eval == 2
    C["F6_one_draw_per_training_forward_none_in_eval"] = {
        "value": {
            "first_forward": [list(s) for s in after_one],
            "after_two_train": after_two,
            "after_eval": after_eval,
        },
        "pass": bool(draws_ok),
    }

    # F6b a derived mask that drops rows, vs the README equations
    keep_np = derived_keep(V)
    keep_t = torch.from_numpy(keep_np.astype(np.float64))
    ref_drop = contract_logits(
        torch.from_numpy(z["h"]),
        torch.from_numpy(z["M_pos"]),
        torch.from_numpy(z["lengths"]),
        *(torch.from_numpy(z[n]) for n in PARAMS),
        keep=keep_t,
    ).numpy()
    for dtype, tag in ((torch.float64, "float64"), (torch.float32, "float32")):
        head = make_head(ctx, dtype).train()
        with FixedKeep(keep_np), torch.no_grad():
            out = head(h64.to(dtype)).cpu().double().numpy()
        if tag == "float64":
            record(
                "F6b_dropped_rows_float64_abs",
                float(np.abs(out - ref_drop).max()),
                tol64,
            )
        else:
            record(
                "F6b_dropped_rows_float32_rel_to_row_max",
                rel_row_max(out, ref_drop),
                tol32,
            )
    C["F6b_mask_rows_dropped"] = {
        "value": int((keep_np == 0).sum()),
        "info": "of %d" % V,
    }

    # F6c a mask passed in: KASHead.forward(hidden, keep=None) since #1123
    if "keep" in inspect.signature(ctx.t6.KASHead.forward).parameters:
        keep_dev = torch.from_numpy(keep_np.astype(bool)).to(ctx.dev)
        head64.train()
        with FixedKeep(np.ones(V, dtype=np.uint8)) as fk, torch.no_grad():
            passed = (
                head64(h64, keep=torch.from_numpy(z["keep"]).to(ctx.dev)).cpu().numpy()
            )
            draws_passed = len(fk.calls)
        record(
            "F6c_passed_fixture_keep_vs_logits_dropped_abs",
            float(np.abs(passed - z["logits_dropped"]).max()),
            tol64,
        )
        for dtype, tag in ((torch.float64, "float64"), (torch.float32, "float32")):
            head = make_head(ctx, dtype).train()
            with FixedKeep(keep_np) as fk, torch.no_grad():
                drawn = head(h64.to(dtype)).cpu().double().numpy()
                n_drawn = len(fk.calls)
                out = head(h64.to(dtype), keep=keep_dev).cpu().double().numpy()
                n_passed = len(fk.calls) - n_drawn
            if tag == "float64":
                record(
                    "F6c_passed_derived_keep_float64_abs",
                    float(np.abs(out - ref_drop).max()),
                    tol64,
                )
            else:
                record(
                    "F6c_passed_derived_keep_float32_rel_to_row_max",
                    rel_row_max(out, ref_drop),
                    tol32,
                )
            C[f"F6c_passed_vs_drawn_same_mask_{tag}_bit_equal"] = {
                "value": bool(np.array_equal(out, drawn)),
                "pass": bool(np.array_equal(out, drawn)),
            }
            draws_passed += n_passed
        head64.eval()
        with torch.no_grad():
            ev = head64(h64).cpu().numpy()
            ev_keep = head64(h64, keep=keep_dev).cpu().numpy()
        C["F6c_no_draw_with_a_passed_mask"] = {
            "value": draws_passed,
            "pass": draws_passed == 0,
        }
        C["F6c_passed_mask_ignored_in_eval_bit_equal"] = {
            "value": bool(np.array_equal(ev, ev_keep)),
            "pass": bool(np.array_equal(ev, ev_keep)),
        }
    else:
        C["F6c_keep_argument"] = {
            "info": "absent: this kas_v2.py's KASHead.forward takes no keep"
        }

    # D1 gradients vs autograd of the README equations
    targets = torch.tensor([(7 * n + 3) % V for n in range(z["h"].shape[0])])
    ref_t = {n: torch.from_numpy(z[n]).clone().requires_grad_(True) for n in PARAMS}
    for mode in ("eval", "train"):
        h_ref = torch.from_numpy(z["h"]).clone().requires_grad_(True)
        for t in ref_t.values():
            t.grad = None
        ref_logits = contract_logits(
            h_ref,
            torch.from_numpy(z["M_pos"]),
            torch.from_numpy(z["lengths"]),
            *(ref_t[n] for n in PARAMS),
            keep=keep_t if mode == "train" else None,
        )
        F.cross_entropy(ref_logits, targets).backward()
        ref_g = {n: ref_t[n].grad.numpy().copy() for n in PARAMS}
        ref_g["h"] = h_ref.grad.numpy().copy()
        for dtype, tag in ((torch.float64, "float64"), (torch.float32, "float32")):
            head = make_head(ctx, dtype)
            head.train(mode == "train")
            h = (
                torch.from_numpy(z["h"])
                .to(device=dev, dtype=dtype)
                .requires_grad_(True)
            )
            if mode == "train":
                with FixedKeep(keep_np):
                    out = head(h)
            else:
                out = head(h)
            F.cross_entropy(out, targets.to(dev)).backward()
            grads = {
                n: getattr(head, n).grad.detach().cpu().double().numpy() for n in PARAMS
            }
            grads["h"] = h.grad.detach().cpu().double().numpy()
            worst = {n: rel_tensor_max(grads[n], ref_g[n]) for n in grads}
            C[f"D1_gradients_{mode}_{tag}"] = {
                "value": worst,
                "limit": GRAD_TOL[tag],
                "pass": bool(max(worst.values()) <= GRAD_TOL[tag]),
            }

    # P parameters and the shape rule
    rep["parameters"] = {
        n: {
            "shape": list(p.shape),
            "shape_rule_group": "muon" if p.ndim == 2 else "adamw",
        }
        for n, p in head64.named_parameters()
    }
    rep["state_dict_keys"] = sorted(head64.state_dict().keys())

    # T1-T3 the full p1536 table
    if table:
        with np.load(ctx.lab / TABLE, allow_pickle=False) as tz:
            tbytes, tlens, ttok = (
                tz["bytes"],
                tz["lengths"].astype(np.int64),
                str(tz["tokenizer_sha256"]),
            )
        rows_t, lens_t = ctx.t6.load_kas_table(131072)
        same = np.array_equal(rows_t.numpy(), tbytes) and np.array_equal(
            lens_t.numpy(), tlens
        )
        C["T1_load_kas_table_equals_raw_table"] = {
            "value": {
                "rows": int(len(lens_t)),
                "table_file_sha256": sha256_file(ctx.lab / TABLE),
                "tokenizer_sha256": ttok,
            },
            "pass": bool(same and ttok == meta["tokenizer_sha256"]),
        }
        h32, hbf = hashlib.sha256(), hashlib.sha256()
        for lo in range(0, len(lens_t), 4096):
            K32 = (
                ctx.codec.codes(rows_t[lo : lo + 4096], lens_t[lo : lo + 4096])
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            h32.update(np.ascontiguousarray(K32).tobytes())
            hbf.update(np.ascontiguousarray(ctx.checker.bf16_bits(K32)).tobytes())
        C["T2_codes_fp32_sha256_matches"] = {
            "value": h32.hexdigest(),
            "pass": h32.hexdigest() == meta["p1536_codes_fp32_sha256"],
        }
        C["T2_codes_bf16_sha256_matches"] = {
            "value": hbf.hexdigest(),
            "pass": hbf.hexdigest() == meta["p1536_codes_bf16_sha256"],
        }

        Vt = len(lens_t)
        plain = {
            "beta": np.ones(33),
            "unigram": np.zeros(Vt),
            "tok_u": np.zeros((Vt, 64)),
        }
        full64 = make_head(ctx, torch.float64, rows_t, lens_t, plain).eval()
        full32 = make_head(ctx, torch.float32, rows_t, lens_t, plain).eval()
        with torch.no_grad():
            s64 = full64(h64).cpu().numpy()
            s32 = full32(h64.float()).cpu().numpy().astype(np.float64)
        S = (z["h"] @ z["W_out"]).reshape(len(z["h"]), 64, 32)
        worst64, worst32 = 0.0, 0.0
        for lo in range(0, Vt, 4096):
            hi = min(lo + 4096, Vt)
            byte_rows = [tbytes[i, : tlens[i]].tobytes() for i in range(lo, hi)]
            ref = np.einsum(
                "vcp,ncp->nv", ctx.checker.reference_positions(G, byte_rows), S
            )
            worst64 = max(worst64, float(np.abs(s64[:, lo:hi] - ref).max()))
            worst32 = max(worst32, rel_row_max(s32[:, lo:hi], ref))
        record("T3_head_byte_path_all_ids_float64_abs", worst64, tol64)
        record("T3_head_byte_path_all_ids_float32_rel_to_row_max", worst32, tol32)

    # P0 the pinned hash. A mismatch does not mean the head is wrong; it means results/ was made from another
    # version of kas_v2.py, so the run ends STALE (exit 2) unless a check fails.
    sha = rep["provenance"]["team6_kas_v2_py_sha256_lf"]
    stale = sha != PINNED_TEAM6_SHA256
    p0 = {
        "value": sha,
        "pinned": PINNED_TEAM6_SHA256,
        "stale": stale,
        "info": "kas_v2.py is not the pinned file, so results/ is stale: rerun and update the pin (README)"
        if stale
        else "kas_v2.py is the pinned file",
    }
    checks_pass = all(v["pass"] for v in C.values() if "pass" in v)
    # Label every row with what it is compared with, first in each entry
    checks = {"P0_team6_kas_v2_py_matches_pinned": p0, **C}
    rep["checks"] = {
        name: {"reference": reference_of(name), **v} for name, v in checks.items()
    }

    rep["status"] = "FAIL" if not checks_pass else "STALE" if stale else "PASS"
    rep["pass"] = rep["status"] == "PASS"
    rep["seconds"] = round(time.time() - t0, 1)
    return rep


def summary_lines(rep: dict) -> list[str]:
    lines = []
    for name, v in rep["checks"].items():
        val = v["value"]
        if "stale" in v:
            status = "STALE" if v["stale"] else "PASS"
            shown = (
                f"{val[:12]}... (pinned {v['pinned'][:12]}...)" if v["stale"] else ""
            )
        elif "pass" not in v:
            status, shown = "INFO", json.dumps(val)
        else:
            status = "PASS" if v["pass"] else "FAIL"
            if isinstance(val, dict) and all(
                isinstance(x, float) for x in val.values()
            ):
                shown = f"{max(val.values()):.3g}"
            else:
                shown = f"{val:.3g}" if isinstance(val, float) else ""
        tag = "  [derived]" if v.get("reference", "").startswith("derived") else ""
        lines.append(f"{status}  {name}  {shown}{tag}".rstrip())
    status = rep["status"]
    if status == "FAIL" and rep["checks"]["P0_team6_kas_v2_py_matches_pinned"]["stale"]:
        status += " (and STALE: kas_v2.py is not the pinned file)"
    lines.append(
        f"OVERALL {status} ({rep['seconds']} s, device {rep['environment']['device']})"
    )
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--lab",
        type=Path,
        default=REPO,
        help="directory that holds teams/ (default: this repository)",
    )
    ap.add_argument(
        "--lab-commit",
        default="",
        help="commit of the lab files (default: git HEAD of --lab)",
    )
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument(
        "--table", action="store_true", help="also run T1-T3 on the full p1536 table"
    )
    ap.add_argument("--out", type=Path, default=None, help="write the JSON report here")
    a = ap.parse_args(argv)
    rep = run(a.lab, a.device, a.table, a.lab_commit)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(
            json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n"
        )
    print("\n".join(summary_lines(rep)))
    return EXIT_CODES[rep["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
