"""Is the Hugging Face ERNIE export the base the heads are trained on? Checks the export against G5's own model.

    python -I check_base.py --state model.safetensors --spec manifest.json --export DIR --data DIR/data.npz --out FILE

The heads read the final-normed hidden state h_t, and test A1 (export_hf.py --verify) compares logits only, so this adds
H1: max |h_export - G5.hidden()| on the same ids. G5 here is `LanguageModel` from teams/05-architecture/harness/week2 with
the checkpoint's weights (model.safetensors made by export_dryrun2_checkpoint.py, whose G5 model hash is checked there).
Both models run in float32 on the CPU; the export keeps the router bias (selection only) and the head bias (lm_head.bias).

Ids: random ids over the whole vocabulary (as A1), real held-out rows (BOS + English text, no padding), and one padded
row: G5 with its `valid` mask against the export without a mask, on the real positions (causal, so right padding must
not matter).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "teams/05-architecture/harness"))
sys.path.insert(0, str(REPO / "teams/12-quantization/scripts"))


def load_g5(state_path, spec_path):
    import export_hf as ex
    from safetensors.torch import load_file
    from week2.model import LanguageModel
    state = load_file(state_path)
    spec = ex.resolve_spec(state, ex.load_spec(Path(spec_path)))
    ref = LanguageModel(dict(spec, mtp="mtp_head.weight" in state), state["embedding.rows"].numpy(),
                        state["embedding.lengths"].numpy()).eval()
    ex.load_reference(ref, state)
    return ref, state, spec


def compare(ref, hf, ids, valid=None, real=None):
    """max |logits| and |hidden| differences and top-1 agreement over the real positions (a bool mask [B, T])."""
    valid = torch.ones_like(ids, dtype=torch.bool) if valid is None else valid
    real = valid if real is None else real
    with torch.no_grad():
        h_ref = ref.hidden(ids, valid)
        lg_ref = ref.head(h_ref)
        out = hf.model(input_ids=ids).last_hidden_state
        lg_hf = hf.lm_head(out)
    dh = (h_ref - out).abs().max(-1).values[real].max().item()
    dl = (lg_ref - lg_hf).abs().max(-1).values[real].max().item()
    top2 = lg_ref.topk(2, -1).values
    flat = ((top2[..., 0] - top2[..., 1]) <= 2e-3)          # a near-tie may flip within the tolerance
    same = ((lg_ref.argmax(-1) == lg_hf.argmax(-1)) | flat)[real]
    return {"max_abs_hidden_diff": dh, "max_abs_logit_diff": dl, "positions": int(real.sum()),
            "same_top1_or_tie": int(same.sum()), "hidden_scale_max_abs": h_ref[real].abs().max().item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True); ap.add_argument("--spec", required=True)
    ap.add_argument("--export", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--tol", type=float, default=1e-3)
    a = ap.parse_args()
    import transformers
    from transformers import AutoModelForCausalLM
    ref, state, spec = load_g5(a.state, a.spec)
    hf = AutoModelForCausalLM.from_pretrained(a.export, dtype=torch.float32).eval()
    assert hf.lm_head.bias is not None, "the export has no lm_head.bias"
    d = np.load(a.data)
    res = {"transformers": transformers.__version__, "torch": torch.__version__,
           "lm_head_bias_max_abs": hf.lm_head.bias.abs().max().item(),
           "router_bias_max_abs": max(l.mlp.moe_statics.e_score_correction_bias.abs().max().item() for l in hf.model.layers),
           "tolerance": a.tol}
    g = torch.Generator().manual_seed(0)
    rnd = torch.randint(0, spec["vocab_size"], (4, 64), generator=g)
    res["H1_random_ids"] = compare(ref, hf, rnd)
    rows, lens = d["held"], d["held_len"]
    full = [i for i in range(len(rows)) if lens[i] >= 512][:4]
    ids = torch.from_numpy(rows[full].astype(np.int64))[:, :512]
    assert (ids[:, 0] == 130725).all()
    res["H1_heldout_rows_512"] = compare(ref, hf, ids)
    # one padded row: real part, then <|pad|>
    i = next(i for i in range(len(d["held"])) if 64 < d["held_len"][i] < d["held"].shape[1] - 64)
    n = int(d["held_len"][i])
    row = torch.from_numpy(d["held"][i:i + 1].astype(np.int64))
    valid = torch.zeros_like(row, dtype=torch.bool)
    valid[0, :n] = True
    res["H1_padded_row"] = dict(compare(ref, hf, row, valid=valid), real_length=n)
    res["passed"] = all(res[k]["max_abs_logit_diff"] <= a.tol and res[k]["max_abs_hidden_diff"] <= a.tol
                        and res[k]["same_top1_or_tie"] == res[k]["positions"]
                        for k in ("H1_random_ids", "H1_heldout_rows_512", "H1_padded_row"))
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
