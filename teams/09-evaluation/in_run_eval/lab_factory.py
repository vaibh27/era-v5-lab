"""--factory for in_run_eval.py: the dry run 2 checkpoint (Team 5's week2 LanguageModel) as a metric_v1 score_fn.

eval_hooks.model_score_fn needs the V5 production model, which is not available outside TSAI. This adapter loads Team 5's lab model
with val_bpb.py's own loader (#1051, rule switch #1379), checks the weights hash when WEIGHTS_SHA256 is given, and scores the way
Team 5's evaluate() does: model.hidden over the valid positions, the head in chunks of EVAL_HEAD_TOKENS, cross entropy in fp32,
bf16 autocast on CUDA (float32 on CPU). Returns nats per position [n, L], 0 where not valid.

Inputs from the environment: MODEL_CONFIG (the run's manifest.json), TOKENIZER (frozen p1536 tokenizer.json),
WEIGHTS_SHA256 (optional). The checkpoint "random-init" builds the model untrained (CPU check).
Another dictionary (optional; unset = p1536 and its table in this repo, as before): TOKENIZER_SHA256 (its tokenizer.json's
sha256), BYTE_TABLE (Team 4's .npz or a plain byte table folder, the final dictionary, #1510), and with a folder
DUPLICATE_ROWS (its duplicate_rows.tsv) and POS_DIM (the model's ke_max_pos), read by Team 5's Artifacts (#1528).
Use:  python teams/09-evaluation/in_run_eval/in_run_eval.py ... --factory lab_factory:score_fn_for
"""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "teams" / "09-evaluation" / "val_bpb"))
import val_bpb as V  # noqa: E402


def score_fn_for(checkpoint, device):
    import torch

    t5 = V.Team5(REPO)
    from week2.evaluation import EVAL_HEAD_TOKENS, token_nll

    m = V.load_model_config(Path(os.environ["MODEL_CONFIG"]))
    random_init = str(checkpoint) == "random-init"
    env = os.environ.get
    a = SimpleNamespace(tokenizer=Path(env("TOKENIZER", "")),
                        byte_table=Path(env("BYTE_TABLE")) if env("BYTE_TABLE") else REPO / V.BYTE_TABLE,
                        duplicate_rows=Path(env("DUPLICATE_ROWS")) if env("DUPLICATE_ROWS") else None,
                        pos_dim=int(env("POS_DIM")) if env("POS_DIM") else None,
                        tokenizer_sha256=env("TOKENIZER_SHA256") or V.P1536_SHA256, random_init=random_init,
                        checkpoint=None if random_init else Path(checkpoint), repo=REPO,
                        weights_sha256=os.environ.get("WEIGHTS_SHA256") or None, device=device)
    art = V.load_artifacts(t5, a, m)
    if a.byte_table.is_dir() and art.pos_dim != m.get("ke_max_pos"):
        raise SystemExit(f"POS_DIM {art.pos_dim} differs from the model config's ke_max_pos {m.get('ke_max_pos')}")
    model, weights = V.build_model(t5, m, art, a)
    amp, precision = V.autocast_for(device)
    print(f"lab_factory: block_size {m['block_size']}, {precision}, {weights}", file=sys.stderr)

    @torch.no_grad()
    def score(inp, tgt, valid):
        keep = np.asarray(valid, dtype=bool)
        x = torch.as_tensor(np.asarray(inp), dtype=torch.long, device=device)
        y = torch.as_tensor(np.asarray(tgt), dtype=torch.long, device=device)
        v = torch.as_tensor(keep, device=device)
        with amp():
            h = model.hidden(x, v)[v]
            t = y[v]
            nll = torch.cat([token_nll(model.head(hh), tt)
                             for hh, tt in zip(h.split(EVAL_HEAD_TOKENS), t.split(EVAL_HEAD_TOKENS))])
        out = np.zeros(keep.shape, dtype=np.float64)
        out[keep] = nll.double().cpu().numpy()
        return out

    return score
