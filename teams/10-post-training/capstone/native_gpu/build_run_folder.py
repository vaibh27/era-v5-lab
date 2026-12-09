"""Build a SMALL randomly initialised G5 run folder at the final padded head width (1,288,064; valid 1,287,967), the adapter's way:
manifest.json, summary.json, checkpoint.pt (what Team 5's train_week2.py writes; the weights are random, nothing is trained), and the
adapter configs. The manifest is labelled AGREED_BASELINE_RUN / smoke false, as the delivery test of rl_job_v1 does, because origin g5_delivery
is what the native route requires: this is a FIXTURE with a delivery label, never a trained checkpoint.

    python build_run_folder.py --out DIR [--n-embd 128 --n-layer 2 ...]
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
import yaml

HOME = Path.home()
REPO = HOME / "gpu_native"
W = HOME / "gpu_work"
sys.path[:0] = [str(REPO / "teams/10-post-training/rl-loop"), str(REPO / "teams/10-post-training/capstone")]
import make_adapter_config as mac  # noqa: E402
import team5_adapter as ta  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--n-embd", type=int, default=128)
ap.add_argument("--n-layer", type=int, default=2)
ap.add_argument("--n-head", type=int, default=4)
ap.add_argument("--n-kv-head", type=int, default=2)
ap.add_argument("--experts", type=int, default=4)
ap.add_argument("--block-size", type=int, default=512)
ap.add_argument("--head-width", type=int, default=1288064)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

TOK, TABLE, DUPS = W / "tokenizer.json", HOME / "e2e/work/out/bt", W / "duplicate_rows.tsv"
POS = 32
team5 = REPO / "teams/05-architecture"
files = {f"harness/week2/{p.name}": mac.sha(p) for p in sorted((team5 / "harness" / "week2").glob("*.py"))}
files["harness/train_week2.py"] = mac.sha(team5 / "harness" / "train_week2.py")
g5cfg = {"root": str(REPO), "pin": "file_hashes", "commit": None, "source_commit": "a" * 40, "files_sha256": files}
g5src = ta._load_g5(g5cfg, Path("/"))
cfg = ta._resolve(g5src, {"arm": "configs/arms/t1.yaml", "resolution": "configs/small/smoke_resolution.yaml"}, "fixture", None)
m = cfg["model"]
m.update(vocab_size=a.head_width, block_size=a.block_size, n_layer=a.n_layer, n_head=a.n_head, n_kv_head=a.n_kv_head, n_embd=a.n_embd, ke_max_pos=POS)
m["moe"].update(num_experts=a.experts, top_k=2, num_shared=0)
errors = g5src["mods"]["week2.config"].validate(cfg)
assert not errors, errors

art = g5src["mods"]["week2.artifacts"].Artifacts(TOK, TABLE, expected_tokenizer_sha=mac.sha(TOK), expected_vocab=1287967, duplicate_rows=DUPS, pos_dim=POS)
t0 = time.time()
torch.manual_seed(a.seed)
model = g5src["mods"]["week2.model"].LanguageModel(m, art.bytes, art.lengths)
n_params = sum(p.numel() for p in model.parameters())
print(json.dumps({"model_constructed": True, "head_out_features": model.head.out_features, "table_rows": int(len(art.lengths)),
                  "params": n_params, "seconds": round(time.time() - t0, 2)}), flush=True)
assert model.head.out_features == a.head_width and len(art.lengths) == 1287967
sd = model.state_dict()
identity_hash = hashlib.sha256(json.dumps({"config": cfg, "table": art.table_content_sha, "seed": a.seed}, sort_keys=True, default=str).encode()).hexdigest()
a.out.mkdir(parents=True, exist_ok=True)
obj = {"model": {k: v.detach().cpu() for k, v in sd.items()}, "step": 0, "identity_sha256": identity_hash}
torch.save(obj, a.out / "checkpoint.pt")
sources = {"train_week2.py": files["harness/train_week2.py"], "model.py": files["harness/week2/model.py"],
           "config.py": files["harness/week2/config.py"], "artifacts.py": files["harness/week2/artifacts.py"]}
manifest = {"identity_sha256": identity_hash, "status": "AGREED_BASELINE_RUN", "smoke": False, "config": cfg, "sources": sources,
            "artifacts": {"tokenizer_sha256": mac.sha(TOK), "table_content_sha256": art.table_content_sha},
            "fixture_note": "random-init stand-in with a delivery label; not a trained checkpoint"}
(a.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
(a.out / "summary.json").write_text(json.dumps({"status": "FIXTURE_RANDOM_INIT", "steps": 0, "final_model_sha256": g5src["mods"]["train_week2"].model_hash(model)}, indent=2), encoding="utf8")
print(json.dumps({"run_folder": str(a.out), "identity_sha256": identity_hash, "params": n_params}), flush=True)
