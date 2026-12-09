"""V3-PT-002 on one 24 GB GPU: adapter config from the final assets, model construction at the padded width, the checkpoint probe, byte decode
and the native valid-vocabulary restriction. Random-init fixture model (see build_run_folder.py); real dictionary, encoder and byte table."""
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
sys.path[:0] = [str(REPO / "teams/10-post-training/rl-loop"), str(REPO / "teams/10-post-training/capstone"), str(REPO / "teams/10-post-training/sft")]
import make_adapter_config as mac  # noqa: E402
import team5_adapter as ta  # noqa: E402

TEAM10 = REPO / "teams/10-post-training"
DICT = HOME / "e2e/work/out/top1m/top1m-v5p-top1m-indic3-forced6-2026-12-06"
ENC = HOME / "e2e/work/supertok_enc"
NATIVE = {"dictionary_dir": str(DICT), "encoder": str(ENC), "dictionary_sha256": json.loads((DICT / "MANIFEST.json").read_text())["dictionary_sha256"],
          "encoder_sha256": hashlib.sha256(ENC.read_bytes()).hexdigest(), "valid_vocab_size": 1287967, "threads": 2}
(W / "native.yaml").write_text(yaml.safe_dump(NATIVE))
run, tok, table, dups = W / "run", W / "tokenizer.json", HOME / "e2e/work/out/bt", W / "duplicate_rows.tsv"
out = {}


def stamp(name, t0, **kv):
    out[name] = {"seconds": round(time.time() - t0, 2), **kv}
    print(json.dumps({name: out[name]}), flush=True)


ids = [5, 6, 7, 8, 9, 10, 4000, 131100, 640000, 1287966]
t0 = time.time()
cfg0 = mac.write_config(W / "adapter_rehearsal.yaml", REPO, run, tok, table, TEAM10, "g10_rehearsal", False, source_commit="a" * 40,
                        probe={"ids": ids}, native=NATIVE, duplicate_rows=dups, pos_dim=32)
cfgd = yaml.safe_load(cfg0.read_text())
assert cfgd["ke2"]["vocab_size"] == 1287967 and cfgd["native"]["valid_vocab_size"] == 1287967
stamp("config_written_from_final_assets", t0, ke2_vocab=cfgd["ke2"]["vocab_size"], pos_dim=cfgd["ke2"]["pos_dim"], native_valid=cfgd["native"]["valid_vocab_size"])

t0 = time.time()
res = ta.build(cfgd, device="cuda")
nll = res.manifest["probe"]["mean_nll"]
stamp("rehearsal_build_and_probe_value", t0, mean_nll=nll, status=res.status)

(W / "probe.json").write_text(json.dumps({"ids": ids, "expected_mean_nll": nll, "atol": 1e-3}))
t0 = time.time()
cfg1 = mac.write_config(W / "adapter.yaml", REPO, run, tok, table, TEAM10, "g5_delivery", False, source_commit="a" * 40,
                        probe=mac.load_probe(W / "probe.json"), native=NATIVE, duplicate_rows=dups, pos_dim=32)
policy, codec = ta.build_policy_and_codec(yaml.safe_load(cfg1.read_text()), device="cuda", allow_fixture=False)
man = codec.adapter_result.manifest
bundle = codec.adapter_result.bundle
stamp("delivery_load_and_probe_verified", t0, status=codec.adapter_result.status, origin=man["origin"], probe_verified_against=man["probe"].get("verified_against"),
      head_out=int(bundle.model.head.out_features), valid_vocab=bundle.valid_vocab,
      params=sum(p.numel() for p in bundle.model.parameters()), gpu_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3))

# byte decode: text -> native ids -> exact bytes from the KE2 table -> the same text
texts = ["नमस्ते दुनिया! 12 + 30 = 42.", "def f(x):\n    return x * 2\n", "હું ગુજરાતી બોલું છું.", "Hello, world. <EMAIL> wrote to <NAME>."]
proto = bundle.native
rows = []
for t in texts:
    ids_t = proto.encode(t)
    back = bundle.completion_bytes(ids_t).decode("utf-8")
    rows.append({"chars": len(t), "ids": len(ids_t), "equal": back == t})
    assert back == t, (t, back)
out["byte_decode"] = rows
print(json.dumps({"byte_decode": rows}), flush=True)

# valid-vocabulary restriction: a padded-only column larger than every valid logit must lose
logits = torch.zeros(2, 3, 1288064, device="cuda")
logits[..., 1287967 + 10] = 100.0      # padded-only column
cut = bundle.native.restrict(logits)
am = cut.argmax(-1)
assert bool((am < 1287967).all()) and bool(torch.isinf(cut[..., 1287967:]).all())
out["restrict"] = {"padded_only_columns": 1288064 - 1287967, "argmax_stays_valid": True}
print(json.dumps({"restrict": out["restrict"]}), flush=True)

# wrong valid sizes are refused before anything is sampled
bad = []
for v in (1287966, 1287968, 1288064):
    n2 = dict(NATIVE, valid_vocab_size=v)
    try:
        mac.write_config(W / "bad.yaml", REPO, run, tok, table, TEAM10, "g5_delivery", False, source_commit="a" * 40, probe=mac.load_probe(W / "probe.json"),
                         native=n2, duplicate_rows=dups, pos_dim=32)
        bad.append({"valid": v, "refused": False})
    except ValueError as e:
        bad.append({"valid": v, "refused": True, "by": "write_config"})
out["wrong_valid_sizes"] = bad
print(json.dumps({"wrong_valid_sizes": bad}), flush=True)
(W / "checks1.json").write_text(json.dumps(out, indent=1))
