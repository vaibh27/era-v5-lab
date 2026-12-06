"""After `mtp_heads_dryrun2.py package`: record the sha256 of the code and of the base files in results/base_info.json and in
every card, then rewrite the weights folder's SHA256SUMS (and its copy results/weights_SHA256SUMS). The heads'
.safetensors are not touched (their sha256 must not change).

    python -I add_provenance.py --heads DIR [--base-info results/base_info.json] [--sums-copy results/weights_SHA256SUMS]
"""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTE = ("sha256 of the adapter and of #1076's mtp_heads.py in the repository folder when these cards were finalised (the "
        "adapter was edited once after the logs in results/ were written; see the README); base_model_safetensors is G5's "
        "model.safetensors made from checkpoint.pt (model hash 8d1600b2...), the exports are the Hugging Face ERNIE folders "
        "the heads were trained and evaluated on")


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", required=True)
    ap.add_argument("--base-info", default=str(HERE / "results/base_info.json"))
    ap.add_argument("--sums-copy", default=str(HERE / "results/weights_SHA256SUMS"))
    a = ap.parse_args()
    info_path, d = Path(a.base_info), Path(a.heads)
    info = json.loads(info_path.read_text())
    info["provenance"] = {
        "adapter_mtp_heads_dryrun2_py_sha256": sha256(HERE / "mtp_heads_dryrun2.py"),
        "mtp_heads_py_1076_sha256": sha256(HERE.parent / "mtp_heads/mtp_heads.py"),
        "base_model_safetensors_sha256": info["g5_model_safetensors_sha256"],
        "base_export_fp32_model_safetensors_sha256": info["export_fp32_sha256"],
        "base_export_bf16_model_safetensors_sha256": info["export_bf16_sha256"],
        "note": NOTE,
    }
    info_path.write_text(json.dumps(info, indent=1))
    for c in sorted(d.glob("*.card.json")):
        card = json.loads(c.read_text())
        card["base"], card["provenance"] = info, info["provenance"]
        c.write_text(json.dumps(card, indent=1))
    lines = [f"{sha256(p)}  {p.name}" for p in sorted(d.iterdir()) if p.name != "SHA256SUMS"]
    (d / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    Path(a.sums_copy).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
