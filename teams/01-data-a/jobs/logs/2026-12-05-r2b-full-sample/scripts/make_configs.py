r"""Write the configs of the R2b full-sample runs: global_dedup.py and global_dedup_sharded.py, 32x4 and 21x6.

pack_order, licence_usable and default_licence_usable are copied from the committed R2b config
(jobs/2026-12-05-r2b-global-dedup-sharded/global_dedup_sharded.json), so both jobs apply the same dedup.py rules.
inputs is "" for global_dedup.py: R2b never reads text, so the two jobs see the same data (text/code pairs are counted
as unresolved in both summaries).

    python -I make_configs.py --repo <era-v5-lab> --base out/r2b-full --workers 8

Writes <base>/cfg/<run>.json for every run below; outputs go to <base>/runs/<run>.
"""
import argparse
import json
from pathlib import Path

COMMITTED = "teams/01-data-a/jobs/2026-12-05-r2b-global-dedup-sharded/global_dedup_sharded.json"
BANDS = {"32x4": {"bands": 32, "rows_per_band": None}, "21x6": {"bands": 21, "rows_per_band": 6}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--base", required=True, help="run folder, relative to the repository root (inside out/)")
    ap.add_argument("--workers", type=int, default=8, help="workers of the one parallel R2b run")
    ap.add_argument("--any-packs", action="store_true", help="do not require all 38 packs (a dry run on a few parts)")
    a = ap.parse_args()
    repo = Path(a.repo).resolve()
    base = json.loads((repo / COMMITTED).read_text(encoding="utf-8"))
    common = {"splits": ["train", "heldout"], "pack_order": base["pack_order"], "licence_usable": base["licence_usable"],
              "default_licence_usable": base["default_licence_usable"],
              "expected_packs": [] if a.any_packs else base["pack_order"]}
    store = f"{a.base}/store"
    runs = {}
    for b, bands in BANDS.items():
        runs[f"gd_{b}"] = ("global_dedup.py", {"store": store, "queue": f"{store}/queue_one_lane.jsonl",
                                               "inputs": "", **bands})
        runs[f"r2b_one_lane_{b}"] = ("global_dedup_sharded.py", {"store": store, "queue": f"{store}/queue_one_lane.jsonl",
                                                                  "workers": 1, **bands})
        runs[f"r2b_lanes_{b}"] = ("global_dedup_sharded.py", {"store": store, "queue": f"{store}/queue_lanes.jsonl",
                                                               "workers": 1, **bands})
    runs[f"r2b_lanes_21x6_w{a.workers}"] = ("global_dedup_sharded.py", {"store": store, "queue": f"{store}/queue_lanes.jsonl",
                                                                         "workers": a.workers, **BANDS["21x6"]})
    cfg_dir = repo / a.base / "cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for name, (script, over) in runs.items():
        cfg = {"_comment": f"R2b full-sample run {name} ({script})", **over, **common, "out": f"{a.base}/runs/{name}"}
        (cfg_dir / f"{name}.json").write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
        print(f"{name}\t{script}")


if __name__ == "__main__":
    main()
