"""Pinned public inputs, splits, leak checks and gates for the rehearsal (prereg 5.3, gates G0-1 to G0-5).

    G10_SURROGATE_PROFILE is set from --model (qwen -> qwen3, smollm2 -> smollm2) before any G10 module is imported.
    python prep_public.py --work W --model qwen|smollm2

Writes W/prep/: sft_{train,dev,test}.tok.jsonl, sft_test_gen.tok.jsonl (test rows with prompt_len <= 384),
gsm_tasks.jsonl, gsm_train_ids.txt, gsm_heldout_ids.txt (128), manifest.json (counts, hashes, gates). Stops with
STOP_TOKENIZER, STOP_LEAK or STOP_PARITY. Rows stay on the machine that runs this; nothing is printed but numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reh_common as C  # noqa: E402  (not "common": that name is Team 7's package)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def l1_overlaps(splits: dict[str, set]) -> list[str]:
    """L1: names of split pairs that share an id (empty when pairwise disjoint)."""
    names = sorted(splits)
    return [f"{a}&{b}" for i, a in enumerate(names) for b in names[i + 1:] if splits[a] & splits[b]]


def l2_near_dup(instr_by_id: dict[str, str], held_ids: set[str]) -> set[str]:
    """L2: non-held rows whose normalised instruction equals the instruction of a dev or test row (dropped from train)."""
    held = {norm(instr_by_id[i]) for i in held_ids}
    return {i for i, s in instr_by_id.items() if i not in held_ids and norm(s) in held}


def download(work: Path, key: str) -> dict:
    from huggingface_hub import hf_hub_download, snapshot_download  # noqa: PLC0415

    src = work / "src"
    repo, rev, _ = C.PINS[key]
    model = Path(snapshot_download(repo, revision=rev, local_dir=src / "model",
                                   allow_patterns=["*.json", "*.safetensors", "*.txt"]))
    dolly = Path(hf_hub_download(C.PINS["dolly"][0], "databricks-dolly-15k.jsonl", revision=C.PINS["dolly"][1],
                                 repo_type="dataset", local_dir=src / "dolly"))
    gsm = Path(hf_hub_download(C.PINS["gsm"][0], "data/train-00000-of-00001.parquet", revision=C.PINS["gsm"][1],
                               repo_type="dataset", local_dir=src / "gsm"))
    return {"model": model, "dolly": dolly, "gsm_train": gsm}


def gates_model(model_dir: Path, retok) -> dict:
    """G0-1 tokenizer, G0-2 weights, G0-3 marker rows in the base embedding, G0-4 decoding config."""
    import torch  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415
    from tokenizers import Tokenizer  # noqa: PLC0415

    tok_sha = C.sha256_file(model_dir / "tokenizer.json")
    want = retok.SURROGATE["tokenizer_sha256"]
    g01 = {"tokenizer_sha256": tok_sha, "profile": retok.PROFILE, "profile_sha256": want, "equal": tok_sha == want}
    try:
        retok.check_tokenizer(Tokenizer.from_file(str(model_dir / "tokenizer.json")))
        g01["check_tokenizer"] = "pass"
    except RuntimeError as exc:
        raise SystemExit(f"STOP_TOKENIZER: {exc}") from exc
    files = sorted(model_dir.glob("*.safetensors"))
    g02 = {"files": {f.name: C.sha256_file(f) for f in files}}
    emb = None
    for f in files:
        with safe_open(str(f), "pt") as sf:
            for k in sf.keys():
                if k.endswith("embed_tokens.weight"):
                    emb = sf.get_tensor(k).float()
    norms = emb.norm(dim=1)
    first = min(sid for _, sid in retok.MARKER_MAP.values())
    ids = list(range(first, first + 7))
    ordinary = torch.ones(norms.numel(), dtype=torch.bool)
    ordinary[[i for i in retok.SPECIAL_IDS if i < norms.numel()]] = False
    g03 = {"ids": ids, "norms": [round(float(norms[i]), 4) for i in ids],
           "p01_all_rows": round(float(torch.quantile(norms[ordinary], 0.01)), 4),
           "p50_all_rows": round(float(torch.quantile(norms[ordinary], 0.50)), 4),
           "note": "norm below the 1st percentile of ordinary rows suggests an untrained row"}
    gc_path = model_dir / "generation_config.json"
    gc = json.loads(gc_path.read_text()) if gc_path.exists() else {}
    non_neutral = {k: gc[k] for k in ("repetition_penalty", "no_repeat_ngram_size", "top_p", "top_k", "temperature",
                                      "do_sample") if k in gc}
    neutralise = (gc.get("repetition_penalty", 1.0) not in (1, 1.0)) or int(gc.get("no_repeat_ngram_size", 0) or 0) > 0
    g04 = {"generation_config": gc, "decoding_keys": non_neutral, "neutralise_for_eval": neutralise}
    return {"G0-1": g01, "G0-2": g02, "G0-3": g03, "G0-4": g04}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--model", choices=sorted(C.PROFILE_OF), required=True)
    args = ap.parse_args(argv)
    os.environ["G10_SURROGATE_PROFILE"] = C.PROFILE_OF[args.model]
    st = C.stage()
    retok = C.load_module("g10_bench_retok", C.TEAM / "sft" / "bench" / "retok.py")
    render = C.load_module("g10_render_reh", C.TEAM / "chat-format" / "render.py")
    bg = C.load_module("g10_build_gsm", C.TEAM / "rl-data" / "build_gsm.py")
    sd = args.work / "prep"
    sd.mkdir(parents=True, exist_ok=True)
    log = sd / "prep.log"
    t0 = time.time()
    src = download(args.work, args.model)
    gates = gates_model(src["model"], retok)
    env = {"G10_SURROGATE_PROFILE": C.PROFILE_OF[args.model]}

    # RL pool (surrogate mechanics only: the licence table excludes this set from capstone RL training)
    import pyarrow.parquet as pq  # noqa: PLC0415
    recs, skipped = bg.build(pq.read_table(src["gsm_train"], columns=["messages", "ground_truth"]).to_pylist())
    flagged_gsm = st.decontam([{"id": r["id"], "text": r["problem"]} for r in recs], sd / "dc_gsm.jsonl", log)
    recs = bg.drop_excluded(recs, flagged_gsm)
    rl_train, rl_held = bg.split(recs, C.GSM_HELDOUT)
    rl_eval = rl_held[:C.GSM_EVAL]
    if l1_overlaps({"train": set(rl_train), "heldout": set(rl_held)}):
        raise SystemExit("STOP_LEAK: L1 GSM train and held-out ids overlap")
    (sd / "gsm_tasks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    (sd / "gsm_train_ids.txt").write_text("".join(i + "\n" for i in rl_train))
    (sd / "gsm_heldout_ids.txt").write_text("".join(i + "\n" for i in rl_eval))

    # SFT rows: Dolly, Team 9 decontamination (L3), held-out v1 text check (L4), convert + retok at 1,024 tokens
    dolly = [json.loads(x) for x in src["dolly"].read_text(encoding="utf-8").splitlines() if x.strip()]
    docs = [{"id": f"dolly/{i}", "text": "\n\n".join(x for x in (r["instruction"], r["context"], r["response"]) if x)}
            for i, r in enumerate(dolly)]
    flagged_dolly = st.decontam(docs, sd / "dc_dolly.jsonl", log)
    held_dir = C.REPO / "teams" / "05-architecture" / "heldout_v1" / "data"
    src_text = (held_dir / "heldout_v1_sources.jsonl").read_text(encoding="utf-8").lower()
    held_docs = {norm(json.loads(x).get("text", "")) for x in (held_dir / "heldout_v1.jsonl").read_text(
        encoding="utf-8").splitlines() if x.strip()}
    held_blob = "\n".join(held_docs)
    l4_equal = {i for i, r in enumerate(dolly) if norm(r["response"]) in held_docs}
    l4_contained = {i for i, r in enumerate(dolly) if len(norm(r["response"])) >= 50 and norm(r["response"]) in held_blob}
    drop_idx = {int(x.split("/")[1]) for x in flagged_dolly} | l4_equal | l4_contained
    kept_rows = [r for i, r in enumerate(dolly) if i not in drop_idx]
    kept = sd / "dolly_kept.jsonl"
    kept.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept_rows), encoding="utf-8")
    instr_of_prompt = {}
    for r in kept_rows:  # the user message as sft/convert.py dolly() builds it -> the row's instruction
        prompt = f"{r['instruction']}\n\n{r['context']}".strip() if r.get("context") else r["instruction"]
        instr_of_prompt.setdefault(prompt, r["instruction"])
    conv, tokf = sd / "dolly.conv.jsonl", sd / "dolly.tok.jsonl"
    tokjson = str(src["model"] / "tokenizer.json")
    C.run(st.convert_cmd(kept, tokjson, conv), log, env=env)
    C.run([C.PY, str(C.TEAM / "sft" / "bench" / "retok.py"), "--tokenizer", tokjson, "--in", str(conv), "--out",
           str(tokf), "--max-tokens", str(C.MAX_TOKENS)], log, env=env)
    retok_line = [x for x in log.read_text().splitlines() if x.startswith("{") and "rows_out" in x][-1]
    retok_rec = json.loads(retok_line)
    rows = C.read_jsonl(tokf)
    if any(r.get("effort", C.EFFORT) != C.EFFORT for r in rows):
        raise SystemExit(f"a Dolly row has an effort tier other than {C.EFFORT}")
    ids = [r["id"] for r in rows]
    test_ids = st.hash_split(ids, C.DOLLY_TEST, C.TEST_SALT)
    rest = [i for i in ids if i not in test_ids]
    dev_ids = st.hash_split(rest, C.DOLLY_DEV, C.DEV_SALT)

    def instruction(r):
        user = next(m["content"] for m in render.parse(r["text"])["messages"] if m["role"] == "user")
        if user not in instr_of_prompt:
            raise SystemExit(f"STOP_LEAK: L2 cannot map row {r['id']} back to a Dolly instruction")
        return instr_of_prompt[user]

    l2_drop = l2_near_dup({r["id"]: instruction(r) for r in rows}, set(test_ids) | set(dev_ids))
    split_of = {i: ("test" if i in test_ids else "dev" if i in dev_ids else "train") for i in ids}
    tagged = [{**r, "split": split_of[r["id"]], "cluster": r["id"]} for r in rows if r["id"] not in l2_drop]
    by = {s: [r for r in tagged if r["split"] == s] for s in ("train", "dev", "test")}
    overl = l1_overlaps({s: {r["id"] for r in v} for s, v in by.items()})
    if overl:
        raise SystemExit(f"STOP_LEAK: L1 Dolly splits overlap: {overl}")
    out_files = {}
    for s in ("train", "dev", "test"):
        p = sd / f"sft_{s}.tok.jsonl"
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in by[s]), encoding="utf-8")
        out_files[s] = p
    gen_rows = [r for r in by["test"] if r["prompt_len"] <= C.GEN_PROMPT_MAX]
    gp = sd / "sft_test_gen.tok.jsonl"
    gp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in gen_rows), encoding="utf-8")
    template = (C.TEAM / "chat-format" / "chat_template.jinja").read_text(encoding="utf-8")
    try:
        parity = st.prompt_parity(src["model"], by["train"], template, limit=300)
    except RuntimeError as exc:
        raise SystemExit(f"STOP_PARITY: {exc}") from exc
    leak = {"L1": {"dolly_pairwise_disjoint": True, "gsm_disjoint": True},
            "L2": {"train_rows_dropped": len(l2_drop)},
            "L3": {"dolly_flagged": len(flagged_dolly), "dolly_docs": len(dolly), "gsm_flagged": len(flagged_gsm),
                   "gsm_records": len(recs) + len(flagged_gsm)},
            "L4": {"sources_mention_dolly": "dolly" in src_text, "response_equals_doc": len(l4_equal),
                   "response_contained_in_doc_min50": len(l4_contained), "dropped": len(l4_equal | l4_contained)},
            "L5": parity}
    info = {"stage": "prep", "model_key": args.model, "pins": {k: C.PINS[k] for k in (args.model, "dolly", "gsm")},
            "profile": C.PROFILE_OF[args.model], "seconds": round(time.time() - t0, 1), "gates": gates, "leak": leak,
            "retok": retok_rec,
            "dolly": {"rows": len(dolly), "kept_before_convert": len(kept_rows), "tok_rows": len(rows),
                      "train": len(by["train"]), "dev": len(by["dev"]), "test": len(by["test"]),
                      "test_gen": len(gen_rows), "supervised_tokens_train": sum(sum(r["loss_mask"][1:]) for r in by["train"])},
            "gsm": {"records": len(recs), "train": len(rl_train), "heldout_pool": len(rl_held), "eval": len(rl_eval),
                    "skipped": skipped},
            "files": {p.name: C.sha256_file(p) for p in [*out_files.values(), gp, sd / "gsm_tasks.jsonl",
                                                         sd / "gsm_train_ids.txt", sd / "gsm_heldout_ids.txt"]}}
    C.write_json(sd / "manifest.json", info)
    for p in (conv, sd / "dc_gsm.jsonl", sd / "dc_dolly.jsonl", tokf):
        p.unlink(missing_ok=True)
    print(json.dumps({"stage": "prep", "done": True, "seconds": info["seconds"], "dolly": info["dolly"],
                      "gsm": {k: v for k, v in info["gsm"].items() if k != "skipped"}, "L2": leak["L2"], "L3": leak["L3"],
                      "L4": leak["L4"], "G0-4_neutralise": gates.get("G0-4", {}).get("neutralise_for_eval"),
                      "G0-1_equal": gates.get("G0-1", {}).get("equal")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
