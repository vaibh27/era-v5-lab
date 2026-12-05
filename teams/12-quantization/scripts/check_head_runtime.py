#!/usr/bin/env python3
"""Does a running llama-server return G5's exact logits, head bias and softcap included? (G12, T12 R1)

    python check_head_runtime.py --checkpoint <run dir | model.safetensors> --tokenizer tokenizer.json --texts <dir of <lang>.txt> \\
        --gguf <file.gguf> --llama-server <llama-server> --out result.json [--windows 10] [--length 256] [--softcap 15]

The reference is G5's own LanguageModel (router_bias zeroed, as every Granite export; weights rounded to bf16, as the GGUF holds them) with the
exact head: logits = cap * tanh((W h + b) / cap), b = head.unigram, cap = 15. For `windows` held-out windows per language (text the head fold
never saw) the server gets the window as a prompt of token ids and returns the top-5 log-probabilities of the next token (n_probs); they are
compared with the reference's log-softmax at the same position: largest absolute difference over the five, and whether the top-1 token is the same.
Run it on three setups to see what each costs: the patched server with a GGUF made by gguf_add_head.py (exact head in the graph), the stock server
with the folded GGUF (approximate bias, no cap), and the stock server with a GGUF without the head bias.
"""
from __future__ import annotations

import argparse, json, socket, subprocess, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def reference_logprobs(h_last, head_w, bias, cap):
    """log-softmax of cap * tanh((W h + b) / cap) at one position; bias and cap may be None (then the head is W h alone)."""
    import torch
    z = torch.nn.functional.linear(h_last.float(), head_w)
    if bias is not None:
        z = z + bias.float()
    if cap:
        z = cap * torch.tanh(z / cap)
    return z.log_softmax(-1)


def compare(top, logp) -> dict:
    """top: the server's top_logprobs [{id, logprob}, ...] (best first); logp: the reference log-probabilities [V]."""
    diffs = [abs(t["logprob"] - float(logp[t["id"]])) for t in top]
    return dict(max_abs=max(diffs), mean_abs=sum(diffs) / len(diffs), same_top1=top[0]["id"] == int(logp.argmax()))


def summarize(rows: list) -> dict:
    n = len(rows)
    return dict(windows=n, same_top1=sum(r["same_top1"] for r in rows), max_abs_logprob_diff=round(max(r["max_abs"] for r in rows), 4),
                mean_abs_logprob_diff=round(sum(r["mean_abs"] for r in rows) / n, 5),
                windows_over_0_05=sum(r["max_abs"] > 0.05 for r in rows))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--spec", type=Path)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--texts", type=Path, required=True)
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--llama-server", type=Path, required=True)
    ap.add_argument("--windows", type=int, default=10, help="held-out windows per language")
    ap.add_argument("--length", type=int, default=256, help="prompt length in tokens")
    ap.add_argument("--tokens", type=int, default=8000, help="ids per language of the fold's split (the windows come from the held-out part)")
    ap.add_argument("--softcap", type=float, default=15.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    import torch
    import export_hf
    sys.path.insert(0, str(export_hf.HARNESS))
    from week2.model import LanguageModel
    weights, found = export_hf.find_checkpoint(a.checkpoint)
    state = export_hf.load_state(weights)
    state = {k: torch.zeros_like(v) if k.endswith(".router_bias") else v for k, v in state.items()}   # Granite cannot hold the selection bias
    spec = export_hf.resolve_spec(state, export_hf.load_spec(a.spec or found))
    ref = LanguageModel(spec, state["embedding.rows"].numpy(), state["embedding.lengths"].numpy()).eval()
    bf16 = lambda t: t.to(torch.bfloat16).float() if t.is_floating_point() and t.ndim > 1 else t
    export_hf.load_reference(ref, {k: v if k.startswith("codec.") else bf16(v) for k, v in state.items()})
    table = bf16(export_hf.fold_ke2(state, spec["n_embd"]))
    ref.embedding.forward = lambda ids: table[ids]
    head_w = bf16(export_hf.fold_kas_head(state)[0])
    bias = state["head.unigram"].float()
    _, held = export_hf.split_fold_texts(a.texts, a.tokenizer, a.tokens, 0.3)
    langs = sorted(p.stem for p in Path(a.texts).glob("*.txt"))

    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    srv = subprocess.Popen([str(a.llama_server), "-m", str(a.gguf), "--port", str(port), "-ngl", "0", "-c", str(2 * a.length), "--no-webui", "-np", "1"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    base = f"http://127.0.0.1:{port}"
    per_lang, rows_all = {}, []
    try:
        for _ in range(600):
            try:
                if json.load(urllib.request.urlopen(base + "/health", timeout=2)).get("status") == "ok":
                    break
            except Exception:
                pass
            if srv.poll() is not None:
                print("llama-server exited while loading:", srv.stderr.read().decode(errors="replace")[-600:], file=sys.stderr); return 3
            time.sleep(0.5)
        for lang, ids in zip(langs, held):
            rows = []
            for w in range(a.windows):
                chunk = ids[w * a.length:(w + 1) * a.length]
                if len(chunk) < a.length:
                    break
                req = urllib.request.Request(base + "/completion", json.dumps(dict(prompt=chunk, n_predict=1, n_probs=5, temperature=0, cache_prompt=False)).encode(),
                                             {"Content-Type": "application/json"})
                probs = json.load(urllib.request.urlopen(req, timeout=600)).get("completion_probabilities")
                if not probs:
                    continue
                x = torch.tensor(chunk)[None]
                with torch.no_grad():
                    h = ref.hidden(x, torch.ones_like(x, dtype=torch.bool))[0, -1]
                rows.append(compare(probs[0]["top_logprobs"], reference_logprobs(h, head_w, bias, a.softcap)))
            if rows:
                per_lang[lang] = summarize(rows); rows_all += rows
            print(lang, per_lang.get(lang), flush=True)
    finally:
        srv.terminate()
        try: srv.wait(30)
        except subprocess.TimeoutExpired: srv.kill()
    result = dict(gguf=a.gguf.name, softcap=a.softcap, length=a.length, windows_per_language=a.windows, pooled=summarize(rows_all), languages=per_lang,
                  reference="G5 LanguageModel, router_bias zeroed, bf16 weights, exact head: cap * tanh((W h + b) / cap)")
    a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print("pooled", json.dumps(result["pooled"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
