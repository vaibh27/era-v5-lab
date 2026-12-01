#!/usr/bin/env python3
"""A3: greedy speculative decoding with Inkling 2 Mini's DSpark draft vs the model alone, via llama-server (one request at a
time, three server launches in the order of --modes). Stores only the sha256 of the generated text (reasoning + NUL +
content), counts, speeds and drafted/accepted tokens; no text.
    python run_a3.py --llama <llama.cpp build/bin> --model <IQ4_NL gguf> --draft <dspark gguf> --out a3_dspark_fixed_order.json --logdir <dir>
A mode 'dspark:default' leaves --spec-draft-n-max unset (3 in llama.cpp aa631e0); 'dspark:7' sets it to 7."""
import argparse, hashlib, json, os, signal, subprocess, sys, time, urllib.request, datetime
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--llama", required=True, help="folder with llama-server (llama.cpp aa631e0, Metal build)")
ap.add_argument("--model", required=True)
ap.add_argument("--draft", required=True)
ap.add_argument("--prompts", default=str(Path(__file__).resolve().parents[2] / "prompts_v1.jsonl"))
ap.add_argument("--n-chat", type=int, default=10); ap.add_argument("--n-reason", type=int, default=10)
ap.add_argument("--max-tokens", type=int, default=192)
ap.add_argument("--modes", default="alone,dspark:default,dspark:7", help="comma list; dspark:<n_max|default>")
ap.add_argument("--port", type=int, default=8089)
ap.add_argument("--out", required=True)
ap.add_argument("--logdir", required=True, help="server logs (a3_server_<mode>.log) go here; a3_stats.py reads them")
ap.add_argument("--ctx", type=int, default=4096)
a = ap.parse_args()
os.makedirs(a.logdir, exist_ok=True)
def scrub(cmd):  # keep file names, not local folders, in the stored command
    return [os.path.basename(c) if os.path.isabs(c) else c for c in cmd]

rows = [json.loads(l) for l in open(a.prompts)]
sel = [r for r in rows if r["category"] == "chat"][:a.n_chat] + [r for r in rows if r["category"] == "reason"][:a.n_reason]
url = f"http://127.0.0.1:{a.port}"

def post(path, body, timeout=900):
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))

def run_mode(mode):
    cmd = [f"{a.llama}/llama-server", "-m", a.model, "--offline", "-ngl", "99", "-c", str(a.ctx), "-fa", "on", "--jinja", "--parallel", "1",
           "--port", str(a.port), "--host", "127.0.0.1", "--no-warmup", "-t", "8"]
    if mode.startswith("dspark"):
        cmd += ["-md", a.draft, "--spec-type", "draft-dspark"]
        n = mode.split(":")[1]
        if n != "default": cmd += ["--spec-draft-n-max", n]
    log = open(f"{a.logdir}/a3_server_{mode.replace(':','_')}.log", "w")
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        while True:
            if p.poll() is not None: raise RuntimeError(f"server exited early (rc={p.returncode}), see {log.name}")
            try:
                if json.load(urllib.request.urlopen(url + "/health", timeout=2)).get("status") == "ok": break
            except Exception: time.sleep(2)
        load_s = time.time() - t0
        per = []
        for r in sel:
            body = {"messages": r["messages"], "temperature": 0, "max_tokens": a.max_tokens, "stream": False, "cache_prompt": False, "seed": 1}
            t = time.time(); resp = post("/v1/chat/completions", body); wall = time.time() - t
            m = resp["choices"][0]["message"]; tm = resp.get("timings", {})
            text = (m.get("reasoning_content") or "") + "\x00" + (m.get("content") or "")
            per.append(dict(id=r["id"], category=r["category"], generated_tokens=resp["usage"]["completion_tokens"], prompt_tokens=resp["usage"]["prompt_tokens"],
                            finish_reason=resp["choices"][0]["finish_reason"], gen_tps=tm.get("predicted_per_second"), predicted_ms=tm.get("predicted_ms"),
                            prompt_tps=tm.get("prompt_per_second"), draft_n=tm.get("draft_n"), draft_n_accepted=tm.get("draft_n_accepted"),
                            wall_s=round(wall, 3), text_sha256=hashlib.sha256(text.encode()).hexdigest()))
            print(mode, per[-1]["id"], per[-1]["generated_tokens"], per[-1]["gen_tps"], per[-1]["draft_n"], per[-1]["draft_n_accepted"], flush=True)
        return dict(mode=mode, cmd=scrub(cmd), load_s=round(load_s, 1), per_prompt=per)
    finally:
        p.send_signal(signal.SIGINT)
        try: p.wait(60)
        except Exception: p.kill()

res = dict(started=datetime.datetime.now().astimezone().isoformat(), prompts_file=os.path.basename(a.prompts), prompts_sha256=hashlib.sha256(open(a.prompts, "rb").read()).hexdigest(), n_prompts=len(sel), max_tokens=a.max_tokens, runs=[])
for mode in a.modes.split(","):
    try: res["runs"].append(run_mode(mode))
    except Exception as e:
        res["runs"].append(dict(mode=mode, error=repr(e))); print("FAILED", mode, e, flush=True)
alone = next((r for r in res["runs"] if r["mode"] == "alone" and "per_prompt" in r), None)
for r in res["runs"]:
    if "per_prompt" not in r or alone is None: continue
    pp = r["per_prompt"]; ap_ = alone["per_prompt"]
    r["same_text_as_alone"] = sum(x["text_sha256"] == y["text_sha256"] for x, y in zip(pp, ap_))
    r["mean_gen_tps"] = sum(x["gen_tps"] for x in pp) / len(pp)
    tot_t = sum(x["generated_tokens"] for x in pp); tot_s = sum(x["predicted_ms"] for x in pp) / 1000
    r["agg_gen_tps"] = tot_t / tot_s
    if pp[0].get("draft_n") is not None:
        dn = sum(x["draft_n"] or 0 for x in pp); da = sum(x["draft_n_accepted"] or 0 for x in pp)
        r["drafted"] = dn; r["accepted"] = da; r["accept_rate"] = da / dn if dn else None
    r["speedup_vs_alone_agg"] = r["agg_gen_tps"] / (sum(x["generated_tokens"] for x in ap_) / (sum(x["predicted_ms"] for x in ap_) / 1000))
res["finished"] = datetime.datetime.now().astimezone().isoformat()
json.dump(res, open(a.out, "w"), indent=1)
print("wrote", a.out)
