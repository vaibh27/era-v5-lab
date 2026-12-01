#!/usr/bin/env python3
"""D1 (chat-completions variant, identical request to run_a3.py plus logprobs=true, top_logprobs=2).
Per generated token the response gives the token id and the top-2 log-probabilities (log-softmax of the target model's logits).
Raw ids / logprobs / text are written to a LOCAL folder (--out), one file per mode; never commit them. analyze_d1.py turns
them into numbers only.
    python run_d1_chat.py --llama <build/bin> --model <gguf> --draft <dspark gguf> --out <local dir> --logdir <dir>
Modes: alone_1, alone_2 (the model alone, twice) and dspark:3 (--spec-draft-n-max 3), each a separate server launch."""
import argparse, json, os, signal, subprocess, time, urllib.request, datetime
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--llama", required=True, help="folder with llama-server (llama.cpp aa631e0, Metal build)")
ap.add_argument("--model", required=True)
ap.add_argument("--draft", required=True)
ap.add_argument("--prompts", default=str(Path(__file__).resolve().parents[2] / "prompts_v1.jsonl"))
ap.add_argument("--modes", default="alone_1,alone_2,dspark:3"); ap.add_argument("--n-chat", type=int, default=10); ap.add_argument("--n-reason", type=int, default=10)
ap.add_argument("--max-tokens", type=int, default=192); ap.add_argument("--port", type=int, default=8090); ap.add_argument("--ctx", type=int, default=4096)
ap.add_argument("--out", required=True); ap.add_argument("--logdir", required=True)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); os.makedirs(a.logdir, exist_ok=True)
rows = [json.loads(l) for l in open(a.prompts)]
sel = [r for r in rows if r["category"] == "chat"][:a.n_chat] + [r for r in rows if r["category"] == "reason"][:a.n_reason]
if a.limit: sel = sel[:a.limit]
url = f"http://127.0.0.1:{a.port}"
def post(path, body, timeout=900):
    return json.load(urllib.request.urlopen(urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=timeout))
def run_mode(mode):
    cmd = [f"{a.llama}/llama-server", "-m", a.model, "--offline", "-ngl", "99", "-c", str(a.ctx), "-fa", "on", "--jinja", "--parallel", "1",
           "--port", str(a.port), "--host", "127.0.0.1", "--no-warmup", "-t", "8"]
    if mode.startswith("dspark"): cmd += ["-md", a.draft, "--spec-type", "draft-dspark", "--spec-draft-n-max", mode.split(":")[1]]
    log = open(f"{a.logdir}/d1_server_{mode.replace(':','_')}.log", "w"); t0 = time.time()
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        while True:
            if p.poll() is not None: raise RuntimeError(f"server exited early rc={p.returncode}")
            try:
                if json.load(urllib.request.urlopen(url + "/health", timeout=2)).get("status") == "ok": break
            except Exception: time.sleep(2)
        per = []
        for r in sel:
            body = {"messages": r["messages"], "temperature": 0, "max_tokens": a.max_tokens, "stream": False, "cache_prompt": False, "seed": 1,
                    "logprobs": True, "top_logprobs": 2}
            t = time.time(); resp = post("/v1/chat/completions", body); wall = time.time() - t
            ch = resp["choices"][0]; m = ch["message"]; tm = resp.get("timings", {}); lp = (ch.get("logprobs") or {}).get("content") or []
            per.append(dict(id=r["id"], category=r["category"], completion_tokens=resp["usage"]["completion_tokens"], prompt_tokens=resp["usage"]["prompt_tokens"],
                            finish_reason=ch["finish_reason"], reasoning_content=m.get("reasoning_content"), content=m.get("content"),
                            ids=[x["id"] for x in lp], logprob=[x["logprob"] for x in lp],
                            top2=[[(y["id"], y["logprob"]) for y in x["top_logprobs"]] for x in lp],
                            gen_tps=tm.get("predicted_per_second"), draft_n=tm.get("draft_n"), draft_n_accepted=tm.get("draft_n_accepted"), wall_s=round(wall, 2)))
            print(mode, r["id"], per[-1]["prompt_tokens"], per[-1]["completion_tokens"], len(lp), ch["finish_reason"], per[-1]["gen_tps"], per[-1]["draft_n"], per[-1]["draft_n_accepted"], flush=True)
        return dict(mode=mode, cmd=cmd, load_s=round(time.time() - t0, 1), per_prompt=per)
    finally:
        p.send_signal(signal.SIGINT)
        try: p.wait(60)
        except Exception: p.kill()
for mode in a.modes.split(","):
    fn = f"{a.out}/d1_{mode.replace(':','_')}{'_smoke' if a.limit else ''}.json"
    if os.path.exists(fn): print("exists, skipping", fn); continue
    try:
        res = run_mode(mode)
        json.dump(dict(started=datetime.datetime.now().astimezone().isoformat(), **res), open(fn, "w"))
    except Exception as e: print("FAILED", mode, repr(e), flush=True)
