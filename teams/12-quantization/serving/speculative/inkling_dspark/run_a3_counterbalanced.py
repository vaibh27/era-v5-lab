#!/usr/bin/env python3
"""A3, counterbalanced: the fixed-order A3 (run_a3.py) ran each mode once in the order alone, 3, 7 drafted, so mode and
warm-up were confounded. This reruns it as a 3 x 3 Latin square: three rounds, and in every round each mode gets one
llama-server launch, with the mode order rotated so each mode runs in each position once:
    round 1: alone, 3, 7      round 2: 3, 7, alone      round 3: 7, alone, 3      (ROUNDS below)
Within a launch: one untimed warm-up request (a prompt that is not one of the 20, 96 new tokens; its numbers are kept but
not used), then the 20 prompts, one at a time. The prompt order is a seeded shuffle per round (same order for the three
modes of a round, different across rounds; seed and orders are stored). Everything else is as in run_a3.py: the same 20
prompts, /v1/chat/completions with the model's own template, temperature 0, seed 1, max_tokens 192, cache_prompt false,
`llama-server -m <target> --offline -ngl 99 -c 4096 -fa on --jinja --parallel 1 --no-warmup -t 8` (+ `-md <draft>
--spec-type draft-dspark`, and `--spec-draft-n-max 7` for the 7 mode).
Stores numbers and the sha256 of the generated text only (no text, no token ids); the server's per-request
'mean len' (tokens per verify step) is read from its log and stored as a number.
    python run_a3_counterbalanced.py --llama <llama.cpp build/bin> --model <IQ4_NL gguf> --draft <dspark gguf> \
        --out results/a3_counterbalanced.json --logdir <dir>        # about 35 minutes of Metal; use caffeinate -i -s
Statistics: a3_counterbalanced_stats.py."""
import argparse, datetime, hashlib, json, os, random, re, signal, subprocess, time, urllib.request
from pathlib import Path

MODES = ("alone", "dspark:default", "dspark:7")
ROUNDS = [("alone", "dspark:default", "dspark:7"), ("dspark:default", "dspark:7", "alone"), ("dspark:7", "alone", "dspark:default")]
ORDER_SEED = 20261201          # prompt order of round r: random.Random(ORDER_SEED + r).shuffle
WARMUP_ID = "chat-11"
WARMUP_TOKENS = 96


def prompt_order(n: int, r: int) -> list[int]:
    idx = list(range(n))
    random.Random(ORDER_SEED + r).shuffle(idx)
    return idx


def mean_lens(log_path: str, expect: int) -> list[dict]:
    """One dict per request, in request order, from llama-server's 'draft acceptance ... mean len' lines."""
    out = []
    for line in open(log_path):
        m = re.search(r"draft acceptance = ([\d.]+) \(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s*([\d.]+)", line)
        if m:
            out.append(dict(accepted=int(m.group(2)), generated=int(m.group(3)), mean_len=float(m.group(4))))
    if len(out) != expect:
        raise RuntimeError(f"{log_path}: {len(out)} 'mean len' lines, expected {expect}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama", required=True, help="folder with llama-server (llama.cpp aa631e0, Metal build)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--prompts", default=str(Path(__file__).resolve().parents[2] / "prompts_v1.jsonl"))
    ap.add_argument("--n-chat", type=int, default=10)
    ap.add_argument("--n-reason", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=192)
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--pause", type=int, default=20, help="seconds between launches")
    ap.add_argument("--out", required=True)
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--ctx", type=int, default=4096)
    a = ap.parse_args()
    os.makedirs(a.logdir, exist_ok=True)
    rows = [json.loads(line) for line in open(a.prompts)]
    sel = [r for r in rows if r["category"] == "chat"][:a.n_chat] + [r for r in rows if r["category"] == "reason"][:a.n_reason]
    warm = next(r for r in rows if r["id"] == WARMUP_ID)
    assert WARMUP_ID not in {r["id"] for r in sel}
    url = f"http://127.0.0.1:{a.port}"

    def scrub(cmd):
        return [os.path.basename(c) if os.path.isabs(c) else c for c in cmd]

    def post(path, body, timeout=900):
        req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=timeout))

    def ask(r, max_tokens):
        body = {"messages": r["messages"], "temperature": 0, "max_tokens": max_tokens, "stream": False, "cache_prompt": False, "seed": 1}
        t = time.time()
        resp = post("/v1/chat/completions", body)
        wall = time.time() - t
        m, tm = resp["choices"][0]["message"], resp.get("timings", {})
        text = (m.get("reasoning_content") or "") + "\x00" + (m.get("content") or "")
        return dict(id=r["id"], category=r["category"], generated_tokens=resp["usage"]["completion_tokens"],
                    prompt_tokens=resp["usage"]["prompt_tokens"], finish_reason=resp["choices"][0]["finish_reason"],
                    gen_tps=tm.get("predicted_per_second"), predicted_ms=tm.get("predicted_ms"), prompt_tps=tm.get("prompt_per_second"),
                    draft_n=tm.get("draft_n"), draft_n_accepted=tm.get("draft_n_accepted"), wall_s=round(wall, 3),
                    text_sha256=hashlib.sha256(text.encode()).hexdigest())

    def launch(mode, rnd, pos):
        cmd = [f"{a.llama}/llama-server", "-m", a.model, "--offline", "-ngl", "99", "-c", str(a.ctx), "-fa", "on", "--jinja", "--parallel", "1",
               "--port", str(a.port), "--host", "127.0.0.1", "--no-warmup", "-t", "8"]
        if mode.startswith("dspark"):
            cmd += ["-md", a.draft, "--spec-type", "draft-dspark"]
            n = mode.split(":")[1]
            if n != "default":
                cmd += ["--spec-draft-n-max", n]
        log_path = f"{a.logdir}/a3cb_r{rnd}_p{pos}_{mode.replace(':', '_')}.log"
        log = open(log_path, "w")
        t0 = time.time()
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            while True:
                if p.poll() is not None:
                    raise RuntimeError(f"server exited early (rc={p.returncode}), see {log_path}")
                try:
                    if json.load(urllib.request.urlopen(url + "/health", timeout=2)).get("status") == "ok":
                        break
                except Exception:
                    time.sleep(2)
            load_s = time.time() - t0
            warm_res = ask(warm, WARMUP_TOKENS)
            order = prompt_order(len(sel), rnd)
            per = []
            for k, i in enumerate(order):
                res = ask(sel[i], a.max_tokens)
                res["order_in_launch"] = k + 1
                per.append(res)
                print(f"r{rnd} p{pos} {mode} {k + 1}/20 {res['id']} {res['generated_tokens']} {res['gen_tps']:.2f} {res['draft_n']} {res['draft_n_accepted']}", flush=True)
            therm = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True).stdout.strip().replace("\n", " | ")
        finally:
            p.send_signal(signal.SIGINT)
            try:
                p.wait(60)
            except Exception:
                p.kill()
        per.sort(key=lambda x: x["id"])                       # stored in prompt-id order; order_in_launch says when it ran
        warm_res.pop("text_sha256")
        launch_rec = dict(round=rnd, position=pos, mode=mode, cmd=scrub(cmd), load_s=round(load_s, 1), warmup=warm_res,
                          prompt_order=[sel[i]["id"] for i in order], pmset_therm_after=therm, per_prompt=per)
        if mode.startswith("dspark"):
            ml = mean_lens(log_path, 1 + len(sel))            # first line is the warm-up request
            by_id = {sel[i]["id"]: ml[1 + k] for k, i in enumerate(order)}
            for x in per:
                x["mean_len"] = by_id[x["id"]]["mean_len"]
                assert by_id[x["id"]]["accepted"] == x["draft_n_accepted"] and by_id[x["id"]]["generated"] == x["draft_n"], x["id"]
        return launch_rec

    res = dict(started=datetime.datetime.now().astimezone().isoformat(), prompts_file=os.path.basename(a.prompts),
               prompts_sha256=hashlib.sha256(open(a.prompts, "rb").read()).hexdigest(), n_prompts=len(sel), max_tokens=a.max_tokens,
               design=dict(rounds=[list(r) for r in ROUNDS], prompt_order_seed=ORDER_SEED, warmup_prompt=WARMUP_ID,
                           warmup_max_tokens=WARMUP_TOKENS, pause_s=a.pause), launches=[])
    for rnd, modes in enumerate(ROUNDS, start=1):
        for pos, mode in enumerate(modes, start=1):
            res["launches"].append(launch(mode, rnd, pos))
            json.dump(res, open(a.out, "w"), indent=1)          # keep what is done so far
            time.sleep(a.pause)
    res["finished"] = datetime.datetime.now().astimezone().isoformat()
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
