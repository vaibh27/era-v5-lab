"""In-memory MBPP tasks and the Study 7 verifier protocol."""
from __future__ import annotations

import json
import os
import secrets
import select
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fn_extract

HERE = Path(__file__).resolve().parent
CHILD = HERE / "mbpp_child.py"
WALL_S = 8.0
PROMPT = ("You are an expert Python programmer, and here is your task: {text} Your code should pass these "
          "tests:\n\n{assert_1}\n")
MAX_RESULT_BYTES = 65536
WHERE_CODE = ("compile", "exec", "setup")
KIND_NAMES = ("SyntaxError", "IndentationError", "TabError", "NameError", "UnboundLocalError", "TypeError",
              "ValueError", "AssertionError", "IndexError", "KeyError", "AttributeError", "ZeroDivisionError",
              "RecursionError", "ImportError", "ModuleNotFoundError", "MemoryError", "OverflowError", "RuntimeError",
              "NotImplementedError", "StopIteration", "OSError", "EOFError", "SystemExit", "KeyboardInterrupt",
              "Other")
CHILD_ENV = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "OMP_NUM_THREADS": "1",
             "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}


def run_one(code: str, setup: str, asserts: list[str], wall_s: float = WALL_S) -> dict:
    """Run one program in a child process. Returns {"code_ok", "asserts": [...], "timed_out", "rc", "seconds"}."""
    t0 = time.monotonic()
    nonce = secrets.token_hex(16)
    r, w = os.pipe()
    payload = json.dumps({"code": code, "setup": setup or "", "asserts": list(asserts), "nonce": nonce,
                          "fd": w}).encode()
    try:
        p = subprocess.Popen([sys.executable, "-I", "-B", str(CHILD)], stdin=subprocess.PIPE,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, pass_fds=(w,),
                             start_new_session=True, close_fds=True, cwd="/tmp", env=CHILD_ENV)
    except BaseException:
        os.close(r)
        os.close(w)
        raise
    os.close(w)
    try:
        p.stdin.write(payload)
        p.stdin.close()
    except (BrokenPipeError, OSError):
        pass
    deadline = t0 + wall_s
    buf, timed_out, done, recs = b"", False, False, []
    while not done:
        left = deadline - time.monotonic()
        if left <= 0:
            timed_out = True
            break
        ready = select.select([r], [], [], left)[0]
        if not ready:
            timed_out = True
            break
        chunk = os.read(r, 65536)
        if not chunk:
            break
        if len(buf) < MAX_RESULT_BYTES:
            buf += chunk
        *lines, rest = buf.split(b"\n")
        for line in lines:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict) and rec.get("nonce") == nonce:  # a forged line without the nonce is ignored
                recs.append(rec)
                done = done or rec.get("stage") == "done"
        buf = rest
    os.close(r)
    try:
        os.killpg(p.pid, signal.SIGKILL)  # on timeout and after exit: nothing the candidate started survives
    except (ProcessLookupError, PermissionError):
        pass
    try:
        rc = p.wait(timeout=5)
    except subprocess.TimeoutExpired:
        p.kill()
        rc = p.wait()
    code_ok, res, where, kind, kinds = None, [], None, None, []
    for rec in recs:
        if rec.get("stage") == "code" and code_ok is None:
            code_ok = bool(rec.get("ok"))
            if not code_ok:
                where = _accept(rec.get("where"), WHERE_CODE)
                kind = _accept(rec.get("kind"), KIND_NAMES)
        elif rec.get("stage") == "assert" and rec.get("i") == len(res) and rec.get("r") in ("pass", "fail", "error"):
            res.append(rec["r"])
            kinds.append(_accept(rec.get("kind"), KIND_NAMES) if rec["r"] == "error" else None)
    cpu_killed = rc in (-signal.SIGXCPU, -signal.SIGKILL) and not done
    return {"code_ok": code_ok, "asserts": res, "timed_out": bool(timed_out or cpu_killed), "rc": rc,
            "done": done, "seconds": round(time.monotonic() - t0, 3), "where": where, "kind": kind,
            "assert_kinds": kinds}


def _accept(v, allowed) -> str:
    """A where/kind value from the child is kept only if it is one of the fixed names, else "Other"."""
    return v if isinstance(v, str) and v in allowed else "Other"


def bucket_of(run: dict) -> str:
    res, timed = run["asserts"], run["timed_out"]
    if run["code_ok"] and len(res) >= 2 and res[0] == "pass" and res[1] == "pass":
        return "pass3" if len(res) == 3 and res[2] == "pass" else "pass2_fail3"
    if run["code_ok"] is None:
        return "timeout" if timed else "error"
    if not run["code_ok"]:
        return "error"
    for i in range(3):
        if i >= len(res):
            return "timeout" if timed else "error"
        if res[i] != "pass":
            return "fail_assert" if res[i] == "fail" else "error"
    return "error"  # unreachable: three passes are pass3


def reward_of(bucket: str, heldout: bool) -> float:
    if heldout:
        return 1.0 if bucket == "pass3" else 0.0
    return 1.0 if bucket in ("pass3", "pass2_fail3") else 0.0


def encode_prefill(tokenizer, prefill: str) -> list[int]:
    """Prefill ids without special tokens; they must decode to exactly `prefill` and none may be a special token
    (raises before any sampling otherwise)."""
    try:
        ids = tokenizer.encode(prefill, add_special_tokens=False)
    except TypeError:
        ids = tokenizer.encode(prefill)
    ids = [int(x) for x in (ids["input_ids"] if hasattr(ids, "keys") else ids)]
    if not ids:
        raise ValueError("prefill encodes to no tokens")
    back = tokenizer.decode(ids, skip_special_tokens=False)
    if back != prefill:
        raise ValueError(f"prefill ids do not decode to the exact prefill string ({len(back)} vs {len(prefill)} chars)")
    special = set(int(x) for x in (getattr(tokenizer, "all_special_ids", None) or []))
    if special & set(ids):
        raise ValueError("prefill ids contain a special token")
    return ids


def apply_prefill(task, ids: list[int]) -> None:
    """Append `ids` to every prompt in task.train and task.heldout IN PLACE (the lists and the prompt list objects
    keep their identity) and rebuild task._items with the new keys; a key collision raises."""
    old = dict(task._items)
    by_obj = {}
    for p in task.train + task.heldout:
        by_obj[id(p)] = old[tuple(p)]
    new = {}
    for p in task.train + task.heldout:
        env_id = by_obj[id(p)]
        p.extend(ids)
        key = tuple(p)
        if key in new:
            raise ValueError(f"prefilled prompt for {env_id!r} collides with {new[key]!r}")
        new[key] = env_id
    task._items = new


def score(row, completion: str, heldout: bool, truncated: bool) -> tuple[float, str]:
    code, info = fn_extract.extract_function_only(completion, truncated)
    if code is None:
        bucket = "suspect" if info["reason"] == "suspect" else "no_function"
        return 0.0, bucket
    result = run_one(code, row["test_setup_code"] or "", row["test_list"])
    bucket = bucket_of(result)
    return reward_of(bucket, heldout), bucket


class MbppTask:
    def __init__(self, tokenizer, train_rows, test_rows):
        import tasks

        def prompts(rows):
            return [
                (str(row["task_id"]), PROMPT.format(text=row["text"], assert_1=row["test_list"][0]))
                for row in rows
            ]

        # Explicit reward callback avoids loading unrelated task assets in RewardEnvTask.
        self.task = tasks.RewardEnvTask(tokenizer, prompts(train_rows), prompts(test_rows), lambda *_: (0.0, {}))
        apply_prefill(self.task, encode_prefill(tokenizer, "```python\n"))
        self.train, self.heldout = self.task.train, self.task.heldout
        self.rows = {str(row["task_id"]): row for row in train_rows + test_rows}
        self.eos = tokenizer.eos_token_id

    def rewards(self, prompts, completions, heldout: bool):
        def score_row(pair):
            prompt, ids = pair
            task_id = self.task._items[tuple(prompt)]
            truncated = self.eos is None or not ids or ids[-1] != self.eos
            text = self.task.decode(ids, env_id=task_id)
            return score(self.rows[task_id], text, heldout, truncated)

        with ThreadPoolExecutor(max_workers=4) as pool:
            return list(pool.map(score_row, zip(prompts, completions)))
