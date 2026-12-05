"""Sandboxed MBPP runner: one candidate program per process.

    sys.executable -I -B mbpp_child.py   (payload JSON on stdin; started by mbpp_task.run_one)

Payload: {"code", "setup", "asserts": [a1, a2, a3], "nonce", "fd"}. The child sets its own limits before running
anything (address space 1 GiB, CPU 6 s, file size 10 MB, no core file), drops to an unprivileged user when it starts
as root (Linux), then runs the code, the setup and each assert under try/except. Results go as JSON lines that
carry the nonce to the pipe `fd` (inherited from the parent); the candidate's own stdout/stderr go to /dev/null in the
parent, so a printed result line is never read. One line per stage, flushed, so a later timeout keeps the earlier
results:  {"nonce", "stage": "code", "ok": bool, "where", "kind"}  and
{"nonce", "stage": "assert", "i": i, "r": "pass"|"fail"|"error", "kind"} and a final {"nonce", "stage": "done"}.

Amendment A2 (C9): compile and exec are separate try blocks, so a failed code stage reports `where` in
("compile", "exec", "setup"); an assert whose result is "error" reports `kind`. `kind` comes from KINDS, a fixed
table bound before any candidate code runs, matched with `type(e) is cls` (a pre-bound `type`), and the name is
taken from the table, never from the exception object; anything else is "Other".

Order is code, then setup, then the asserts (MBPP's setup code uses classes the solution defines).
No task text is ever written anywhere by this file.
"""
import builtins
import json
import os
import sys

AS_BYTES = 1 << 30
CPU_S = 6
FSIZE = 10 * 1024 * 1024
UNPRIV_UID = 65534  # nobody
KINDS = tuple((getattr(builtins, n), n) for n in (
    "SyntaxError", "IndentationError", "TabError", "NameError", "UnboundLocalError", "TypeError", "ValueError",
    "AssertionError", "IndexError", "KeyError", "AttributeError", "ZeroDivisionError", "RecursionError", "ImportError",
    "ModuleNotFoundError", "MemoryError", "OverflowError", "RuntimeError", "NotImplementedError", "StopIteration",
    "OSError", "EOFError", "SystemExit", "KeyboardInterrupt"))  # bound at import, before any candidate code runs
_type = type


def kind_of(e, _kinds=KINDS, _t=_type) -> str:
    t = _t(e)
    for cls, name in _kinds:
        if t is cls:
            return name
    return "Other"


def _limits() -> None:
    import resource
    for lim, val in ((resource.RLIMIT_CPU, (CPU_S, CPU_S + 1)), (resource.RLIMIT_FSIZE, (FSIZE, FSIZE)),
                     (resource.RLIMIT_CORE, (0, 0)), (resource.RLIMIT_AS, (AS_BYTES, AS_BYTES))):
        try:
            resource.setrlimit(lim, val)
        except (ValueError, OSError):
            if sys.platform.startswith("linux"):
                raise  # on the job's Linux image every limit must hold
            # macOS (local CPU tests only) rejects RLIMIT_AS; the wall timeout in the parent still applies


def _drop_privileges() -> None:
    if os.name != "posix" or os.geteuid() != 0:
        return
    import resource
    os.setgroups([])
    os.setgid(UNPRIV_UID)
    os.setuid(UNPRIV_UID)
    if os.geteuid() == 0:
        raise RuntimeError("could not drop root")
    try:  # bounded process count for the unprivileged user (fork bombs)
        resource.setrlimit(resource.RLIMIT_NPROC, (256, 256))
    except (ValueError, OSError):
        pass


def main() -> None:
    payload = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    sys.stdin.close()
    nonce, fd = payload["nonce"], int(payload["fd"])
    out = os.fdopen(fd, "w", buffering=1)
    dumps, assertion_error, base_exc, kind_ = json.dumps, AssertionError, BaseException, kind_of  # bound before candidate code runs

    def emit(rec: dict) -> None:
        out.write(dumps({"nonce": nonce, **rec}) + "\n")
        out.flush()

    _limits()
    _drop_privileges()
    code, setup, asserts = payload["code"], payload.get("setup") or "", list(payload["asserts"])
    del payload
    ns = {"__name__": "__candidate__", "__builtins__": builtins}
    where = kind = None
    try:
        compiled = compile(code, "<candidate>", "exec")
    except base_exc as e:  # noqa: BLE001
        where, kind = "compile", kind_(e)
    if where is None:
        try:
            exec(compiled, ns)  # noqa: S102  (the sandbox's job)
        except base_exc as e:  # noqa: BLE001  (SystemExit, KeyboardInterrupt from the candidate included)
            where, kind = "exec", kind_(e)
    if where is None and setup.strip():
        try:
            exec(compile(setup, "<setup>", "exec"), ns)  # noqa: S102
        except base_exc as e:  # noqa: BLE001
            where, kind = "setup", kind_(e)
    ok = where is None
    emit({"stage": "code", "ok": ok, "where": where, "kind": kind})
    if ok:
        for i, a in enumerate(asserts):
            k = None
            try:
                exec(compile(a, f"<assert{i + 1}>", "exec"), ns)  # noqa: S102
                r = "pass"
            except assertion_error:
                r = "fail"
            except base_exc as e:  # noqa: BLE001
                r, k = "error", kind_(e)
            emit({"stage": "assert", "i": i, "r": r, "kind": k})
    emit({"stage": "done"})
    out.close()
    os._exit(0)  # skip atexit handlers the candidate may have registered


if __name__ == "__main__":
    main()
