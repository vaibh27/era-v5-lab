"""Which committed checkpoints a restart may try, newest first (ADR 0001 §3).

In simple words: this is the one rule for "is there anything to resume from?". `Checkpointer.candidates()` uses it
to restore, and `queue/job_queue.py start-mode` uses it to choose fresh or resume before the trainer starts, so the
launcher and the restore can never disagree. It has no torch import, so the job wrapper stays light.

The function only decides. Reading `latest.json` and `commits.jsonl` is the caller's job, because the callers need
different failure behavior: a restore may treat a missing file as empty, and start-mode must fail closed.
"""


def allowed_after_rollback(rollback):
    """The commits a restart may fall back to after a rollback (Team 7 on #1694).

    In simple words: a rollback abandons the commits after its step on the branch it came from. A restart
    may use what the rollback attempt (or a later one) committed, or the source branch at or before the
    rollback step. It never goes back to the abandoned commits. `rollback` is latest.json's "rollback"
    record (None: no rollback, every commit is allowed). Commits from attempts before the rollback have a
    lower epoch; a commit line without "epoch" is from before epochs existed (0).
    """
    if not rollback:
        return lambda c: True
    epoch, source, step = int(rollback["epoch"]), rollback["source_branch"], int(rollback["from_step"])
    return lambda c: int(c.get("epoch") or 0) >= epoch or (c["branch"] == source and c["step"] <= step)


def pick_candidates(commits: list, latest, from_step: int = None) -> list:
    """Commits to try, newest first.

    commits    the parsed lines of commits.jsonl, oldest first
    latest     the parsed latest.json, or None when the file does not exist
    from_step  a rollback: only the newest commit at that step, whatever latest.json says

    After a rollback (latest.json has a "rollback" record), the fallback list leaves out the commits the
    rollback abandoned: see allowed_after_rollback. If none of the allowed ones is usable, the restore stops
    (no usable checkpoint, exit 78) rather than continue from an abandoned commit.
    """
    if from_step is not None:
        return [c for c in reversed(commits) if c["step"] == from_step][:1]
    if latest is None:
        return []
    allowed = allowed_after_rollback(latest.get("rollback"))
    rest = [c for c in reversed(commits) if c["path"] != latest.get("path") and allowed(c)]
    # a claim with no commit yet has path None: only the commit history is left to try
    return ([latest] if latest.get("path") else []) + rest
