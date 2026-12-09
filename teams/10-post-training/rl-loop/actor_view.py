"""What the actor may see of a task (acceptance check RL-01): an allowlist of files; everything else in a task folder
(hidden tests, reference solution, metadata) is oracle and is never read here."""
from __future__ import annotations

from pathlib import Path

ACTOR_FILES = ("prompt.md",)      # code tasks today: the prompt only (visible_tests.json is not shown to the actor)


def render_actor_view(task_dir, allow=ACTOR_FILES, raw: bool = True) -> str:
    """The actor's text for one task folder from the allowlisted files only. raw=True with one file returns that file's text
    unchanged (what code_task_prompts always gave); otherwise each file follows a '## name' line, in allowlist order."""
    d = Path(task_dir)
    texts = [(name, (d / name).read_text(encoding="utf-8")) for name in allow if (d / name).is_file()]
    if raw and len(allow) == 1:
        if not texts:
            raise FileNotFoundError(d / allow[0])
        return texts[0][1]
    return "".join(f"## {name}\n{text.rstrip()}\n" for name, text in texts)
