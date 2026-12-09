"""Fixture RL tasks for the plumbing run (statements and tests are made up; the reward is a stand-in coin, never a verifier)."""
import json
from pathlib import Path

W = Path.home() / "gpu_work" / "fixture"
W.mkdir(parents=True, exist_ok=True)
STATEMENTS = [
    "Read an integer n and print n + 1.", "Read two integers and print their sum.", "Read a word and print it twice, separated by a space.",
    "Read an integer and print whether it is even (YES or NO).", "Read n and print the numbers 1 to n, one per line.", "Read a string and print it reversed.",
    "Read three integers and print the largest.", "Read an integer and print its square.", "Read a line and print the number of characters.",
    "Read n and print the sum of 1 to n.", "Read an integer and print its absolute value.", "Read two integers and print the smaller one.",
    "Read a line and print it in upper case.", "Read n and print n factorial.", "ગુજરાતી: એક સંખ્યા વાંચો અને તેને બમણી છાપો.", "हिंदी: एक संख्या पढ़ें और उसका दुगुना छापें।",
]
rows = [{"id": f"fx-{i:03d}", "statement": s, "tests": [{"input": "3\n", "output": "4\n"}], "source": "fixture"} for i, s in enumerate(STATEMENTS)]
(W / "cc.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
(W / "train.pool.jsonl").write_text("".join(json.dumps({"id": r["id"]}) + "\n" for r in rows[:12]), encoding="utf-8")
(W / "heldout.pool.jsonl").write_text("".join(json.dumps({"id": r["id"]}) + "\n" for r in rows[12:]), encoding="utf-8")
print(len(rows), "tasks")
