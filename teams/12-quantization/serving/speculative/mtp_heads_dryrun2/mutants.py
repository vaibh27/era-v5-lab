"""Plant one bug at a time in a copy of mtp_heads_dryrun2.py and check that test_mtp_heads_dryrun2.py fails.

python mutants.py .   (from this folder; writes mutants.txt)"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SRC = Path(sys.argv[1]).resolve()
MUT = [
    ("head A drops the bias in forward", "            z = z + self.lm_bias\n", "            pass\n"),
    ("head A does not keep the bias", 'self.register_buffer("lm_bias", b.detach().float().clone())', "self.lm_bias = None"),
    ("head A bias not saved with the head", "return {k: v.contiguous() for k, v in mh.head_state(head).items()}",
     'return {k: v.contiguous() for k, v in mh.head_state(head).items() if k != "lm_bias"}'),
    ("first row starts with EOS, not BOS", "prev = BOS if start == 0 else ids[start - 1]", "prev = EOS if start == 0 else ids[start - 1]"),
    ("later window does not start with the previous token", "prev = BOS if start == 0 else ids[start - 1]", "prev = BOS"),
    ("window step T, not T-1", "range(0, len(ids), T - 1)", "range(0, len(ids), T)"),
    ("padding is scored", "target[pos >= lens[:, None]] = -100", "target[pos >= 10 ** 9] = -100"),
    ("mask off by one", "target[pos >= lens[:, None]] = -100", "target[pos > lens[:, None]] = -100"),
    ("teacher-forced counts padding", "m2 = target != -100", "m2 = torch.ones_like(target, dtype=torch.bool)"),
    ("base top-1 mask off by one", "m1 = pos < ln[:, None]", "m1 = pos <= ln[:, None]"),
    ("base-greedy agreement misaligned", "hit_g += ((draft == greedy[:, 1:]) & m2).sum().item()", "hit_g += ((draft == greedy[:, :-1]) & m2).sum().item()"),
    ("scored tokens counts padding", "scored += int((target != -100).sum())", "scored += target.numel()"),
    ("optimizer step dropped", "        opt.step()\n", ""),
    ("head file loads with extra tensors", "    assert not res.unexpected_keys, res\n", ""),
    ("head file loads with missing tensors", 'assert not [k for k in res.missing_keys if not k.startswith(("embed.", "head."))], res', "pass"),
    ("card hash of the wrong file", '"safetensors_sha256": sha256_file(dst)', '"safetensors_sha256": sha256_file(src.with_name(src.stem + ".card.json"))'),
    ("card without the proxy label", '"proxy_label": PROXY_LABEL', '"proxy_label": ""'),
    ("SHA256SUMS lists the wrong digest", 'lines.append(f"{sha256_file(p)}  {p.name}")', 'lines.append(f"{sha256_text(p.name)}  {p.name}")'),
    ("prompts shifted in the layout", "rows[:, :PROMPT_LEN] = prompts", "rows[:, 1:PROMPT_LEN + 1] = prompts"),
    ("diverge compares plain with plain", "enumerate(zip(plain, spec))", "enumerate(zip(plain, plain))"),
    ("report does not label the base dtype", "mh.label = lambda r: label(r) + f\" [{r.get('base_dtype', 'bf16')} base]\"", "mh.label = label"),
    ("proxy label loses 'no softcap'", "kept, no softcap; greedy", "kept; greedy"),
    # the t+2 shift in draft_batch and in the training loss, and BOS on the prompts
    ("target is token t+1, not t+2", "    target = ids[:, 2:].clone()\n", "    target = ids[:, 1:-1].clone()\n"),
    ("head is given token t+2 (leaks its target)", "logits = head(h[:, :-2], ids[:, 1:-1])", "logits = head(h[:, :-2], ids[:, 2:])"),
    ("head is given h_{t+1} instead of h_t", "logits = head(h[:, :-2], ids[:, 1:-1])", "logits = head(h[:, 1:-1], ids[:, 1:-1])"),
    ("training loss computed on token t+1", "loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), ignore_index=-100)",
     "loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:-1].reshape(-1), ignore_index=-100)"),
    ("prompts without BOS", "prompts.append([BOS] + ids[:PROMPT_LEN - 1])", "prompts.append(ids[:PROMPT_LEN])"),
]
here = Path(__file__).resolve().parent
lines = []
for name, old, new in MUT:
    d = Path(tempfile.mkdtemp())
    src = (SRC / "mtp_heads_dryrun2.py").read_text()
    assert src.count(old) >= 1, name
    # the adapter finds #1076's file as ../mtp_heads, so keep that layout
    shutil.copytree(SRC.parent / "mtp_heads", d / "mtp_heads", ignore=shutil.ignore_patterns("results", "__pycache__"))
    d = d / "mtp_heads_dryrun2"
    d.mkdir()
    (d / "mtp_heads_dryrun2.py").write_text(src.replace(old, new, 1))
    shutil.copy(SRC / "test_mtp_heads_dryrun2.py", d)
    r = subprocess.run([sys.executable, "-I", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "test_mtp_heads_dryrun2.py"],
                       cwd=d, capture_output=True, text=True)
    out = (r.stdout or "").strip().splitlines()
    lines.append(f"{'KILLED ' if r.returncode else 'SURVIVED'} {name}: {out[-1] if out else ''}")
    print(lines[-1], flush=True)
    shutil.rmtree(d.parent)
(SRC / "mutants.txt").write_text("\n".join(lines) + "\n")
print(f"{sum(l.startswith('KILLED') for l in lines)} of {len(lines)} killed")
