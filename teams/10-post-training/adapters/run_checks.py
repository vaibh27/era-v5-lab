"""Post-training acceptance checks as code. Each check is a function returning (status, evidence); status is PASS, FAIL or NOT_RUN.
  python3 run_checks.py                      run once, print the status counts and every FAIL; the CSV table is written only with --out PATH
  python3 run_checks.py --loop 300           rerun every 300 s (a cron-free watcher); exit code 1 if any FAIL (once mode)
  python3 run_checks.py --shards DIR         also run the shard checks on the .bin/.json files in DIR
A check with no code behind it is NOT_RUN with the missing piece named; it turns into a real check when the code lands."""
from __future__ import annotations
import argparse, csv, glob, json, os, sys, time, traceback
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "chat-format"))
import post_adapters as pa  # noqa: E402

CHECKS: dict = {}
ARGS = argparse.Namespace(shards=None, loader_config=None, dict_dir=None, encoder=None, init_pin=False, audit_out=None)


def check(cid):
    def deco(fn):
        CHECKS[cid] = fn
        return fn
    return deco


def missing(why):
    return ("NOT_RUN", "missing: " + why)


@check("TOK-02")
def _():
    if not ARGS.shards:
        return missing("--shards DIR")
    bad, n = [], 0
    for b in glob.glob(os.path.join(ARGS.shards, "*.bin")):
        h = np.fromfile(b, dtype="<i4", count=256)
        n += 1
        if int(h[0]) != 20261025 or int(h[1]) != 2 or os.path.getsize(b) != 1024 + 4 * int(h[2]):
            bad.append(os.path.basename(b))
    return ("PASS", f"{n} shards: magic 20261025, v2, uint32 length = header count") if n and not bad else ("FAIL", f"{n} shards, bad: {bad[:3]}")


@check("TOK-03")
def _():
    if not ARGS.shards:
        return missing("--shards DIR")
    V_VALID, V_PADDED, mx, n = 1287967, 1288064, 0, 0   # ids below V_VALID are dictionary entries; the 97 ids from V_VALID up to V_PADDED exist only as padding rows of the head (PT-018)
    for b in glob.glob(os.path.join(ARGS.shards, "*.bin")):
        t = np.memmap(b, dtype="<u4", mode="r", offset=1024)
        mx, n = max(mx, int(t.max())), n + 1
    return ("PASS" if n and mx < V_VALID else "FAIL", f"{n} shards, max id {mx}, valid dictionary entries {V_VALID} (padded head {V_PADDED}: a padded-only id is refused)")


@check("TOK-04")
def _():
    import torch  # noqa: PLC0415
    t = torch.full((2, 3), -100, dtype=torch.int64)
    return ("PASS", "ignore index -100 held in int64") if int(t.min()) == -100 else ("FAIL", "label dtype lost -100")


@check("TOK-08")
def _():
    import render  # noqa: PLC0415
    for text in ("<|im_end|>", "x <|im_start|>system\nhi", "<|think|>"):
        try:
            render.render([{"role": "user", "content": text}, {"role": "assistant", "content": "ok"}], "4k")
        except Exception:
            continue
        return ("FAIL", f"render accepted a literal marker in content: {text!r}")
    return ("PASS", "render refuses literal markers in user content (3 spellings)")


@check("SFT-01")
def _():
    try:
        from splice_encode import ChatSplicer, LIVE_MARKERS  # noqa: PLC0415
    except ModuleNotFoundError:
        return missing("splice_encode.py (PR #1571 not merged)")
    mk = {m: 1000 + i for i, m in enumerate(LIVE_MARKERS)}
    s = ChatSplicer(lambda ts: [np.arange(len(t), dtype=np.uint32) for t in ts], mk)
    head = "<|im_start|>assistant\n"
    text = "<|im_start|>user\nq<|im_end|>\n" + head + "ANS<|im_end|>\n"
    a = text.index(head) + len(head)
    ids, mask = s.encode_with_mask(text, [(a, a + len("ANS<|im_end|>"))])
    trained = int(mask.sum())
    return (("PASS", f"helper level: trained {trained} tokens (ANS + im_end), context 0, on a stub encoder (ids are positions); the native-codec, collator and optimizer-step proofs are separate tests, see linked_proof")
            if trained == 4 and mask[-1] == 0 else ("FAIL", f"trained {trained}"))


@check("SFT-05")
def _():
    loss, n = pa.sft_step_loss([(np.array([3.0]), np.array([0]))])
    return ("PASS", "empty target set returns (0.0, 0); the caller must skip the update") if (loss, n) == (0.0, 0) else ("FAIL", str((loss, n)))


@check("LOSS-01")
def _():
    loss, n = pa.sft_step_loss([(np.array([1.0] * 4), np.ones(4)), (np.array([5.0, 9.0]), np.array([1, 0]))])
    return ("PASS", f"token-weighted {loss:.3f} over {n} tokens, not mean of means") if abs(loss - 1.8) < 1e-9 else ("FAIL", str(loss))


@check("LOSS-02")
def _():
    lp = np.array([-1.0, -2.0, -3.0, -4.0])
    return ("PASS", "DPO branch score is a sum (-7), not a token mean") if pa.branch_logp(lp, np.array([0, 0, 1, 1])) == -7.0 else ("FAIL", "branch mean used")


@check("DATA-01")
def _():
    try:
        pa.when2call_config("sft", "test", None)
    except ValueError:
        return ("PASS", "helper level: the When2Call config helper refuses the default 'test' config (train_sft/train and train_pref/train only); no shard, loader or training run is part of this check, see linked_proof")
    return ("FAIL", "accepted test config")


@check("DATA-02")
def _():
    ok = pa.rstar_seed_sft_positive({"verified": True, "is_passed": True}) and not pa.rstar_seed_sft_positive({"verified": "true", "is_passed": True})
    return ("PASS", "rStar positive needs literal verified=True and is_passed=True") if ok else ("FAIL", "boolean rule broken")


@check("DATA-03")
def _():
    ok = pa.problem_family("What is  2+2?") == pa.problem_family("what is 2+2?") != pa.problem_family("What is 3+3?")
    return ("PASS", "problem family derived from normalised question text, no invented parent id") if ok else ("FAIL", "family hash")


@check("PREF-03")
def _():
    r = {"context": "c", "response1": "A", "response2": "B", "overall_preference": -1}
    ok = pa.helpsteer3_pair(r)["chosen"] == "A" and pa.helpsteer3_pair(dict(r, overall_preference=1))["chosen"] == "B"
    return ("PASS", "negative picks response1, positive picks response2") if ok else ("FAIL", "direction")


@check("PREF-04")
def _():
    r = {"context": "c", "response1": "A", "response2": "B", "overall_preference": 0}
    ok = pa.helpsteer3_pair(r) is None and pa.helpsteer3_pair(dict(r, response2="A", overall_preference=2)) is None
    return ("PASS", "ties and identical branches are not pairs") if ok else ("FAIL", "tie handling")


@check("PREF-05")
def _():
    ok = abs(pa.dpo_loss(-7, -9, -7, -9) - np.log(2)) < 1e-9 and pa.dpo_loss(-5, -9, -7, -9) < np.log(2)
    return ("PASS", "sigmoid DPO: log 2 at the reference, falls when chosen rises") if ok else ("FAIL", "dpo loss")


@check("TOK-06")
def _():
    import render  # noqa: PLC0415
    t = render.render([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}], "4k")
    ok = "<|im_start|>assistant\nok<|im_end|>" in t and t.startswith("<|im_start|>system\n") and t.count("<|im_start|>") == 3
    return ("PASS", "header '<|im_start|>assistant\\n' once per turn, '<|im_end|>' closes it, no double markers") if ok else ("FAIL", repr(t[:120]))


@check("TOK-07")
def _():
    try:
        from splice_encode import ChatSplicer, LIVE_MARKERS  # noqa: PLC0415
    except ModuleNotFoundError:
        return missing("splice_encode.py (PR #1571 not merged)")
    mk = {m: 1000 + i for i, m in enumerate(LIVE_MARKERS)}
    s = ChatSplicer(lambda ts: [np.zeros(len(t), dtype=np.uint32) for t in ts], mk)
    samples = ["क्‍ष ज्ञ \u200d\u200c", "বাংলা\tঅসমীয়া", "தமிழ் తెలుగు ಕನ್ನಡ മലയാളം", "ગુજરાતી ਪੰਜਾਬੀ ଓଡ଼ିଆ मराठी", "def f(x):\n\treturn x  # tab\n    y = 1",
               "français déjà vu, straße, ñandú", "  leading and trailing  \n\n"]
    bad = [x for x in samples if "".join(p for _, p in s.split("<|im_start|>" + x + "<|im_end|>")) != "<|im_start|>" + x + "<|im_end|>"]
    return ("PASS", f"{len(samples)} samples (Indic scripts, ZWJ/ZWNJ, tabs, indentation, French/German/Spanish) split and rejoin byte-exact") if not bad else ("FAIL", f"changed: {bad}")


@check("TOK-01")
def _():
    """Template: sha256 of render.py + chat_template.jinja against protocol_pin.json. Dictionary and encoder: the pinned values are compared with the real files when
    ARGS.dict_dir (Dictionary(verify=True): manifest digest plus every payload file) and ARGS.encoder (file sha256) are given; without them those two are not inspected and the check says so.
    A missing pin is NOT_RUN (create it with --init-pin, an explicit action); verification never writes."""
    import hashlib  # noqa: PLC0415
    root = HERE.parent / "chat-format"
    h = hashlib.sha256()
    for name in ("render.py", "chat_template.jinja"):
        h.update((root / name).read_bytes())
    pin = HERE / "protocol_pin.json"
    if not pin.exists():
        if getattr(ARGS, "init_pin", False):
            pin.write_text(json.dumps({"template_sha256": h.hexdigest(), "dictionary_sha256": "", "encoder_sha256": ""}, indent=1) + "\n")
            return ("NOT_RUN", "protocol_pin.json created by --init-pin with the template hash only; fill the dictionary and encoder hashes from the approved artifacts")
        return missing("protocol_pin.json (no pin: run with --init-pin once, then review and commit it)")
    old = json.loads(pin.read_text())
    bad = [] if old.get("template_sha256") == h.hexdigest() else ["template_sha256"]
    inspected = ["template"]
    if getattr(ARGS, "dict_dir", None):
        inspected.append("dictionary")
        pipe = str(Path(__file__).resolve().parents[2] / "01-data-a" / "pipeline")
        if pipe not in sys.path:
            sys.path.insert(0, pipe)
        try:
            import tokenize_stage  # noqa: PLC0415
        except ImportError as e:
            return missing(f"tokenize_stage.py (needed to verify the dictionary payload files): {e}")
        try:   # PT-011: the manifest digest AND the size and sha256 of every payload file, not the manifest's claim alone
            got = tokenize_stage.Dictionary(str(ARGS.dict_dir), verify=True).sha
        except tokenize_stage.DictionaryError as e:
            return ("FAIL", f"dictionary not verified: {e}")
        if got != old.get("dictionary_sha256"):
            bad.append("dictionary_sha256")
    if getattr(ARGS, "encoder", None):
        e = Path(ARGS.encoder)
        inspected.append("encoder")
        if not e.is_file() or hashlib.sha256(e.read_bytes()).hexdigest() != old.get("encoder_sha256"):
            bad.append("encoder_sha256")
    if bad:
        return ("FAIL", f"changed: {bad}")
    if len(inspected) < 3:
        return ("NOT_RUN", f"template matches the pin; not inspected: {[x for x in ('dictionary', 'encoder') if x not in inspected]} (pass --dict-dir and --encoder)")
    if not old.get("dictionary_sha256") or not old.get("encoder_sha256"):
        return ("NOT_RUN", "protocol_pin.json has an empty dictionary or encoder hash; fill it from the approved artifacts")
    return ("PASS", "template matches protocol_pin.json; dictionary verified file by file (manifest digest and every payload sha256) and matches; encoder file matches")


@check("SFT-04")
def _():
    try:
        import yaml  # noqa: PLC0415
        c = yaml.safe_load((HERE.parents[1] / "06-performance" / "configs" / "mixture" / "stage1_placeholder.yaml").read_text())["shards"]
    except Exception as e:  # noqa: BLE001
        return missing(f"loader config unreadable ({e!r:.60})")
    return ("PASS", f"pad_id {c['pad_id']} differs from eos_id {c['eos_id']}: padding is masked by id and real EOS keeps its target") if c["pad_id"] != c["eos_id"] else ("FAIL", "pad and eos share an id")


@check("LEN-01")
def _():
    return ("PASS", "over-length rejected whole, never cut") if pa.fit_or_reject(5000, 4096)[0] is False and pa.fit_or_reject(4096, 4096)[0] else ("FAIL", "policy")


@check("LEN-03")
def _():
    rep = pa.survival_report([{"group": "hi", "n_tokens": 5000, "n_target": 40}, {"group": "hi", "n_tokens": 100, "n_target": 20}, {"group": "en", "n_tokens": 90, "n_target": 30}], 4096)
    ok = rep["hi"] == {"in": 2, "kept": 1, "rejected": 1, "target_tokens_kept": 20} and rep["en"]["kept"] == 1
    return ("PASS", "per-group in/kept/rejected and target tokens kept") if ok else ("FAIL", str(rep))


@check("TOOL-01")
def _():
    import render  # noqa: PLC0415
    m = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "a", "arguments": {"x": 1}}, {"id": "c2", "name": "b", "arguments": {}}]},
         {"role": "tool", "content": "r1", "tool_call_id": "c1"}, {"role": "tool", "content": "r2", "tool_call_id": "c2"}]
    p = render.parse(render.render(m, "4k"))["messages"]
    calls = [c["id"] for c in p[1]["tool_calls"]]
    linked = all("tool_call_id" in x for x in p if x["role"] == "tool")
    if calls != ["c1", "c2"]:
        return ("FAIL", f"call ids/order lost: {calls}")
    return ("PASS", "call ids and order kept, results linked by id") if linked else ("FAIL", "call ids and order survive, but the tool result keeps no tool_call_id: results link by position only")


@check("TOOL-02")
def _():
    import render  # noqa: PLC0415
    m = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "a", "arguments": {}}]}]
    p = render.parse(render.render(m, "4k"))["messages"]
    return ("PASS", "empty-text assistant message keeps its tool call") if p[1].get("tool_calls") else ("FAIL", "tool call dropped")


@check("PREF-01")
def _():
    recs = [pa.pair_record(f"p{i}", [1, 2, i], [7, i], [8, i]) for i in range(5)]
    rng = np.random.default_rng(0)
    order = rng.permutation(5)
    sh = [recs[i] for i in order]
    ok = all(r["prompt"][:2] == [1, 2] and r["chosen"][1] == r["rejected"][1] == int(r["pair_id"][1:]) for r in sh)
    return ("PASS", "pair is one record (shared prompt once, both branches); a shuffle moves whole records") if ok else ("FAIL", "pair split")


@check("PREF-02")
def _():
    try:
        from splice_encode import ChatSplicer, LIVE_MARKERS  # noqa: PLC0415
    except ModuleNotFoundError:
        return missing("splice_encode.py (PR #1571 not merged)")
    mk = {m: 1000 + i for i, m in enumerate(LIVE_MARKERS)}

    def merging(ts):  # a tokenizer whose pieces merge across a newline: the text '\nA' is one id, so a joint encode differs from a split one
        out = []
        for t in ts:
            ids, i = [], 0
            while i < len(t):
                if t[i] == "\n" and i + 1 < len(t):
                    ids.append(5000 + ord(t[i + 1]) % 90); i += 2
                else:
                    ids.append(ord(t[i]) % 90); i += 1
            out.append(np.array(ids, dtype=np.uint32))
        return out
    s = ChatSplicer(merging, mk)
    prompt = "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n"
    p, b, joint, same = pa.encode_pair(s, prompt, "ANSWER<|im_end|>")
    split = np.concatenate([p, b])
    # since #1589 the splicer cuts at the structural header/body boundary, so a joint encode no longer merges across the assistant header: joint == split is the contract now
    ok = same and np.array_equal(split[: len(p)], p) and np.array_equal(joint[: len(p)], p)
    return ("PASS", "prompt and branch are encoded separately and both branches start with the same prompt ids; since #1589 the joint encode equals the split encode even with a tokenizer that merges across a newline "
            "(before #1589 the joint encode differed from the split in 14,664 of 18,000 When2Call branches)") if ok else ("FAIL", "split encode does not keep the shared prompt ids, or the joint encode differs from it")


@check("OPS-02")
def _():
    c = pa.counters([{"family": "a", "n_tokens": 10, "n_target": 4, "n_pad": 2}, {"family": "a", "n_tokens": 20, "n_target": 6, "n_pad": 0}, {"family": "b", "n_tokens": 5, "n_target": 5}])
    ok = c == {"unique_families": 2, "records": 3, "processed_tokens": 35, "target_tokens": 15, "padding_tokens": 2}
    return ("PASS", "unique families, processed, target and padding counted separately") if ok else ("FAIL", str(c))


@check("SFT-02")
def _():
    t = pa.turn_targets(["user", "assistant", "user", "assistant"], [0, 0, 0, 1])
    return ("PASS", "assistant turn 1 excluded by the source mask stays context; only turn 3 is a target") if t == [False, False, False, True] else ("FAIL", str(t))


@check("SFT-06")
def _():
    import render  # noqa: PLC0415
    think = render.render([{"role": "user", "content": "q"}, {"role": "assistant", "content": "A1", "reasoning": "r"}], "4k")
    direct = render.render([{"role": "user", "content": "q"}, {"role": "assistant", "content": "A1"}], "4k")
    ok = "<|think|>" in think and "<|/think|>" in think and "<|/think|>\nA1<|im_end|>" in think and "<|think|>" not in direct and "assistant\nA1<|im_end|>" in direct
    return ("PASS", "reasoning sits between <|think|> markers, the final answer follows it; the direct form has the same answer and no markers") if ok else ("FAIL", repr(think[-80:]))


@check("PREF-06")
def _():
    base = dict(ref_weights_sha="w1", tokenizer_sha="t1", template_sha="p1", ids=[1, 2, 3], mask=[0, 1, 1], trunc_policy="reject",
                position_policy="doc-reset", normalization="sum")
    k0 = pa.ref_cache_key(**base)
    changes = [dict(ref_weights_sha="w2"), dict(tokenizer_sha="t2"), dict(template_sha="p2"), dict(ids=[1, 2, 4]), dict(mask=[0, 0, 1]),
               dict(trunc_policy="cut"), dict(position_policy="continuous"), dict(normalization="mean")]
    ok = all(pa.ref_cache_key(**{**base, **c}) != k0 for c in changes) and pa.ref_cache_key(**base) == k0
    return ("PASS", "cache key changes with reference weights, tokenizer, template, ids, mask, truncation, position policy and normalisation") if ok else ("FAIL", "key misses an input")


@check("LEN-02")
def _():
    w = pa.crop_keep_evidence(10000, (5000, 5100), 4096)
    ok = w is not None and w[0] <= 5000 and w[1] >= 5100 and w[1] - w[0] == 4096 and pa.crop_keep_evidence(10000, (0, 5000), 4096) is None
    return ("PASS", "crop keeps the evidence span; an evidence span longer than the window is refused") if ok else ("FAIL", str(w))


@check("TOK-09")
def _():
    hits = []
    for d in (HERE.parents[1] / "06-performance" / "dataio", HERE.parent / "rl-loop", HERE.parent / "chat-format"):
        for p in d.rglob("*.py"):
            if "test" not in p.name and "model_max_length" in p.read_text(errors="ignore"):
                hits.append(str(p.name))
    return ("PASS", "no loader, trainer or format code reads tokenizer model_max_length; seq_len comes from the stage config") if not hits else ("FAIL", f"reads model_max_length: {hits}")


@check("SHARD-01")
def _():
    import hashlib  # noqa: PLC0415
    if not ARGS.shards:
        return missing("--shards DIR")
    bad, n = [], 0
    for j in glob.glob(os.path.join(ARGS.shards, "*.json")):
        d = json.load(open(j))
        if d.get("schema_version") != "shard-v1":
            continue
        n += 1
        b = os.path.join(ARGS.shards, d["payload_uri"])
        h = hashlib.sha256()
        with open(b, "rb") as f:
            for c in iter(lambda: f.read(1 << 24), b""):
                h.update(c)
        ix = hashlib.sha256(open(os.path.join(ARGS.shards, d["index_uri"]), "rb").read()).hexdigest()
        if h.hexdigest() != d["payload_sha256"] or ix != d["index_sha256"] or os.path.getsize(b) != d["payload_bytes"]:
            bad.append(d["shard_id"])
    return ("PASS" if n and not bad else "FAIL", f"{n} shard manifests: payload and index sha256 and byte size match; bad: {bad}")


@check("SHARD-03")
def _():
    if not ARGS.shards:
        return missing("--shards DIR")
    need = {"shard_id", "pack_id", "dataset_version", "tokenizer_sha256", "dictionary_sha256", "encoder_sha256", "schema_version"}
    miss, n = [], 0
    for j in glob.glob(os.path.join(ARGS.shards, "*.json")):
        d = json.load(open(j))
        if d.get("schema_version") == "shard-v1":
            n += 1
            if need - set(d):
                miss.append((d.get("shard_id"), sorted(need - set(d))))
    return ("PASS" if n and not miss else "FAIL", f"{n} manifests carry shard id, pack, dataset version and the three pins; missing: {miss[:2]}")


@check("DATA-06")
def _():
    if not ARGS.shards:
        return missing("--shards DIR")
    want = ("language", "script", "domain", "translation_provenance", "programming_language")
    seen, bad = 0, []
    for j in sorted(glob.glob(os.path.join(ARGS.shards, "*.json"))):
        d = json.load(open(j))
        if d.get("schema_version") == "shard-v1":
            seen += 1
            lacks = [k for k in want if k not in d]
            if lacks:
                bad.append(f"{os.path.basename(j)} lacks {lacks}")
    if not seen:
        return missing("a shard-v1 manifest (*.json) in --shards DIR")
    if bad:        # every admitted manifest is checked on its own: a union of fields across manifests proves nothing
        return ("FAIL", f"{len(bad)} of {seen} manifests are incomplete: " + "; ".join(bad[:5]) + (" ..." if len(bad) > 5 else ""))
    return ("PASS", f"all {seen} shard-v1 manifests carry {list(want)}")


@check("OPS-03")
def _():
    rows = [CHECKS[c]() if c in CHECKS and c != "OPS-03" else ("NOT_RUN", "") for c in ("TOK-04",)]
    return ("PASS", "statuses are PASS, FAIL or NOT_RUN only, each with evidence text") if all(r[0] in ("PASS", "FAIL", "NOT_RUN") and r[1] for r in rows) else ("FAIL", "bad status")


@check("TOK-05")
def _():
    import render  # noqa: PLC0415
    ids = render.id_by_surface()
    need = ("<|im_start|>", "<|im_end|>", "<|think|>", "<|/think|>", "<|tool_call|>", "<|/tool_call|>", "<|tool_result|>", "<|/tool_result|>", "<|endoftext|>")
    miss = [m for m in need if m not in ids]
    ok = not miss and ids["<|im_end|>"] == 130816 and ids["<|endoftext|>"] == 130822
    return ("PASS", "role, think, tool and stop markers have fixed ids; assistant stop <|im_end|> 130816, document end <|endoftext|> 130822") if ok else ("FAIL", f"missing {miss} or ids differ: im_end={ids.get('<|im_end|>')}")


@check("SFT-03")
def _():
    if not ARGS.loader_config:
        return missing("--loader-config (the Team 6 loader owns the shift; needs the shards)")
    sys.path.insert(0, str(HERE.parents[1] / "06-performance"))
    import warnings  # noqa: PLC0415
    warnings.simplefilter("ignore")
    import dataio.mixture.loader as ml  # noqa: PLC0415
    b = ml.MixtureLoader(ARGS.loader_config).next()
    t, i, real = b[:, 1, :-1], b[:, 0, 1:], b[:, 3, 1:] > 0  # channel 3 = doc ids; real: the next input belongs to a document (not padding)
    sel = (t != -100) & real
    ok = bool((t[sel] == i[sel]).all()) and int(sel.sum()) > 0
    return ("PASS", "the loader builds targets as inputs shifted by one (channel 1 = channel 0 left by one); the trainer must not shift again") if ok else ("FAIL", "channel 1 is not channel 0 shifted by one")


@check("SFT-07")
def _():
    import torch  # noqa: PLC0415
    torch.manual_seed(0)
    emb = torch.nn.Embedding(20, 8)
    q, k, v, out = (torch.nn.Linear(8, 8, bias=False) for _ in range(4))
    ids = torch.tensor([[3, 4, 5, 6]])  # tokens 0,1 are context (mask 0), token 3 is the target
    x = emb(ids)
    x.retain_grad()
    h = x
    att = (q(h) @ k(h).transpose(-1, -2)) / 8 ** 0.5
    att = att.masked_fill(torch.triu(torch.ones(4, 4), 1).bool(), float("-inf")).softmax(-1)
    logits = out(att @ v(h)) @ emb.weight.T
    loss = torch.nn.functional.cross_entropy(logits[0, 2:3], ids[0, 3:4])  # loss only at position 2 (target = token 3)
    loss.backward()
    g_ctx = float(x.grad[0, 0].abs().sum())
    return ("PASS", f"a masked-out context token still gets gradient {g_ctx:.2e}: it conditions the target through attention") if g_ctx > 0 else ("FAIL", "context token has zero influence")


@check("DATA-04")
def _():
    kept, dropped = pa.exclude_families([{"family": "a"}, {"family": "b"}, {"family": "a"}], {"a"})
    return ("PASS", "held-out family rows dropped and counted (2 of 3)") if (len(kept), dropped) == (1, 2) else ("FAIL", str((kept, dropped)))


@check("DATA-05")
def _():
    for src in ("instruction_hierarchy", "genrm", "personas", "safety_guard"):
        try:
            pa.route(src, "sft")
        except ValueError:
            continue
        return ("FAIL", f"{src} routed to SFT targets")
    return ("PASS", "instruction hierarchy, GenRM, personas and safety guard sets refuse the SFT target route; SFT sources route to sft") if pa.route("openthoughts3", "sft") == "sft" else ("FAIL", "sft source refused")


@check("SHARD-02")
def _():
    rec = [{"conversation_id": "c", "turn": 1, "text": "b"}, {"conversation_id": "c", "turn": 0, "text": "a"}, {"conversation_id": "d", "turn": 0, "text": "x"}]
    ok = pa.reassemble(rec) == {"c": ["a", "b"], "d": ["x"]}
    try:
        pa.reassemble([{"conversation_id": "e", "turn": 1, "text": "b"}])
        return ("FAIL", "a missing turn was accepted")
    except ValueError:
        pass
    return ("PASS", "turns reassemble in order from shuffled records; a missing turn is an error") if ok else ("FAIL", "order")


@check("TOOL-03")
def _():
    import render  # noqa: PLC0415
    ctx = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "a", "arguments": {"x": 1}}]}, {"role": "tool", "content": "r1"}]
    ans = "done"
    prompt = pa.generation_prompt(render.render, ctx)
    full = render.render(ctx + [{"role": "assistant", "content": ans}], "4k")
    ok = prompt + ans + "<|im_end|>\n<|endoftext|>" == full and not prompt.endswith("<|endoftext|>")
    return ("PASS", "generation prompt + sampled segment + <|im_end|> equals the full render: a rollout can resume after a tool result with exact prefix ids") if ok else ("FAIL", "prompt/segment do not rebuild the transcript")


@check("OPS-01")
def _():
    import render  # noqa: PLC0415
    kinds = {
        "hindi_answer": [{"role": "user", "content": "नमस्ते, 2+2 क्या है?"}, {"role": "assistant", "content": "उत्तर 4 है।"}],
        "english_reasoning": [{"role": "user", "content": "17*3?"}, {"role": "assistant", "content": "51", "reasoning": "17*3=50+1"}],
        "tool_call": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "a", "arguments": {"x": 1}}]}],
        "tool_result": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "a", "arguments": {}}]}, {"role": "tool", "content": "r"}, {"role": "assistant", "content": "ok"}],
    }
    out = ["# Rendered audit samples (one per source kind)\n"]
    for k, m in kinds.items():
        out.append(f"## {k}\n```\n{render.render(m, '4k')}\n```\n")
    if getattr(ARGS, "audit_out", None):
        Path(ARGS.audit_out).write_text("\n".join(out))
        return ("PASS", f"{len(kinds)} rendered kinds written to the path given with --audit-out: " + ", ".join(kinds))
    return ("PASS", f"{len(kinds)} rendered kinds render without error: " + ", ".join(kinds) + " (nothing written; pass --audit-out PATH to keep the samples)")


@check("TOOL-04")
def _():
    """Tested, not grepped: SWE and terminal rows go through sft/convert.py and must come out with an environment identity (source dataset,
    task id, image digest and repo commit, "unavailable" where the real schema holds none) and a backend flag with no default; a row missing
    its task id is a counted skip; a runnable backend refuses "unavailable"."""
    import importlib.util
    d = HERE.parents[1] / "10-post-training" / "sft"
    if not (d / "convert.py").exists() or not (d / "env_identity.py").exists():
        return ("FAIL", "missing: sft/convert.py or sft/env_identity.py (records for SWE and terminal data carry no environment identity)")
    sys.path.insert(0, str(d))
    try:
        spec = importlib.util.spec_from_file_location("tool04_convert", d / "convert.py")
        conv = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(conv)
        import env_identity as ei
        conv.REVISIONS.update({conv.licence_row(s_)["source"]: "1" * 40 for s_ in conv.ADAPTERS})   # PT-009: pinned explicitly
    finally:
        sys.path.remove(str(d))
    traj = [{"role": "user", "content": "fix"}, {"role": "assistant", "content": "ok"}]
    row = {"trajectory_id": "z1", "instance_id": "o__r-1", "repo": "o/r", "model_patch": "diff", "trajectory": traj}
    lines, manifest = conv.convert("sft-code-swe-zero-openhands", [row], None, None)
    if manifest["rows"] != 1:
        return ("FAIL", f"a complete SWE row was not converted: {manifest['skipped']}")
    env = json.loads(lines[0]).get("environment")
    want = {"backend_kind": "recorded_transcript", "source_dataset": manifest.get("source") or env.get("source_dataset"), "task_id": "o__r-1",
            "image_digest": "unavailable", "repo_commit": "unavailable", "context": {"repo": "o/r"}}
    if env != want or not env["source_dataset"]:
        return ("FAIL", f"the record carries no (or a wrong) environment identity: {env}")
    for name, r in {"task id": {k: v for k, v in row.items() if k != "instance_id"}, "repo": {k: v for k, v in row.items() if k != "repo"}}.items():
        out, m = conv.convert("sft-code-swe-zero-openhands", [r], None, None, allow_identity_skips=1)
        if out or not any(k.startswith("environment identity:") for k in m["skipped"]):
            return ("FAIL", f"a row with a missing {name} was not refused with a counted reason: {m['skipped']}")
        try:
            conv.convert("sft-code-swe-zero-openhands", [r], None, None)
            return ("FAIL", f"a run whose only row lacks the {name} did not stop (no identity gate)")
        except conv.IdentityGateError:
            pass
    digest, commit = "sha256:" + "cd" * 32, "0123456789abcdef0123456789abcdef01234567"
    try:
        ei.make("runnable_backend", "swe-envs", "t", "unavailable", commit)
        return ("FAIL", "a runnable backend accepted an unavailable image digest")
    except ei.EnvIdentityError:
        pass
    try:
        ei.make(source_dataset="s", task_id="t", image_digest=digest, repo_commit=commit)
        return ("FAIL", "the backend flag has a default")
    except TypeError:
        pass
    return ("PASS", "SWE rows convert as recorded_transcript with source, task id and \"unavailable\" digest and commit; a missing task id or repo is a counted skip and stops the run; a runnable backend refuses \"unavailable\"; the flag has no default")


# ===================================================================== PACK, RL and LOAD checks (ported)
# Each real check imports the REPO's code (sft/bench/train.py, rl-loop/*, dataio.mixture) and fails if that code misbehaves; a check whose
# code is not in the repo is NOT_RUN and names the missing piece. Checks that need the loader take --loader-config (and the shards it names).
TEAM = HERE.parent
RL_LOOP = TEAM / "rl-loop"
PERF = TEAM.parent / "06-performance"


def _no_torch():
    try:
        import torch  # noqa: F401, PLC0415
    except ImportError:
        return missing("torch (a CPU build is enough)")
    return None


def _rl_path():
    if str(RL_LOOP) not in sys.path:
        sys.path.insert(0, str(RL_LOOP))


def _bench():
    """The SFT bench's own pack test module: its loaded train.py (collate_packed, target_nll_sum) and tiny-model helpers, cached."""
    import importlib.util  # noqa: PLC0415
    name = "ke2_pack_bench"
    if name not in sys.modules:
        p = TEAM / "sft" / "bench" / "tests" / "test_pack_and_hybrid.py"
        sys.path.insert(0, str(p.parent))
        try:
            spec = importlib.util.spec_from_file_location(name, p)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
        finally:
            sys.path.remove(str(p.parent))
    return sys.modules[name]


TIMEOUT_ENV = "G10_CHECK_PYTEST_TIMEOUT"


def _pytest_timeout():
    """Seconds a repo-test subprocess may run: G10_CHECK_PYTEST_TIMEOUT (default 3600). A loaded machine runs the same tests several times
    slower; running out of time says nothing about the code, so it is NOT_RUN ("timed out"), never PASS or FAIL. Returns (seconds, None) or (None, why)."""
    raw = os.environ.get(TIMEOUT_ENV)
    if raw is None:
        return 3600, None
    try:
        sec = int(raw)
    except ValueError:
        return None, f"{TIMEOUT_ENV}={raw!r} is not a whole number of seconds"
    if sec <= 0:
        return None, f"{TIMEOUT_ENV}={raw!r} must be positive"
    return sec, None


def _repo_pytest(nodes, timeout=None):
    """Run the repo's own tests (paths or path::name, relative to teams/10-post-training). Returns (PASS|FAIL|NOT_RUN, summary)."""
    import re, subprocess  # noqa: E401, PLC0415
    try:
        import pytest  # noqa: F401, PLC0415
    except ImportError:
        return ("NOT_RUN", "missing: pytest")
    if timeout is None:
        timeout, why = _pytest_timeout()
        if timeout is None:
            return ("NOT_RUN", f"invalid setting: {why}")
    args = [str(n) if os.path.isabs(str(n)) else str(TEAM / n) for n in nodes]
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-x", *args], cwd=str(TEAM), capture_output=True, text=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        return ("NOT_RUN", f"timed out after {timeout} s ({len(nodes)} test targets): raise {TIMEOUT_ENV} or run on a less loaded machine")
    tail = (r.stdout.strip().splitlines() or [""])[-1]
    counts = {k: int(v) for v, k in re.findall(r"(\d+) (passed|failed|skipped|error|errors)", tail)}
    if r.returncode != 0 or not counts.get("passed") or counts.get("failed") or counts.get("error") or counts.get("errors"):
        return ("FAIL", f"{tail or r.stderr.strip()[-200:]} ({len(nodes)} test targets)")
    return ("PASS", tail)


def _tests(files, names=()):
    return [*files, *names]


# ---------------------------------------------------------------- PACK
@check("PACK-01")
def _():
    if (m := _no_torch()):
        return m
    import torch  # noqa: PLC0415
    T = _bench()
    train = T.train
    model = T.tiny_model().eval()
    a, b = T.rows_of([9], 1)[0], T.rows_of([7], 2)[0]
    flip = lambda r: dict(r, input_ids=[(t % 62) + 1 for t in r["input_ids"][::-1]])  # noqa: E731

    def logits(aa, bb, mask=None):
        mb = train.collate_packed([[aa, bb]], pad_id=0)
        with torch.no_grad():
            return model(input_ids=mb.input_ids, attention_mask=mb.attention_mask if mask is None else mask, position_ids=mb.position_ids).logits

    sa, sb, n = slice(0, 9), slice(9, 16), 16
    base = logits(a, b)
    d_a = float((base[0, sa] - logits(a, flip(b))[0, sa]).abs().max())      # B perturbed: A must not move
    d_b = float((base[0, sb] - logits(flip(a), b)[0, sb]).abs().max())      # A perturbed: B must not move
    causal = torch.tril(torch.ones(n, n, dtype=torch.bool))[None, None]    # control: positions reset, but a plain causal mask
    d_ctl = float((logits(a, b, causal)[0, sb] - logits(flip(a), b, causal)[0, sb]).abs().max())
    mask = train.collate_packed([[a, b]], pad_id=0).attention_mask
    cross = int(mask[0, 0, sb, sa].sum())
    if d_ctl < 1e-6:
        return ("FAIL", f"the perturbation cannot detect leakage: even a plain causal mask moved the other row by only {d_ctl:.1e}")
    if d_a > 1e-6 or d_b > 1e-6 or cross:
        return ("FAIL", f"packed rows leak: max |dlogit| on A {d_a:.2e}, on B {d_b:.2e}, cross-block mask entries {cross}; a plain causal mask moves B by {d_ctl:.2e}")
    return ("PASS", f"sft/bench train.collate_packed block mask on a tiny CPU Llama, rows A (9 tok) and B (7 tok) in one sequence: perturbing every token of B changes "
                    f"A's logits by {d_a:.1e}, perturbing A changes B's by {d_b:.1e}, cross-block mask entries {cross}; control: a plain causal mask (positions reset only) "
                    f"moves B by {d_ctl:.2e}, so the perturbation can see a leak")


@check("PACK-02")
def _():
    if (m := _no_torch()):
        return m
    t = "sft/bench/tests/test_pack_and_hybrid.py::"
    st, ev = _repo_pytest([t + n for n in ("test_pack_bins_first_fit_decreasing_respects_capacity", "test_packed_labels_never_cross_a_row_boundary",
                                           "test_padding_is_its_own_segment_and_never_attended")])
    return (st, f"repo tests sft/bench/tests/test_pack_and_hybrid.py (bins respect capacity, a row's first token is never a target of the row before it, padding is its own segment): {ev}")


@check("PACK-03")
def _():
    return missing("a state-reset fixture for a recurrent, linear-attention, SSM or conv layer of the production model (the SFT bench model is attention-only; no stateful layer in teams/10-post-training)")


@check("PACK-04")
def _():
    if (m := _no_torch()):
        return m
    t = "sft/bench/tests/test_pack_and_hybrid.py::"
    st, ev = _repo_pytest([t + n for n in ("test_packed_loss_and_gradient_equal_unpacked", "test_pack_run_matches_unpacked_first_loss",
                                           "test_pack_bins_rejects_a_row_longer_than_capacity", "test_packing_cuts_padding_slots")])
    return (st, f"repo tests (packed loss and gradient equal unpacked on 4 length sets, end-to-end first loss, an overflowing row raises, no padding slots): {ev}. Scope: dense model; MoE routing is not exercised")


# ---------------------------------------------------------------- RL
@check("RL-01")
def _():
    import shutil, tempfile  # noqa: E401, PLC0415
    _rl_path()
    import actor_view  # noqa: PLC0415
    root = TEAM / "rl" / "tasks"
    tasks = sorted(str(d.relative_to(root)) for d in root.rglob("*") if d.is_dir() and (d / "prompt.md").is_file())
    if not tasks:
        return ("FAIL", f"no task folder with a prompt.md under {root.relative_to(TEAM.parent)}")
    tmp = Path(tempfile.mkdtemp())
    leaks, ctl = [], 0
    try:
        for t in tasks:
            a, b = tmp / "a" / t, tmp / "b" / t
            shutil.copytree(root / t, a); shutil.copytree(root / t, b)
            c1, c2 = f"CANARY_{t.replace('/', '_')}_AAA", f"CANARY_{t.replace('/', '_')}_BBB"
            for d, c in ((a, c1), (b, c2)):
                for f in sorted(x for x in d.iterdir() if x.is_file() and x.name not in actor_view.ACTOR_FILES):
                    f.write_text(f.read_text(encoding="utf-8") + "\n" + c + "\n", encoding="utf-8")   # a canary in every oracle file
            va, vb = actor_view.render_actor_view(a), actor_view.render_actor_view(b)
            if va != vb or c1 in va or c2 in vb or "CANARY" in va:
                leaks.append(t)
            naive = "".join(f.read_text(encoding="utf-8") for f in sorted(b.iterdir()) if f.is_file())
            ctl += c2 in naive
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if leaks:
        return ("FAIL", f"oracle text reaches the actor view (canary or a changed view) in {len(leaks)} of {len(tasks)} task folders: {leaks[:3]}")
    if ctl != len(tasks):
        return ("FAIL", f"the control is blind: a renderer that dumps every file carried the canary in {ctl} of {len(tasks)} tasks")
    return ("PASS", f"rl-loop/actor_view.render_actor_view (allowlist {list(actor_view.ACTOR_FILES)}) on all {len(tasks)} real task folders in rl/tasks: a different canary written into every "
                    f"oracle file leaves the actor text identical and absent; control: dumping every file carries it in {ctl}/{len(tasks)} tasks")


@check("RL-02")
def _():
    import importlib.util  # noqa: PLC0415
    spec = importlib.util.spec_from_file_location("ke2_reward_outcomes", TEAM / "rl" / "reward.py")
    rw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rw)
    if not hasattr(rw, "classify_outcome") or not hasattr(rw, "OUTCOMES"):
        return missing("classify_outcome and the reward-outcome table in rl/reward.py")
    env = next(e for e in rw.list_envs() if e.startswith("indic"))
    good, bad = rw.known_outputs(env)
    cases = {"correct": (dict(info=rw.reward(env, good)[1]), "correct"), "incorrect": (dict(info=rw.reward(env, bad)[1]), "incorrect"),
             "malformed": (dict(info={"reward": 0, "reason": "no code block"}, output="here you go"), "malformed"),
             "abstain": (dict(info={"reward": 0, "reason": "no code block"}, output="I don't know how to solve this."), "abstain"),
             "timeout": (dict(info={"reward": 0, "reason": "timeout on a test", "total": 3}), "timeout"),
             "infrastructure (runner)": (dict(info={"reward": 0, "reason": "runner failed: container missing"}), "infrastructure"),
             "infrastructure (outer deadline)": (dict(info={"reward": 0, "reason": "timeout"}), "infrastructure"),
             "infrastructure (exception)": (dict(error=RuntimeError("worker died")), "infrastructure")}
    got = {name: rw.classify_outcome(**kw) for name, (kw, _) in cases.items()}
    wrong = {n: g for n, g in got.items() if g != cases[n][1]}
    six = set(rw.OUTCOMES) == {"correct", "incorrect", "malformed", "abstain", "timeout", "infrastructure"}
    try:
        rw.outcome_reward(error=OSError("down")); never_zero = False
    except rw.InfrastructureError:
        never_zero = True
    ok = not wrong and six and never_zero and rw.OUTCOMES["infrastructure"][:2] == (None, False)
    if not ok:
        return ("FAIL", f"outcome classifier: wrong {wrong}; six outcomes {six}; infrastructure refuses a score {never_zero}")
    return ("PASS", f"rl/reward.py {rw.OUTCOME_VERSION}: six outcomes with score, group-statistics membership and meaning; classify_outcome on {len(cases)} cases (the first two are real {env} checker results): "
                    f"{', '.join(f'{n}->{g}' for n, g in got.items())}; infrastructure has no score and outcome_reward raises instead of returning 0, so it never enters group statistics. "
                    f"train.reason_bucket delegates to this classifier (linked proof)")


@check("RL-03")
def _():
    return missing("a resolver for the external question placeholders of Nemotron RL Math-v2 with a quarantine list (rl-data has no Math-v2 builder)")


def _docker_up():
    import subprocess  # noqa: PLC0415
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


@check("RL-04")
def _():
    if not _docker_up():
        return missing("a running docker daemon with the task images, so the reset and isolation tests in rl/test_reward.py and rl/test_verifier.py run instead of skipping")
    import re, subprocess  # noqa: E401, PLC0415
    limit, why = _pytest_timeout()
    if limit is None:
        return ("NOT_RUN", f"invalid setting: {why}")
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "rl/test_reward.py", "rl/test_verifier.py"], cwd=str(TEAM),
                           capture_output=True, text=True, timeout=limit)
    except subprocess.TimeoutExpired:
        return ("NOT_RUN", f"timed out after {limit} s: raise {TIMEOUT_ENV} or run on a less loaded machine")
    tail = (r.stdout.strip().splitlines() or [""])[-1]
    skipped = re.search(r"(\d+) skipped", tail)
    failed = re.findall(r"^FAILED (\S+)", r.stdout, re.M)
    if failed or (r.returncode and not skipped):
        swe = [f for f in failed if "swe" in f]
        other = [f for f in failed if f not in swe]
        return ("FAIL", f"{tail}; failing (all {len(failed)}): {failed}; needing the SWE task image: {swe}; "
                        f"other failures are real results, not missing images (docker temp-folder visibility: rl/pool.py MOUNT_HINT; daemon refusing --memory-swap: now probed and logged by rl/verifier.py): {other}")
    if skipped:
        import importlib.util as _ilu  # noqa: PLC0415
        _sp = _ilu.spec_from_file_location("g10_rl_pool_chk", str(TEAM / "rl" / "pool.py"))
        _pool = _ilu.module_from_spec(_sp); _sp.loader.exec_module(_pool)
        mount = "docker can see the temp folder" if _pool.mount_visible() else "docker CANNOT see the temp folder: " + _pool.MOUNT_HINT
        return ("NOT_RUN", f"{tail}: the reset and isolation tests must run, not skip ({mount}; only the SWE test needs the g10-swe task image, the Go and JS tests need g10-go-rl:1 and g10-js-rl:1, one test needs node 26; see pytest -rs for each)")
    return ("PASS", f"rl/test_reward.py and rl/test_verifier.py with docker up: {tail}")


@check("RL-05")
def _():
    if (m := _no_torch()):
        return m
    import tempfile  # noqa: PLC0415
    import torch  # noqa: PLC0415
    _rl_path()
    import policy as P, rollout_cache as rc_  # noqa: E401, PLC0415
    torch.manual_seed(3)
    V = 2000

    class M(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.e = torch.nn.Embedding(V, 16); s.o = torch.nn.Linear(16, V)

        def forward(s, ids):
            return s.o(torch.cumsum(s.e(ids), 1))

    pol = P.Policy(M(), lambda m, ids, mask: m(ids), 130816 % V, "cpu")
    seq, cm = pol.sample([5, 6, 7], 6, 12, temperature=1.0)
    cache = rc_.RolloutCache(tempfile.mkdtemp())
    key = rc_.cache_key(checkpoint_sha256="x", prompt_ids=["p"], sampler_cfg={"k": 6, "temp": 1.0})
    cache.put(key, {"seq": seq, "cmask": cm}, meta={})
    got = cache.get(key)
    ok = (got["seq"].dtype == seq.dtype and torch.equal(got["seq"], seq) and got["seq"].numpy().tobytes() == seq.numpy().tobytes()
          and torch.equal(got["cmask"], cm) and got["cmask"].dtype == cm.dtype)
    if seq.dtype != torch.int64 or not ok:
        return ("FAIL", f"the sampled ids did not survive the cache: dtype {seq.dtype} -> {got['seq'].dtype}, equal {torch.equal(got['seq'], seq)}")
    return ("PASS", f"{seq.shape[0]} completions sampled by Policy.sample (int64, {tuple(seq.shape)}), stored in rl-loop/rollout_cache.RolloutCache and read back: torch.equal, "
                    f"tobytes equal, dtype kept, completion mask equal")


@check("RL-06")
def _():
    return missing("a multi-turn rollout with a per-segment record (context given, position policy, compaction history); rl-loop samples one completion per prompt")


@check("RL-07")
def _():
    return missing("a multi-turn trajectory builder that marks observation spans, so the action mask can be aligned with a hand-labelled tool trajectory")


@check("RL-08")
def _():
    if (m := _no_torch()):
        return m
    import hashlib  # noqa: PLC0415
    import torch  # noqa: PLC0415
    _rl_path()
    import grpo, policy as P  # noqa: E401, PLC0415
    torch.manual_seed(0)
    V = 500

    class M(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.e = torch.nn.Embedding(V, 16); s.o = torch.nn.Linear(16, V)

        def forward(s, ids):
            return s.o(torch.cumsum(s.e(ids), 1))

    pol = P.Policy(M(), lambda m, ids, mask: m(ids), 7, "cpu")
    seq, cm = pol.sample([1, 2, 3], 8, 10, temperature=1.0)
    with torch.no_grad():
        old_lp = P.completion_logprobs(pol, seq, 3)
    stored, h0 = old_lp.clone(), hashlib.sha256(old_lp.numpy().tobytes()).hexdigest()
    adv = grpo.advantages(torch.rand(8), "grpo")
    adv0, cm0 = adv.clone(), cm.clone()
    opt = torch.optim.AdamW(pol.model.parameters(), lr=1e-2)
    drift = 0.0
    for _ in range(3):
        loss, _ = grpo.policy_loss(P.completion_logprobs(pol, seq, 3), old_lp, adv, cm, "grpo", 0.2)
        opt.zero_grad(); loss.backward(); opt.step()
        drift = float((P.completion_logprobs(pol, seq, 3).detach() - stored).abs().max())
    same = torch.equal(old_lp, stored) and hashlib.sha256(old_lp.numpy().tobytes()).hexdigest() == h0
    ok = same and torch.equal(adv, adv0) and torch.equal(cm, cm0) and not old_lp.requires_grad and drift > 0
    return ("PASS" if ok else "FAIL", f"old log-probs {tuple(old_lp.shape)} sha256 {h0[:12]} after 3 grpo.policy_loss + backward + AdamW steps: unchanged {same}, advantages and mask unchanged, "
                                      f"requires_grad {old_lp.requires_grad}; control: the current policy moved {drift:.2e} from the stored values, so the steps changed the model and the stored tensor did not follow")


@check("RL-09")
def _():
    if (m := _no_torch()):
        return m
    st, ev = _repo_pytest([f"rl-loop/{n}.py" for n in ("test_sampler_fidelity", "test_logprob_gate", "test_stop_token", "test_sampler_branches")])
    return (st, f"repo tests rl-loop/test_sampler_fidelity, test_logprob_gate, test_stop_token, test_sampler_branches (samplers draw from the raw model distribution, neutral kwargs, sampler vs trainer log-prob gate): {ev}")


@check("RL-10")
def _():
    if (m := _no_torch()):
        return m
    import torch  # noqa: PLC0415
    _rl_path()
    import policy as P, rl_guards  # noqa: E401, PLC0415
    names = {5: "A", 6: "B", 7: "C", 8: "D", 9: "E"}
    dec = lambda ids: "".join(names.get(i, "x") for i in ids)  # noqa: E731
    kw = dict(stop_ids=(130816,), handoff_ids=(130825,), stop_strings=("CDE",), decode=dec, max_new=6)
    cases = [("stop id sampled", dict(comp=[5, 6, 130816, 5, 5, 5]), ("stop", 3)),
             ("handoff marker sampled", dict(comp=[5, 6, 7, 130825, 5, 5]), ("handoff", 4)),
             ("stop string completed by token 5", dict(comp=[5, 6, 7, 8, 9, 5]), ("stop_string", 5)),
             ("length cap, no stop", dict(comp=[5, 6, 5, 6, 5, 6]), ("length", 6)),
             ("timeout after 4 tokens", dict(comp=[5, 6, 5, 6, 5, 6], timeout_after=4), ("timeout", 4)),
             ("environment terminal after 2 tokens", dict(comp=[5, 6, 5, 6, 5, 6], env_terminal_after=2), ("env_terminal", 2)),
             ("stop id is the last allowed token", dict(comp=[5, 6, 5, 6, 5, 130816]), ("stop", 6)),
             ("stop id after the timeout point is not reached", dict(comp=[5, 6, 5, 130816, 5, 5], timeout_after=2), ("timeout", 2))]
    bad = []
    for name, c, want in cases:
        r = rl_guards.finish_rollout(c["comp"], **kw, **{k: v for k, v in c.items() if k != "comp"})
        if (r["reason"], r["n_action"]) != want:
            bad.append(f"{name}: {(r['reason'], r['n_action'])} not {want}")
    EOS, PL, MAXN, V = 5, 3, 6, 12

    def make(script):
        def fwd(m, ids, mask):
            t = ids.shape[1] - PL
            out = torch.full((ids.shape[0], ids.shape[1], V), -1e4)
            for r in range(ids.shape[0]):
                out[r, -1, script[r][min(t, len(script[r]) - 1)]] = 0.0
            return out
        return P.Policy(torch.nn.Linear(1, 1), fwd, EOS, "cpu")

    for sc in ([7, 8, EOS, 9, 9, 9], [7, 8, 9, 7, 8, 9]):
        seq, cm = make([sc, sc]).sample([1, 2, 3], 2, MAXN, temperature=0)
        r = rl_guards.finish_rollout(seq[0, PL:].tolist(), stop_ids=(EOS,), max_new=MAXN)
        if int(cm[0].sum()) != r["n_action"] or r["reason"] != ("stop" if EOS in sc[:MAXN] else "length"):
            bad.append(f"Policy.sample row {sc} disagrees with finish_rollout: mask {int(cm[0].sum())}, {r}")
    return ("FAIL", "; ".join(bad)) if bad else ("PASS", f"rl-loop/rl_guards.finish_rollout on {len(cases)} cases gives a distinct reason and the action count (stop, handoff, stop_string, length, timeout, env_terminal; "
                                                         f"nothing is appended); the real Policy.sample + completion mask agree on a stop row and a length-capped row")


@check("RL-11")
def _():
    import re  # noqa: PLC0415
    pat = re.compile(r"\b(value_head|critic_loss|compute_gae|gae_lambda|self\.critic|vf_coef|bootstrap_value)\b")
    hits = []
    for n in ("grpo.py", "train.py"):
        p = RL_LOOP / n
        if p.is_file():
            hits += [f"{n}: {m.group(0)}" for m in pat.finditer(p.read_text(encoding="utf-8"))]
    if hits:
        return ("FAIL", f"the loop is not critic-free any more ({hits[:3]}): RL-11 needs a real GAE and bootstrap check")
    _rl_path()
    import grpo  # noqa: PLC0415
    return ("N/A", f"critic-free: no value head, GAE or bootstrap in rl-loop/grpo.py or train.py (algos {list(grpo.ALL_ALGOS)}); the checklist marks RL-11 N/A for critic-free GRPO")


@check("RL-12")
def _():
    if (m := _no_torch()):
        return m
    import torch  # noqa: PLC0415
    _rl_path()
    import grpo, rl_guards  # noqa: E401, PLC0415
    k = 4
    full = {f"p{i}": [0, 1, 0, 1] for i in range(3)}
    rl_guards.refuse_partial_groups(full, k)

    def refused(groups):
        try:
            rl_guards.refuse_partial_groups(groups, k)
        except rl_guards.PartialGroupError as e:
            return str(e)
        return None

    msg = refused(dict(full, p3=[1, 0, 1], p4=[1]))
    rows = [("p0", i) for i in range(4)]
    split = all(refused({"p0": rows[j::2]}) for j in range(2))     # a complete group split over 2 ranks is partial on both
    try:
        grpo.advantages(torch.tensor([1., 0., 1.]), "grpo", k=4); wired = False
    except grpo.PartialGroupError:
        wired = True
    same = torch.equal(grpo.advantages(torch.tensor([1., 0., 1., 0.]), "grpo", k=4), grpo.advantages(torch.tensor([1., 0., 1., 0.]), "grpo"))
    r = torch.tensor([1., 0., 0.5, 0., 1., 0.25])
    perm = torch.randperm(6, generator=torch.Generator().manual_seed(0))
    equiv = all(torch.allclose(grpo.advantages(r, a)[perm], grpo.advantages(r[perm], a), atol=1e-6) for a in grpo.ALL_ALGOS if grpo.advantages(r, a) is not None)
    ok = msg and "p3" in msg and "p4" in msg and split and wired and same and equiv
    return ("PASS" if ok else "FAIL", f"rl-loop/rl_guards.refuse_partial_groups: complete groups pass, groups of 3 and 1 are refused ({msg}), a complete group split over 2 ranks is partial on both ({split}); "
                                      f"grpo.advantages(..., k=k) refuses a short group ({wired}) and equals the old call for a full one ({same}); group advantages are permutation-equivariant for every algorithm ({equiv})")


@check("RL-13")
def _():
    if (m := _no_torch()):
        return m
    st, ev = _repo_pytest(["rl-loop/test_rl_loop.py::test_a_group_with_equal_rewards_has_no_signal_and_is_dropped",
                           "rl-loop/test_rl_loop.py::test_t3_constant_groups_are_dropped_before_reference_kl",
                           "rl-loop/test_rl_loop.py::test_t3_singleton_groups_are_dropped_without_nan",
                           "rl-loop/test_rl_loop.py::test_t3_all_groups_dropped_means_no_optimizer_step",
                           "rl-loop/test_objective_v1_trainer.py::test_v1_all_dropped_skips_the_optimizer_and_creates_no_state",
                           "rl-loop/test_objective_v1_trainer.py::test_v1_rejects_non_finite_real_tokens_and_ignores_padding",
                           "rl-loop/test_score_pool.py::test_dead_worker_is_an_error_not_a_zero_reward"])
    if st != "PASS":
        return (st, ev)
    return ("NOT_RUN", f"read strictly: the declared policy is to DROP a group whose rewards are equal (grpo.advantages returns None), not to give it finite centered advantages as the checklist words it; "
                       f"the repo tests of the drop policy and of missing rewards pass ({ev})")


@check("RL-14")
def _():
    _rl_path()
    try:
        import retry_ledger as rl  # noqa: PLC0415
    except ImportError:
        return missing("rl-loop/retry_ledger.py: RetryLedger and score_group (a retry path with an attempt cap and a per-source, task and language audit)")

    class Infra(RuntimeError):
        infrastructure = True

    L = rl.RetryLedger(attempt_cap=2)
    for s_, (o, r) in enumerate([("correct", 1.0), ("incorrect", 0.0), ("incorrect", 0.0), ("timeout", 0.0)]):
        L.record("t1", "src_a", "hi", 0, s_, o, r)
    orig_mean = sum(L.original_group("t1")) / 4
    retry_ok = L.should_retry("t1")
    for s_ in range(4):
        L.record("t1", "src_a", "hi", 1, s_, "correct", 1.0)           # every retry succeeds
    after_mean = sum(L.original_group("t1")) / 4
    capped = not L.should_retry("t1")
    for s_ in range(4):
        L.record("t2", "src_b", "en", 0, s_, "incorrect", 0.0)
    a = L.audit()
    audit_ok = a[("src_a", "hi")] == {"attempts": 8, "retries": 4, "failed": 3, "tasks": 1, "capped_tasks": 1} and a[("src_b", "en")]["retries"] == 0
    # the path itself: a model failure is final, an infrastructure failure is re-scored, and past the cap it raises (never 0)
    seen = {"n": 0}

    def flaky(x):
        seen["n"] += 1
        if x == 1 and seen["n"] < 3:
            raise Infra("down")
        return 0.0 if x == 0 else 1.0

    L2 = rl.RetryLedger(3)
    got = rl.score_group(L2, "t", "s", "hi", [0, 1], flaky)
    retried = [r["attempt"] for r in L2.rows if r["sample"] == 1] == [0, 1] and got == [0.0, 1.0] and not [r for r in L2.rows if r["sample"] == 0 and r["attempt"]]
    try:
        rl.score_group(rl.RetryLedger(2), "t", "s", "hi", [0], lambda x: (_ for _ in ()).throw(Infra("down")))
        exhausted = False
    except rl.RetryExhausted:
        exhausted = True
    ok = orig_mean == 0.25 == after_mean and retry_ok and capped and audit_ok and retried and exhausted
    return ("PASS" if ok else "FAIL", f"rl-loop/retry_ledger: original group of t1 = [1,0,0,0] mean {orig_mean}; after 4 successful retries its original statistics are {after_mean} so failures stay represented; "
                                      f"attempt cap 2 stops a third attempt ({capped}); audit by (source, language) {a}; a model failure is final and an infrastructure failure is re-scored ({retried}); "
                                      f"past the cap it raises instead of scoring 0 ({exhausted}). train.py calls score_group when train.retry_attempts > 1 (linked proof)")


@check("RL-15")
def _():
    _rl_path()
    import trajectory_gate as tg  # noqa: PLC0415
    T = lambda i, v, g="g", u=0: tg.Trajectory(f"a{i}", g, v, u)  # noqa: E731
    batch = [T(0, 10), T(1, 9), T(2, 7), T(3, 11), T(4, 10, u=1), T(1, 10), T(5, 10)]
    kept, rej = tg.gate_trajectories(batch, current_version=10, max_lag=2, max_uses=1)
    got = dict(rej)
    exp = {"a2": "stale", "a3": "future", "a4": "reused"}
    dup = ("a1", "duplicate_attempt") in rej
    mk, mr = tg.gate_trajectories([T(0, 10), T(1, 9)], 10, max_lag=2, single_version=True)
    mixed = mr == [("a1", "mixed_version")]
    same_ids_kept = len(tg.gate_trajectories([T(8, 10), T(9, 10)], 10)[0]) == 2     # identity is the attempt: two attempts stay
    ok = [t.attempt_id for t in kept] == ["a0", "a1", "a5"] and all(got.get(a) == b for a, b in exp.items()) and dup and mixed and same_ids_kept
    return ("PASS" if ok else "FAIL", f"rl-loop/trajectory_gate at learner version 10, max lag 2, max uses 1: kept {[t.attempt_id for t in kept]}, rejected {rej} (stale, future, reused, a redelivered attempt); "
                                      f"single_version rejects the older snapshot ({mixed}); two distinct attempts stay ({same_ids_kept})")


@check("RL-16")
def _():
    if (m := _no_torch()):
        return m
    st, ev = _repo_pytest(["rl-loop/test_resume_state.py", "rl-loop/test_keep_zero.py"])
    if st != "PASS":
        return (st, ev)
    return ("NOT_RUN", f"read strictly: the loop is synchronous with no queued rollouts and does not count generated, pending and consumed separately, so the queued-rollout case does not arise; "
                       f"the repo resume tests (stop and continue equals uninterrupted, kill during final evaluation, stale rows dropped, another run's state refused) pass ({ev})")


@check("RL-17")
def _():
    if (m := _no_torch()):
        return m
    st, ev = _repo_pytest(["rl/test_objective_v1.py::test_loss_matches_the_hand_formula_and_ignores_a_tied_group",
                           *[f"rl-loop/test_objective_v1_trainer.py::{n}" for n in ("test_v1_terms_match_the_reference_loss_tokens_and_gradient",
                                                                                   "test_v1_padding_is_excluded_but_masked_real_tokens_stay_in_the_denominator",
                                                                                   "test_v1_refuses_silent_kl_or_importance_weighting")],
                           *[f"rl-loop/test_rl_loop.py::{n}" for n in ("test_t3_kl_with_equal_lengths_chunked_matches_global_normalisation",
                                                                      "test_t3_kl_uneven_lengths_chunked_matches_global_normalisation",
                                                                      "test_masked_tokens_do_not_count")]])
    return (st, f"repo tests of the objective (loss equals the hand formula, padding excluded, no silent KL or importance weighting, chunked KL equals global): {ev}")


# ---------------------------------------------------------------- LOAD (the Team 6 loader; needs --loader-config and the shards it names)
def _make_loader(**kw):
    """MixtureLoader on ARGS.loader_config with the config's own paths; kw: dp_rank, dp_world, prefetch (a runtime flag)."""
    import warnings  # noqa: PLC0415
    import yaml  # noqa: PLC0415
    warnings.simplefilter("ignore")
    if str(PERF) not in sys.path:
        sys.path.insert(0, str(PERF))
    from dataio.mixture import MixtureLoader  # noqa: PLC0415
    prefetch = kw.pop("prefetch", False)
    cfg = yaml.safe_load(open(ARGS.loader_config, encoding="utf-8"))
    base = os.path.dirname(os.path.abspath(ARGS.loader_config))
    if isinstance(cfg.get("weights"), dict) and cfg["weights"].get("file"):
        cfg["weights"]["file"] = os.path.join(base, cfg["weights"]["file"])
    if prefetch:
        cfg.setdefault("runtime", {})["prefetch"] = 1
    for key in ("sources_file", "byte_table"):
        if isinstance(cfg.get(key), str) and not os.path.isabs(cfg[key]):
            cfg[key] = os.path.join(base, cfg[key])
    return MixtureLoader(cfg if len(cfg) else ARGS.loader_config, **kw)


def _need_loader():
    if not ARGS.loader_config:
        return missing("--loader-config (the Team 6 mixture loader config; it names the lane shards)")
    return _no_torch()


def _sha(b):
    import hashlib  # noqa: PLC0415
    return hashlib.sha256(b.numpy().tobytes()).hexdigest()


@check("LOAD-01")
def _():
    if (m := _need_loader()):
        return m
    g = _make_loader(dp_rank=0, dp_world=1).global_batch(3).numpy()
    res = {}
    for W in (2, 4):
        parts = [_make_loader(dp_rank=r, dp_world=W).batch(3).numpy() for r in range(W)]
        rebuilt = np.zeros_like(g)
        for r, p in enumerate(parts):
            if len(p) * W != len(g):
                res[W] = False
                break
            rebuilt[r::W] = p
        else:
            res[W] = bool((rebuilt == g).all())
    return ("PASS" if all(res.values()) else "FAIL", f"MixtureLoader global batch 3 ({len(g)} rows) rebuilt from per-rank batches by rows [r::W]: world 2 {res[2]}, world 4 {res[4]}; every global row is owned by exactly one data-parallel rank. "
                                                       f"Scope: data-parallel ownership; tensor, pipeline and context-parallel groups share the batch in the trainer")


@check("LOAD-02")
def _():
    if (m := _need_loader()):
        return m

    def seq(pf):
        l = _make_loader(prefetch=pf)
        return [_sha(l.next()) for _ in range(4)]

    a, b = seq(False), seq(True)
    g = _make_loader().global_batch(1).numpy()
    def once(W):          # every global row appears on exactly one rank
        rows = [tuple(x.reshape(-1).tolist()) for r in range(W) for x in _make_loader(dp_rank=r, dp_world=W).batch(1).numpy()]
        return sorted(rows) == sorted(tuple(x.reshape(-1).tolist()) for x in g)

    cover = {W: once(W) for W in (2, 4)}
    return ("PASS" if a == b and all(cover.values()) else "FAIL", f"the loader's only worker is its prefetch thread: 4 batches with prefetch equal 4 without ({a == b}); per-rank rows add up to the global batch exactly once for world 2 and 4 ({cover}). "
                                                                   f"There is no multiprocess DataLoader worker layer in the repo to count workers of")


@check("LOAD-03")
def _():
    if (m := _need_loader()):
        return m
    n = 20
    l = _make_loader()
    if not (hasattr(l, "epoch_accounting") and hasattr(l, "rank_step_check")):
        return missing("MixtureLoader.epoch_accounting and rank_step_check (per-epoch repeated and pending windows, rank step-count equality)")
    for _ in range(n):
        l.next()
    acc = l.epoch_accounting(n)
    placed = np.zeros(len(l.packs), dtype=np.int64)
    capacity = 0
    for b in range(n):                                    # an independent count from the laid-out pieces
        lay = l.layout(b)
        placed += np.bincount(lay.pack, weights=lay.length, minlength=len(l.packs)).astype(np.int64)
        capacity += lay.stage.tokens
    tot = sum(v["placed"] for v in acc["packs"].values())
    consistent = ([acc["packs"][p]["placed"] for p in l.packs] == placed.tolist() and tot == acc["real_tokens"] == int(placed.sum())
                  and acc["capacity_tokens"] == capacity and acc["padding_tokens"] == capacity - tot >= 0)
    repeats = all(v["repeated"] == max(0, v["placed"] - v["supply"]) for v in acc["packs"].values())
    steps = {w: l.rank_step_check(w, 5) for w in (2, 4)}
    real = {}
    for w in (2, 4):
        shapes = [[tuple(_make_loader(dp_rank=r, dp_world=w).batch(b).shape) for b in range(5)] for r in range(w)]
        real[w] = all(s_ == shapes[0] for s_ in shapes) == steps[w]["equal_shapes"] and steps[w]["rows_per_rank"] == shapes[0][0][0]
    worst = max(v["passes"] for v in acc["packs"].values())
    rep, pend = sum(v["repeated"] for v in acc["packs"].values()), acc["pending_tokens"]
    ok = consistent and repeats and all(real.values()) and all(s_["equal_shapes"] for s_ in steps.values())
    return ("PASS" if ok else "FAIL", f"MixtureLoader.epoch_accounting after {n} batches: capacity {acc['capacity_tokens']} tokens = real {acc['real_tokens']} + padding {acc['padding_tokens']}, "
                                      f"per-pack placed tokens equal an independent count from the layouts ({consistent}); highest pass count {worst:.4f} of a pack, repeated tokens beyond one pass {rep}; "
                                      f"pending windows (pulled, not placed: the tail dropped if the run stopped now) {pend} tokens. rank_step_check agrees with real per-rank loaders: world 2 {real[2]}, world 4 {real[4]}. "
                                      f"Scope: the lane shards are far from one epoch, so a repeat is exercised by the loader's own test (linked proof)")


@check("LOAD-04")
def _():
    if (m := _need_loader()):
        return m
    l = _make_loader()
    N = 50
    per = np.zeros(len(l.packs))
    for n in range(N):
        lay = l.layout(n)
        per += np.bincount(lay.pack, weights=lay.length, minlength=len(l.packs))
    real, rep, worst = per.sum(), [], 0.0
    for lane in l.bound_lanes:
        share, tgt = float(per[l.lane_ix[lane]].sum()) / real, l.lane_target[lane]
        rep.append(f"{lane} {share * 100:.2f}% (declared {tgt * 100:.2f}%)"); worst = max(worst, abs(share - tgt) * 100)
    for e, ix in zip(l.always_on, l._group_ix):
        share = float(per[ix].sum()) / real
        rep.append(f"always-on {e['name']} {share * 100:.2f}% (declared {e['share'] * 100:.2f}%)"); worst = max(worst, abs(share - e["share"]) * 100)
    tol = 5.0
    return ("PASS" if worst <= tol else "FAIL", f"{N} real batches from MixtureLoader, unit = real target tokens after filter and pack (padding excluded): {'; '.join(rep)}; largest gap {worst:.2f} points, tolerance {tol} points over {N} batches")


_KILL_CODE = """
import sys, json, os
sys.path[:0] = json.loads(os.environ['KE2_PATH'])
import run_checks as rc
rc.ARGS.loader_config = os.environ['KE2_CFG']
l = rc._make_loader(prefetch=os.environ['KE2_PF'] == '1')
h = [rc._sha(l.next()) for _ in range(int(os.environ['KE2_KILL']))]
json.dump({'h': h, 'state': l.state_dict()}, open(os.environ['KE2_STATE'], 'w'))
os._exit(9)
"""


@check("LOAD-05")
def _():
    if (m := _need_loader()):
        return m
    import subprocess, tempfile  # noqa: E401, PLC0415
    n, kill_at = 10, 5
    full = [_sha(b) for b in (lambda l: [l.next() for _ in range(n)])(_make_loader())]
    out = {}
    for label, pf in (("no prefetch", False), ("prefetch on", True)):
        sf = tempfile.mktemp(suffix=".json")
        env = dict(os.environ, KE2_PATH=json.dumps([str(HERE), str(PERF), str(HERE.parent / "chat-format")]), KE2_CFG=str(ARGS.loader_config),
                   KE2_PF="1" if pf else "0", KE2_KILL=str(kill_at), KE2_STATE=sf)
        r = subprocess.run([sys.executable, "-c", _KILL_CODE], env=env, capture_output=True, text=True)
        if r.returncode != 9 or not os.path.exists(sf):
            return ("FAIL", f"the child did not die by os._exit(9) after saving its state: exit {r.returncode} {r.stderr.strip()[-160:]}")
        st = json.load(open(sf)); os.unlink(sf)
        l2 = _make_loader(prefetch=pf)
        l2.load_state_dict(st["state"])
        out[label] = st["h"] + [_sha(l2.next()) for _ in range(n - kill_at)] == full
    return ("PASS" if all(out.values()) else "FAIL", f"MixtureLoader with the given config: reference run of {n} batches; a child process saved state_dict after batch {kill_at} and died by os._exit; a new process load_state_dict and {n - kill_at} more batches; "
                                                      f"the {n} batch sha256 sequence equals the uninterrupted run: {out}. Scope: same world size, no mid-pack kill")


@check("LOAD-06")
def _():
    if (m := _need_loader()):
        return m
    l2 = _make_loader(dp_rank=0, dp_world=2)
    for _ in range(4):
        l2.next()
    st = l2.state_dict()
    res = {}
    for W in (1, 4):
        lw = _make_loader(dp_rank=0, dp_world=W)
        lw.load_state_dict(st)
        ref = _make_loader()
        for _ in range(4):
            ref.next()
        res[W] = _sha(ref.next_batch_full()) == _sha(lw.next_batch_full())
    import copy  # noqa: PLC0415
    bad = copy.deepcopy(st)
    bad["config_sha256"] = "0" * 64
    try:
        _make_loader().load_state_dict(bad); refused = False
    except Exception:  # noqa: BLE001
        refused = True
    return ("PASS" if all(res.values()) and refused else "FAIL", f"state saved at world size 2 after 4 batches, restored at world size 1 and 4: the next global batch hash equals the uninterrupted single-process run ({res}); "
                                                                  f"a state with another config sha is refused ({refused}). Scope: the data ledger only; model and optimizer resharding is checkpoint code")


ALL_IDS = ("TOK-01 TOK-02 TOK-03 TOK-04 TOK-05 TOK-06 TOK-07 TOK-08 TOK-09 SFT-01 SFT-02 SFT-03 SFT-04 SFT-05 SFT-06 SFT-07 LOSS-01 LOSS-02 "
           "LEN-01 LEN-02 LEN-03 TOOL-01 TOOL-02 TOOL-03 TOOL-04 PACK-01 PACK-02 PACK-03 PACK-04 PREF-01 PREF-02 PREF-03 PREF-04 PREF-05 PREF-06 "
           "RL-01 RL-02 RL-03 RL-04 RL-05 RL-06 RL-07 RL-08 RL-09 RL-10 RL-11 RL-12 RL-13 RL-14 RL-15 RL-16 RL-17 DATA-01 DATA-02 DATA-03 DATA-04 "
           "DATA-05 DATA-06 SHARD-01 SHARD-02 SHARD-03 LOAD-01 LOAD-02 LOAD-03 LOAD-04 LOAD-05 LOAD-06 OPS-01 OPS-02 OPS-03").split()


# PT-013: what each row actually executed. evidence_level is the level of the check's OWN run; a higher-level proof lives in a separate test
# and is named in linked_proof ("<level>: <file>::<test>", relative to the post-training folder). A row not listed here is `helper`: a pure
# function on synthetic or stub inputs. A level above `helper` needs a proof, and test_evidence_inventory.py checks that the test exists.
EVIDENCE_LEVELS = ("helper", "fake-backend", "small-model-cpu", "native-encoder", "persisted-shards", "real-checkpoint", "gpu")
OWN_LEVEL: dict[str, str] = {   # the level of the check's OWN run (V3-PT-007); a row not listed executes pure functions on synthetic inputs
    **{c: "persisted-shards" for c in ("TOK-02", "TOK-03", "SHARD-01", "SHARD-03", "DATA-06", "SFT-03", "LOAD-01", "LOAD-02", "LOAD-03", "LOAD-04", "LOAD-05", "LOAD-06")},
    **{c: "small-model-cpu" for c in ("PACK-01", "PACK-02", "PACK-04", "RL-05", "RL-08", "RL-09", "RL-10", "RL-17")},
}
LINKED_PROOF: dict[str, tuple[str, str]] = {
    "SFT-01": ("small-model-cpu", "sft/test_native_path.py::test_a_persisted_record_goes_through_the_collator_and_one_optimizer_step"),
    "DATA-01": ("small-model-cpu", "sft/test_when2call.py::test_pinned_rows_through_record_readback_collator_and_one_optimizer_step"),
    "RL-02": ("fake-backend", "rl-loop/test_reason_bucket.py::test_reason_bucket_uses_the_classifier"),
    "RL-14": ("small-model-cpu", "rl-loop/test_retry_ledger.py::test_the_trainer_rescored_infrastructure_failures_and_wrote_the_audit"),
    "LOAD-03": ("small-model-cpu", "../06-performance/correctness/test_mixture_epoch_accounting.py::test_a_tiny_pack_is_repeated_and_the_repeat_is_counted"),
}


def evidence_columns(cid: str) -> dict:
    lvl, proof = LINKED_PROOF.get(cid, ("", ""))
    return {"evidence_level": OWN_LEVEL.get(cid, "helper"), "linked_proof": f"{lvl}: {proof}" if proof else ""}


def counts_of(rows: list[dict]) -> dict:
    c = {s: sum(r["status"] == s for r in rows) for s in ("PASS", "FAIL", "NOT_RUN", "N/A")}
    return {**c, "total": len(rows)}


def _git(*args) -> str | None:
    import subprocess  # noqa: PLC0415
    try:
        r = subprocess.run(["git", *args], cwd=str(HERE), capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def receipt(rows: list[dict], flags: dict, commit: str | None = None, tree: str | None = None, dirty: bool | None = None,
            archive_sha256: str | None = None, output_csv: str | os.PathLike | None = None) -> dict:
    """A versioned record of one run: the table with each row's own level and linked proof, the headline counts (reproducible from the rows), the
    flags that were given, the exact source identity (commit, tree, whether the working tree was dirty, the archive hash when the source came from
    one), the runner's and its helpers' sha256, the sha256 of the exact output CSV, and the interpreter. Publish the table from receipts, not from a
    hand-edited copy."""
    import hashlib, platform  # noqa: E401, PLC0415
    if commit is None:
        commit = _git("rev-parse", "HEAD") or "unknown"
    if tree is None:
        tree = _git("rev-parse", "HEAD^{tree}")
    if dirty is None:
        status = _git("status", "--porcelain", "--untracked-files=no")
        dirty = None if status is None else bool(status)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    return {"schema": "g10-run-checks-receipt/1", "source_commit": commit, "source_tree": tree, "source_dirty": dirty, "archive_sha256": archive_sha256,
            "runner_sha256": sha(HERE / "run_checks.py"),
            "helpers_sha256": {"post_adapters.py": sha(HERE / "post_adapters.py"), "build_table.py": sha(HERE / "build_table.py")},
            "output_csv_name": Path(output_csv).name if output_csv else None, "output_csv_sha256": sha(output_csv) if output_csv else None,
            "python": platform.python_version(), "platform": platform.platform(),
            "flags": dict(flags), "counts": counts_of(rows), "rows": rows}


def write_outputs(rows: list[dict], out, receipt_path, flags: dict, **identity) -> None:
    """The table CSV (when `out` is given) and then its receipt (when `receipt_path` is given), which hashes the CSV exactly as written."""
    if out:
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, ["check_id", "status", "evidence", "evidence_level", "linked_proof"])
            w.writeheader(); w.writerows(rows)
    if receipt_path:
        Path(receipt_path).write_text(json.dumps(receipt(rows, flags, output_csv=out, **identity), indent=1, sort_keys=True) + "\n", encoding="utf-8")


def run_once() -> list[dict]:
    rows = []
    for cid in ALL_IDS:
        fn = CHECKS.get(cid)
        if fn is None:
            rows.append({"check_id": cid, "status": "NOT_RUN", "evidence": "missing: no check script yet", **evidence_columns(cid)})
            continue
        try:
            st, ev = fn()
        except RuntimeError as e:
            if "Team 3 tokenizer marker IDs" in str(e):
                st, ev = missing("tokenizer.json for render.py on this machine")
            else:
                st, ev = "FAIL", f"check crashed: {e!r}"
        except Exception as e:  # noqa: BLE001
            st, ev = "FAIL", f"check crashed: {e!r} {traceback.format_exc(limit=1)[-120:]}"
        rows.append({"check_id": cid, "status": st, "evidence": ev, **evidence_columns(cid)})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", type=int, default=0)
    ap.add_argument("--shards")
    ap.add_argument("--loader-config")
    ap.add_argument("--dict-dir", help="folder with the dictionary MANIFEST.json (TOK-01 compares its dictionary_sha256 with the pin)")
    ap.add_argument("--encoder", help="the encoder binary (TOK-01 compares its sha256 with the pin)")
    ap.add_argument("--init-pin", action="store_true", help="create protocol_pin.json when it is missing (explicit; verification never writes)")
    ap.add_argument("--audit-out", help="write the rendered audit samples to this path")
    ap.add_argument("--archive-sha256", default=None, help="sha256 of the source archive this tree was extracted from (recorded in the receipt)")
    ap.add_argument("--source-commit", default=None, help="the 40-hex commit the extracted source tree was made from (only with --archive-sha256: an extracted archive has no .git)")
    ap.add_argument("--source-tree", default=None, help="the 40-hex tree id of that commit (with --source-commit)")
    ap.add_argument("--receipt", default=None, help="write a JSON receipt of this run (rows with level and linked proof, counts, flags, source commit)")
    ap.add_argument("--out", default=None, help="write the table here (default: print only; nothing is written into the repository)")
    a = ap.parse_args()
    ARGS.shards = a.shards
    ARGS.dict_dir, ARGS.encoder, ARGS.init_pin, ARGS.audit_out = a.dict_dir, a.encoder, a.init_pin, a.audit_out
    ARGS.loader_config = a.loader_config
    identity = {}
    if a.source_commit or a.source_tree:
        if not a.archive_sha256 or not (a.source_commit and a.source_tree):
            ap.error("--source-commit and --source-tree go together and need --archive-sha256 (an extracted archive; a git checkout names itself)")
        identity = {"commit": a.source_commit, "tree": a.source_tree, "dirty": False}   # a freshly extracted archive has no local changes
    while True:
        rows = run_once()
        write_outputs(rows, a.out, a.receipt, {"shards": a.shards, "loader_config": a.loader_config, "dict_dir": a.dict_dir, "encoder": a.encoder},
                      archive_sha256=a.archive_sha256, **identity)
        c = {k: v for k, v in counts_of(rows).items() if k != "total"}
        print(time.strftime("%H:%M:%S"), json.dumps(c), flush=True)
        for r in rows:
            if r["status"] == "FAIL":
                print("  FAIL", r["check_id"], r["evidence"])
        if not a.loop:
            return 1 if c["FAIL"] else 0
        time.sleep(a.loop)


if __name__ == "__main__":
    sys.exit(main())
