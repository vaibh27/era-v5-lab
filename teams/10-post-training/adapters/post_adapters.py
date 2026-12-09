"""Post-training source adapters and loss reductions, each written to one line of ERA_V5_POSTTRAINING_DATA_CONTRACT (7 Dec 2026).
Pure functions on plain rows and tensors. Tested against the documented schemas with small rows; real-row runs are a separate step."""
from __future__ import annotations

from typing import Sequence

import numpy as np


# DATA-01: never use an implicit config. When2Call's default configuration is "test".
WHEN2CALL_TRAIN = {"sft": ("train_sft", "train"), "pref": ("train_pref", "train")}


def when2call_config(kind: str, config: str | None = None, split: str | None = None) -> tuple[str, str]:
    """The (config, split) to load. Refuses anything that is not the named training config and split."""
    if kind not in WHEN2CALL_TRAIN:
        raise ValueError(f"when2call kind must be one of {sorted(WHEN2CALL_TRAIN)}, not {kind!r}")
    want = WHEN2CALL_TRAIN[kind]
    got = (config or want[0], split or want[1])
    if got != want:
        raise ValueError(f"when2call {kind}: config/split {got} is not {want}; the dataset default is 'test'")
    return want


# DATA-02: rStar-Coder seed_sft positives need the literal booleans verified=True and is_passed=True.
def rstar_seed_sft_positive(row: dict) -> bool:
    return row.get("verified") is True and row.get("is_passed") is True


# DATA-03: problem family derived from the question text, never from an invented parent field.
def problem_family(question: str) -> str:
    import hashlib
    norm = " ".join(question.split()).casefold()
    return "pf:" + hashlib.sha256(norm.encode("utf-8")).hexdigest()[:20]


# PREF-03 / PREF-04: HelpSteer3 overall_preference: negative selects response1, positive selects response2, zero is a tie.
def helpsteer3_pair(row: dict) -> dict | None:
    """chosen/rejected from overall_preference. A tie returns None (it is not a strict pair); identical branches also return None."""
    p = row["overall_preference"]
    if not isinstance(p, (int, float)) or isinstance(p, bool):
        raise TypeError("overall_preference must be a number")
    r1, r2 = row["response1"], row["response2"]
    if p == 0 or r1 == r2:
        return None
    chosen, rejected = (r1, r2) if p < 0 else (r2, r1)
    return {"prompt": row["context"], "chosen": chosen, "rejected": rejected, "strength": abs(p)}


# PREF-05: vanilla sigmoid DPO: sum of continuation log-probs per branch (prompt and padding excluded), then the pair loss.
def branch_logp(token_logps: np.ndarray, target_mask: np.ndarray) -> float:
    if token_logps.shape != target_mask.shape:
        raise ValueError("token_logps and target_mask must have the same shape")
    return float((token_logps * (target_mask != 0)).sum())


def dpo_loss(pol_chosen: float, pol_rejected: float, ref_chosen: float, ref_rejected: float, beta: float = 0.1) -> float:
    z = beta * ((pol_chosen - ref_chosen) - (pol_rejected - ref_rejected))
    return float(np.logaddexp(0.0, -z))  # -log sigmoid(z), stable


# SFT-05 / LOSS-01: the token-weighted SFT loss: sum of eligible token losses over the whole effective step / eligible token count.
def sft_step_loss(microbatches: Sequence[tuple[np.ndarray, np.ndarray]]) -> tuple[float, int]:
    """microbatches: (per-token losses, 0/1 mask). Returns (loss, eligible tokens). Zero eligible tokens returns (0.0, 0): the caller must skip the update."""
    total, n = 0.0, 0
    for loss, mask in microbatches:
        m = mask != 0
        total += float(loss[m].sum())
        n += int(m.sum())
    return (total / n if n else 0.0), n


# LEN-01: an overlength example is rejected whole (or routed to a longer profile), never cut in the middle.
def fit_or_reject(n_tokens: int, max_len: int) -> tuple[bool, str]:
    return (True, "fits") if n_tokens <= max_len else (False, f"overlength {n_tokens} > {max_len}")


# LEN-03 / OPS-02: counts per group, so length filtering and target survival are visible.
def survival_report(rows: Sequence[dict], max_len: int) -> dict:
    """rows: dicts with group (language/source/task), n_tokens, n_target. Returns per group in/kept/rejected and target tokens kept."""
    out: dict = {}
    for r in rows:
        g = out.setdefault(r["group"], {"in": 0, "kept": 0, "rejected": 0, "target_tokens_kept": 0})
        g["in"] += 1
        ok, _ = fit_or_reject(r["n_tokens"], max_len)
        g["kept" if ok else "rejected"] += 1
        g["target_tokens_kept"] += r["n_target"] if ok else 0
    return out


# PREF-01: a pair is one record: the shared prompt ids once, both branches after it. Shuffling moves whole records.
def pair_record(pair_id: str, prompt_ids, chosen_ids, rejected_ids) -> dict:
    return {"pair_id": pair_id, "prompt": [int(x) for x in prompt_ids], "chosen": [int(x) for x in chosen_ids], "rejected": [int(x) for x in rejected_ids]}


def counters(records: Sequence[dict]) -> dict:
    """OPS-02: separate counters. records: family, n_tokens (serialized, non-padding), n_target, n_pad."""
    fam = {r["family"] for r in records}
    return {"unique_families": len(fam), "records": len(records), "processed_tokens": sum(r["n_tokens"] for r in records),
            "target_tokens": sum(r["n_target"] for r in records), "padding_tokens": sum(r.get("n_pad", 0) for r in records)}


# SFT-02: source turn mask (Nemotron Chat v4 metadata.train_turns_mask) intersected with assistant spans; excluded turns stay as context.
# An entry must be a literal boolean (True/False, or the integers 1/0), as in sft/convert.py _literal_turn_mask; "false", None or 2 raise.
def turn_targets(roles: Sequence[str], train_turns_mask: Sequence[int]) -> list[bool]:
    if len(roles) != len(train_turns_mask):
        raise ValueError("train_turns_mask must have one entry per turn")
    flags = []
    for i, m in enumerate(train_turns_mask):
        if m is True or m is False:
            flags.append(m)
        elif type(m) is int and m in (0, 1):
            flags.append(bool(m))
        else:
            raise ValueError(f"train_turns_mask[{i}] is not a boolean ({m!r})")
    return [r == "assistant" and m for r, m in zip(roles, flags)]


# PREF-06: a reference-score cache key names everything the score depends on, including the position policy and the loss normalisation
# (PT-008): the same ids and mask scored under another position policy or normalisation are a different score. All arguments are required.
def ref_cache_key(ref_weights_sha: str, tokenizer_sha: str, template_sha: str, ids, mask, trunc_policy: str, *, position_policy: str,
                  normalization: str) -> str:
    import hashlib
    h = hashlib.sha256()
    for part in (ref_weights_sha, tokenizer_sha, template_sha, trunc_policy, position_policy, normalization):
        h.update(part.encode() + b"\x00")
    h.update(np.asarray(ids, dtype=np.uint32).tobytes() + b"\x00" + np.asarray(mask, dtype=np.uint8).tobytes())
    return h.hexdigest()


# LEN-02: crop a long document around its evidence; refuse when the evidence cannot fit.
def crop_keep_evidence(n_tokens: int, evidence: tuple[int, int], max_len: int) -> tuple[int, int] | None:
    a, b = evidence
    if b - a > max_len:
        return None
    start = max(0, min(a - (max_len - (b - a)) // 2, n_tokens - max_len))
    return start, min(n_tokens, start + max_len)


# DATA-04: rows of a held-out problem family are dropped, with the count.
def exclude_families(rows: Sequence[dict], heldout: set) -> tuple[list, int]:
    kept = [r for r in rows if r["family"] not in heldout]
    return kept, len(rows) - len(kept)


# DATA-05: one objective per source. Labels, rubrics and seeds can never be routed to the assistant SFT target.
OBJECTIVE = {"instruction_hierarchy": "judge_rubric", "genrm": "reward_model", "helpsteer3": "preference", "personas": "generation_seed",
             "safety_guard": "classifier", "openthoughts3": "sft", "nemotron_chat_v4": "sft", "rstar_seed_sft": "sft", "rl_math": "rl_prompt"}


def route(source: str, as_objective: str) -> str:
    have = OBJECTIVE.get(source)
    if have is None:
        raise KeyError(f"source {source!r} has no declared objective")
    if have != as_objective:
        raise ValueError(f"{source} is a {have} source, not {as_objective}")
    return have


# SHARD-02: turns of one conversation come back in order from shuffled records; a missing turn is an error.
def reassemble(turn_records: Sequence[dict]) -> dict:
    out: dict = {}
    for r in turn_records:
        out.setdefault(r["conversation_id"], {})[r["turn"]] = r["text"]
    for cid, turns in out.items():
        if sorted(turns) != list(range(len(turns))):
            raise ValueError(f"conversation {cid} is missing a turn: have {sorted(turns)}")
    return {cid: [t[i] for i in range(len(t))] for cid, t in out.items()}


# TOOL-03 / RL: the prompt the policy sees at generation time: the transcript up to the assistant header, with no <|endoftext|> and no answer.
def generation_prompt(render_fn, messages: Sequence[dict], effort: str = "4k") -> str:
    text = render_fn(list(messages), effort)
    eot = "<|endoftext|>"
    if not text.endswith(eot):
        raise ValueError("rendered transcript must end with <|endoftext|>")
    return text[: -len(eot)] + "<|im_start|>assistant\n"


# PREF-02: the token boundary strategy. The prompt (up to and including the assistant header) and each branch are encoded SEPARATELY,
# the same cut a rollout has (prompt ids, then sampled ids). Encoding header and branch as one text gives different ids in most rows.
def encode_pair(splicer, prompt_text: str, branch_text: str):
    """(prompt ids, branch ids, joint ids). Train on prompt + branch; joint is returned only to measure the difference."""
    import numpy as _np
    p = splicer.encode(prompt_text)
    b = splicer.encode(branch_text)
    return p, b, splicer.encode(prompt_text + branch_text), _np.array_equal(_np.concatenate([p, b]), splicer.encode(prompt_text + branch_text))
