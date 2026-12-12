"""Study 29: Zero-memory Base Self-Replay (KL(p_base || p_theta)) and negative-control sequence generators."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import torch


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def generate_base_self_replay(
    lm: torch.nn.Module,
    bos_id: int,
    eos_id: int,
    vocab_size: int,
    forbidden_ids: set[int] | list[int] | tuple[int, ...],
    *,
    n_rows: int = 980,
    seq_len: int = 512,
    seed: int = 29000,
    batch_size: int = 64,
    device: str = "cuda",
    use_bf16: bool = True,
) -> tuple[list[dict], dict]:
    """Sample unconditional T=1.0 sequences directly from frozen Base (x ~ p_base).

    Minimising causal NLL on these rows adds E_{x~p_base}[-log p_theta(x)] = H(p_base) + KL(p_base || p_theta)
    with zero reference-model VRAM during SFT and zero extra optimizer state.
    All G10 chat-marker IDs are masked out before sampling so self-replay never interferes with --marker-rows.
    """
    t0 = time.monotonic()
    lm.eval()
    forbidden = sorted({int(i) for i in forbidden_ids if 0 <= int(i) < vocab_size})
    forb_tensor = torch.tensor(forbidden, dtype=torch.long, device=device) if forbidden else None
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    rows: list[dict] = []
    uniq_ratios: list[float] = []
    marker_hits = 0
    forbidden_set = set(forbidden)

    amp_enabled = use_bf16 and str(device).startswith("cuda")
    seeds_cycle = (int(bos_id), int(eos_id))

    g5_decode = None
    if hasattr(lm, "blocks") and hasattr(lm, "head"):
        try:
            import g5_decode as _g5_decode
            _g5_decode.check_supported(lm)
            g5_decode = _g5_decode
        except Exception:
            g5_decode = None

    for start in range(0, n_rows, batch_size):
        bs = min(batch_size, n_rows - start)
        init = [seeds_cycle[(start + i) % 2] for i in range(bs)]
        x = torch.tensor(init, dtype=torch.long, device=device).unsqueeze(1)
        if g5_decode is not None:
            caches = [{"size": seq_len} for _ in lm.blocks]
            key_ok = torch.ones((bs, seq_len), dtype=torch.bool, device=device)
            seq_buf = torch.empty((bs, seq_len), dtype=torch.long, device=device)
            seq_buf[:, 0] = x[:, 0]
            cur = x
            for step in range(seq_len - 1):
                pos = torch.full((bs, 1), step, dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    hidden = g5_decode.forward_rows(lm, cur, caches, step, pos, key_ok)[:, -1]
                    logits = lm.head(hidden)[:, :vocab_size]
                logits = logits.float()
                if forb_tensor is not None:
                    logits.index_fill_(-1, forb_tensor, float("-inf"))
                probs = torch.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1, generator=gen)
                seq_buf[:, step + 1] = nxt[:, 0]
                cur = nxt
            seqs = seq_buf.cpu().tolist()
        else:
            for _ in range(seq_len - 1):
                valid = torch.ones_like(x, dtype=torch.bool)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    out = lm(x, valid)
                    logits = (out[0] if isinstance(out, tuple) else out)[:, -1, :vocab_size]
                logits = logits.float()
                if forb_tensor is not None:
                    logits.index_fill_(-1, forb_tensor, float("-inf"))
                probs = torch.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1, generator=gen)
                x = torch.cat([x, nxt], dim=1)
            seqs = x.cpu().tolist()
        for offset, ids in enumerate(seqs):
            idx = start + offset
            if any(tid in forbidden_set for tid in ids[1:]):
                marker_hits += 1
            uniq_ratios.append(len(set(ids)) / len(ids))
            rows.append({
                "id": f"s29_base_self_replay_{idx:04d}",
                "input_ids": ids,
                "loss_mask": [0] + [1] * (len(ids) - 1),
                "prompt_len": 1,
                "n_tokens": len(ids),
                "n_trained": len(ids) - 1,
                "split": "train",
            })

    if marker_hits != 0:
        raise RuntimeError(f"forbidden chat markers leaked into {marker_hits} self-replay rows")

    stats = {
        "kind": "base_self_replay_t1",
        "n_rows": len(rows),
        "seq_len": seq_len,
        "seed": seed,
        "bos_id": int(bos_id),
        "eos_id": int(eos_id),
        "forbidden_count": len(forbidden),
        "chat_marker_hits": marker_hits,
        "mean_unique_ratio": round(sum(uniq_ratios) / max(len(uniq_ratios), 1), 4),
        "min_unique_ratio": round(min(uniq_ratios), 4) if uniq_ratios else 0.0,
        "seconds": round(time.monotonic() - t0, 2),
    }
    return rows, stats


def generate_random_token_control(
    vocab_size: int,
    forbidden_ids: set[int] | list[int] | tuple[int, ...],
    *,
    n_rows: int = 434,
    seq_len: int = 512,
    seed: int = 29999,
) -> tuple[list[dict], dict]:
    """Uniform random vocabulary token sequences (negative control defeating H3 gradient-noise)."""
    forbidden_set = {int(i) for i in forbidden_ids if 0 <= int(i) < vocab_size}
    allowed = torch.tensor([i for i in range(vocab_size) if i not in forbidden_set], dtype=torch.long)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    idx = torch.randint(0, len(allowed), (n_rows, seq_len), generator=gen)
    toks = allowed[idx].tolist()
    rows = [
        {
            "id": f"s29_rand_tok_ctrl_{i:04d}",
            "input_ids": seq,
            "loss_mask": [0] + [1] * (len(seq) - 1),
            "prompt_len": 1,
            "n_tokens": len(seq),
            "n_trained": len(seq) - 1,
            "split": "train",
        }
        for i, seq in enumerate(toks)
    ]
    return rows, {
        "kind": "random_token_control",
        "n_rows": len(rows),
        "seq_len": seq_len,
        "seed": seed,
        "allowed_vocab": len(allowed),
        "chat_marker_hits": 0,
    }


def write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    tmp.replace(path)
    return _sha256_file(path)


def build_mixed_train_file(
    chat_path: Path,
    replay_rows: list[dict],
    out_path: Path,
    replay_frac: float,
) -> dict:
    """Append n_rep = round(n_chat * p / (1 - p)) replay rows to a4_train.jsonl (0% returns chat copy)."""
    if not 0.0 <= replay_frac < 0.5:
        raise ValueError(f"replay_frac must be in [0, 0.5), got {replay_frac}")
    chat_rows = [json.loads(line) for line in chat_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if any("mbpp" in r["id"].casefold() for r in chat_rows):
        raise ValueError("MBPP contamination detected in chat_path")
    n_chat = len(chat_rows)
    n_rep = 0 if replay_frac == 0.0 else round(n_chat * replay_frac / (1.0 - replay_frac))
    if n_rep > len(replay_rows):
        raise ValueError(f"need {n_rep} replay rows for frac={replay_frac}, only have {len(replay_rows)}")
    chosen_replay = replay_rows[:n_rep]
    combined = chat_rows + chosen_replay
    digest = write_jsonl(out_path, combined)

    chat_sup = sum(sum(r["loss_mask"]) for r in chat_rows)
    rep_sup = sum(sum(r["loss_mask"]) for r in chosen_replay)
    tot_sup = chat_sup + rep_sup
    return {
        "out_path": str(out_path),
        "sha256": digest,
        "chat_rows": n_chat,
        "replay_rows": n_rep,
        "total_rows": len(combined),
        "target_replay_row_frac": replay_frac,
        "actual_replay_row_frac": round(n_rep / max(len(combined), 1), 6),
        "chat_sup_tokens": chat_sup,
        "replay_sup_tokens": rep_sup,
        "actual_replay_tok_frac": round(rep_sup / max(tot_sup, 1), 6),
    }
