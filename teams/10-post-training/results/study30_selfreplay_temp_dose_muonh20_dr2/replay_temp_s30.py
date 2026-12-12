"""Study 30: Temperature-controlled offline Base Self-Replay generator (T != 1.0 ablation of forward KL)."""
from __future__ import annotations

import time
import torch


@torch.no_grad()
def generate_base_self_replay_temp(
    lm: torch.nn.Module,
    bos_id: int,
    eos_id: int,
    vocab_size: int,
    forbidden_ids: set[int] | list[int] | tuple[int, ...],
    *,
    temperature: float = 0.8,
    n_rows: int = 980,
    seq_len: int = 512,
    seed: int = 30080,
    batch_size: int = 64,
    device: str = "cuda",
    use_bf16: bool = True,
) -> tuple[list[dict], dict]:
    """Sample unconditional temperature-scaled sequences from a frozen base checkpoint.

    Uses Team 10's batched KV-cached `g5_decode.forward_rows` path when a supported Team 5 model is
    provided, falling back to full-context forward on generic/mock models.
    All G10 chat-marker token IDs are masked before sampling.
    """
    if temperature <= 0.0:
        raise ValueError("temperature must be > 0")
    t0 = time.monotonic()
    lm.eval()
    forbidden = sorted({int(i) for i in forbidden_ids if 0 <= int(i) < vocab_size})
    forb_tensor = torch.tensor(forbidden, dtype=torch.long, device=device) if forbidden else None
    forbidden_set = set(forbidden)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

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

    rows: list[dict] = []
    uniq_ratios: list[float] = []
    marker_hits = 0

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
                logits = logits.float() / float(temperature)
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
                logits = logits.float() / float(temperature)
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
                "id": f"s30_base_self_replay_T{int(round(temperature * 10)):02d}_{idx:04d}",
                "input_ids": ids,
                "loss_mask": [0] + [1] * (len(ids) - 1),
                "prompt_len": 1,
                "n_tokens": len(ids),
                "n_trained": len(ids) - 1,
                "split": "train",
            })

    if marker_hits != 0:
        raise RuntimeError(f"forbidden chat markers leaked into {marker_hits} T={temperature} replay rows")

    stats = {
        "kind": f"base_self_replay_T{temperature}",
        "temperature": temperature,
        "n_rows": len(rows),
        "seq_len": seq_len,
        "seed": seed,
        "chat_marker_hits": marker_hits,
        "mean_unique_ratio": round(sum(uniq_ratios) / max(len(uniq_ratios), 1), 4),
        "min_unique_ratio": round(min(uniq_ratios), 4) if uniq_ratios else 0.0,
        "seconds": round(time.monotonic() - t0, 2),
    }
    return rows, stats
