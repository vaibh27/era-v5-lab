"""Offline zero-memory Base Self-Replay generator and SFT JSONL mixer for Team 5 / G10 models.

Generates marker-free continuations directly from a frozen base checkpoint (default T=1.0, top_p=1.0,
top_k=0) and interleaves them deterministically into an existing `sft_g5.py` training JSONL stream.
Training standard causal NLL on these rows adds no extra reference-model memory, no extra optimizer
state, and no external data during Muon-only SFT (Studies 29 and 30).

Usage:
    python capstone/base_self_replay.py \
        --adapter-config <run_folder/adapter.yaml> \
        --chat-train <a4_train.jsonl> \
        --out <output_dir> \
        --replay-frac 0.05 \
        --seq-len 512 \
        --seed 29000
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Sequence

import torch

HERE = Path(__file__).resolve().parent
TEAM10 = HERE.parent
for _p in (TEAM10 / "rl-loop", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

MARKER_NAMES = (
    "im_start",
    "tool_call",
    "tool_result",
    "im_end",
    "endoftext",
    "think",
    "think_end",
    "tool_call_end",
    "tool_result_end",
)


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: Path, rows: Sequence[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    return sha256_file(path)


def required_replay_rows(chat_rows: int, replay_frac: float) -> int:
    if chat_rows <= 0:
        raise ValueError(f"chat_rows must be > 0, got {chat_rows}")
    if not (0.0 < replay_frac < 1.0):
        raise ValueError(f"replay_frac must lie in (0, 1), got {replay_frac}")
    return max(1, int(round(chat_rows * replay_frac / (1.0 - replay_frac))))


def _try_g5_decode(lm: torch.nn.Module):
    if not (hasattr(lm, "blocks") and hasattr(lm, "head")):
        return None
    try:
        import g5_decode as _g5_decode

        _g5_decode.check_supported(lm)
        return _g5_decode
    except Exception:
        return None


@torch.no_grad()
def generate_base_self_replay(
    lm: torch.nn.Module,
    bos_id: int,
    eos_id: int,
    vocab_size: int,
    forbidden_ids: Sequence[int] | set[int],
    *,
    n_rows: int,
    seq_len: int = 512,
    temperature: float = 1.0,
    seed: int = 29000,
    batch_size: int = 64,
    device: str = "cuda",
    use_bf16: bool = True,
    seed_prefixes: Sequence[Sequence[int]] | None = None,
) -> tuple[list[dict], dict]:
    """Sample marker-free continuations from a frozen base LM.

    Uses Team 10's batched KV-cache `g5_decode.forward_rows` when supported by `lm`, falling back to
    full-context forward for generic models. Prefix tokens receive `loss_mask=0` and all generated
    continuation tokens receive `loss_mask=1`.
    """
    if n_rows <= 0:
        raise ValueError(f"n_rows must be > 0, got {n_rows}")
    if seq_len < 2:
        raise ValueError(f"seq_len must be >= 2, got {seq_len}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if abs(temperature - 1.0) > 1e-6:
        warnings.warn(
            f"Base Self-Replay temperature={temperature} != 1.0 departs from exact forward KL "
            "KL(p_base || p_theta); Study 30 showed T=0.8 reduces buffer diversity and worsens retention.",
            UserWarning,
            stacklevel=2,
        )

    t0 = time.monotonic()
    lm.eval()
    forbidden = sorted({int(i) for i in forbidden_ids if 0 <= int(i) < vocab_size})
    forb_tensor = torch.tensor(forbidden, dtype=torch.long, device=device) if forbidden else None
    forbidden_set = set(forbidden)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    amp_enabled = bool(use_bf16 and str(device).startswith("cuda"))
    g5_decode = _try_g5_decode(lm)

    if seed_prefixes:
        clean_prefixes = [list(map(int, p)) for p in seed_prefixes if len(p) > 0]
        if not clean_prefixes:
            raise ValueError("seed_prefixes contained no non-empty prefix")
        prefix_len = len(clean_prefixes[0])
        if any(len(p) != prefix_len for p in clean_prefixes):
            raise ValueError("all seed_prefixes must have equal token length for batched decoding")
        if prefix_len >= seq_len:
            raise ValueError(f"prefix length {prefix_len} must be < seq_len {seq_len}")
    else:
        clean_prefixes = [[int(bos_id)], [int(eos_id)]]
        prefix_len = 1

    rows: list[dict] = []
    uniq_ratios: list[float] = []
    marker_hits = 0

    for start in range(0, n_rows, batch_size):
        bs = min(batch_size, n_rows - start)
        init_rows = [clean_prefixes[(start + i) % len(clean_prefixes)] for i in range(bs)]
        x = torch.tensor(init_rows, dtype=torch.long, device=device)

        if g5_decode is not None:
            caches = [{"size": seq_len} for _ in lm.blocks]
            key_ok = torch.ones((bs, seq_len), dtype=torch.bool, device=device)
            seq_buf = torch.empty((bs, seq_len), dtype=torch.long, device=device)
            seq_buf[:, :prefix_len] = x
            # Prefill prefix tokens
            for p_step in range(prefix_len):
                pos = torch.full((bs, 1), p_step, dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    hidden = g5_decode.forward_rows(lm, x[:, p_step : p_step + 1], caches, p_step, pos, key_ok)[:, -1]
            # Autoregressive continuation
            for step in range(prefix_len - 1, seq_len - 1):
                if step >= prefix_len:
                    pos = torch.full((bs, 1), step, dtype=torch.long, device=device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                        hidden = g5_decode.forward_rows(lm, cur, caches, step, pos, key_ok)[:, -1]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    logits = lm.head(hidden)[:, :vocab_size]
                logits = logits.float()
                if abs(temperature - 1.0) > 1e-6:
                    logits = logits / float(temperature)
                if forb_tensor is not None:
                    logits.index_fill_(-1, forb_tensor, float("-inf"))
                probs = torch.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1, generator=gen)
                seq_buf[:, step + 1] = nxt[:, 0]
                cur = nxt
            seqs = seq_buf.cpu().tolist()
        else:
            for _ in range(seq_len - prefix_len):
                valid = torch.ones_like(x, dtype=torch.bool)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    out = lm(x, valid)
                    logits = (out[0] if isinstance(out, tuple) else out)[:, -1, :vocab_size]
                logits = logits.float()
                if abs(temperature - 1.0) > 1e-6:
                    logits = logits / float(temperature)
                if forb_tensor is not None:
                    logits.index_fill_(-1, forb_tensor, float("-inf"))
                probs = torch.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1, generator=gen)
                x = torch.cat([x, nxt], dim=1)
            seqs = x.cpu().tolist()

        loss_mask = [0] * prefix_len + [1] * (seq_len - prefix_len)
        n_trained = seq_len - prefix_len
        for offset, ids in enumerate(seqs):
            idx = start + offset
            if any(tid in forbidden_set for tid in ids[prefix_len:]):
                marker_hits += 1
            uniq_ratios.append(len(set(ids)) / len(ids))
            rows.append({
                "id": f"base_self_replay_{idx:05d}",
                "input_ids": ids,
                "loss_mask": list(loss_mask),
                "prompt_len": prefix_len,
                "n_tokens": seq_len,
                "n_trained": n_trained,
                "split": "train",
            })

    if marker_hits != 0:
        raise RuntimeError(f"forbidden chat markers leaked into {marker_hits} generated replay rows")

    stats = {
        "n_rows": len(rows),
        "seq_len": seq_len,
        "prefix_len": prefix_len,
        "temperature": float(temperature),
        "seed": int(seed),
        "kv_cached": g5_decode is not None,
        "forbidden_count": len(forbidden),
        "chat_marker_hits": marker_hits,
        "mean_unique_ratio": round(sum(uniq_ratios) / max(len(uniq_ratios), 1), 4),
        "min_unique_ratio": round(min(uniq_ratios), 4) if uniq_ratios else 0.0,
        "seconds": round(time.monotonic() - t0, 2),
    }
    return rows, stats


def mix_chat_and_replay(
    chat_path: Path,
    replay_rows: Sequence[dict],
    out_path: Path,
    replay_frac: float,
) -> dict:
    """Deterministically interleave `replay_frac` fraction of replay rows into a chat training JSONL."""
    chat_rows = [json.loads(line) for line in chat_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    n_chat = len(chat_rows)
    n_rep = required_replay_rows(n_chat, replay_frac)
    if len(replay_rows) < n_rep:
        raise ValueError(f"need {n_rep} replay rows for frac={replay_frac}, got {len(replay_rows)}")
    selected = list(replay_rows[:n_rep])

    # Even deterministic interleaving so any prefix / epoch slice preserves the target mix ratio
    total = n_chat + n_rep
    mixed: list[dict] = []
    c_idx = r_idx = 0
    for pos in range(total):
        want_r = int((pos + 1) * n_rep // total)
        if r_idx < want_r and r_idx < n_rep:
            mixed.append(selected[r_idx])
            r_idx += 1
        else:
            mixed.append(chat_rows[c_idx])
            c_idx += 1
    assert c_idx == n_chat and r_idx == n_rep

    sha = write_jsonl(out_path, mixed)
    chat_tok = sum(int(sum(r["loss_mask"])) for r in chat_rows)
    rep_tok = sum(int(sum(r["loss_mask"])) for r in selected)
    return {
        "mixed_file": out_path.name,
        "mixed_sha256": sha,
        "chat_rows": n_chat,
        "replay_rows": n_rep,
        "total_rows": total,
        "target_replay_row_frac": float(replay_frac),
        "actual_replay_row_frac": round(n_rep / total, 6),
        "chat_supervised_tokens": chat_tok,
        "replay_supervised_tokens": rep_tok,
        "actual_replay_token_frac": round(rep_tok / max(chat_tok + rep_tok, 1), 6),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate marker-free Base Self-Replay rows and mix into SFT JSONL.")
    ap.add_argument("--adapter-config", type=Path, required=True, help="Team 5 run-folder adapter YAML.")
    ap.add_argument("--chat-train", type=Path, required=True, help="Input chat SFT train JSONL.")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for replay.jsonl, mixed_train.jsonl, manifest.json.")
    ap.add_argument("--replay-frac", type=float, default=0.05, help="Target replay row fraction in (0, 1) (default: 0.05).")
    ap.add_argument("--seq-len", type=int, default=512, help="Replay sequence length (default: 512).")
    ap.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature (default: 1.0 for exact forward KL).")
    ap.add_argument("--seed", type=int, default=29000, help="Sampling RNG seed.")
    ap.add_argument("--batch-size", type=int, default=64, help="Generation batch size.")
    ap.add_argument("--device", default="cuda", help="Device (cuda, cpu, mps).")
    ap.add_argument("--no-bf16", action="store_true", help="Disable CUDA BF16 autocast during generation.")
    ap.add_argument("--seed-prefixes-json", type=Path, default=None, help="Optional JSON file with list of equal-length token-ID prefixes.")
    args = ap.parse_args(argv)

    chat_count = sum(1 for line in args.chat_train.read_text(encoding="utf-8").splitlines() if line.strip())
    n_rep = required_replay_rows(chat_count, args.replay_frac)

    import target_adapter as ta

    render = _load("g10_render_for_base_self_replay", TEAM10 / "chat-format" / "render.py")
    bundle = ta.build(args.adapter_config, device=args.device).require_bundle()
    lm = bundle.model
    tok = bundle.artifacts.tokenizer
    native = getattr(bundle, "native", None)
    vocab_size = int(native.valid_vocab_size if native is not None else bundle.spec.get("vocab_size", tok.get_vocab_size()))
    bos_id = tok.token_to_id("<|begin_of_text|>") or int(bundle.special["bos_id"])
    eos_id = tok.token_to_id("<|end_of_text|>") or int(bundle.special["eos_id"])
    marker_ids = [tid for n in MARKER_NAMES if (tid := tok.token_to_id(render.T[n])) is not None]

    seed_prefixes = json.loads(args.seed_prefixes_json.read_text(encoding="utf-8")) if args.seed_prefixes_json else None
    rows, stats = generate_base_self_replay(
        lm, bos_id, eos_id, vocab_size, marker_ids,
        n_rows=n_rep, seq_len=args.seq_len, temperature=args.temperature,
        seed=args.seed, batch_size=args.batch_size, device=args.device,
        use_bf16=not args.no_bf16, seed_prefixes=seed_prefixes,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    replay_path = args.out / "replay.jsonl"
    stats["replay_file"] = replay_path.name
    stats["replay_sha256"] = write_jsonl(replay_path, rows)

    mixed_path = args.out / "mixed_train.jsonl"
    mix_meta = mix_chat_and_replay(args.chat_train, rows, mixed_path, args.replay_frac)

    manifest = {
        "chat_train_sha256": sha256_file(args.chat_train),
        "replay": stats,
        "mix": mix_meta,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("BASE_SELF_REPLAY_OK", json.dumps(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
