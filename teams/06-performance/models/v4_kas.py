"""Lab 5 design task 1(b): the V4 body with Team 4's KAS v2 head (models/kas_v2.py), unpatched.

V4 is `The-School-of-AI/LLM` at commit V4_COMMIT. Its 2B run (`configs/train_2b.yaml`, no `model.model_name`, so
`scripts/save_init_model.py` picks the "1b" class) builds `lightninglm/models/recurrence_model_1b_non_rev.py:Model1B`:
gated DeltaNet + GSA in a DDDGDDDG pattern, mHC with 4 streams, dense FFN, MTP block, non-reversible.

This module does not copy V4. It imports Model1B from a checkout of that exact commit and refuses any other commit or
a changed model file (V4 stays unpatched, Raj 28 Nov). Fetch it once with `jobs/fetch_v4.sh`; the path comes from
$G6_V4_ROOT (default ~/.cache/era-perf/v4-LLM-2c18402e).

What changes from V4, and only this:
  - the output head: KASHead instead of V4's lm_head (head="kas_v2"); head="dense" keeps V4's lm_head, as the control;
  - the loss is computed here, as V4's train.py does it (`uses_custom_forward` path):
      x = ids[:, :-2], y_ntp = ids[:, 1:-1], y_mtp = ids[:, 2:]
      loss = CE(head(h_ntp), y_ntp) + 0.3 * CE(head(h_mtp), y_mtp) + aux       (EXP_MTP_WEIGHT unset -> 0.3)
    with the same head for NTP and MTP (V4 shares lm_head), in checkpointed position chunks (memory-bounded; V4 uses
    a fused linear CE, which needs a [V, d] weight that the KAS head does not have).
    1(c) (#1069), one change at a time from the 1(b) pin ("chunked", default: one dropout mask per head call, i.e.
    per CE chunk, 2 * ce_chunks per step):
      "chunked_one_mask" (A1): the same chunked CE, but one mask per step, drawn here and passed to every head call
        (KASHead.forward(hidden, keep), OK'd by Team 5 in G5, 30 Nov); the same draw as the fold arms make;
      "fold_chunked" (B) / "fold_fused" (C): fold the KAS head once per forward into W [V, d] + b [V]
        (models/kas_fold.py, one mask), shared by NTP and MTP, then chunked or fused CE on it.
  - embedding: V4's "standard" nn.Embedding. The 2B run uses V4's Kronecker embedding, which needs V4's tokenizer
    files; Team 5's KASInput is held for Raj (#967 open question 2).
Not patched: no document mask, no position ids, no cu_seqlens (finding in teams/06-performance/results/design3_packing.md).

Precision follows V4's DeepSpeed bf16 mode: the body runs with bf16 weights and no autocast (V4's DeltaNet passes q/k
from F.normalize to fla; under autocast they are fp32 while v is bf16, and fla's kernel refuses mixed dtypes).
The trainer keeps fp32 master weights (jobs/run_v4_baseline_1b.py). The KAS head computes in fp32 by design.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

V4_REPO = "https://github.com/The-School-of-AI/LLM"
V4_COMMIT = "2c18402e6394de37b7d6b1a1655c7ca878ad377f"
V4_MODEL_FILE = "lightninglm/models/recurrence_model_1b_non_rev.py"
FLA_COMMIT = "d792da6dd544d28980205817b20535500c3f243e"   # V4 requirements/stable-cu128.txt
MTP_WEIGHT = 0.3                # V4 train.py: EXP_MTP_WEIGHT unset -> 0.3
IGNORE_INDEX = -100
HEADS = ("kas_v2", "dense")
# Loss path of the head (Lab 5 1(c), #1069). chunked = the 1(b) pin: KASHead (or V4's lm_head) in checkpointed position
# chunks, one KAS dropout mask per chunk and per NTP/MTP call. fold_chunked = the KAS head folded once per forward
# (models/kas_fold.py) into W [V, d] + b [V], shared by NTP and MTP (one mask per step), then the same chunked CE on
# h W^T + b. fold_fused = the same fold, then models/linear_ce.py:linear_cross_entropy_fused. Each arm changes one thing
# against the one before it. The fold arms need head="kas_v2".
CE_IMPLS = ("chunked", "chunked_one_mask", "fold_chunked", "fold_fused")

# V4's 2B shape (Model1B ModelConfig defaults at V4_COMMIT), and how the local bring-up scales it down.
V4_2B_SHAPE = dict(hidden_size=4096, num_layers=8, num_deltanet_layers=6, num_gsa_layers=2, delta_v_heads=32,
                   delta_head_dim=128, delta_gate_dim=384, gsa_num_heads=16, gsa_head_dim=256,
                   shared_expert_intermediate_size=2048, n_streams=4)


# Lab rule 6: trainable V4 parameters that get no gradient in V4's own training call, and why (checked at V4_COMMIT,
# torch 2.14.1, fla d792da6, CUDA). The 1(b) baseline keeps them: V4 stays unpatched. Any other parameter without a
# gradient fails the check in jobs/run_v4_baseline_1b.py.
V4_NO_GRAD = {
    r"^body\.(lambda_r_raw|memory_ln\..*|memory_gate_proj\..*)$":
        "memory injection runs only with prev_memory_stream; V4 train.py passes prev_memory_stream=None",
    r"^body\.layers\.\d+\.attn_block\.sublayer\.(b_proj|gk_proj)\.(weight|bias)$":
        "V4 finding: DeltaNet beta / decay-gate projections. On CUDA V4 computes them with fused_beta_gk_proj_triton "
        "(lightninglm/kernels/triton_fused_proj.py), a forward-only Triton kernel with no autograd backward, so they "
        "never train; with the kernel switched off (torch path) they get gradients",
    r"^body\.(layers\.\d+\.attn_block\.sublayer|mtp_block\.attn)\.(W_Iq|W_Ik|W_Iw)\.weight$":
        "GSA lightning indexer: used only to pick the top-k keys (fused_indexer_topk); the selection is not "
        "differentiable and V4 has no indexer loss",
    r"^body\.(layers\.\d+\.attn_block\.sublayer|mtp_block\.attn)\.gate_bias$":
        "GSA indexer gate bias: read only by fused_indexer_topk (top-k selection), as the indexer weights",
}


def explain_no_grad(names) -> tuple[dict, list]:
    """({name: reason} for names V4_NO_GRAD explains, [names it does not explain])."""
    import re
    explained, unexplained = {}, []
    for n in names:
        reason = next((r for pat, r in V4_NO_GRAD.items() if re.match(pat, n)), None)
        (explained.__setitem__(n, reason) if reason else unexplained.append(n))
    return explained, unexplained


def default_root() -> Path:
    return Path(os.environ.get("G6_V4_ROOT", Path.home() / ".cache" / "era-perf" / f"v4-LLM-{V4_COMMIT[:8]}"))


def _git(root: Path, *args) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def check_v4_checkout(root: Path) -> dict:
    """The checkout is V4_COMMIT and the model file is unchanged. Returns the provenance record."""
    if not (root / V4_MODEL_FILE).is_file():
        raise FileNotFoundError(f"V4 checkout not found at {root}; run jobs/fetch_v4.sh (or set G6_V4_ROOT)")
    head = _git(root, "rev-parse", "HEAD")
    if head != V4_COMMIT:
        raise RuntimeError(f"V4 checkout at {root} is {head}, expected {V4_COMMIT}")
    dirty = _git(root, "status", "--porcelain", "--untracked-files=no", "--", "lightninglm")
    if dirty:
        raise RuntimeError(f"V4 checkout has local changes under lightninglm/ (V4 must stay unpatched):\n{dirty}")
    sha = hashlib.sha256((root / V4_MODEL_FILE).read_bytes()).hexdigest()
    return {"v4_repo": V4_REPO, "v4_commit": head, "v4_model_file": V4_MODEL_FILE, "v4_model_sha256": sha}


def import_model1b(root: Path | None = None):
    """(Model1B, ModelConfig, provenance) from the pinned checkout."""
    root = Path(root) if root is not None else default_root()
    prov = check_v4_checkout(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from lightninglm.models import recurrence_model_1b_non_rev as v4    # noqa: E402
    return v4.Model1B, v4.ModelConfig, prov


def v4_config(ModelConfig, vocab_size: int, shape: dict):
    """V4's ModelConfig with the given shape overrides; everything else stays V4's default."""
    c = ModelConfig()
    c.vocab_size = vocab_size
    unknown = [k for k in shape if not hasattr(c, k)]
    if unknown:
        raise KeyError(f"not V4 ModelConfig fields: {unknown}")
    for k, v in shape.items():
        setattr(c, k, v)
    if c.num_deltanet_layers + c.num_gsa_layers != c.num_layers:
        raise ValueError("num_deltanet_layers + num_gsa_layers must equal num_layers")
    # save_init_model.py sets these for every V4 run
    c.moe_backend = "auto"
    c.require_fused_moe_kernel = False
    c.allow_moe_vectorized_fallback = True
    return c


class V4KAS(nn.Module):
    """V4 Model1B body + an output head (kas_v2 or V4's dense lm_head). forward(ids) -> (None, loss, parts)."""

    def __init__(self, *, head: str = "kas_v2", shape: dict | None = None, vocab_size: int = 131072,
                 kas_prior: bool = True, ce_chunks: int = 8, v4_root: Path | None = None, head_bytes=None,
                 ce_impl: str = "chunked"):
        super().__init__()
        if head not in HEADS:
            raise ValueError(f"head={head!r} not in {HEADS}")
        if ce_impl not in CE_IMPLS:
            raise ValueError(f"ce_impl={ce_impl!r} not in {CE_IMPLS}")
        if ce_impl != "chunked" and head != "kas_v2":
            raise ValueError(f"ce_impl={ce_impl!r} changes the KAS head's loss path; it needs head='kas_v2'")
        self.ce_impl = ce_impl
        self.fold_events = None       # (start, end) CUDA events of the last fold, when record_fold_time is set
        self.record_fold_time = False
        self.phase_marks = None       # [(name, CUDA event)] of the last step, when record_phases is set
        self.record_phases = False
        self.profile_labels = False   # torch.profiler record_function labels in forward (jobs/run_v4_baseline_1b.py)
        Model1B, ModelConfig, self.provenance = import_model1b(v4_root)
        self.head_mode, self.ce_chunks, self.vocab_size = head, ce_chunks, vocab_size
        self.v4_cfg = v4_config(ModelConfig, vocab_size, shape or {})
        self.body = Model1B(self.v4_cfg, embedding_type="standard")
        d = self.v4_cfg.hidden_size
        self.prior_identity = None
        if head == "kas_v2":
            from models.kas_v2 import KASCodec, KASHead, initialize_prior, load_kas_table
            rows, lengths = head_bytes if head_bytes is not None else load_kas_table(vocab_size)
            self.kas_codec = KASCodec()
            self.head = KASHead(rows, lengths, d, self.kas_codec)
            if kas_prior:
                self.prior_identity = initialize_prior(self.head, {})
            self.body.lm_head = None        # V4's forward(return_hidden=True) never reads it; no unused [V, d] weight
        else:
            self.head = self.body.lm_head

    def body_to(self, dtype):
        """Cast the V4 body to dtype, as DeepSpeed bf16 does (the dense control's lm_head is part of the body).
        The KAS head is not in the body and keeps fp32 parameters."""
        self.body.to(dtype)
        return self

    @property
    def folds(self) -> bool:
        return self.ce_impl.startswith("fold_")

    def draw_keep(self):
        """Arm chunked_one_mask: the step's tok_u row mask [V, 1], drawn as correction_row_dropout draws it (one
        torch.rand of shape [V, 1] < 1 - p), or None when the head draws none (eval, or tok_dropout 0)."""
        head = self.head
        if not head.training or head.tok_dropout == 0:
            return None
        return torch.rand((head.tok_u.shape[0], 1), device=head.tok_u.device) < 1.0 - head.tok_dropout

    def _logits(self, h, keep=None):
        if self.head_mode == "kas_v2":
            return self.head(h.float(), keep=keep).contiguous().float()
        return self.head(h).float()

    def _ce(self, h, y, fold=None, keep=None):
        """Mean CE over non-ignored targets. fold=None: the head in checkpointed position chunks (bounds the saved
        [N, V] logits), with keep passed to every chunk (None: each head call draws its own mask). fold=(W, b): fp32
        logits h W^T + b, chunked as above (fold_chunked) or fused (fold_fused)."""
        h, y = h.reshape(-1, h.shape[-1]), y.reshape(-1)
        if fold is not None and self.ce_impl == "fold_fused":
            from models.linear_ce import linear_cross_entropy_fused
            W, b = fold
            return linear_cross_entropy_fused(h.float(), W, y, bias=b, chunks=self.ce_chunks,
                                              ignore_index=IGNORE_INDEX)

        if fold is None:
            def piece(hc, yc):
                return F.cross_entropy(self._logits(hc, keep), yc, reduction="sum", ignore_index=IGNORE_INDEX)
        else:
            W, b = fold

            def piece(hc, yc):
                return F.cross_entropy(F.linear(hc.float(), W, b), yc, reduction="sum", ignore_index=IGNORE_INDEX)

        total = sum(torch.utils.checkpoint.checkpoint(piece, hc, yc, use_reentrant=False)
                    for hc, yc in zip(h.chunk(self.ce_chunks), y.chunk(self.ce_chunks)))
        return total / (y != IGNORE_INDEX).sum().clamp_min(1)

    def fold_head(self):
        """(W [V, d], b [V]) of the KAS head, fp32, one dropout mask (models/kas_fold.py)."""
        from models.kas_fold import fold_kas_head
        timed = self.record_fold_time and torch.cuda.is_available() and self.head.W_out.is_cuda
        if timed:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        with torch.autocast(device_type=self.head.W_out.device.type, enabled=False):
            W, b = fold_kas_head(self.head)
        if timed:
            end.record()
            self.fold_events = (start, end)
        return W, b

    def masks_per_step(self, mtp: bool = True) -> int:
        """KAS dropout masks drawn per training forward: one per head call (chunked), one per step
        (chunked_one_mask, fold_*)."""
        if self.head_mode != "kas_v2":
            return 0
        return 1 if self.ce_impl != "chunked" else self.ce_chunks * (2 if mtp else 1)

    def head_loss(self, h_ntp, y_ntp, h_mtp=None, y_mtp=None):
        """(loss, parts): NTP CE + MTP_WEIGHT * MTP CE through the configured ce_impl; the fold arms fold once and
        reuse (W, b) for MTP, as V4 shares lm_head; chunked_one_mask draws one mask and reuses it the same way.
        Split out of forward() so the runner can time the head alone."""
        fold = self.fold_head() if self.folds else None
        keep = self.draw_keep() if self.ce_impl == "chunked_one_mask" else None
        loss_ntp = self._ce(h_ntp, y_ntp, fold, keep)
        loss, parts = loss_ntp, {"loss_ntp": loss_ntp.detach()}
        if h_mtp is not None:
            loss_mtp = self._ce(h_mtp, y_mtp, fold, keep)
            loss = loss + MTP_WEIGHT * loss_mtp
            parts["loss_mtp"] = loss_mtp.detach()
        return loss, parts

    def mark(self, name: str):
        """Phase timing (record_phases): a CUDA event on the current stream, in order. Called from the autograd
        thread too (gradient hooks); the backward runs on the forward's stream, so the events stay in stream order."""
        if self.record_phases and self.phase_marks is not None:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self.phase_marks.append((name, ev))

    def enable_phase_marks(self):
        """Mark the end of the head's backward: when the head's gradient reaches its inputs (aliases of h_ntp, h_mtp;
        hooked in forward) and each time a head parameter's gradient is accumulated (all its uses, the fold included). Autograd
        runs ready nodes in reverse creation order, and the head's nodes are created after the body's, so the head's
        backward finishes before the body's starts; the last such mark is its end."""
        if getattr(self, "_phase_hooks", None) is None:
            head = {id(p) for p in self.head.parameters()}
            self._phase_hooks = [p.register_post_accumulate_grad_hook(lambda _p: self.mark("head_bwd"))
                                 for p in self.head.parameters() if p.requires_grad]
            # The check of that order on every phase step: a mark at each body gradient (phase_times head_first).
            self._phase_hooks += [p.register_post_accumulate_grad_hook(lambda _p: self.mark("body_grad"))
                                  for p in self.parameters() if p.requires_grad and id(p) not in head]
        self.record_phases = True

    def phase_times(self) -> dict:
        """ms per phase of the last step from its marks (needs a synchronize after the step)."""
        m = self.phase_marks
        first = {}
        for name, ev in m:
            first.setdefault(name, ev)
        t0 = first["fwd_start"]
        at = {name: t0.elapsed_time(ev) for name, ev in first.items()}
        head_bwd_end = max(t0.elapsed_time(ev) for name, ev in m if name == "head_bwd")
        names = [name for name, _ in m]
        last_head = max(i for i, name in enumerate(names) if name == "head_bwd")
        first_body = min((i for i, name in enumerate(names) if name == "body_grad"), default=len(names))
        out = {"body_fwd": at["head_start"] - at["fwd_start"], "head_fwd": at["head_end"] - at["head_start"],
               "head_bwd": head_bwd_end - at["bwd_start"], "body_bwd": at["bwd_end"] - head_bwd_end,
               "opt": at["step_end"] - at["bwd_end"], "step": at["step_end"]}
        out["other"] = out["step"] - sum(v for k, v in out.items() if k != "step")
        out["head_first"] = last_head < first_body          # the head's backward ended before any body gradient
        return out

    def forward(self, ids: torch.Tensor):
        """ids: [B, T + 2] token ids. Returns (None, loss, parts) with V4's loss composition."""
        x, y_ntp, y_mtp = ids[:, :-2].contiguous(), ids[:, 1:-1].contiguous(), ids[:, 2:].contiguous()
        if self.record_phases:
            self.phase_marks = []
        label = torch.profiler.record_function if self.profile_labels else (lambda _n: contextlib.nullcontext())
        self.mark("fwd_start")
        with label("v4_body_fwd"):
            h_ntp, h_mtp, aux = self.body(x, next_token_ids=y_ntp, attention_mask=None, return_loss=True,
                                          return_memory=False, prev_memory_stream=None, return_hidden=True)
        self.mark("head_start")
        if self.record_phases:
            # The head reads an alias of each hidden state, so the hook sees the head's own gradient only (h_ntp also
            # feeds V4's MTP branch, so a hook on h_ntp itself would wait for part of the body's backward).
            h_ntp, h_mtp = h_ntp.view_as(h_ntp), h_mtp.view_as(h_mtp)
            for h in (h_ntp, h_mtp):
                h.register_hook(lambda g: self.mark("head_bwd"))
        with label("kas_head_loss_fwd"):
            loss, parts = self.head_loss(h_ntp, y_ntp, h_mtp, y_mtp)
        self.mark("head_end")
        if aux is not None and aux.numel() > 0:
            aux_term = (aux if aux.numel() == 1 else aux.mean()).squeeze().float()
            loss = loss + aux_term
            parts["aux"] = aux_term.detach()
        return None, loss, parts

    def param_counts(self):
        n = sum(p.numel() for p in self.parameters())
        return n, n        # dense FFN: every parameter is active
