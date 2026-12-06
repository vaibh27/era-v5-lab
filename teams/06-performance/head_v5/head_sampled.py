"""Sampled-softmax training loss for the production KAS head over a very large vocabulary (E2 option 1). Exact evaluation stays head_ce.fused_kas_ce (kas_v10).

MATH. The production head scores every row v of the dictionary for a hidden h:
    z_v(h) = beta[len_v] * len_v^-1/2 * sum_{p<len_v} S[row_v[p]*32 + p]  +  unigram_v  +  (tok_c h)^T tok_u_v ,     S = h W_out   (cell (p, b) -> column b*32 + p)
    loss   = CE( softcap(z) ) with softcap(z) = c tanh(z / c), c = 15.
Sampled softmax (Jean et al. 2015, TF sampled_softmax_loss with subtract_log_q): draw M units s_1..s_M i.i.d. from a proposal q (shared by the whole batch).
For a position n with target t_n:   logit_t = zc_t - log(M q_t),  logit_s = zc_s - log(M q_s) (an accidental hit s == t_n is masked to -inf),
    loss_n = -logit_t + logsumexp({logit_t} U {logit_s}).      (zc = softcapped z)
E[sum_s exp(logit_s)] = sum_{v != t} exp(zc_v)  (importance weights 1/(M q_v)), so the denominator is an unbiased estimate of the exact one and the loss is consistent as M grows;
with the candidate set equal to the whole vocabulary and q = 1/V, M q = 1 ... see tests: with M = V candidates enumerated (no sampling) and no correction the loss and gradients equal the exact CE.
NOTE (3 Dec, found by the gate test): with target_correct=True (the E2 setting, TF sampled_softmax_loss) the target logit also has log(M q_t) subtracted, so as M -> infinity the loss converges to the CE whose
denominator EXCLUDES the target, not to the exact CE. With target_correct=False the denominator is exp(z_t) + the unbiased estimate of the rest, and the loss converges to the exact CE (the log of the estimate is
still biased at finite M, Jensen). The E2 runs used target_correct=True; which one trains better is open.
Candidate logits use the incidence form: S[:, cells] summed over positions = S @ B with B [8192, M] holding len^-1/2 at the row's cells (fp32, TF32 matmul off in tests).
"""
import math
import torch
import torch.nn.functional as F

CELLS = 8192


def _incidence(rows, lens, cand, dt=torch.float32):
    """B [8192, M]: B[row[p]*32+p, j] = len^-1/2 for candidate j (positions beyond len are masked). rows uint8 [V,32], lens long [V]."""
    r = rows[cand].long()                                      # [M, 32]
    ln = lens[cand]                                            # [M]
    pos = torch.arange(32, device=rows.device)[None, :]
    valid = pos < ln[:, None]
    cell = r * 32 + pos                                        # column index in S (cell (p, b) -> b*32 + p)
    B = torch.zeros(CELLS, len(cand), device=rows.device, dtype=dt)
    col = torch.arange(len(cand), device=rows.device)[:, None].expand_as(cell)
    B.index_put_((cell[valid], col[valid]), (ln.double().rsqrt().to(dt)[:, None].expand_as(cell))[valid], accumulate=True)
    return B


def logits_rows(head, h, S, rows, lens, cand, B=None):
    """z for candidate rows (shared by all positions): [N, M] (before softcap)."""
    dt = h.dtype
    if B is None: B = _incidence(rows, lens, cand, dt)
    z = (S @ B) * head.beta.to(dt)[lens[cand]][None, :] + head.unigram.to(dt)[cand][None, :]
    z = z + (h @ head.tok_c.to(dt).t()) @ head.tok_u.to(dt)[cand].t()
    return z


def target_logit(head, h, S, rows, lens, y):
    r = rows[y].long(); ln = lens[y]
    pos = torch.arange(32, device=y.device)[None, :]
    cell = r * 32 + pos; valid = pos < ln[:, None]
    dt = h.dtype
    g = torch.gather(S, 1, cell) * valid * ln.double().rsqrt().to(dt)[:, None]
    z = g.sum(1) * head.beta.to(dt)[ln] + head.unigram.to(dt)[y] + ((h @ head.tok_c.to(dt).t()) * head.tok_u.to(dt)[y]).sum(1)
    return z


@torch.compiler.disable
def sampled_ce(head, rows, lens, h, y, q_probs, m, generator=None, softcap=15.0, cand=None, correct=True, target_correct=True):
    """h [N, d], y [N] -> mean sampled-softmax loss (scalar, fp32). q_probs [V] proposal (sums to 1). cand overrides sampling (tests)."""
    V = q_probs.numel()
    h = h if h.dtype == torch.float64 else h.float()
    S = h @ head.W_out.to(h.dtype)                                 # [N, 8192]
    if cand is None:
        cand = torch.multinomial(q_probs, m, replacement=True, generator=generator)
    zc = softcap * torch.tanh(logits_rows(head, h, S, rows, lens, cand) / softcap)            # [N, M]
    zt = softcap * torch.tanh(target_logit(head, h, S, rows, lens, y) / softcap)              # [N]
    if correct:
        lq = torch.log(m * q_probs.to(h.dtype))
        zc = zc - lq[cand][None, :]
        if target_correct: zt = zt - lq[y]
    hit = cand[None, :] == y[:, None]
    zc = zc.masked_fill(hit, float("-inf"))
    lse = torch.logsumexp(torch.cat([zt[:, None], zc], 1), 1)
    return (lse - zt).mean()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Row-sparse variant (E2): tok_u [V, 64] and unigram [V] are NOT optimizer parameters. Only the rows touched by a step (the candidates and the targets, about 16k of 8.47M)
# are gathered into small leaf tensors, get a gradient, and are updated by a row-wise lazy RMS update (one second-moment scalar per row, per-row step count for the bias correction).
# EXCEPTION to the Muon-only policy, tok_u and unigram only (V5 policy is Muon-only; a dense AdamW state for this table is 6.5 GiB and Muon on it about 0.5 s per step).
@torch.compiler.disable
def sampled_ce_sparse(head, rows, lens, h, y, q_probs, m, generator=None, softcap=15.0, target_correct=True):
    dt = torch.float64 if h.dtype == torch.float64 else torch.float32
    h = h.to(dt)
    S = h @ head.W_out.to(dt)
    cand = torch.multinomial(q_probs, m, replacement=True, generator=generator)
    U = torch.unique(torch.cat([cand, y]))
    tu = head.tok_u.data[U].to(dt).clone().requires_grad_(True)
    un = head.unigram.data[U].to(dt).clone().requires_grad_(True)
    cl = torch.searchsorted(U, cand); yl = torch.searchsorted(U, y)
    B = _incidence(rows, lens, cand, dt)
    tc = h @ head.tok_c.to(dt).t()
    zc = (S @ B) * head.beta.to(dt)[lens[cand]][None, :] + un[cl][None, :] + tc @ tu[cl].t()
    zc = softcap * torch.tanh(zc / softcap)
    zt = target_logit_rows(head, h, S, rows, lens, y, un[yl], tu[yl], tc)
    zt = softcap * torch.tanh(zt / softcap)
    lq = torch.log(m * q_probs.to(dt))
    zc = (zc - lq[cand][None, :]).masked_fill(cand[None, :] == y[:, None], float("-inf"))
    ztc = zt - lq[y] if target_correct else zt
    lse = torch.logsumexp(torch.cat([ztc[:, None], zc], 1), 1)
    head._pending.append((U, tu, un))
    return (lse - ztc).mean()


def target_logit_rows(head, h, S, rows, lens, y, un_y, tu_y, tc):
    dt = h.dtype
    r = rows[y].long(); ln = lens[y]
    pos = torch.arange(32, device=y.device)[None, :]
    cell = r * 32 + pos; valid = pos < ln[:, None]
    g = torch.gather(S, 1, cell) * valid * ln.double().rsqrt().to(dt)[:, None]
    return g.sum(1) * head.beta.to(dt)[ln] + un_y + (tc * tu_y).sum(1)


def init_sparse_state(head):
    V = head.out_features
    head._pending = []
    head.register_buffer("_v_tu", torch.zeros(V, device=head.tok_u.device), persistent=False)
    head.register_buffer("_v_un", torch.zeros(V, device=head.tok_u.device), persistent=False)
    head.register_buffer("_n_row", torch.zeros(V, dtype=torch.int32, device=head.tok_u.device), persistent=False)
    head.tok_u.requires_grad_(False); head.unigram.requires_grad_(False)


@torch.no_grad()
def sparse_apply(head, lr, beta2=0.95, eps=1e-8, clip=1.0):
    """lazy row-wise update of the touched rows of tok_u and unigram from the pending gradients (call right after the optimizer step)."""
    for U, tu, un in head._pending:
        if tu.grad is None: continue
        head._n_row[U] += 1
        c = head._n_row[U].to(torch.float32)
        bc = 1.0 - beta2 ** c
        g = tu.grad; head._v_tu[U] = beta2 * head._v_tu[U] + (1 - beta2) * (g * g).mean(1)
        head.tok_u.data[U] -= (lr * g / ((head._v_tu[U] / bc).sqrt()[:, None] + eps)).to(head.tok_u.dtype)
        gu = un.grad; head._v_un[U] = beta2 * head._v_un[U] + (1 - beta2) * gu * gu
        head.unigram.data[U] -= (lr * gu / ((head._v_un[U] / bc).sqrt() + eps)).to(head.unigram.dtype)
    head._pending = []


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Piece 2 (3 Dec): the production call shape. Same maths as sampled_ce / sampled_ce_sparse, but (a) several heads at once (NTP + MTP: pairs [(h_k, y_k, w_k)]) that share ONE candidate sample,
# ONE incidence matrix and one gather of the touched rows, (b) the step's row-dropout scale (head._row_mask = mask / keep, [V, 1], drawn once per step by head.begin_step()) applied to tok_u,
# (c) ignore_index targets skipped (the mean is over the valid rows of each head; none valid = loss 0 and zero gradients), as in head_ce.fused_kas_ce_multi.
@torch.compiler.disable
def sampled_ce_multi(head, rows, lens, pairs, q_probs, m, generator=None, softcap=15.0, target_correct=True, sparse=False, ignore_index=-100, cand=None):
    h0 = pairs[0][0]
    dt = torch.float64 if h0.dtype == torch.float64 else torch.float32
    if cand is None: cand = torch.multinomial(q_probs, m, replacement=True, generator=generator)
    safe = [torch.where(y == ignore_index, torch.zeros_like(y), y) for _, y, _ in pairs]
    U = torch.unique(torch.cat([cand] + safe))
    rs = None
    if head.training and getattr(head, "tok_dropout", 0.0) > 0.0:
        if head._row_mask is None: raise RuntimeError("sampled_ce_multi in training mode needs an open head step (head.begin_step())")
        rs = head._row_mask.to(dt)[U]                                            # [U, 1]
    if sparse:
        tu = head.tok_u.data[U].to(dt).clone().requires_grad_(True); un = head.unigram.data[U].to(dt).clone().requires_grad_(True)
    else:
        tu = head.tok_u.to(dt)[U]; un = head.unigram.to(dt)[U]
    tu_eff = tu * rs if rs is not None else tu
    cl = torch.searchsorted(U, cand)
    gather = (lambda ids: head.rows_for(ids)) if rows is None else (lambda ids: (rows[ids], lens[ids]))
    rc, lc = gather(cand)
    B = _incidence(rc, lc, torch.arange(len(cand), device=cand.device), dt)
    lq = torch.log(m * q_probs.to(dt))
    beta = head.beta.to(dt); W = head.W_out.to(dt); tck = head.tok_c.to(dt).t()
    total = None
    for (h, y, w), ys in zip(pairs, safe):
        h = h.to(dt); S = h @ W; tc = h @ tck
        zc = (S @ B) * beta[lc][None, :] + un[cl][None, :] + tc @ tu_eff[cl].t()
        zc = softcap * torch.tanh(zc / softcap) - lq[cand][None, :]
        yl = torch.searchsorted(U, ys)
        ry, ly = gather(ys)
        zt = target_logit_rows(head, h, S, ry, ly, torch.arange(len(ys), device=ys.device), un[yl], tu_eff[yl], tc)
        zt = softcap * torch.tanh(zt / softcap)
        if target_correct: zt = zt - lq[ys]
        zc = zc.masked_fill(cand[None, :] == ys[:, None], float("-inf"))
        per = torch.logsumexp(torch.cat([zt[:, None], zc], 1), 1) - zt
        valid = (y != ignore_index).to(dt)
        loss = (per * valid).sum() / valid.sum().clamp(min=1.0)
        total = w * loss if total is None else total + w * loss
    if sparse: head._pending.append((U, tu, un))
    return total
