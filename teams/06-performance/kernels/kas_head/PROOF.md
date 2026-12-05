# KAS v2 Head + Softcapped Cross-Entropy: Mathematical Proof & Gradient Derivation

This document gives the forward mathematics and hand derivation of every gradient for `teams/06-performance/kernels/kas_head/stream.py` (`kas_stream`), mapped line-by-line to the implementation (§1–4), and for `kernels/kas_head/v10.py` (`kas_v10`, the fused Triton kernel, §5).

---

## 1. Notation & Shapes

| Symbol | Shape | Meaning |
|---|---|---|
| $h \in \mathbb{R}^{N \times d}$ | `[N, d]` | Input hidden states (or concatenated main + MTP hidden states in `kas_head_ce_multi`) |
| $y \in \{-100, 0, \dots, V-1\}^N$ | `[N]` | Target token IDs (`-100` = ignored) |
| $w \in \mathbb{R}_{\ge 0}^N$ | `[N]` | Per-token loss weight: $w_n = \frac{\alpha_k}{|\{i \in \text{head } k : y_i \neq -100\}|}$ if $y_n \neq -100$, else $0$ |
| $W_{\text{out}} \in \mathbb{R}^{d \times (C \cdot P)}$ | `[d, C*32]` | KAS output projection ($C$ channels, $P = 32$ byte positions). $C$ is the codec's channel count, read from its $G$ (`G.shape[1]`; 64 for the V2 codec); a $W_{\text{out}}$ of another width raises `ValueError` (`stream.py:49-53`, `_common.py:116-122`) |
| $G \in \mathbb{R}^{B \times C}$ | `[256, C]` | Frozen KAS byte-codec matrix ($B = 256$ byte values; $C = 64$ for the V2 codec) |
| $Q \in \mathbb{R}^{(P \cdot B) \times d}$ | `[8192, d]` | Cell table: $Q_{p, b, d} = \sum_{c=0}^{C-1} (W_{\text{out}})_{d, c, p}\, G_{b, c}$ |
| $\beta \in \mathbb{R}^{P+1}$ | `[33]` | Learnable per-length scalar |
| $s_{\text{scale}} \in \mathbb{R}^{\sum_v L_v}$ | `[\sum L_v]` | Frozen $1/\sqrt{L_v}$ per-byte scale |
| $\gamma \in \mathbb{R}^{\sum_v L_v}$ | `[\sum L_v]` | Per-byte weight: $\gamma_j = s_{\text{scale}, j} \cdot \beta_{L_{v(j)}}$ |
| $U_{\text{tok}} \in \mathbb{R}^{V \times r}$, $C_{\text{tok}} \in \mathbb{R}^{r \times d}$ | `[V, r]`, `[r, d]` | Low-rank token residual (with optional vocabulary dropout mask $k_v \in \{0,1\}$) |
| $u \in \mathbb{R}^V$ | `[V]` | Unigram bias |
| $c > 0$ (or `None`) | scalar | Softcap value (`15.0` in V4; identity when `None`) |

---

## 2. Forward Pass (`stream.py`)

### 2.1 Cell Table & Per-Byte Weight Build (`stream.py:44-57`)
Built **once** per `kas_head_ce_multi` call and shared across the main head and all MTP heads (`stream.py:191`):

$$Q_{p, b, d} = \sum_{c=0}^{C-1} (W_{\text{out}})_{d, c, p}\, G_{b, c} \quad (\text{\texttt{stream.py:54}})$$

$$\gamma_j = s_{\text{scale}, j} \cdot \beta_{L_{v(j)}} \quad (\text{\texttt{stream.py:55-56}})$$

### 2.2 Vocabulary Dropout on $U_{\text{tok}}$ (`stream.py:60-66`)
In training mode with $p_{\text{drop}} > 0$ and mask $k \in \{0, 1\}^V$:

$$\tilde{U}_{\text{tok}, v} = U_{\text{tok}, v} \cdot \frac{k_v}{1 - p_{\text{drop}}} \quad (\text{\texttt{stream.py:66}})$$

### 2.3 Chunked Effective Weight $W^{(c)}$ (`stream.py:69-73`)
The full vocabulary $V$ is partitioned into contiguous chunks $[v_0, v_1)$ of size $V_c \le \texttt{chunk}$ (`stream.py:131-133`). For each token $v \in [v_0, v_1)$ with byte-cell indices $\{i_j : j \in [\text{off}_v, \text{off}_{v+1})\}$:

$$W^{(c)}_{v - v_0, :} = \sum_{j = \text{off}_v}^{\text{off}_{v+1} - 1} \gamma_j\, Q_{i_j, :} + \tilde{U}_{\text{tok}, v, :}\, C_{\text{tok}} \in \mathbb{R}^{d} \quad (\text{\texttt{stream.py:70-73}})$$

The first term is computed by `F.embedding_bag(..., mode="sum", per_sample_weights=per_byte[b0:b1])` and added to $\tilde{U}_{\text{tok}}[v_0:v_1]\, C_{\text{tok}}$ via `torch.addmm`. Neither the full $[V, d]$ folded matrix nor the full $[N, V]$ logits matrix is ever materialized.

### 2.4 Pre-Cap Logits, Softcap, and Online Log-Sum-Exp (`stream.py:76-84, 127-140`)
For chunk $c = [v_0, v_1)$:

$$a^{(c)}_{n, j} = \langle h_n, W^{(c)}_{j, :} \rangle + u_{v_0 + j} \quad (\text{\texttt{stream.py:78, 135}})$$

$$z^{(c)}_{n, j} = \phi(a^{(c)}_{n, j}) = \begin{cases} c \tanh(a^{(c)}_{n, j} / c) & \text{if } c > 0 \\ a^{(c)}_{n, j} & \text{if } c = \text{None} \end{cases} \quad (\text{\texttt{stream.py:79-80}})$$

Online `(max, sum-exp)` recurrence across chunks $c = 1, \dots, K$ (`stream.py:81-82`), initialized at $m^{(0)}_n = -\infty$, $s^{(0)}_n = 0$ (`stream.py:127-129`):

$$m^{(c)}_n = \max\!\left(m^{(c-1)}_n,\; \max_{j} z^{(c)}_{n, j}\right)$$

$$s^{(c)}_n = s^{(c-1)}_n \exp\!\left(m^{(c-1)}_n - m^{(c)}_n\right) + \sum_{j=0}^{V_c - 1} \exp\!\left(z^{(c)}_{n, j} - m^{(c)}_n\right)$$

**Inductive invariant:** $s^{(c)}_n \exp(m^{(c)}_n) = \sum_{v < v_1} \exp(z_{n, v})$. After the final chunk (`stream.py:137`):

$$\text{lse}_n = m^{(K)}_n + \log s^{(K)}_n = \log \sum_{v=0}^{V-1} \exp(z_{n, v})$$

The target logit $z_{n, y_n}$ is captured in the unique chunk where $v_0 \le y_n < v_1$ (`stream.py:83-84, 134`), and the scalar loss (`stream.py:140`) is:

$$L = \sum_{n=0}^{N-1} w_n \left(\text{lse}_n - z_{n, y_n}\right)$$

When all targets are ignored ($y_n = -100\;\forall n$), `valid` is all `False`, so $w_n = 0$ (`stream.py:180, 185`), `lse` is finite, `target` is $0$, and $L = 0$ with zero NaNs.

### 2.5 Target validation, TSAI F1 (`stream.py:181, 186-189`)
A target is either `ignore_index` (`-100`) or in $[0, V)$. Anything else raises `ValueError` before the pass. Without the check, a stray $-1$ (the internal "no target" marker, `stream.py:183`) or a $y_n \ge V$ would never fall inside a chunk, so the token would keep its weight $w_n > 0$ with target logit $0$: $L$ would silently gain $w_n\,\text{lse}_n$. Test: `correctness/test_kas_stream.py::test_bad_targets_are_rejected` ($-1$, $-2$, $V$, $500000$).

---

## 3. Backward Pass & Hand Derivation (`stream.py:87-99, 143-170`)

Let $g = \frac{\partial \mathcal{L}}{\partial L}$ be the upstream scalar gradient and define $g_{w, n} = g \cdot w_n$ (`stream.py:155`).

### 3.1 Gradient w.r.t. Softcapped Logits $z_{n, v}$
Differentiating $L = \sum_n w_n \left(\log \sum_v e^{z_{n, v}} - z_{n, y_n}\right)$ with respect to $z_{n, v}$:

$$\frac{\partial \mathcal{L}}{\partial z_{n, v}} = g_{w, n} \left(\frac{e^{z_{n, v}}}{\sum_{v'} e^{z_{n, v'}}} - \mathbb{1}[v = y_n]\right) = g_{w, n} \left(\exp(z_{n, v} - \text{lse}_n) - \mathbb{1}[v = y_n]\right)$$

Using the saved $\text{lse}_n$ (`stream.py:138, 144`), each chunk recomputes $p^{(c)}_{n, j} = \exp(z^{(c)}_{n, j} - \text{lse}_n)$ in one pass with no second normalization (`stream.py:92-96`). When $y_n = -100$, `inside` is `False` (`y` was remapped to `-1` at `stream.py:183`) and $g_{w, n} = 0$, so $\frac{\partial \mathcal{L}}{\partial z_{n, v}} = 0$.

### 3.2 Chain Rule Through Softcap $\phi(a) = c \tanh(a / c)$
Let $t = \tanh(a / c)$. Since $\frac{d}{da}\left[c \tanh(a/c)\right] = c \cdot \frac{1}{c}(1 - \tanh^2(a/c)) = 1 - t^2$:

$$\frac{\partial \mathcal{L}}{\partial a^{(c)}_{n, j}} = \frac{\partial \mathcal{L}}{\partial z^{(c)}_{n, j}} \cdot \begin{cases} 1 - t^2 & \text{if } c > 0 \\ 1 & \text{if } c = \text{None} \end{cases} \quad (\text{\texttt{stream.py:91, 97-98}})$$

Denote this matrix by $P^{(c)} \in \mathbb{R}^{N \times V_c}$ (`p` returned at `stream.py:99`).

### 3.3 Gradient w.r.t. Unigram Bias $u$ (`stream.py:99, 163`)
Since $a^{(c)}_{n, j} = \langle h_n, W^{(c)}_{j, :} \rangle + u_{v_0 + j}$:

$$\frac{\partial \mathcal{L}}{\partial u_{v_0 + j}} = \sum_{n=0}^{N-1} P^{(c)}_{n, j} = \texttt{p.sum(0)} \quad (\text{\texttt{stream.py:99, 163}})$$

### 3.4 Gradient w.r.t. Hidden States $h$ (`stream.py:165`)
Summing over all vocabulary chunks $c$:

$$\frac{\partial \mathcal{L}}{\partial h} = \sum_{c=1}^{K} P^{(c)}\, W^{(c)} \in \mathbb{R}^{N \times d} \quad (\text{\texttt{stream.py:153, 165}})$$

### 3.5 Gradient w.r.t. Chunk Weight $W^{(c)}$ and Head Parameters (`stream.py:158-168`)
For chunk $c$:

$$\frac{\partial \mathcal{L}}{\partial W^{(c)}} = (P^{(c)})^\top h \in \mathbb{R}^{V_c \times d} \quad (\text{\texttt{stream.py:167}})$$

Calling `W.backward(dW_c)` (`stream.py:167`) propagates $\frac{\partial \mathcal{L}}{\partial W^{(c)}}$ through `_chunk_weight` (`stream.py:69-73`) into the detached leaves `(Q, per_byte, tok_u, tok_c)` (`stream.py:150-151`):

1. **Low-rank residual $U_{\text{tok}}$ and $C_{\text{tok}}$:**
   $$\frac{\partial \mathcal{L}}{\partial \tilde{U}_{\text{tok}}[v_0:v_1]} = \frac{\partial \mathcal{L}}{\partial W^{(c)}}\, C_{\text{tok}}^\top, \qquad \frac{\partial \mathcal{L}}{\partial C_{\text{tok}}} = \sum_{c=1}^{K} \tilde{U}_{\text{tok}}[v_0:v_1]^\top \frac{\partial \mathcal{L}}{\partial W^{(c)}}$$
   Autograd outside `_StreamedKASCE` then multiplies by $\frac{k_v}{1 - p_{\text{drop}}}$ (`stream.py:66`) to obtain $\frac{\partial \mathcal{L}}{\partial U_{\text{tok}}}$.

2. **Cell table $Q$ and per-byte weights $\gamma$ (`embedding_bag`, `mode="sum"`):**
   Since $W^{(c)}_{v - v_0, :} = \sum_{j = \text{off}_v}^{\text{off}_{v+1}-1} \gamma_j\, Q_{i_j, :}$:
   $$\frac{\partial \mathcal{L}}{\partial Q_{i, :}} = \sum_{c=1}^{K} \sum_{v \in [v_0, v_1)} \sum_{j \in [\text{off}_v, \text{off}_{v+1}),\; i_j = i} \gamma_j\, \frac{\partial \mathcal{L}}{\partial W^{(c)}_{v - v_0, :}}$$
   $$\frac{\partial \mathcal{L}}{\partial \gamma_j} = \left\langle Q_{i_j, :},\; \frac{\partial \mathcal{L}}{\partial W^{(c)}_{v(j) - v_0, :}} \right\rangle$$

3. **$W_{\text{out}}$ and $\beta$ (via `build_table`, `stream.py:44-57`):**
   Autograd backpropagates $\frac{\partial \mathcal{L}}{\partial Q}$ through `einsum("dcp,bc->pbd", ...)` (`stream.py:54`) and $\frac{\partial \mathcal{L}}{\partial \gamma}$ through `per_byte = scales * beta[lengths_rep]` (`stream.py:55-56`):
   $$\frac{\partial \mathcal{L}}{\partial (W_{\text{out}})_{d, c, p}} = \sum_{b=0}^{B-1} \frac{\partial \mathcal{L}}{\partial Q_{p, b, d}}\, G_{b, c}, \qquad \frac{\partial \mathcal{L}}{\partial \beta_\ell} = \sum_{j : L_{v(j)} = \ell} s_{\text{scale}, j}\, \frac{\partial \mathcal{L}}{\partial \gamma_j}$$

### 3.6 Precision of the gradients (cf. TSAI F3)
With the default `compute_dtype=torch.bfloat16`, the matrix $P^{(c)}$ is cast to bf16 (`stream.py:99`) before the two GEMMs that use it: $dh = P^{(c)} W^{(c)}$ (`stream.py:165`) and $dW^{(c)} = (P^{(c)})^\top h$ (`stream.py:167`). $h$ and $W^{(c)}$ enter the forward GEMM in bf16 too (`stream.py:126, 135`). The accumulations ($m$, $s$, lse, the target logit, $dh$, $du$) stay fp32 (`stream.py:123, 127-129, 146, 153-155`). So the loss is within $10^{-4}$ of fp32 (the CUDA test's gate), but each gradient is only as accurate as a bf16 GEMM: the CUDA test gates them at $3 \times 10^{-2}$ relative (`correctness/test_kas_stream.py::test_compiled_bf16_on_cuda_meets_tsai_gates`), as for `kas_v10`. With `compute_dtype=torch.float64` the whole pass is fp64; the gradcheck uses that. **fp64 exactness (TSAI's follow-up to #1167):** the per-token weight $w_n = \alpha_k / \text{count}_k$ used to be divided by an integer count, which PyTorch does in fp32, so the fp64 path carried about $3 \times 10^{-8}$ relative error in the loss and every gradient. That was not intended. The count is now converted to the path's dtype first (`stream.py:185`): fp64 matches a dense float64 reference to $10^{-12}$ (loss) and $10^{-10}$ (gradients) at channel counts 64, 48 and 256 (`correctness/test_kas_codec_channels.py`). The bf16 and fp32 paths are bit-identical to before, since their division was already fp32. The gradcheck could not see the old error because the rounding was the same in the forward and the backward.

### 3.7 Determinism Guarantee
No atomic floating-point additions are used:
- Vocabulary chunks execute in fixed ascending order $v_0 = 0, \texttt{chunk}, 2\cdot\texttt{chunk}, \dots$ (`stream.py:131, 156`).
- `F.embedding_bag(..., mode="sum")` backward uses deterministic sort + segmented reduce (only `mode="max"` is non-deterministic in PyTorch).
- Verified bit-for-bit across two separate OS processes: sha256 of the loss and all six gradients (`correctness/test_kas_stream.py::test_determinism_across_two_processes`). On CUDA it runs the compiled bf16 path. It passed on two GPUs, a local GPU and one cloud GPU (the run log on #1167); on a CPU-only machine it checks the fp32 path.

---

## 4. Verification Summary (`kas_stream`)
- **Finite-difference `torch.autograd.gradcheck` in `fp64`** on small odd shapes (`V=23, N=11, d=5, chunk=7`: a partial last chunk, one ignored target), over $h$ and all five head parameters, at `atol=1e-8, rtol=1e-6`. With softcap `15.0` it uses the full Jacobian; with `None`, gradcheck's fast mode. `W_out` is scaled so that logits reach $|z| \approx 10$, where the softcap is far from linear: `correctness/test_kas_stream.py::test_gradcheck_fp64_small_odd_shapes`.
- **The gradcheck catches a wrong backward:** with the softcap derivative $1 - t^2$ removed it fails (`test_gradcheck_catches_a_missing_softcap_derivative`). At $|z| \approx 1$ it did not, which is why the logits are scaled.
- **Edge cases:** all targets ignored (`-100`; loss 0, exactly zero gradients), small `N` (`N=7`), a whole ignored 64-token block (`[0:64]`), a whole dropped vocab chunk (`keep[10000:20000] = False`): `correctness/test_kas_stream.py::test_edge_*`. `kas_stream` has no token tiles; the tile cases matter for `kas_v10`.
- **Bad targets** ($-1$, $-2$, $V$, $500000$) raise (§2.5).
- **Cross-process determinism:** `correctness/test_kas_stream.py::test_determinism_across_two_processes`.
- **Rule 6 gradient coverage:** `correctness/test_kas_stream.py::test_gradient_coverage_every_head_parameter`.

---

## 5. `kas_v10`: fused Triton kernel (`v10.py`)

`kas_v10` computes the same head and loss as §1–2, in a different order.

- `kas_stream` builds each chunk's weight $W^{(c)}$ (§2.3).
- `kas_v10` never builds a weight. It reads the byte sum of each logit from a transposed cell table, inside one Triton program per vocabulary tile.

Line numbers are `v10.py` unless marked `_common.py`.

**Scope.** The loss is the softcapped cross-entropy of §2.4 and nothing else: no label smoothing and no z-loss. Team 5's recipe has an optional output z-loss (`run.z_loss_weight`, #893, off by default); turning it on would need a z-loss term here (it reuses lse).

---

### 5.1 Notation

**Names used in §5.** Some letters of §1–4 mean several things, so §5 renames them:

| §5 | §1–4 | Meaning |
|---|---|---|
| $\tau > 0$ | $c$ | softcap |
| $\Gamma \in \mathbb{R}^{256 \times C}$ | $G$ | codec matrix ($C = 64$ for the V2 codec) |
| $\mathcal{L}$ | $L$ | loss |
| $\xi \in \{0,1\}^V$ | $k$ | keep mask (row dropout) |
| $\delta$ | $p_{\text{drop}}$ | drop rate |

Conventions:

- $v$ is a **kernel row** (see $\pi$ below), $n$ a token, $p$ a byte position.
- Logits are written row first, $z_{v,n}$. This is the transpose of §2–3's $z_{n,v}$.
- $\mathbb{1}[\cdot]$ is the indicator.

**Vocabulary order and cells**

| Symbol | Meaning | Code |
|---|---|---|
| $\pi$ | $\pi(i)$ = original token id of kernel row $i$ (`meta.perm`). Rows are sorted by length, then bytes. `meta.inv` $= \pi^{-1}$. | `_common.py:55-102` |
| $L_v$, $b_{v,p}$ | length and bytes of kernel row $v$ (those of token $\pi(v)$) | `_common.py:72-79` |
| $\kappa(v,p) = 256p + b_{v,p}$ | the cell of row $v$ at position $p < L_v$ (`meta.cells`) | `_common.py:78-79` |
| $\mathcal{K}(v) = \{\kappa(v,p) : p < L_v\}$ | the cells of row $v$ | |
| $\mathcal{T}_t = \{tB_V, \dots, \min((t+1)B_V, V) - 1\}$ | the rows of vocabulary tile $t$; $B_V$ = `block_v` = 128 | `v10.py:227-230` |

**Tables built from $h$** (all heads' tokens concatenated, so they are built once for the main head and every MTP head; `v10.py:520-523`)

| Symbol | Shape | Meaning | Code |
|---|---|---|---|
| $Q$ | `[8192, d]` | $Q_{256p + b} = \sum_c \Gamma_{b,c}\, (W_{\text{out}})_{:,\, 32c + p}$, with $C$ = the codec's channel count, read from its $\Gamma$ ($[256, C]$; 64 for the V2 codec) | `_common.py:116-131` |
| $S = h Q^\top$ | `[N, 8192]` | cell scores, stored transposed as $S^\top = Q h^\top$ | `_common.py:133` |
| $\eta = h\, C_{\text{tok}}^\top$ | `[N, 64]` | low-rank hidden (`hc`) | `_common.py:133` |

**Per-row and per-token values**

| Symbol | Meaning | Code |
|---|---|---|
| $\sigma_v$ | $1/\sqrt{L_v}$ as the code uses it: rounded to fp32 on the bf16 and fp32 paths, in fp64 on the fp64 path | `v10.py:397` |
| $\omega_v = \beta_{L_v}\, \sigma_v$ | per-row weight (`w_s`) | `v10.py:398` |
| $u_v$ | unigram of row $v$, i.e. of token $\pi(v)$ (`uni_s`) | `v10.py:525` |
| $\tilde U_v$ | low-rank row (`u_s`): $\frac{\xi_{\pi(v)}}{1 - \delta}\, U_{\text{tok}, \pi(v)}$ in training with $\delta > 0$; $U_{\text{tok}, \pi(v)}$ in eval mode or with $\delta = 0$. $\xi$ is the `keep` mask passed in, or drawn once per call when none is passed; every formula below holds for whichever mask is used. | `_common.py:136-142`, `v10.py:524` |
| $\tilde y_n = \pi^{-1}(y_n)$ | target in kernel order; $-1$ if ignored | `v10.py:531` |
| $\lambda_n$ | token scale: $\alpha_{H(n)}$ divided by the number of valid tokens of head $H(n)$; $0$ if $y_n$ is ignored | `v10.py:526-533, 466` |

---

### 5.2 Forward

#### Step 1. The logit

For kernel row $v$ and token $n$:

$$\text{byte}_{v,n} = \sum_{p < L_v} S^\top_{\kappa(v,p),\, n}$$

$$a_{v,n} = \omega_v\, \text{byte}_{v,n} + u_v + \langle \tilde U_v, \eta_n \rangle$$

$$z_{v,n} = \phi(a_{v,n}) = \tau \tanh(a_{v,n} / \tau) \qquad (z = a \text{ without a softcap})$$

Code: `_tile`, `v10.py:199-219`.

- **This is the head's logit.** It is `KASHead.forward`'s logit for token $\pi(v)$, by linearity:
  - $\langle h_n,\ \omega_v \textstyle\sum_p Q_{\kappa(v,p)} \rangle = \omega_v \sum_p S^\top_{\kappa(v,p),n}$
  - $\langle h_n,\ \tilde U_v C_{\text{tok}} \rangle = \langle \tilde U_v, \eta_n \rangle$
- **The softcap cannot overflow.** `_softcap` (`v10.py:182-186`) computes $\tau\, \mathrm{sgn}(x) \frac{1 - e^{-2|x|}}{1 + e^{-2|x|}}$ with $x = a/\tau$. That equals $\tau \tanh x$.

#### Step 2. The byte sum as a dot product

> **Lemma (one cell per position).** $p \mapsto \kappa(v,p)$ is one-to-one on $p < L_v$, because $\lfloor \kappa(v,p) / 256 \rfloor = p$.
>
> So $\lvert \mathcal{K}(v) \rvert = L_v$, and $\sum_{p < L_v} S^\top_{\kappa(v,p),n} = \sum_{k \in \mathcal{K}(v)} S^\top_{k,n}$.

For each tile $t$, `tile_cells` (`v10.py:127-155`) builds:

- the tile's distinct cells $k_1, \dots, k_{m_t}$, padded to blocks of 32 with cell 0;
- the incidence $A^{(t)}_{vj} = \mathbb{1}[k_j \in \mathcal{K}(v)]$, stored as one int32 bitmask per (block, row). Padding cells have $A = 0$.

By the lemma:

$$\text{byte}_{v,n} = \sum_{j=1}^{m_t} A^{(t)}_{vj}\, S^\top_{k_j, n}$$

Code: one `tl.dot` per block of 32 cells (`v10.py:207-212`). Then `v10.py:215` adds $\omega_v \text{byte}$, $u_v$ and $\tilde U \eta^\top$ (a second `tl.dot`), and `v10.py:217-218` applies $\phi$.

#### Step 3. Log-sum-exp

There are two paths.

**(a) Softcap $\tau \le 40$: fixed shift.** Each tile writes

$$E_{t,n} = \sum_{v \in \mathcal{T}_t} e^{z_{v,n} - \tau}$$

and then

$$\text{lse}_n = \tau + \log \sum_t E_{t,n} = \log \sum_v e^{z_{v,n}}$$

Code: `_fwd_kernel_cap`, `v10.py:241-242`; the sum at `v10.py:407`. Why this is safe:

- $|z_{v,n}| \le \tau$, so every term lies in $[e^{-2\tau}, 1]$.
- At $\tau = 40$ (`MAX_SHIFT_CAP`, `v10.py:76-79`): $e^{-80} \approx 1.8 \cdot 10^{-35}$, above fp32's smallest normal ($1.18 \cdot 10^{-38}$).
- $e^{-2\tau} \le \sum_t E_{t,n} \le V$, so the log is finite and nothing overflows.
- Rows past $V$ add $0$.

**(b) No softcap, or $\tau > 40$: online max.** Each tile writes

$$m_{t,n} = \max_{v \in \mathcal{T}_t} z_{v,n}, \qquad q_{t,n} = \sum_{v \in \mathcal{T}_t} e^{z_{v,n} - m_{t,n}}$$

and with $m_n = \max_t m_{t,n}$:

$$\text{lse}_n = m_n + \log \sum_t q_{t,n}\, e^{m_{t,n} - m_n} = \log \sum_v e^{z_{v,n}}$$

Code: `_fwd_kernel_nocap`, `v10.py:264-268`; the merge at `v10.py:414-415`. Why this is safe:

- Every tile holds at least one real row ($v < V$), so $m_{t,n}$ is finite and $q_{t,n} \ge 1$.
- Rows past $V$ are $-\infty$.

#### Step 4. The target logit

- **Online path:** the one tile that holds $\tilde y_n$ writes $z_{\tilde y_n, n}$ (`v10.py:269-273`).
- **Fixed-shift path:** torch computes $\hat z_{\tilde y_n, n}$ from the target row's own cells (`target_logit`, `v10.py:377-389`).
- **Ignored tokens** get $0$.

The torch value uses the same formula, but only in exact arithmetic. In floating point, torch sums in another order and uses `torch.tanh`, so

$$\hat z_{\tilde y_n, n} = z_{\tilde y_n, n} + O(\varepsilon_{32})$$

#### Step 5. The loss

$$\mathcal{L} = \sum_n \lambda_n \left(\text{lse}_n - z_{\tilde y_n, n}\right)$$

Code: `v10.py:466-468`.

- This is §2.4's loss, $\sum_k \alpha_k \cdot \text{mean CE}_k$.
- If every target is ignored, $\lambda \equiv 0$ and $\mathcal{L} = 0$.
- On the fixed-shift path the returned value is $\mathcal{L}' = \sum_n \lambda_n (\text{lse}_n - \hat z_{\tilde y_n, n})$, and

$$\lvert \mathcal{L} - \mathcal{L}' \rvert \le \sum_n \lambda_n\, \lvert \hat z_{\tilde y_n, n} - z_{\tilde y_n, n} \rvert = O(\varepsilon_{32})$$

- So, on the fixed-shift path only, a token whose target probability is about 1 can show a per-token loss of about $-\varepsilon_{32}$. On the online path the kernel writes both lse and the target from the same $z$, and when the target is the largest logit, $\text{lse}_n = m_n + \log(1 + \dots) \ge z_{\tilde y_n, n}$.
- The backward (§5.3) is the exact gradient of $\mathcal{L}$. It differs from that of $\mathcal{L}'$ only by this rounding.

---

### 5.3 Backward

The backward recomputes the logits tile by tile, so no $[N, V]$ buffer is kept. It runs in chunks of `chunk_n` tokens (`_backward`, `v10.py:419-456`).

Let $\bar g$ be the upstream gradient and $\bar\lambda_n = \bar g\, \lambda_n$ (`v10.py:431`). With no tokens ($N = 0$), every gradient is $0$ (`v10.py:427-430`).

#### Step 1. Gradient of the logits

With the softmax $P_{v,n} = e^{z_{v,n} - \text{lse}_n}$ (as in §3.1–3.2):

$$\frac{\partial \mathcal{L}}{\partial z_{v,n}} = \bar\lambda_n \left(P_{v,n} - \mathbb{1}[v = \tilde y_n]\right)$$

Through the softcap, using $\phi'(a) = 1 - \tanh^2(a/\tau) = 1 - (z/\tau)^2$:

$$\Delta_{v,n} := \frac{\partial \mathcal{L}}{\partial a_{v,n}} = \frac{\partial \mathcal{L}}{\partial z_{v,n}} \left(1 - (z_{v,n}/\tau)^2\right) \qquad (\text{no softcap: factor } 1)$$

Code: `v10.py:303-307`. Notes:

- The saved $\text{lse}$ gives the softmax in one pass, with no second normalisation.
- The target term's derivative is $-\mathbb{1}[v = \tilde y_n]$, whichever code computed its value in the forward.
- Ignored tokens have $\bar\lambda_n = 0$, so $\Delta_{\cdot,n} = 0$.
- **Masked entries are exactly 0.** Rows past $V$ and token columns past the chunk are set to $0$ (`v10.py:308-310`). A masked column loads $\text{lse} = 0$; without a softcap its $e^{z}$ could overflow, so this select is what guarantees $0$.

#### Step 2. Gradients of the kernel's inputs

From $a_{v,n} = \omega_v \text{byte}_{v,n} + u_v + \langle \tilde U_v, \eta_n\rangle$:

| Gradient of | Formula | Code |
|---|---|---|
| unigram $u_v$ | $\sum_n \Delta_{v,n}$ | `acc_uni`, `v10.py:311` |
| row weight $\omega_v$ | $\sum_n \Delta_{v,n}\, \text{byte}_{v,n}$ | `acc_w`, `v10.py:312` |
| low-rank row $\tilde U_v$ | $\sum_n \Delta_{v,n}\, \eta_n$ | `acc_u`, `v10.py:313-314` |
| low-rank hidden $\eta_n$ | $\sum_v \Delta_{v,n}\, \tilde U_v$ | `dhc`, one GEMM per chunk, `v10.py:454` |
| cell table $S^\top_{k,n}$ | $\sum_{v:\ k \in \mathcal{K}(v)} \omega_v\, \Delta_{v,n}$ (one term per row, by the lemma) | `_cell_items` + `_cell_reduce`, `v10.py:326-356` |
| $\beta_\ell$ | $\sum_{v:\ L_v = \ell} \sigma_v\, \dfrac{\partial \mathcal{L}}{\partial \omega_v}$ | `segment_dbeta`, `_common.py:105-113`, called at `v10.py:455` |

- **$\beta$ is exact for the computed forward.** Its row uses the same $\sigma_v$ as the forward (`_common.py:107-108`), not $1/\sqrt{L}$ in exact arithmetic.
- **Per-row sums stay in registers.** Each program owns one vocabulary tile. `acc_uni`, `acc_w` and `acc_u` are summed over the chunk's token tiles and stored once; each later chunk loads them and adds, in chunk order (`FIRST`, `v10.py:292-323`).
- **$\Delta$ is written to a `[V, chunk_n]` buffer** (`v10.py:313, 315-316`) for the two cell-side sums.

#### Step 3. The cell table sum, without atomics

1. `cell_csr` (`v10.py:158-174`) lists, for each cell $k$, the rows $v$ with $k \in \mathcal{K}(v)$, in ascending kernel order, split into items of at most `seg` rows.
2. `_cell_items` (`v10.py:326-343`) sums each item's $\omega_v \Delta_{v,\cdot}$, in that order, into one partial row.
3. `_cell_reduce` (`v10.py:346-356`) adds a cell's partials, in item order, into $\partial \mathcal{L} / \partial S^\top_{k,\cdot}$. An unused cell gets $0$, so every element of the `torch.empty` buffer is written.

Every output element is written by exactly one program, in a fixed order. There are no atomics.

$\beta$ also uses no atomics: $\sigma_v\, \partial \mathcal{L} / \partial \omega_v$ is reordered by length and summed by prefix sums in float64 (`_common.py:109-112`).

#### Step 4. Through torch autograd

The kernel returns $\nabla_{S^\top}\mathcal{L}$, $\nabla_\eta \mathcal{L}$, $\nabla_{\tilde U} \mathcal{L}$, $\nabla_u \mathcal{L}$ and $\nabla_\beta \mathcal{L}$ (`v10.py:456, 479`). Autograd then applies the chain rule of the ops that built those inputs (`_common.py:125-142`, `v10.py:521-525`):

$$\nabla_h \mathcal{L} = (\nabla_{S^\top} \mathcal{L})^\top Q + (\nabla_\eta \mathcal{L})\, C_{\text{tok}}$$

$$\nabla_Q \mathcal{L} = (\nabla_{S^\top} \mathcal{L})\, h \qquad\qquad \nabla_{C_{\text{tok}}} \mathcal{L} = (\nabla_\eta \mathcal{L})^\top h$$

$$\frac{\partial \mathcal{L}}{\partial (W_{\text{out}})_{:,\, 32c + p}} = \sum_b \Gamma_{b,c}\, \frac{\partial \mathcal{L}}{\partial Q_{256p + b}}$$

$$\frac{\partial \mathcal{L}}{\partial U_{\text{tok}, i}} = \frac{\xi_i}{1 - \delta}\, \frac{\partial \mathcal{L}}{\partial \tilde U_{\pi^{-1}(i)}} \qquad (\text{eval mode or } \delta = 0\text{: factor } 1)$$

- Dropped rows ($\xi_i = 0$) get exactly $0$.
- The unigram gradient goes back through $\pi$. That is a permutation, so no entries are summed.
- The concatenated heads' $\nabla_h$ is split back per head.
- Every head parameter (`W_out`, `beta`, `unigram`, `tok_u`, `tok_c`) and every head's $h$ gets a gradient. Rule 6 checks that none is missing (`correctness/test_kas_v10.py::test_rule6_gradient_coverage`).
- The backward is `once_differentiable` (`v10.py:477`), so second-order gradients are not supported.

---

### 5.4 Precision (TSAI F3)

**What is bf16 on the default path.** $S^\top$, $\eta$ and $\tilde U$ are bf16, and every dot accumulates in fp32 (`v10.py:206, 212, 215`). These are also **stored** in bf16:

- $\Delta$, in the `[V, chunk_n]` buffer (`v10.py:313-316`);
- $\nabla_{S^\top} \mathcal{L}$ (the `dS` buffer has $S^\top$'s dtype; `v10.py:436, 356`);
- $\nabla_\eta \mathcal{L}$ (`v10.py:437`);
- $\nabla_{\tilde U} \mathcal{L}$ (accumulated in fp32, cast at `v10.py:456`).

The autograd GEMMs for $\nabla_h$, $\nabla_Q$ (hence $\nabla_{W_{\text{out}}}$) and $\nabla_{C_{\text{tok}}}$ run in bf16 with fp32 accumulation.

**What stays fp32.** Only $\nabla_u$ and $\nabla_\omega$ (hence $\nabla_\beta$) stay fp32 end to end. lse, the target logit and the loss are fp32.

**Resulting gradient error** (gate 3e-2):

- 5.7e-3 relative on the bench's seeded head at N 8,192 (`results/kas_head/v10.md`);
- 6.2e-3 to 7.9e-3 in Team 4's referee against float64 at init scale (`results/kas_head/cuda_checklist_*_v10.log`).

**The other two paths.**

- `cell_dtype=torch.float32` is the IEEE fp32 reference path (fp32 tables, IEEE dots, `v10.py:192-193`). It is not exact maths.
- `cell_dtype=torch.float64` runs every table, dot and accumulator in float64 (`_acc`, `v10.py:361-367`; `F64`, `v10.py:190-191`). The gradcheck uses it.

**$\phi'$ rounding.** $\phi'$ is computed as $1 - (z/\tau)^2$ from the capped logit, as Liger and Gemma 2 do. When $|a| \gg \tau$, $z/\tau$ rounds towards 1 and the true value $\phi' = \operatorname{sech}^2(a/\tau) \approx 4e^{-2|a|/\tau}$ loses its relative precision (it can come out as 0). Its absolute error stays below about $2\varepsilon_{32}$, so the gradient stays correct to fp32.

**$\nabla_\beta$ rounding.** Prefix-sum differences have error about $\varepsilon_{64} \sum_v |\sigma_v\, \partial \mathcal{L}/\partial \omega_v|$, summed over all rows (not one length's segment). That is far below every tolerance used.

---

### 5.5 Guards

| Guard | What it does | Code |
|---|---|---|
| Targets (F1) | A target that is neither `ignore_index` nor in $[0, V)$ fails: a device-side assert by default (no host sync), or `ValueError` with `Config(check_targets=True)`. Before, $-1$ read the last kernel row. | `_check_targets`, `v10.py:496-503`, called at `v10.py:530` |
| Index width (F4) | The `[tiles, N]` partials use an int64 row offset, and the other large offsets are int64, so N past 2M tokens per call does not wrap. | `v10.py:228, 251`; `v10.py:210, 214, 315, 340, 343, 356` |
| Stale metadata (F7) | The kernel-order tables are cached on the head and rebuilt when its byte table (`lengths`, `indices`, `offsets`) is replaced or written in place. | `_common.py:62-71, 101` |
| Softcap sign | A negative softcap is rejected; `None` or 0 means no softcap. | `v10.py:516-517` |

---

### 5.6 Determinism

There are no atomics anywhere:

- per-row sums run in a fixed token order, in the program that owns the row (`v10.py:295-323`);
- the cell sum follows the host CSR's fixed order (`v10.py:326-356`);
- $\beta$ uses prefix sums (`_common.py:109-112`);
- the gather through $\pi$ (`tok_u[perm]`, `unigram[perm]`, `v10.py:524-525`) has an index backward that PyTorch may run as an atomic scatter. $\pi$ is a permutation, so each destination receives exactly one term, added to 0: the result is exact whatever the order;
- the rest are cuBLAS GEMMs and torch reductions.

Results are bit-equal, run to run and across processes, under these conditions:

1. No Triton autotune: every kernel has one compiled configuration, so its reduction trees are fixed.
2. The same GPU model and the same Triton, CUDA and cuBLAS builds.
3. cuBLAS GEMMs on one stream, or `CUBLAS_WORKSPACE_CONFIG=:4096:8` when several streams are used.

Checked across two separate processes (sha256 of the loss and of every gradient):

- one head and four heads: `correctness/test_kas_v10_checklist.py::test_bit_equal_across_two_processes`;
- at TSAI's shape (V 131,072; d 4096 at N 8191, 8192, 8193; d 768 at N 8192): `jobs/kas_head_checklist.py`.

---

### 5.7 What the tests check (`correctness/test_kas_v10_checklist.py`)

**fp64 gradcheck**

Shapes: V 301, d 24, N 37 and 23. These give partial vocabulary and token tiles, several token chunks and cells split into several items. Row lengths are 1–32, so every $\beta_\ell$ and every position is used. Some targets are ignored; one head and two heads.

| Test | What it covers |
|---|---|
| `test_gradcheck_fp64` | Fast mode (a random projection $v^\top J u$, not the full Jacobian) over every head's $h$ and all five head parameters, at softcap 15, 50 and none |
| `test_gradcheck_fp64_full_jacobian` | The full Jacobian over $h$, $\beta$ and unigram at softcap 15 (1,222 inputs) |
| `test_gradcheck_fp64_train_mode_keep_mask` | Train mode with a fixed keep mask (20% of rows dropped), so the dropout chain rule is gradchecked |
| `test_gradcheck_detects_a_small_gradient_error` | The check has teeth: $\nabla_\beta$ off by 1e-4 relative makes the gradcheck fail |

- **The softcap is really exercised.** $h$ is scaled so the pre-cap logits reach $|a| \ge 10$ at softcap 15 ($\phi'$ down to about 0.66) and $|a| \ge 35$ at softcap 50 (the online path; $\phi'$ down to about 0.64). Both are asserted.
- **Tile sizes.** fp64 tiles are 16 tokens × 32 rows × 16 cells (`_fit`, `v10.py:484-493`). The production tiles (128 × 128 × 32) and mask bits 16–31 are covered by the fp32 and bf16 tests below.

**fp64 values.** The loss is within 1e-12 and every gradient within 1e-10 of float64 autograd of the gather head (`KASHead.forward`), at softcap 15, 50 and none (`test_fp64_matches_fp64_autograd_of_the_gather_head`).

**Edge cases** (fp32 and bf16, against the fp32 reference):

- all targets ignored: loss 0 and every gradient exactly 0, one and two heads;
- N 1, 5 and 37 (below one tile);
- a whole dropped vocabulary tile;
- a whole ignored token tile;
- softcap on and off.

**Review regressions:**

- no NaN from masked token columns (no softcap, unigram 100, a partial last token tile);
- N = 0 gives loss 0 and zero gradients;
- a negative softcap is rejected.

**Guards:** bad targets ($-1$, $-2$, $V$, $500000$) and the stale cache (F7).

**Also, in `correctness/test_kas_v10.py`:** fp32 and bf16 against the fp32 reference, tile and chunk shapes, the keep mask, MTP with one table build, and Rule 6.
