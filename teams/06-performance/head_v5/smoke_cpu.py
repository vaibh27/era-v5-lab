"""CPU smoke for head_v5 (runs from a fresh clone of main, no GPU, no data):  python teams/06-performance/head_v5/smoke_cpu.py
Checks, on a toy byte table (V = 300 rows, width 32):
  1. fused_kas_ce (the exact head loss) equals the explicit softcapped cross-entropy of KASHead.forward;
  2. fused_kas_bag_ce (TST bag loss, one vocabulary pass) equals the s-pass reference fused_kas_ce_multi, and bag_loss with single_pass False/True agree;
  3. the sampled head with every row as a candidate, uniform q and target_correct=False equals the exact cross-entropy (head_sampled.py), and bag_loss_sampled runs;
  4. KASInput.forward_bags with bags of one id equals KASInput.forward.
On a machine with a GPU it also checks the single-pass bag kernel. Prints SMOKE_PASS."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))     # teams/06-performance on the path, as main's tests do
import numpy as np, torch
from head_v5.embedding_head import KASCodec, KASHead, KASInput
from head_v5.head_ce import fused_kas_ce, fused_kas_ce_multi, fused_kas_bag_ce
from head_v5.tst import bag_loss, bag_loss_sampled
from head_v5 import head_sampled as hs

torch.manual_seed(0); rng = np.random.default_rng(0)
V, W, N, S = 300, 32, 40, 4
lens = torch.from_numpy(rng.integers(1, 33, size=V)); rows = torch.zeros(V, 32, dtype=torch.uint8)
for i, l in enumerate(lens.tolist()): rows[i, :l] = torch.from_numpy(rng.integers(0, 256, size=l).astype(np.uint8))
codec = KASCodec.onehot8192()
head = KASHead(rows, lens, W, codec, tok_dropout=0.0)
with torch.no_grad():
    head.unigram.normal_(0, 0.5); head.tok_u.normal_(0, 0.1); head.tok_c.normal_(0, 0.3)
head.eval()
h = torch.randn(N, W); y = torch.randint(0, V, (N,)); y[3] = -100
def ref_ce(hh, yy, cap=15.0):
    z = cap * torch.tanh(head(hh).float() / cap); keep = yy != -100
    return torch.nn.functional.cross_entropy(z[keep], yy[keep])
a, b = float(fused_kas_ce(head, h, y)), float(ref_ce(h, y)); print("exact CE", a, b); assert abs(a - b) < 1e-4
tg = torch.randint(0, V, (N, S)); tg[0, 2:] = -100; tg[5] = -100
one = float(fused_kas_bag_ce(head, h, tg)); multi = float(fused_kas_ce_multi(head, [(h, tg[:, i].contiguous(), 1.0 / S) for i in range(S)]))
print("bag CE one pass", one, "s passes", multi); assert abs(one - multi) < 1e-4
bm = torch.ones(N, dtype=torch.bool); bm[7] = False
l1 = float(bag_loss(head, h.view(4, 10, W), tg.view(4, 10, S), bm.view(4, 10), single_pass=True)); l2 = float(bag_loss(head, h.view(4, 10, W), tg.view(4, 10, S), bm.view(4, 10), single_pass=False))
assert abs(l1 - l2) < 1e-4, (l1, l2)
lens_l = lens.long()
q = torch.full((V,), 1.0 / V, dtype=torch.float64)
cand = torch.arange(V)
hd = h.double(); yy = y.clamp_min(0)
head64 = head.double()
sc = float(hs.sampled_ce(head64, rows, lens_l, hd, yy, q, V, cand=cand, softcap=15.0, correct=False, target_correct=False))
ex = float(torch.nn.functional.cross_entropy(15.0 * torch.tanh(head64(hd) / 15.0), yy))
print("sampled (all rows, no correction)", sc, "exact", ex); assert abs(sc - ex) < 1e-6
bl = float(bag_loss_sampled(head64, rows, lens_l, hd.view(4, 10, W), tg.clamp_min(0).view(4, 10, S), bm.view(4, 10), q.float(), 64, torch.Generator().manual_seed(1)))
assert np.isfinite(bl); print("bag_loss_sampled", bl)
inp = KASInput(rows, lens, W, codec); ids = torch.randint(0, V, (2, 5))
f1 = inp(ids); f2 = inp.forward_bags(ids[..., None], torch.ones(2, 5, dtype=torch.int32)); assert torch.allclose(f1, f2, atol=1e-5), float((f1 - f2).abs().max())
if torch.cuda.is_available():                       # optional GPU check of the kernel addition kas_head_bag_ce (bf16 speed path tolerances)
    hc = KASHead(rows, lens, W, codec, tok_dropout=0.0).cuda().train(); object.__setattr__(hc, "codec", hc.codec.to("cuda"))
    with torch.no_grad(): hc.unigram.normal_(0, 0.5); hc.tok_u.normal_(0, 0.1); hc.tok_c.normal_(0, 0.3)
    hh = h.float().cuda().requires_grad_(True); tgc = tg.cuda(); hc.begin_step(torch.Generator().manual_seed(1))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        g1 = fused_kas_bag_ce(hc, hh, tgc); g2 = fused_kas_ce_multi(hc, [(hh, tgc[:, i].contiguous(), 1.0 / S) for i in range(S)])
    print("cuda bag CE one pass", float(g1), "s passes", float(g2)); assert abs(float(g1) - float(g2)) < 2e-3 * abs(float(g2))
    g1.backward(); assert torch.isfinite(hh.grad).all()
print("SMOKE_PASS")
