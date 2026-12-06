"""D6 analysis v1, part 2: tables from analyze.py output, science / math / Indic checks. Writes markdown pieces to <analysis>/parts/."""
import sys, json, os, argparse, tempfile
from pathlib import Path
import numpy as np, pandas as pd, yaml
from scipy import stats
sys.dont_write_bytecode = True


def _args(need_runs=False, need_weights=False, need_proxy=False, need_state=False):
    """Command line. Every path is an argument; nothing is hard-coded. All directories are plain paths (repo-relative or absolute)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--analysis', required=True,
                   help="analysis directory: analyze.py's analysis.json and analysis_summary.csv are read from it and the tables written into it")
    if need_runs:
        p.add_argument('--runs', required=True, help='runs directory: <arm>/s<seed>/{run_manifest.json, h1_summary.json, h2_summary.json, h1_docs.csv, h2_docs.csv.gz} (files may also sit in an eval/ subfolder)')
    if need_weights:
        p.add_argument('--weights-dir', required=True, help='directory of the mix files (B0.yaml, Cup.yaml, ..., caps.yaml), i.e. teams/01-data-a/mix/weights')
    if need_proxy:
        p.add_argument('--proxy-dir', required=True, help='directory holding analyze.py (teams/01-data-a/mix/proxy); imported, never modified')
    if need_state:
        p.add_argument('--state', default=str(Path(tempfile.gettempdir()) / 'd6_v1_state.pkl'),
                       help='intermediate pickle passed from d6_v1.py to the later scripts (not a result; do not commit it)')
    return p.parse_args()


def _ev(run_dir):
    """Folder of a run's eval files: the run folder itself, or its eval/ subfolder (the layout written by train_proxy.py / eval_proxy.py)."""
    run_dir = Path(run_dir)
    return run_dir / 'eval' if (run_dir / 'eval').is_dir() else run_dir

ARGS = _args(need_runs=True, need_weights=True, need_state=True)
O = str(Path(ARGS.analysis)) + '/'
R = str(Path(ARGS.runs)) + '/'
W = str(Path(ARGS.weights_dir)) + '/'
os.makedirs(O + 'parts', exist_ok=True)
DF = pd.read_csv(O + 'analysis_summary.csv')
st = pd.read_pickle(ARGS.state)
Y, meta, FIT = st['Y'], st['meta'], st['FIT']
ARMS = ['B0', 'Cup', 'Mup', 'Sup', 'Aup', 'Eup', 'Cdn', 'E30C42']
NB = ARMS[1:]
MIX = {a: yaml.safe_load(open(W + f'{a}.yaml'))['lanes'] for a in ARMS}
INDIC = ['hi', 'bn', 'ta', 'te', 'kn', 'ml', 'mr', 'gu', 'pa', 'or', 'as']
out = {}


def row(level, kind, name, arm):
    return DF[(DF.level == level) & (DF.kind == kind) & (DF.name == name) & (DF.arm == arm)].iloc[0]


def wide(level, kind, names, labels=None):
    labels = labels or names
    t1 = ['| ' + kind + ' | ' + ' | '.join(ARMS) + ' |', '|---|' + '---:|' * len(ARMS)]
    t2 = ['| ' + kind + ' | B0 range | ' + ' | '.join(NB) + ' |', '|---|---:|' + '---|' * len(NB)]
    foot = []
    for n, lab in zip(names, labels):
        c1, c2 = [], []
        for a in ARMS:
            r = row(level, kind, n, a)
            c1.append(f'{r.bpb_mean:.4f} ({2 * r.bpb_half_range:.4f})')
        b = row(level, kind, n, 'B0')
        for a in NB:
            r = row(level, kind, n, a)
            mark = '*' if r.counts else ('†' if r.ci_excludes_0 else '')
            c2.append(f'{r.delta_vs_base:+.4f} [{r.delta_ci_lo:+.4f}, {r.delta_ci_hi:+.4f}]{mark}')
            if r.spread_arm > r.spread_base:
                foot.append(f'{lab}/{a} (arm range {r.spread_arm:.4f} > B0 range {r.spread_base:.4f})')
        t1.append(f'| {lab} | ' + ' | '.join(c1) + ' |')
        t2.append(f'| {lab} | {2 * b.bpb_half_range:.4f} | ' + ' | '.join(c2) + ' |')
    return '\n'.join(t1), '\n'.join(t2), foot


parts = []
for level, kind, names, labels, title in [
    ('h1', 'lane', ['english', 'code', 'math', 'science', 'indic', 'indic_mean'], ['en', 'code', 'math', 'sci', 'indic (pooled)', 'indic_mean (11 slices)'], 'H1 lanes (heldout_v1)'),
    ('h1', 'pooled', ['pooled'], ['H1 pooled'], 'H1 pooled'),
    ('h2', 'lane', ['english', 'code', 'code-adjacent', 'math', 'science', 'indic'], None, 'H2 lanes (validation shards)'),
    ('h2', 'pooled', ['pooled'], ['H2 pooled'], 'H2 pooled')]:
    a, b, foot = wide(level, kind, names, labels)
    parts.append(f'**{title}: mean bpb over 2 seeds (seed range = max - min in brackets)**\n\n{a}\n\n**{title}: delta vs B0, paired by seed, mean over 2 seeds [95% document-bootstrap CI]**. `*` passes the rule; `†` CI excludes 0 but |delta| is not above the threshold.\n\n{b}\n'
                 + ('\nArm range above the B0 range (the threshold is then the arm range): ' + '; '.join(foot) + '\n' if foot else '\n'))
open(O + 'parts/s1_lane_tables.md', 'w').write('\n'.join(parts))
# slices
a, b, foot = wide('h1', 'slice', ['en', 'code', 'math', 'sci'] + INDIC)
open(O + 'parts/s1_h1_slices.md', 'w').write(a + '\n\n' + b + '\n' + ('\nArm range above B0 range: ' + '; '.join(foot) if foot else ''))
# H2 packs pass counts
cnt = DF[(DF.level == 'h2') & (DF.kind == 'pack') & (DF.arm != 'B0')].groupby('arm').counts.agg(['sum', 'count'])
print('H2 packs passing', cnt.T.to_string())
cnt1 = DF[(DF.level == 'h1') & (DF.kind == 'slice') & (DF.arm != 'B0')].groupby('arm').counts.agg(['sum', 'count'])
print('H1 slices passing', cnt1.T.to_string())
# list of passing / non-passing per arm for lanes
for level, kind in [('h1', 'lane'), ('h1', 'pooled'), ('h2', 'lane'), ('h2', 'pooled')]:
    d = DF[(DF.level == level) & (DF.kind == kind) & (DF.arm != 'B0')]
    print(level, kind, 'fails:', [(r['name'], r['arm']) for _, r in d[~d.counts.astype(bool)].iterrows()])

# ------------------------------------------------------------------ fit table (main targets)
LANES5 = ['english', 'code', 'code-adjacent', 'math', 'science']
main_t = ['h1:en', 'h1:code', 'h1:math', 'h1:sci', 'h1:indic_mean', 'h2:code-adjacent', 'h2:english', 'h2:code', 'h2:math', 'h2:science', 'h2:indic']
lines = ['| target | alpha | ' + ' | '.join(f'beta {l}' for l in LANES5) + ' | seed SD (pure) | resid SD | F(2,8) | p |', '|---|---:|' + '---:|' * 5 + '---:|---:|---:|---:|']
for c in main_t:
    r = FIT[FIT.col == c].iloc[0]
    cells = []
    for l in LANES5:
        b, s = r['b_' + l], r['se_' + l]
        cells.append(f'{b:+.4f} ({s:.4f}){"**" if abs(b) > 2 * s else ""}')
    lines.append(f'| {r.target} | {r.alpha:.4f} | ' + ' | '.join(cells) + f' | {r.sigma_pure:.4f} | {r.sigma_resid:.4f} | {r.F:.2f} | {r.p:.3f} |')
open(O + 'parts/s2_fit.md', 'w').write('\n'.join(lines))
LS = st['LS']
l2 = ['| target | LOO RMS | LOO max (arm) | seed SD of a 2-seed mean | LOO RMS / seed SD |', '|---|---:|---|---:|---:|']
for c in main_t:
    r = LS[LS.col == c].iloc[0]
    l2.append(f'| {r.target} | {r.loo_rms:.4f} | {r.loo_max:.4f} ({r.loo_max_arm}) | {r.sd_2seed_mean:.4f} | {r.ratio:.1f} |')
open(O + 'parts/s2_loo.md', 'w').write('\n'.join(l2))
# indic slices fit table
l3 = ['| slice | alpha | ' + ' | '.join(f'beta {l}' for l in LANES5) + ' | seed SD | resid SD | F p | LOO RMS |', '|---|---:|' + '---:|' * 5 + '---:|---:|---:|---:|']
for c in ['h1:' + k for k in INDIC]:
    r = FIT[FIT.col == c].iloc[0]; lo = LS[LS.col == c].iloc[0]
    l3.append(f'| {r.target[-2:]} | {r.alpha:.3f} | ' + ' | '.join(f'{r["b_" + l]:+.3f} ({r["se_" + l]:.3f})' for l in LANES5) + f' | {r.sigma_pure:.4f} | {r.sigma_resid:.4f} | {r.p:.3f} | {lo.loo_rms:.4f} |')
open(O + 'parts/s2_indic_fit.md', 'w').write('\n'.join(l3))

# ------------------------------------------------------------------ fitted vs observed objective gains per arm
B = np.linalg.lstsq(np.array([[1] + [np.log(r['w'][l]) for l in LANES5] for r in st['runs']]), np.column_stack([Y[c].values for c in ['h1:en', 'h1:code', 'h1:math', 'h1:sci', 'h2:code-adjacent', 'h1:indic_mean']]), rcond=None)[0]
OBS = st['OBS']
cmp = []
for a in ARMS:
    x = np.array([1] + [np.log(MIX[a][l]) for l in LANES5]); x0 = np.array([1] + [np.log(MIX['B0'][l]) for l in LANES5])
    pf = (x - x0) @ B  # 6 lane deltas fitted vs fitted B0
    o = OBS[OBS.arm == a][['english', 'code', 'math', 'science', 'code-adjacent', 'indic']].mean().values - OBS[OBS.arm == 'B0'][['english', 'code', 'math', 'science', 'code-adjacent', 'indic']].mean().values
    cmp.append(dict(arm=a, fit_obj5=pf[:5].mean(), obs_obj5=o[:5].mean(), fit_obj6=pf.mean(), obs_obj6=o.mean(), fit_cadj=pf[4], obs_cadj=o[4]))
CMP = pd.DataFrame(cmp)
CMP.to_csv(O + 'fitted_vs_observed_gain_by_arm.csv', index=False)
print(CMP.round(4).to_string())
# per-seed paired observed objective gain
for a in NB:
    d = []
    for s in [1234, 1235]:
        d.append(float(OBS[(OBS.arm == a) & (OBS.seed == s)].obj5.iloc[0] - OBS[(OBS.arm == 'B0') & (OBS.seed == s)].obj5.iloc[0]))
    print(a, 'obj5 paired delta per seed', np.round(d, 4))

# ------------------------------------------------------------------ science
def val(arm, seed, col):
    return float(Y[col][(meta.arm == arm) & (meta.seed == seed)].iloc[0])


cols = [('h1:en', 'H1 en'), ('h1:sci', 'H1 sci'), ('h2:english', 'H2 english'), ('h2:science', 'H2 science')]
sl = ['| arm | english w | science w | seed | ' + ' | '.join('d ' + n for _, n in cols) + ' |', '|---|---:|---:|---|' + '---:|' * 4]
D = []
for a in NB:
    for s in [1234, 1235]:
        d = [val(a, s, c) - val('B0', s, c) for c, _ in cols]
        D.append(dict(arm=a, seed=s, **{n: x for (c, n), x in zip(cols, d)}))
        sl.append(f'| {a} | {MIX[a]["english"]:.3f} | {MIX[a]["science"]:.3f} | {s} | ' + ' | '.join(f'{x:+.4f}' for x in d) + ' |')
DD = pd.DataFrame(D)
open(O + 'parts/s4_science_by_seed.md', 'w').write('\n'.join(sl))
print('\nB0 per seed: H1 sci', val('B0', 1234, 'h1:sci'), val('B0', 1235, 'h1:sci'), 'H1 en', val('B0', 1234, 'h1:en'), val('B0', 1235, 'h1:en'))
print(DD[DD.arm.isin(['Sup'])].round(4).to_string())
for tgt, src in [('H1 sci', 'H1 en'), ('H2 science', 'H2 english')]:
    x, y = DD[src].values, DD[tgt].values
    sr = stats.linregress(x, y)
    print(f'{tgt} vs {src}: n={len(x)} slope {sr.slope:.3f} (se {sr.stderr:.3f}) intercept {sr.intercept:+.4f} r {sr.rvalue:.3f}')
    for s in [1234, 1235]:
        m = DD.seed == s
        sr2 = stats.linregress(DD[src][m], DD[tgt][m])
        print(f'   seed {s}: slope {sr2.slope:.3f} (se {sr2.stderr:.3f}) r {sr2.rvalue:.3f}')
# arms where english cut and science not cut
# per-doc: Sup vs B0 by seed on H1 sci and H2 science
def docs1(arm, s):
    d = pd.read_csv(_ev(f'{R}{arm}/s{s}') / 'h1_docs.csv'); return d
def docs2(arm, s):
    return pd.read_csv(_ev(f'{R}{arm}/s{s}') / 'h2_docs.csv.gz')
rng = np.random.default_rng(7)
for arm in ['Sup', 'Mup', 'Aup']:
    for s in [1234, 1235]:
        a1, b1 = docs1(arm, s), docs1('B0', s)
        m = a1.slice == 'sci'
        da, db = a1[m].reset_index(drop=True), b1[b1.slice == 'sci'].reset_index(drop=True)
        assert (da.doc_id == db.doc_id).all()
        bpd = da.bits / da.bytes - db.bits / db.bytes
        idx = rng.integers(0, len(da), (5000, len(da)))
        bs = (da.bits.values[idx].sum(1) / da.bytes.values[idx].sum(1)) - (db.bits.values[idx].sum(1) / db.bytes.values[idx].sum(1))
        d = da.bits.sum() / da.bytes.sum() - db.bits.sum() / db.bytes.sum()
        print(f'H1 sci {arm} s{s}: delta {d:+.4f} CI [{np.percentile(bs, 2.5):+.4f},{np.percentile(bs, 97.5):+.4f}] docs worse {(bpd > 0).mean():.2f} (n={len(da)})')
for s in [1234, 1235]:
    a2, b2 = docs2('Sup', s), docs2('B0', s)
    a2, b2 = a2[a2['pack'] == 'sci-finepdfs'].reset_index(drop=True), b2[b2['pack'] == 'sci-finepdfs'].reset_index(drop=True)
    assert (a2.doc_id == b2.doc_id).all()
    bpd = a2.bits / a2.bytes - b2.bits / b2.bytes
    idx = rng.integers(0, len(a2), (5000, len(a2)))
    bs = (a2.bits.values[idx].sum(1) / a2.bytes.values[idx].sum(1)) - (b2.bits.values[idx].sum(1) / b2.bytes.values[idx].sum(1))
    d = a2.bits.sum() / a2.bytes.sum() - b2.bits.sum() / b2.bytes.sum()
    print(f'H2 sci-finepdfs Sup s{s}: delta {d:+.4f} CI [{np.percentile(bs, 2.5):+.4f},{np.percentile(bs, 97.5):+.4f}] docs worse {(bpd > 0).mean():.2f} (n={len(a2)})')
print(FIT[FIT.col.isin(['h1:sci', 'h2:science'])][['target', 'b_english', 'se_english', 'b_science', 'se_science', 'b_math', 'se_math']].round(4).to_string())
for c in ['h1:sci', 'h2:science']:
    r = FIT[FIT.col == c].iloc[0]
    print(c, 't(beta_science)=', r.b_science / r.se_science, 'p=', 2 * stats.t.sf(abs(r.b_science / r.se_science), 10))
# the Sup decomposition via fit
x = {l: np.log(MIX['Sup'][l] / MIX['B0'][l]) for l in LANES5}
r = FIT[FIT.col == 'h1:sci'].iloc[0]
print('Sup H1 sci fitted contributions', {l: round(r['b_' + l] * x[l], 4) for l in LANES5}, 'sum', round(sum(r['b_' + l] * x[l] for l in LANES5), 4))
r = FIT[FIT.col == 'h2:science'].iloc[0]
print('Sup H2 sci fitted contributions', {l: round(r['b_' + l] * x[l], 4) for l in LANES5}, 'sum', round(sum(r['b_' + l] * x[l] for l in LANES5), 4))

# ------------------------------------------------------------------ math dose-response
ml = ['| arm | math w | ln(w / 0.08) | ' + ' | '.join(['H1 d s1234', 'H1 d s1235', 'H1 d mean', 'H2 d s1234', 'H2 d s1235', 'H2 d mean']) + ' | fitted partial H1 | fitted partial H2 |', '|---|---:|---:|' + '---:|' * 8]
rows = []
for a in NB:
    lr = np.log(MIX[a]['math'] / MIX['B0']['math'])
    h1d = [val(a, s, 'h1:math') - val('B0', s, 'h1:math') for s in [1234, 1235]]
    h2d = [val(a, s, 'h2:math') - val('B0', s, 'h2:math') for s in [1234, 1235]]
    x = {l: np.log(MIX[a][l] / MIX['B0'][l]) for l in LANES5}
    fp1 = FIT[FIT.col == 'h1:math'].iloc[0]['b_math'] * x['math']; fp2 = FIT[FIT.col == 'h2:math'].iloc[0]['b_math'] * x['math']
    rows.append(dict(arm=a, w=MIX[a]['math'], lr=lr, h1=np.mean(h1d), h2=np.mean(h2d)))
    ml.append(f'| {a} | {MIX[a]["math"]:.3f} | {lr:+.3f} | {h1d[0]:+.4f} | {h1d[1]:+.4f} | {np.mean(h1d):+.4f} | {h2d[0]:+.4f} | {h2d[1]:+.4f} | {np.mean(h2d):+.4f} | {fp1:+.4f} | {fp2:+.4f} |')
open(O + 'parts/s4_math.md', 'w').write('\n'.join(ml))
M = pd.DataFrame(rows)
for k in ['h1', 'h2']:
    sr = stats.linregress(M.lr, M[k]); print(f'math {k} simple slope delta vs ln ratio: {sr.slope:.4f} (se {sr.stderr:.4f}) r {sr.rvalue:.3f}')
    r = FIT[FIT.col == f'{k}:math'].iloc[0]
    print(k, 'multi-lane fit beta_math', round(r.b_math, 4), round(r.se_math, 4))
# 1235 math B0
print('B0 math H1 per seed', val('B0', 1234, 'h1:math'), val('B0', 1235, 'h1:math'), 'H2', val('B0', 1234, 'h2:math'), val('B0', 1235, 'h2:math'))
# Mup, Cdn H1 math per seed values and arm
for a in ['B0', 'Mup', 'Cdn', 'Sup', 'Aup', 'Eup', 'Cup', 'E30C42']:
    print(a, 'H1 math', round(val(a, 1234, 'h1:math'), 4), round(val(a, 1235, 'h1:math'), 4), 'H2 math', round(val(a, 1234, 'h2:math'), 4), round(val(a, 1235, 'h2:math'), 4))

# ------------------------------------------------------------------ Indic
tgt = [('indic_mean (11 slices)', 'h1:indic_mean'), ('indic pooled', 'h1:indic'), ('H2 indic lane', 'h2:indic')] + [(f'H1 {k}', f'h1:{k}') for k in INDIC]
il = ['| slice | B0 s1234 | B0 s1235 | B0 range | pooled seed SD (8 arms, df 8) | SD of a 2-seed-mean delta (7 arms, df 7) | arms passing analyze rule | arms with |t| > 2.4 (paired, df 7) |', '|---|---:|---:|---:|---:|---:|---|---|']
res = []
for lab, c in tgt:
    y = Y[c].values
    ss, df = 0, 0
    for a in ARMS:
        v = y[(meta.arm == a).values]; ss += ((v - v.mean()) ** 2).sum(); df += 1
    sd_pure = np.sqrt(ss / df)
    d1 = np.array([val(a, 1234, c) - val('B0', 1234, c) for a in NB]); d2 = np.array([val(a, 1235, c) - val('B0', 1235, c) for a in NB])
    s2d = np.mean((d1 - d2) ** 2 / 2)  # variance of one seed's paired delta
    se_mean = np.sqrt(s2d / 2)
    dm = (d1 + d2) / 2
    tt = dm / se_mean
    sig = [a for a, t in zip(NB, tt) if abs(t) > stats.t.ppf(0.975, 7)]
    if c.startswith('h1:') and c[3:] in INDIC:
        rr = [row('h1', 'slice', c[3:], a) for a in NB]
    elif c == 'h1:indic_mean':
        rr = [row('h1', 'lane', 'indic_mean', a) for a in NB]
    elif c == 'h1:indic':
        rr = [row('h1', 'lane', 'indic', a) for a in NB]
    else:
        rr = [row('h2', 'lane', 'indic', a) for a in NB]
    passing = [a for a, r_ in zip(NB, rr) if r_.counts]
    il.append(f'| {lab} | {val("B0", 1234, c):.4f} | {val("B0", 1235, c):.4f} | {abs(val("B0", 1234, c) - val("B0", 1235, c)):.4f} | {sd_pure:.4f} | {se_mean:.4f} | {", ".join(passing) or "none"} | {", ".join(f"{a} ({t:+.1f})" for a, t in zip(NB, tt) if abs(t) > 2.4) or "none"} |')
    res.append(dict(lab=lab, c=c, d1=d1, d2=d2, dm=dm, se=se_mean, tt=tt))
open(O + 'parts/s4_indic_noise.md', 'w').write('\n'.join(il))
# per-arm indic_mean and bn per seed, paired deltas
al = ['| arm | indic_mean s1234 | s1235 | d s1234 | d s1235 | d mean | bn s1234 | bn s1235 | as s1234 | as s1235 | pa s1234 | pa s1235 |', '|---|' + '---:|' * 11]
for a in ARMS:
    cells = [f'{val(a, 1234, "h1:indic_mean"):.4f}', f'{val(a, 1235, "h1:indic_mean"):.4f}']
    if a == 'B0':
        cells += ['-', '-', '-']
    else:
        d1_, d2_ = val(a, 1234, 'h1:indic_mean') - val('B0', 1234, 'h1:indic_mean'), val(a, 1235, 'h1:indic_mean') - val('B0', 1235, 'h1:indic_mean')
        cells += [f'{d1_:+.4f}', f'{d2_:+.4f}', f'{(d1_ + d2_) / 2:+.4f}']
    for k in ['bn', 'as', 'pa']:
        cells += [f'{val(a, 1234, "h1:" + k):.3f}', f'{val(a, 1235, "h1:" + k):.3f}']
    al.append(f'| {a} | ' + ' | '.join(cells) + ' |')
open(O + 'parts/s4_indic_arms.md', 'w').write('\n'.join(al))
for r in res[:3]:
    print(r['lab'], 'SE(mean delta)', round(r['se'], 4), 'deltas', dict(zip(NB, np.round(r['dm'], 4))), 't', dict(zip(NB, np.round(r['tt'], 1))))
# seed effect per arm on indic_mean (s1235 minus s1234)
print('indic_mean s1235-s1234 per arm', {a: round(val(a, 1235, 'h1:indic_mean') - val(a, 1234, 'h1:indic_mean'), 4) for a in ARMS})
print('bn s1235-s1234 per arm', {a: round(val(a, 1235, 'h1:bn') - val(a, 1234, 'h1:bn'), 3) for a in ARMS})
print('H2 indic s1235-s1234 per arm', {a: round(val(a, 1235, 'h2:indic') - val(a, 1234, 'h2:indic'), 4) for a in ARMS})
# indic_mean without bn, as, pa
oth = [k for k in INDIC if k not in ('bn', 'as', 'pa')]
Yo = Y[['h1:' + k for k in oth]].mean(axis=1).values
print('indic mean of 8 slices (no bn/as/pa) by arm:', {a: tuple(np.round(Yo[(meta.arm == a).values], 4)) for a in ARMS})
y8 = {a: Yo[(meta.arm == a).values] for a in ARMS}
d1 = np.array([y8[a][0] - y8['B0'][0] for a in NB]); d2 = np.array([y8[a][1] - y8['B0'][1] for a in NB])
se8 = np.sqrt(np.mean((d1 - d2) ** 2 / 2) / 2)
print('8-slice indic mean: delta means', dict(zip(NB, np.round((d1 + d2) / 2, 4))), 'SE', round(se8, 4), 't', dict(zip(NB, np.round((d1 + d2) / 2 / se8, 1))))
# pooled per-arm SD of seed difference, seeds for bn
print('done')
