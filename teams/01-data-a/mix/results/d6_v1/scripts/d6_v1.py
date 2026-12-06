"""D6 analysis v1 (16 runs): own OLS fit with SEs, leave-one-mix-out, best mix with and without Indic (parametric bootstrap),
science / math / Indic checks. Reads analyze.py outputs (analysis.json, analysis_summary.csv) and the run summaries. Read-only for code."""
import sys, json, glob, itertools, argparse, tempfile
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

ARGS = _args(need_runs=True, need_weights=True, need_proxy=True, need_state=True)
sys.path.insert(0, ARGS.proxy_dir)
import analyze as AN  # noqa: E402  (imported read-only)

O = str(Path(ARGS.analysis)) + '/'
R = str(Path(ARGS.runs)) + '/'
W = str(Path(ARGS.weights_dir)) + '/'
A = json.load(open(O + 'analysis.json'))
DF = pd.read_csv(O + 'analysis_summary.csv')
LANES5 = ['english', 'code', 'code-adjacent', 'math', 'science']
INDIC = list(AN.INDIC)
ARMS = ['B0', 'Cup', 'Mup', 'Sup', 'Aup', 'Eup', 'Cdn', 'E30C42']
NB = [a for a in ARMS if a != 'B0']
SEEDS = [1234, 1235]
rng = np.random.default_rng(20261130)

# ---------------------------------------------------------------- load run summaries
runs = []
for arm in ARMS:
    for s in SEEDS:
        p = f'{R}{arm}/s{s}/'
        m = json.load(open(p + 'run_manifest.json'))
        h1 = json.load(open(_ev(p) / 'h1_summary.json'))
        h2 = json.load(open(_ev(p) / 'h2_summary.json'))
        assert m['arm'] == arm and int(m['seed']) == s
        w = {k: float(v) for k, v in m['lane_weights'].items()}
        t = {}
        for sl, d in h1['slices'].items():
            t['h1:' + sl] = d['bpb']
        t['h1:indic_mean'] = float(np.mean([h1['slices'][k]['bpb'] for k in INDIC]))
        t['h1:indic'] = h1['lanes']['indic']['bpb']
        for ln in ['english', 'code', 'math', 'science']:
            t['h1:lane_' + ln] = h1['lanes'][ln]['bpb']
        t['h1:pooled'] = h1['pooled']['bpb'] if isinstance(h1['pooled'], dict) else h1['pooled']
        for ln, d in h2['lanes'].items():
            t['h2:' + ln] = d['bpb']
        for pk, d in h2['packs'].items():
            t['h2pack:' + pk] = d['bpb']
        t['h2:pooled'] = h2['pooled']['bpb'] if isinstance(h2['pooled'], dict) else h2['pooled']
        runs.append(dict(arm=arm, seed=s, w=w, t=t))
Y = pd.DataFrame([r['t'] for r in runs])
meta = pd.DataFrame([dict(arm=r['arm'], seed=r['seed']) for r in runs])
X = np.array([[1] + [np.log(r['w'][l]) for l in LANES5] for r in runs])
mix_of = meta.arm.values
# consistency with analyze.py rows
chk = DF[(DF.level == 'h1') & (DF.kind == 'slice') & (DF.name == 'sci') & (DF.arm == 'Sup')].iloc[0]
assert abs(json.loads(chk.bpb_by_seed)['1235'] - Y['h1:sci'][(meta.arm == 'Sup') & (meta.seed == 1235)].iloc[0]) < 1e-9

# targets for fit: (label, column)
TG = [('H1 english (en)', 'h1:en'), ('H1 code', 'h1:code'), ('H1 math', 'h1:math'), ('H1 science (sci)', 'h1:sci'),
      ('H1 indic_mean (11 slices)', 'h1:indic_mean'), ('H2 code-adjacent', 'h2:code-adjacent'),
      ('H2 english', 'h2:english'), ('H2 code', 'h2:code'), ('H2 math', 'h2:math'), ('H2 science', 'h2:science'), ('H2 indic', 'h2:indic')]
TG += [(f'H1 indic slice {k}', f'h1:{k}') for k in INDIC]


def ols(y, Xm):
    b = np.linalg.lstsq(Xm, y, rcond=None)[0]
    r = y - Xm @ b
    dof = len(y) - Xm.shape[1]
    s2 = float(r @ r) / dof
    cov = s2 * np.linalg.inv(Xm.T @ Xm)
    return b, np.sqrt(np.diag(cov)), r, dof, s2


def pure_error(y):
    ss, df = 0.0, 0
    for a in ARMS:
        v = y[mix_of == a]
        ss += float(((v - v.mean()) ** 2).sum()); df += len(v) - 1
    return ss, df


fitrows, XtXi = [], np.linalg.inv(X.T @ X)
for lab, col in TG:
    y = Y[col].values
    b, se, r, dof, s2 = ols(y, X)
    ss_pe, df_pe = pure_error(y)
    ss_res = float(r @ r)
    ss_lof = ss_res - ss_pe
    df_lof = len(ARMS) - X.shape[1]
    F = (ss_lof / df_lof) / (ss_pe / df_pe)
    p = float(stats.f.sf(F, df_lof, df_pe))
    se_pe = np.sqrt(ss_pe / df_pe * np.diag(XtXi))
    row = dict(target=lab, col=col, alpha=b[0], resid_rms=np.sqrt(ss_res / len(y)), sigma_resid=np.sqrt(s2), sigma_pure=np.sqrt(ss_pe / df_pe),
               F=F, p=p, df_lof=df_lof, df_pe=df_pe)
    for i, l in enumerate(LANES5):
        row['b_' + l] = b[i + 1]; row['se_' + l] = se[i + 1]; row['sePE_' + l] = se_pe[i + 1]
    fitrows.append(row)
FIT = pd.DataFrame(fitrows)
FIT.to_csv(O + 'fit_table.csv', index=False)
# cross-check vs analyze.py's fit (alpha, beta, F, p) for en and cadj
for lab, col, key in [('en', 'h1:en', 'en'), ('cadj', 'h2:code-adjacent', 'h2:code-adjacent'), ('sci', 'h1:sci', 'sci')]:
    f = A['fit']['slices'][key]; mine = FIT[FIT.col == col].iloc[0]
    assert abs(f['alpha'] - mine.alpha) < 1e-6, (lab, f['alpha'], mine.alpha)
    assert abs(f['lack_of_fit']['F'] - mine.F) < 1e-6 and f['lack_of_fit']['df_pure_error'] == 8 and f['lack_of_fit']['df_lack_of_fit'] == 2
print('own OLS matches analyze.py fit (alpha, F, df) for en, sci, cadj')

# ---------------------------------------------------------------- leave-one-mix-out
loo_rows = []
for a in ARMS:
    tr = mix_of != a; te = mix_of == a
    for lab, col in TG:
        y = Y[col].values
        b = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
        pred = float((X[te] @ b).mean()); obs = float(y[te].mean())
        loo_rows.append(dict(arm=a, col=col, target=lab, pred=pred, obs=obs, err=pred - obs))
LOO = pd.DataFrame(loo_rows)
LOO.to_csv(O + 'loo_by_arm.csv', index=False)
loo_sum = []
for lab, col in TG:
    e = LOO[LOO.col == col].set_index('arm').err
    fr = FIT[FIT.col == col].iloc[0]
    sd2 = fr.sigma_pure / np.sqrt(2)  # SD of a 2-seed mean
    loo_sum.append(dict(target=lab, col=col, loo_rms=float(np.sqrt((e ** 2).mean())), loo_rms_excl_B0=float(np.sqrt((e.drop('B0') ** 2).mean())),
                        loo_max=float(e.abs().max()), loo_max_arm=e.abs().idxmax(), sd_2seed_mean=sd2, ratio=float(np.sqrt((e ** 2).mean()) / sd2)))
LS = pd.DataFrame(loo_sum)
LS.to_csv(O + 'loo_summary.csv', index=False)

# ---------------------------------------------------------------- best mix: analyze default + no-Indic (own objective via analyze.best_mix)
cfg = yaml.safe_load(open(W + 'caps.yaml'))
tried = A['tried_weight_range']
fit = A['fit']
caps = cfg['caps']; floor = cfg['floor']; fixed = cfg['fixed']
OBJ5 = {l: 1.0 for l in ['english', 'code', 'math', 'science', 'code-adjacent']}
BM = {
    'default_main': A['best_mix']['main_in_tried_range'],
    'default_extrap': A['best_mix']['extrapolated'],
    'noindic_main': AN.best_mix(fit, floor, fixed, caps, OBJ5, tried),
    'noindic_extrap': AN.best_mix(fit, floor, fixed, caps, OBJ5, None),
}
# sanity: default reproduced by calling analyze.best_mix again
chk = AN.best_mix(fit, floor, fixed, caps, None, tried)
assert all(abs(chk['weights'][k] - BM['default_main']['weights'][k]) < 1e-9 for k in chk['weights'])
W0 = {l: float(v) for l, v in yaml.safe_load(open(W + 'B0.yaml'))['lanes'].items()}
MIX = {a: {l: float(v) for l, v in yaml.safe_load(open(W + f'{a}.yaml'))['lanes'].items()} for a in ARMS}
CORE = [('english', 'h1:en'), ('code', 'h1:code'), ('math', 'h1:math'), ('science', 'h1:sci'), ('code-adjacent', 'h2:code-adjacent'), ('indic', 'h1:indic_mean')]
colidx = {c: i for i, (_, c) in enumerate(CORE)}
B = np.column_stack([FIT[FIT.col == c].iloc[0][['b_' + l for l in LANES5]].values.astype(float) for _, c in CORE])  # 5 x 6 betas
SE = np.column_stack([FIT[FIT.col == c].iloc[0][['se_' + l for l in LANES5]].values.astype(float) for _, c in CORE])
Yc = np.column_stack([Y[c].values for _, c in CORE])
Bfull = np.linalg.lstsq(X, Yc, rcond=None)[0]  # 6 x 6 (alpha + 5 betas) x targets
Res = Yc - X @ Bfull
dof = len(Yc) - X.shape[1]
Sig = Res.T @ Res / dof  # target covariance of residuals
L_X = np.linalg.cholesky(XtXi)
L_S = np.linalg.cholesky(Sig)


def draws(n, mode='joint'):
    """parametric bootstrap of the (6 x 6) coefficient matrix: matrix-normal (joint) or independent per target, scaled by sqrt(dof/chi2) (t)."""
    out = np.empty((n, 6, 6))
    for i in range(n):
        if mode == 'joint':
            Z = rng.standard_normal((6, 6))
            D = L_X @ Z @ L_S.T
        else:
            Z = rng.standard_normal((6, 6))
            D = L_X @ Z * np.sqrt(np.diag(Sig))[None, :]
        out[i] = Bfull + D * np.sqrt(dof / rng.chisquare(dof))
    return out


def xvec(w):
    return np.array([1] + [np.log(w[l]) for l in LANES5])


def lane_delta(coefs, w, w0=W0):
    dx = xvec(w) - xvec(w0)
    return coefs @ dx  # (...,6) per target


def summarise(d, label):
    q = np.percentile(d, [2.5, 50, 97.5], axis=0)
    return q


ND = 20000
D_joint = draws(ND, 'joint')
D_ind = draws(ND, 'indep')
OBJ_COLS = {'default (6 lanes incl. Indic)': [0, 1, 2, 3, 4, 5], 'no Indic (5 lanes)': [0, 1, 2, 3, 4]}
bm_out = {}
nearest = {}
for key, bm in BM.items():
    w = bm['weights']
    pt = (xvec(w) - xvec(W0)) @ Bfull  # point estimate per target (6,)
    res = dict(weights=w, outside_tried=bm.get('outside_tried_range', [l for l in AN.LANES if not tried[l][0] - 1e-9 <= w[l] <= tried[l][1] + 1e-9]))
    ocols = OBJ_COLS['default (6 lanes incl. Indic)'] if key.startswith('default') else OBJ_COLS['no Indic (5 lanes)']
    for mode, D in [('joint', D_joint), ('indep', D_ind)]:
        dl = np.einsum('nkt,k->nt', D, xvec(w) - xvec(W0))  # n x 6 lane deltas
        obj = dl[:, ocols].mean(axis=1)
        res[mode] = dict(lanes={CORE[i][0]: dict(pt=float(pt[i]), lo=float(np.percentile(dl[:, i], 2.5)), hi=float(np.percentile(dl[:, i], 97.5)),
                                                 p_neg=float((dl[:, i] < 0).mean())) for i in range(6)},
                         obj=dict(pt=float(pt[ocols].mean()), lo=float(np.percentile(obj, 2.5)), hi=float(np.percentile(obj, 97.5)), p_neg=float((obj < 0).mean())))
    # re-optimised w*_b per draw (joint), stability
    wb = []
    for i in range(0, 2000):
        Bm = D_joint[i]
        fit_b = json.loads(json.dumps(fit))
        # overwrite coefs of the targets that the objective uses
        for (lane, col), j in zip(CORE, range(6)):
            keyname = {'h1:en': 'en', 'h1:code': 'code', 'h1:math': 'math', 'h1:sci': 'sci', 'h2:code-adjacent': 'h2:code-adjacent'}.get(col)
            if keyname is None:
                continue
            fit_b['slices'][keyname]['alpha'] = float(Bm[0, j])
            fit_b['slices'][keyname]['beta'] = {l: float(Bm[k + 1, j]) for k, l in enumerate(LANES5)}
        if key.startswith('default'):  # Indic slices: scale slice betas so their mean equals the drawn indic_mean coefs
            bsl = np.array([[fit['slices'][s]['beta'][l] for l in LANES5] for s in INDIC]).mean(axis=0)
            for s in INDIC:
                for k, l in enumerate(LANES5):
                    fit_b['slices'][s]['beta'][l] += float(Bm[k + 1, 5] - bsl[k])
        try:
            tr_ = tried if key.endswith('main') else None
            wb.append(AN.best_mix(fit_b, floor, fixed, caps, None if key.startswith('default') else OBJ5, tr_)['weights'])
        except Exception as e:  # noqa
            pass
    res['reopt'] = {l: [float(np.percentile([x[l] for x in wb], q)) for q in (2.5, 25, 50, 75, 97.5)] for l in LANES5}
    # nearest tried mix
    dist = {}
    for a, m in MIX.items():
        dist[a] = dict(ln_l2=float(np.sqrt(sum((np.log(w[l]) - np.log(m[l])) ** 2 for l in LANES5))), tv=float(0.5 * sum(abs(w[l] - m[l]) for l in AN.LANES)),
                       maxabs=float(max(abs(w[l] - m[l]) for l in LANES5)))
    res['nearest'] = dist
    # observed + fitted objective of tried arms under this objective
    bm_out[key] = res
json.dump(dict(bm=bm_out), open(O + 'best_mix_uncertainty.json', 'w'), indent=1)

# LOO error of the objective itself (pred - observed, objective = mean over the lanes)
lo_ = []
for a in ARMS:
    e = {c: LOO[(LOO.arm == a) & (LOO.col == c)].err.iloc[0] for _, c in CORE}
    cols = [c for _, c in CORE]
    lo_.append(dict(arm=a, obj6=np.mean([e[c] for c in cols]), obj5=np.mean([e[c] for c in cols[:5]])))
LOBJ = pd.DataFrame(lo_); LOBJ.to_csv(O + 'loo_objective_by_arm.csv', index=False)
print('LOO objective err RMS: obj6 %.4f obj5 %.4f' % (np.sqrt((LOBJ.obj6 ** 2).mean()), np.sqrt((LOBJ.obj5 ** 2).mean())))
# ---------------------------------------------------------------- model-free: observed objective per arm
obs_rows = []
for a in ARMS:
    for s in SEEDS:
        i = [k for k, r in enumerate(runs) if r['arm'] == a and r['seed'] == s][0]
        v = Yc[i]
        obs_rows.append(dict(arm=a, seed=s, **{CORE[j][0]: v[j] for j in range(6)}, obj6=v.mean(), obj5=v[:5].mean()))
OBS = pd.DataFrame(obs_rows)
OBS.to_csv(O + 'observed_objective_by_run.csv', index=False)

# save a few pieces for the summary script
pd.to_pickle(dict(FIT=FIT, LS=LS, LOO=LOO, OBS=OBS, Y=Y, meta=meta, runs=runs, bm=bm_out), ARGS.state)
print('done')
