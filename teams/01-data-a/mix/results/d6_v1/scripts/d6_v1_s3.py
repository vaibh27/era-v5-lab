"""Part 4: the best mixes (MAIN / EXTRAPOLATED, with and without Indic) with parameter-bootstrap intervals, as a markdown table (parts/s3_bestmix.md)."""
import json, sys, os, yaml, argparse, tempfile, pandas as pd
from pathlib import Path
sys.dont_write_bytecode=True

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

ARGS=_args(need_weights=True)
O=str(Path(ARGS.analysis))+'/'
W=str(Path(ARGS.weights_dir))+'/'
os.makedirs(O+'parts',exist_ok=True)
bm=json.load(open(O+'best_mix_uncertainty.json'))['bm']
LS=pd.read_csv(O+'loo_summary.csv').set_index('col')
L=['english','code','code-adjacent','math','science','indic']
mix=lambda a:{l:float(v) for l,v in yaml.safe_load(open(W+a+'.yaml'))['lanes'].items()}
rows=[('B0',mix('B0')),('Aup (nearest tried)',mix('Aup'))]
names={'default_main':'(a) default objective, MAIN','default_extrap':'(a) default objective, EXTRAPOLATED','noindic_main':'(b) no-Indic objective, MAIN','noindic_extrap':'(b) no-Indic objective, EXTRAPOLATED'}
for k in names: rows.append((names[k],bm[k]['weights']))
t=['| mix | '+' | '.join(L)+' |','|---|'+'---:|'*6]
for n,w in rows: t.append(f'| {n} | '+' | '.join(f'{w[l]:.3f}' for l in L)+' |')
s=['**Weights**\n','\n'.join(t),'']
colmap={'english':'h1:en','code':'h1:code','math':'h1:math','science':'h1:sci','code-adjacent':'h2:code-adjacent','indic':'h1:indic_mean'}
for k in ['noindic_main','default_main','noindic_extrap','default_extrap']:
    v=bm[k]; j=v['joint']; n=5 if k.startswith('noindic') else 6
    t=['| lane | predicted change vs B0 (bpb) | 95% interval | P(change < 0) | share of objective change | LOO RMS of this lane |','|---|---:|---|---:|---:|---:|']
    for l in L:
        d=j['lanes'][l]; inobj=(l!='indic') or n==6
        t.append(f'| {l}{"" if inobj else " (not in objective)"} | {d["pt"]:+.4f} | [{d["lo"]:+.4f}, {d["hi"]:+.4f}] | {d["p_neg"]:.3f} | {(d["pt"]/n if inobj else float("nan")):+.4f} | {LS.loc[colmap[l]].loo_rms:.4f} |')
    o=j['obj']; ind=v['indep']['obj']
    t.append(f'| **objective (mean of {n} lanes)** | **{o["pt"]:+.4f}** | [{o["lo"]:+.4f}, {o["hi"]:+.4f}] | {o["p_neg"]:.4f} | | |')
    s.append(f'**{names[k]}**: weights '+', '.join(f'{l} {v["weights"][l]:.3f}' for l in L)+f'. Outside the tried range: {v["outside_tried"] or "none"}. Independent-per-target draws give the objective interval [{ind["lo"]:+.4f}, {ind["hi"]:+.4f}].\n\n'+'\n'.join(t)+'\n')
    ra=v['reopt']; s.append('Re-optimised w* over 2,000 parameter draws (2.5 / 25 / 50 / 75 / 97.5 percentile): '+'; '.join(f'{l} '+'/'.join(f'{x:.3f}' for x in ra[l]) for l in ['english','code','code-adjacent','math','science'])+'\n')
    nr=sorted(v['nearest'].items(),key=lambda kv:kv[1]['ln_l2'])[:3]
    s.append('Nearest tried mixes (L2 distance of ln-weights over the 5 free lanes / total-variation distance incl. Indic / largest single-lane weight gap): '+'; '.join(f'{a} {d["ln_l2"]:.2f} / {d["tv"]:.3f} / {d["maxabs"]:.3f}' for a,d in nr)+'\n')
open(O+'parts/s3_bestmix.md','w').write('\n'.join(s))
print('\n'.join(s))
