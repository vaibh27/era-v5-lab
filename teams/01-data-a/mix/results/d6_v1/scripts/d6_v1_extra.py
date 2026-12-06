"""Part 3: seed fixed-effect refit (sensitivity), paired-noise SEs for lane deltas, Indic w* uncertainty with seed FE."""
import sys, json, argparse, tempfile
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

ARGS=_args(need_weights=True, need_state=True)
O=str(Path(ARGS.analysis))+'/'
W=str(Path(ARGS.weights_dir))+'/'
st=pd.read_pickle(ARGS.state); Y,meta,FIT,runs=st['Y'],st['meta'],st['FIT'],st['runs']
L5=['english','code','code-adjacent','math','science']
ARMS=['B0','Cup','Mup','Sup','Aup','Eup','Cdn','E30C42']; NB=ARMS[1:]
X=np.array([[1]+[np.log(r['w'][l]) for l in L5] for r in runs]); sd=(meta.seed.values==1235).astype(float)
XS=np.column_stack([X,sd])
bm=json.load(open(O+'best_mix_uncertainty.json'))['bm']
W0={l:float(v) for l,v in yaml.safe_load(open(W+'B0.yaml'))['lanes'].items()}
main_t=['h1:en','h1:code','h1:math','h1:sci','h1:indic_mean','h2:code-adjacent','h2:english','h2:code','h2:math','h2:science','h2:indic','h1:bn']
rows=[]
for c in main_t:
    y=Y[c].values
    b=np.linalg.lstsq(XS,y,rcond=None)[0]; r=y-XS@b; dof=len(y)-XS.shape[1]; s2=r@r/dof; cov=s2*np.linalg.inv(XS.T@XS)
    b0=np.linalg.lstsq(X,y,rcond=None)[0]; r0=y-X@b0; s0=np.sqrt(r0@r0/(len(y)-6))
    # pure error with seed FE: residual after seed+arm effects (arm x seed additive) -> df = 16-8-1=7
    A=np.column_stack([ (meta.arm.values==a).astype(float) for a in ARMS]+[sd]); ba=np.linalg.lstsq(A,y,rcond=None)[0]; ra=y-A@ba; spe=np.sqrt(ra@ra/(len(y)-A.shape[1]))
    ssres=r@r; ssp=ra@ra; dfl=len(ARMS)-6 ; dfp=len(y)-A.shape[1]
    F=((ssres-ssp)/dfl)/(ssp/dfp) if dfp>0 else np.nan; p=stats.f.sf(F,dfl,dfp)
    # delta from the best-mix change for this target
    out=dict(target=c,sd_noFE=s0,sd_FE=np.sqrt(s2),seed_effect=b[-1],seed_effect_se=np.sqrt(cov[-1,-1]),pure_FE=spe,F_FE=F,p_FE=p)
    for k,l in enumerate(L5): out['b_'+l]=b[k+1]; out['se_'+l]=np.sqrt(cov[k+1,k+1])
    for key in ['default_main','noindic_main']:
        w=bm[key]['weights']; dx=np.array([np.log(w[l]/W0[l]) for l in L5]); out['dpred_'+key]=float(b[1:6]@dx); out['dpred_se_'+key]=float(np.sqrt(dx@cov[1:6,1:6]@dx))
    rows.append(out)
E_=pd.DataFrame(rows); E_.to_csv(O+'fit_seed_fixed_effect.csv',index=False)
pd.set_option('display.width',250)
print(E_[['target','sd_noFE','sd_FE','seed_effect','seed_effect_se','pure_FE','F_FE','p_FE']].round(4).to_string())
print(E_[['target','dpred_default_main','dpred_se_default_main','dpred_noindic_main','dpred_se_noindic_main']].round(4).to_string())
# paired-noise SE of a 2-seed mean delta, per target; and t per arm
def v(a,s,c): return float(Y[c][(meta.arm==a)&(meta.seed==s)].iloc[0])
print()
rows=[]
for c in ['h1:en','h1:code','h1:math','h1:sci','h1:indic_mean','h2:english','h2:code','h2:code-adjacent','h2:math','h2:science','h2:indic']:
    d1=np.array([v(a,1234,c)-v('B0',1234,c) for a in NB]); d2=np.array([v(a,1235,c)-v('B0',1235,c) for a in NB])
    se=np.sqrt(np.mean((d1-d2)**2/2)/2); dm=(d1+d2)/2
    rows.append(dict(target=c,se_paired_mean_delta=se,**{a:f'{x:+.4f} (t {x/se:+.1f})' for a,x in zip(NB,dm)}))
P=pd.DataFrame(rows); P.to_csv(O+'paired_noise_by_target.csv',index=False); print(P.to_string())
