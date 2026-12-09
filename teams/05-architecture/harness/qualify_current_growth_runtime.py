"""Current native trainer recovery qualification; tiny synthetic fixtures, not quality evidence."""
import argparse,copy,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
TEAM=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(TEAM/'harness'),str(TEAM/'tests')]
import numpy as np
import torch
import train_week2 as trainer
from test_week2_model import fixture
from week2.growth_optimizer import tree_sha256, audit_optimizer, migrate_optimizer_state
from week2.model import LanguageModel
from week2.optim import build_optimizer
from week2.team7_checkpoints import write_native_checkpoint
STAGES=['dense','upcycle','depth','experts']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2)+'\n',encoding='utf8')
def artifacts():
    cfg,rows,lengths=fixture();rows=np.tile(rows,(1,8));lengths=np.ones(31,dtype=np.int16)
    return SimpleNamespace(bytes=rows,lengths=lengths,pos_dim=32,bos_id=0,pad_id=1,eos_id=30,normalize_input=False,
        encode=lambda text:[2+(ord(c)-97)%26 for c in text],identity=lambda:{'scope':'synthetic-engineering-fixture','rows_sha256':hashlib.sha256(rows.tobytes()).hexdigest()})
def config(stage,seed):
    c,_,_=fixture();c=copy.deepcopy(c);m=c['model'];m.update(ke_max_pos=32,head_mode='kas_v2',n_layer=3 if stage in ['depth','experts'] else 2,attn_pattern=['G']*(3 if stage in ['depth','experts'] else 2))
    m['moe'].update(num_experts=1 if stage=='dense' else (16 if stage=='experts' else 8),top_k=1 if stage=='dense' else 2,num_shared=0 if stage=='dense' else 1,ffn_hidden=32 if stage=='dense' else 4,route_sample_bias=stage!='dense',bias_gamma=.001)
    if stage!='dense':m['moe']['shared_ffn_hidden']=4
    c['run'].update(seed=seed,dtype='fp32',steps=8,batch_size=1,micro_batch_size=1)
    c['optim'].update(name='muon',schedule='wsd',muon_lr=.006,lr=.001,router_on_muon=True,head_sgd=False,weight_decay=0,warmup_frac=.5,decay_frac=.25,final_lr_frac=0)
    return c
def worker(a):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cfg=config(a.stage,a.seed);art=artifacts();stage=json.loads((a.root/a.stage/'stage.json').read_text())
    out=a.root/a.stage/a.label
    args=['train_week2.py','--config','synthetic.yaml','--tokenizer','synthetic.json','--byte-table','synthetic.npz','--train-data',str(a.root/'train.jsonl'),'--heldout-data',str(a.root/'heldout.jsonl'),'--eval-batch-tokens',str(a.eval_batch_tokens),'--out',str(out),'--smoke','--smoke-steps','8','--smoke-batch-size','1','--device',a.device,'--watchdog-s','0','--growth-stage',str(a.root/a.stage/'stage.json'),'--expert-load-every','1']
    if a.stage!='dense':args+=['--route-window','0:6']
    if a.mode=='template':args+=['--prepare-only']
    elif a.mode=='resume':args+=['--resume',str(a.root/a.stage/'interrupted/checkpoint.pt')]
    elif a.stage!='dense':args+=['--resume',str(a.root/a.stage/'initializer/checkpoint.pt')]
    if a.mode=='interrupt':args+=['--stop-after','4']
    original=trainer.write_native_checkpoint
    def save(state,path):
        original(state,path)
        if a.mode=='interrupt' and state['step']==4:
            dump(out/'paused.json',{'step':4,'route_window':state.get('route_window'),'checkpoint_sha256':sha(path)})
            while True:time.sleep(.05)
    with patch.object(sys,'argv',args),patch.object(trainer,'load_runtime',return_value=cfg),patch.object(trainer,'Artifacts',return_value=art),patch('week2.kas_v2.initialize_prior',return_value={'test_only':True}),patch.object(trainer,'write_native_checkpoint',side_effect=save):trainer.main()
def convert(root,stage):
    i=STAGES.index(stage);parent=root/STAGES[i-1]/'baseline';template=root/stage/'template';src=torch.load(parent/'checkpoint.pt',map_location='cpu',weights_only=False);dst=torch.load(template/'checkpoint.pt',map_location='cpu',weights_only=False);art=artifacts()
    with patch('week2.kas_v2.initialize_prior',return_value={'test_only':True}):
        sm=LanguageModel(src['growth_native']['identity']['config']['model'],art.bytes,art.lengths);tm=LanguageModel(dst['growth_native']['identity']['config']['model'],art.bytes,art.lengths)
    sm.load_state_dict(src['model'],strict=True);so=build_optimizer(sm,src['growth_native']['identity']['config']['optim']);so.load_state_dict(src['optimizer']);to=build_optimizer(tm,dst['growth_native']['identity']['config']['optim'])
    if stage=='upcycle':
        sm.spec['moe']['route_sample_bias']=True
        for block in sm.blocks:block.moe.route_sample_bias=True
        from week2.growth_dense_channels import build_dense_channel_upcycle as build,load_dense_channel_upcycle as load
        kw={'seed':9001}
    elif stage=='depth':
        from week2.growth_depth import build_depth_growth as build,load_depth_growth as load
        kw={'layer_map':[0,0,1]}
    else:
        from week2.growth_experts import build_expert_growth as build,load_expert_growth as load
        kw={'seed':9002}
    weights,receipt=build(sm,tm,**kw);load(sm,tm,weights,receipt,**kw);migration=migrate_optimizer_state(sm,tm,so,to,receipt)
    dst['model']=tm.state_dict();dst['optimizer']=to.state_dict()
    for k in ['stream','torch_rng','cuda_rng','python_rng','numpy_rng']:dst[k]=copy.deepcopy(src[k])
    lineage={'conversion_sha256':tree_sha256(receipt),'optimizer_migration':migration,'source_cumulative_tokens':sum(x.get('train/scored_tokens',0) for x in src['rows'])+src['growth_native']['lineage'].get('source_cumulative_tokens',0)}
    if 'parent_map'in receipt:lineage['parent_map']=receipt['parent_map']
    dst['growth_native']['lineage']=lineage;dst['growth_native']['optimizer_layout']=audit_optimizer(tm,to)['layout'];out=root/stage/'initializer';out.mkdir();write_native_checkpoint(dst,out/'checkpoint.pt');dump(out/'receipt.json',{'conversion':receipt,'migration':migration})
def launch(a,stage,label,mode):
    folder=a.root/stage/label; logs=a.root/'logs'; logs.mkdir(exist_ok=True); log_path=logs/(stage+'-'+label+'.txt');log=log_path.open('w',encoding='utf8');env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    cmd=[sys.executable,str(Path(__file__).resolve()),'--worker','--root',str(a.root),'--stage',stage,'--label',label,'--mode',mode,'--device',a.device,'--seed',str(a.seed),'--eval-batch-tokens',str(a.eval_batch_tokens)]
    t=time.monotonic();p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
    try:
        if mode=='interrupt':
            while not (folder/'paused.json').exists():
                if p.poll()is not None:raise RuntimeError(log_path.read_text(encoding='utf8'))
                if time.monotonic()-t>180:raise TimeoutError('Pause deadline exceeded')
                time.sleep(.05)
            p.kill();p.wait(timeout=20)
            if os.name!='nt' and p.returncode!=-9:raise RuntimeError('Expected SIGKILL')
            dump(folder/'kill-proof.json',{'returncode':p.returncode,'scope':'hard kill after committed native checkpoint at update 4; not mid-update/publication atomicity'})
        else:
            p.wait(timeout=240)
            if p.returncode:raise RuntimeError(log_path.read_text(encoding='utf8'))
    finally:
        if p.poll()is None:p.kill();p.wait()
        log.close()
    return time.monotonic()-t

def main(a):
    if a.root.exists():raise ValueError('Use a fresh output directory')
    a.root.mkdir(parents=True);dump(a.root/'runtime.json',{'torch':str(torch.__version__),'cuda':torch.version.cuda,'device':a.device,'gpu':torch.cuda.get_device_name() if a.device=='cuda' else None,'seed':a.seed,'eval_batch_tokens':a.eval_batch_tokens,'scope':'synthetic tiny native trainer; no real shard loader or quality qualification'})
    (a.root/'train.jsonl').write_text('{"text":"abcdefghijklmnop"}\n'*6,encoding='utf8');(a.root/'heldout.jsonl').write_text('{"text":"qrstuvwxyz"}\n',encoding='utf8')
    records=[]
    for stage in STAGES:
        d=a.root/stage;d.mkdir();decl={'schema_version':1,'kind':stage,'stage_id':stage}
        if stage!='dense':
            parent=a.root/STAGES[STAGES.index(stage)-1]/'baseline';decl['parent']={'checkpoint_sha256':sha(parent/'checkpoint.pt'),'manifest_sha256':sha(parent/'manifest.json')};decl['conversion']={'layer_map':[0,0,1]} if stage=='depth' else {'seed':9001 if stage=='upcycle' else 9002}
        dump(d/'stage.json',decl)
        if stage!='dense':launch(a,stage,'template','template');convert(a.root,stage)
        timing={}
        for label,mode in [('baseline','run'),('interrupted','interrupt'),('resumed','resume')]:timing[label]=launch(a,stage,label,mode)
        baseline=torch.load(d/'baseline/checkpoint.pt',map_location='cpu',weights_only=False);resumed=torch.load(d/'resumed/checkpoint.pt',map_location='cpu',weights_only=False)
        checks={k:tree_sha256(baseline[k])==tree_sha256(resumed[k]) for k in ['model','optimizer','stream','torch_rng','cuda_rng','python_rng','trace','ntp_trace','step','route_window','identity_sha256'] if k in baseline}
        norm=lambda n:(n[0],n[1].tolist(),*n[2:]);checks['numpy_rng']=tree_sha256(norm(baseline['numpy_rng']))==tree_sha256(norm(resumed['numpy_rng']))
        checks['lineage']=tree_sha256(baseline['growth_native']['lineage'])==tree_sha256(resumed['growth_native']['lineage'])
        if stage!='dense':checks['window_interrupted_inside']=json.loads((d/'interrupted/paused.json').read_text())['route_window']==[0,6]
        interrupted=torch.load(d/'interrupted/checkpoint.pt',map_location='cpu',weights_only=False)
        checks['nonzero_muon_at_interrupt']=any(torch.is_tensor(v) and bool(v.count_nonzero()) for state in interrupted['optimizer']['muon']['state'].values() for v in state.values())
        route=lambda q:[{k:r.get(k) for k in ['step','expert_load','route_sampling_active']} for r in q['rows']]
        checks['routing_trace']=tree_sha256(route(baseline))==tree_sha256(route(resumed))
        if stage!='dense':
            active=[r.get('route_sampling_active') for r in baseline['rows']]
            checks['sampled_then_ordinary']=any(active) and not bool(active[-1])
        costs={k:sum(float(r.get(k,0)) for r in baseline['rows']) for k in ['perf/step_ms','perf/optimizer_ms','perf/batch_fetch_ms']}
        costs['peak_gpu_alloc_gb']=max(float(r.get('perf/peak_gpu_alloc_gb',0)) for r in baseline['rows'])
        costs['direct_gpu_idle']='unmeasured; elapsed-minus-step time includes CPU, evaluation, startup and checkpoint overhead'
        result={'costs':costs,'fingerprints':{k:tree_sha256(baseline[k]) for k in ['model','optimizer','stream','trace','ntp_trace']},'stage':stage,'pass_all':all(checks.values()),'checks':checks,'process_elapsed_seconds':timing,'scope':'CPU/GPU engineering only; process elapsed includes startup, scoring, training and checkpoint; not measured GPU idle'};dump(d/'comparison.json',result);records.append(result);dump(a.root/'summary.json',{'pass_all':all(r['pass_all'] for r in records),'stages':records})
        if not result['pass_all']:raise ValueError(result)
        print(stage,'PASS',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--seed',type=int,default=1234);p.add_argument('--eval-batch-tokens',type=int,required=True,help='token budget for train_week2 held-out scoring (no default)');p.add_argument('--worker',action='store_true');p.add_argument('--stage',choices=STAGES);p.add_argument('--label');p.add_argument('--mode');a=p.parse_args();
    if a.eval_batch_tokens < 1: p.error('--eval-batch-tokens must be at least 1; there is no default')
    worker(a) if a.worker else main(a)
