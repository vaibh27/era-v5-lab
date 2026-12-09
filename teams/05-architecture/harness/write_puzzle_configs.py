"""Write matched A-D native trainer configurations and commands; never launches jobs."""
import argparse,copy,json,hashlib,sys
from pathlib import Path
import yaml
from week2.growth_arm_import import read_arm
from week2.growth_optimizer import tree_sha256
from week2.config import load_runtime,validate

TEAM=Path(__file__).resolve().parents[1]
REPO=TEAM.parents[1]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_once(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.read_text(encoding='utf8')!=value:raise ValueError('Refusing to overwrite a different frozen config: '+str(path))
    path.write_text(value,encoding='utf8')
def compile_commands(prepared,source_manifest,data_root,run_root,*,eval_batch_tokens,eval_points=4,mixture_config=None,leak_check=None,qualification=False):
    if mixture_config is not None and (leak_check is None or not Path(leak_check).is_file()):
        raise ValueError('Packed growth commands require --leak-check: Data A leak_summary.json')
    if mixture_config is None and leak_check is not None:
        raise ValueError('--leak-check applies only to packed mixture commands')
    if mixture_config is not None:
        from importlib.util import find_spec
        if find_spec('week2.mixture_source') is None:
            raise ValueError('Packed growth commands require upstream loader/trainer wiring PR #1006; no competing adapter is bundled')
    prepared,source_manifest,data_root,run_root=map(lambda x:Path(x).resolve(),[prepared,source_manifest,data_root,run_root])
    if type(eval_points) is not int or not 1<=eval_points<=8:raise ValueError('Evaluation points must be1..8')
    descriptors={arm:read_arm(prepared/(arm+'.json')) for arm in 'ABCD' if (prepared/(arm+'.json')).exists()}
    if not descriptors:raise ValueError('No prepared arms')
    seeds={d['seed'] for d in descriptors.values()}
    if len(seeds)!=1:raise ValueError('Arm seeds differ')
    seed=next(iter(seeds));manifest=json.loads(source_manifest.read_text(encoding='utf8'));source_hash=sha(source_manifest)
    if any(d['lineage']['source_manifest_sha256']!=source_hash for d in descriptors.values()):raise ValueError('Source manifest differs')
    budget=next(iter(descriptors.values()))['budget'];source_cfg=manifest['config'];train=data_root/'data/train/train.shard-windows.json'
    if not manifest['train_sha256'].startswith('mixture:') and sha(train)!=manifest['train_sha256']:raise ValueError('Training pool differs from source')
    if any(d['budget']!=budget for d in descriptors.values()):raise ValueError('Arms must have identical exposure')
    if any(d['budget']['steps']<=d['lineage']['route_window'][1] for d in descriptors.values()):raise ValueError('Need exposure after protection ends')
    packed=budget.get('sampler_kind')=='g6-mixture'
    if packed != (mixture_config is not None):raise ValueError('Packed descriptor requires exactly its mixture config')
    if packed:
        mixture_config=Path(mixture_config).resolve();leak_check=Path(leak_check).resolve()
        for d in descriptors.values():
            expected=d['lineage']['mixture_pin'].get('leak_check_sha256')
            if expected is not None and sha(leak_check)!=expected:raise ValueError('Leak-check receipt differs from frozen preparation')
        if any(d['lineage']['mixture_pin']['config_file_sha256']!=sha(mixture_config) for d in descriptors.values()):raise ValueError('Mixture config file differs from frozen preparation')
    namespace=f'puzzle-s{seed}-'+tree_sha256({a:d['seal'] for a,d in descriptors.items()})[:12]+('-qual' if qualification else '')
    runtime=TEAM/'configs'/('runtime-'+namespace+'.yaml')
    rt=yaml.safe_load((TEAM/'configs/runtime.yaml').read_text(encoding='utf8'))
    rt['run'].update(micro_batch_size=source_cfg['run']['micro_batch_size'],eval_every_steps=max(1,budget['steps']//eval_points))
    write_once(runtime,yaml.safe_dump(rt,sort_keys=False));jobs=[]
    for arm,d in descriptors.items():
        initializer=(prepared/d['initializer']['path']).resolve()
        if not initializer.is_relative_to(prepared) or not initializer.is_file() or sha(initializer)!=d['initializer']['sha256']:raise ValueError('Initializer path/hash differs')
        model=d['lineage']['expert_receipt']['target_spec']
        optim=copy.deepcopy(source_cfg['optim']);optim.update(schedule='wsd',warmup_frac=.25 if qualification else d['lineage'].get('lr_warmup_frac',.05),decay_frac=.25 if qualification else .1,final_lr_frac=0.)
        run={k:copy.deepcopy(v) for k,v in source_cfg['run'].items() if k not in ['micro_batch_size','eval_every_steps','flush_every_steps']}
        run.update(steps=budget['steps'],max_time_min=540,dtype='fp32',pack=packed,tst=False)
        config=TEAM/'configs/arms'/namespace/(arm+'.yaml')
        leaf=dict(inherit='../dryrun2.yaml',intended=dict(arm='puzzle-'+arm,comparison_final=False,instructor_expert_ffn=model['moe']['ffn_hidden']),model=model,optim=optim,run=run)
        write_once(config,yaml.safe_dump(leaf,sort_keys=False))
        resolved=load_runtime(config,runtime);errors=validate(resolved, external_route_window=d['lineage']['route_window'][1]>d['lineage']['route_window'][0])
        if errors or resolved['model']!=model:raise ValueError('Resolved arm differs: '+str(errors))
        directory=run_root/f'{arm}-s{seed}';stage=directory/'stage.json'
        write_once(stage,json.dumps(dict(schema_version=1,kind=d['lineage'].get('stage_kind','experts'),stage_id=f'puzzle-{arm}-s{seed}',parent={'checkpoint_sha256':d['lineage']['source_checkpoint_sha256'],'manifest_sha256':source_hash},conversion=d['lineage'].get('stage_conversion',{'seed':d['lineage']['expert_receipt'].get('policy',{}).get('seed',0)})),indent=2))
        command=[sys.executable,str(TEAM/'harness/train_week2.py'),'--config',str(config),'--runtime',str(runtime),'--seed',str(seed),'--device','cuda','--smoke','--smoke-steps',str(budget['steps']),'--growth-stage',str(stage),'--puzzle-arm',str(prepared/(arm+'.json')),'--out',str(directory/'attempts/0001'),'--run-id',f'puzzle-{arm}-s{seed}','--checkpoint-store',str(directory/'store'),'--local-retain','2','--reserve-gib','3','--checkpoint-interval-s','300','--expert-load-every','25','--eval-batch-tokens',str(eval_batch_tokens),'--route-window',f"{d['lineage']['route_window'][0]}:{d['lineage']['route_window'][1]-d['lineage']['route_window'][0]}"]
        for flag,path in [('mixture-config' if packed else 'train-data',mixture_config if packed else train),('tokenizer',data_root/'artifacts/tokenizer_latest.json'),('byte-table',data_root/'artifacts/raw_table_P32.npz'),('heldout-data',data_root/'data/heldout/heldout_v1.jsonl'),('heldout-sources',data_root/'data/heldout/heldout_v1_sources.jsonl'),('heldout-sha256',data_root/'data/heldout/heldout_v1.sha256'),('heldout-report',data_root/'data/heldout/provenance.json')]:
            if not path.is_file():raise ValueError('Missing pinned input: '+str(path))
            command+=['--'+flag,str(path)]
        if packed:command+=['--leak-check',str(leak_check)]
        command+=['--tokenizer-release','frozen-p1536']
        if d['lineage']['family_distinct']:command+=['--family-distinct']
        fresh=command+['--puzzle-initial',str(initializer)]
        resume=[str(directory/'attempts/0002') if item==str(directory/'attempts/0001') else item for item in command]+['--resume-committed']
        jobs.append(dict(arm=arm,seed=seed,model=model,parameter_count=d['parameter_count'],targets=budget['loss_targets'],initial_command=fresh,resume_command=resume,config=str(config),runtime=str(runtime),environment={'PYTHONPATH':str(REPO/'teams/07-infrastructure'),'CUDA_VISIBLE_DEVICES':'one assigned GPU per seed','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8'}))
    result=dict(schema='g5-puzzle-jobs/1',status='COMMANDS_PREPARED_NOT_LAUNCHED',seed=seed,jobs=jobs,GPU_qualification_required=True,overnight_launch_enabled=False,leak_check_sha256=sha(leak_check) if packed else None,source_manifest_sha256=source_hash,preparation=str(prepared),notes=['Run arms sequentially per GPU; one seed on each free GPU','Final native snapshots and checkpoint stores coexist; finish storage consolidation before unattended launch','This compiler does not change the fixed budget or run any training'])
    run_root.mkdir(parents=True,exist_ok=True);write_once(run_root/'commands.json',json.dumps(result,indent=2));return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['prepared','source-manifest','data-root','run-root']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--qualification',action='store_true');p.add_argument('--mixture-config',type=Path);p.add_argument('--leak-check',type=Path);p.add_argument('--eval-points',type=int,default=4)
    p.add_argument('--eval-batch-tokens',type=int,required=True,help='token budget for train_week2 held-out scoring (no default)');a=p.parse_args()
    if a.eval_batch_tokens < 1: p.error('--eval-batch-tokens must be at least 1; there is no default')
    result=compile_commands(a.prepared,a.source_manifest,a.data_root,a.run_root,eval_batch_tokens=a.eval_batch_tokens,eval_points=a.eval_points,mixture_config=a.mixture_config,leak_check=a.leak_check,qualification=a.qualification);print(json.dumps({'seed':result['seed'],'arms':[j['arm'] for j in result['jobs']],'launched':False}))
if __name__=='__main__':main()
