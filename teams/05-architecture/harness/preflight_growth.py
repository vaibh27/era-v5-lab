"""Bounded native GPU/CPU engineering probe, never a scientific training launch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import uuid

import yaml

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['fixture','tokenizer','byte-table','out']:
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--shape',choices=['tiny','experiment'],default='experiment')
    parser.add_argument('--steps',type=int,default=4)
    parser.add_argument('--batch-size',type=int,default=1)
    parser.add_argument('--seed',type=int,default=1234)
    parser.add_argument('--heldout',type=Path,help='Explicit short validation fixture for a prepared real training pool')
    parser.add_argument('--eval-batch-tokens',type=int,required=True,
                        help='token budget for train_week2 held-out scoring (no default)')
    parser.add_argument('--attention',choices=['eager','sdpa'],default='eager')
    parser.add_argument('--parent',type=Path,help='Native preflight parent checkpoint directory')
    parser.add_argument('--transition',choices=['upcycle','depth','experts'])
    args=parser.parse_args()
    if args.eval_batch_tokens < 1:
        parser.error('--eval-batch-tokens must be at least 1; there is no default')
    if not 2<=args.steps<=20 or args.batch_size<=0:parser.error('Preflight requires 2-20 steps and a positive batch size')
    if bool(args.parent)!=bool(args.transition):parser.error('Parent and transition must be supplied together')
    if args.out.exists() and any(args.out.iterdir()):parser.error('Use a fresh output directory')
    args.out.mkdir(parents=True,exist_ok=True)
    args.out=args.out.resolve();args.fixture=args.fixture.resolve()
    declaration=json.loads((args.fixture/'train.shard-windows.json').read_text(encoding='utf8'))
    if declaration.get('purpose') not in {'engineering_preflight_only','scientific_training'}:parser.error('Unknown training input purpose')
    team=Path(__file__).resolve().parents[1];repo=team.parents[1]
    arm_dir=team/'configs/arms'/('preflight-'+uuid.uuid4().hex[:8]);arm_dir.mkdir()
    arm=arm_dir/'dense.yaml'
    tiny=args.shape=='tiny';width,layers,heads,kv,hidden=(16,2,4,2,32) if tiny else (768,8,12,4,1536)
    experts,top_k=1,1
    conversion={}
    if args.parent:
        args.parent=args.parent.resolve()
        parent_manifest=json.loads((args.parent/'manifest.json').read_text(encoding='utf8'))
        source=parent_manifest['config']['model']
        if parent_manifest['config']['run']['seed']!=args.seed:parser.error('Retain the parent lineage seed')
        width,layers,heads,kv=source['n_embd'],source['n_layer'],source['n_head'],source['n_kv_head']
        hidden,experts,top_k=source['moe']['ffn_hidden'],source['moe']['num_experts'],source['moe']['top_k']
        if args.transition=='upcycle':
            if experts!=1 or hidden%8:parser.error('Upcycle preflight needs a dense source divisible into eight experts')
            experts,hidden,top_k=8,hidden//8,2
            conversion=dict(seed=100000+args.seed,perturbation_rms=0.001,router_std=0.01)
        elif args.transition=='depth':
            conversion=dict(layer_map=list(range(layers))+[layers-1]);layers+=1
        else:
            experts*=2;conversion=dict(seed=200000+args.seed,perturbation_rms=0.001)
    arm.write_text(yaml.safe_dump(dict(inherit='../dryrun2.yaml',
        intended=dict(arm='growth-dense-preflight',instructor_expert_ffn=hidden,comparison_final=False),
        model=dict(n_embd=width,n_layer=layers,n_head=heads,n_kv_head=kv,block_size=declaration['seq_len'],
            attn_pattern=['G']*layers,attn_impl=args.attention,moe=dict(num_experts=experts,top_k=top_k,num_shared=0,ffn_hidden=hidden)),
        optim=dict(warmup_frac=0.25,decay_frac=0.25),
        run=dict(batch_size=args.batch_size,max_time_min=5,tst=False)),sort_keys=False),encoding='utf8')
    stage=args.out/'dense-stage.json'
    stage_spec=dict(schema_version=1,stage_id=(args.transition or 'dense')+'-preflight',kind=args.transition or 'dense')
    if args.parent:
        stage_spec.update(parent={key:hashlib.sha256((args.parent/name).read_bytes()).hexdigest()
            for key,name in [('checkpoint_sha256','checkpoint.pt'),('manifest_sha256','manifest.json')]},conversion=conversion)
    stage.write_text(json.dumps(stage_spec,indent=2)+'\n',encoding='utf8')
    command=[sys.executable,str(team/'harness/train_week2.py'),'--config',str(arm),
        '--tokenizer',str(args.tokenizer.resolve()),'--byte-table',str(args.byte_table.resolve()),
        '--train-data',str(args.fixture/'train.shard-windows.json'),'--heldout-data',str(args.heldout.resolve() if args.heldout else args.fixture/'validation.jsonl'),
        '--eval-batch-tokens',str(args.eval_batch_tokens),
        '--out',str(args.out/'native'),'--tokenizer-release','frozen-p1536','--device',args.device,
        '--smoke','--smoke-steps',str(args.steps),'--smoke-batch-size',str(args.batch_size),
        '--growth-stage',str(stage),'--seed',str(args.seed),
        '--expert-load-every','1']
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             CUBLAS_WORKSPACE_CONFIG=':4096:8')
    env.pop('G5_DOCUMENT_CACHE_DIR',None)
    started=time.perf_counter()
    commands=[]
    if args.parent:
        template_command=list(command)
        template_command[template_command.index('--out')+1]=str(args.out/'template')
        template_command+=['--prepare-only']
        convert_command=[sys.executable,str(team/'harness/prepare_growth_stage.py'),'--parent',str(args.parent),
            '--template',str(args.out/'template'),'--out',str(args.out/'converted'),
            '--tokenizer',str(args.tokenizer.resolve()),'--byte-table',str(args.byte_table.resolve())]
        for index,prepare in enumerate([template_command,convert_command]):
            commands.append(prepare)
            with (args.out/f'prepare-{index}.log').open('w',encoding='utf8') as log:
                result=subprocess.run(prepare,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=120)
            if result.returncode:raise RuntimeError(f'Preparation failed: see {args.out / ("prepare-"+str(index)+".log")}')
        command+=['--resume',str(args.out/'converted/checkpoint.pt')]
    commands.append(command)
    (args.out/'command.json').write_text(json.dumps(command,indent=2)+'\n',encoding='utf8')
    (args.out/'commands.json').write_text(json.dumps(commands,indent=2)+'\n',encoding='utf8')
    try:
        with (args.out/'native.log').open('w',encoding='utf8') as log:
            result=subprocess.run(command,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=300)
    except subprocess.TimeoutExpired:
        raise RuntimeError('Preflight exceeded the 300-second bound; see native.log')
    if result.returncode:raise RuntimeError(f'Native preflight failed (exit {result.returncode}); see {args.out / "native.log"}')
    manifest=json.loads((args.out/'native/manifest.json').read_text(encoding='utf8'))
    rows=[json.loads(line) for line in (args.out/'native/metrics.jsonl').read_text(encoding='utf8').splitlines()]
    steps=[row for row in rows if row['step']>0]
    if len(steps)!=args.steps:raise ValueError('Preflight did not complete every requested update')
    import torch
    checkpoint=torch.load(args.out/'native/checkpoint.pt',map_location='cpu',weights_only=False)
    report=dict(status='PASS_ENGINEERING_ONLY',eligible_for_quality_comparison=False,shape=args.shape,stage=stage_spec['kind'],
        parameters=manifest['parameters'],device=args.device,sequence_length=declaration['seq_len'],
        batch_size=args.batch_size,micro_batch_size=manifest['config']['run']['micro_batch_size'],
        steps=len(steps),elapsed_seconds=round(time.perf_counter()-started,3),
        computation_dtype=manifest['config']['run']['dtype'],
        stored_expert_weight_dtype=str(checkpoint['model']['blocks.0.moe.experts.0.gate.weight'].dtype),
        boundary_policy=declaration['boundary_policy'],
        eos_targets_seen=sum(r['train/eos_targets'] for r in steps),
        content_tokens_seen=sum(r['train/content_tokens'] for r in steps),
        scored_tokens_including_eos=sum(r['train/scored_tokens'] for r in steps),
        median_warm_step_ms=statistics.median(r['perf/step_ms'] for r in steps[1:]),
        median_warm_useful_tokens_per_second=statistics.median(r['perf/useful_tokens_per_second'] for r in steps[1:]),
        median_optimizer_fraction=statistics.median(r['perf/optimizer_fraction'] for r in steps[1:]),
        peak_gpu_allocated_GiB=max(r['perf/peak_gpu_alloc_gb'] for r in steps),
        final_validation_subset_bpb=steps[-1]['val/bpb'],
        limitations=['Four/short-step engineering measurement; not steady-state throughput or a trained dense source.',
                    'Validation is a short whole-document subset, not the complete official evaluation.',
                    'Selected scientific pool still needs approved full-set v2 clearance; any v3/MATH audit is supplementary and explicitly pinned.',
                    'Native file checkpoints used; Team7 lazy-state DCP compatibility remains separate.'])
    if args.device=='cuda':
        report['gpu']=torch.cuda.get_device_name(0)
        report['compute_capability']=list(torch.cuda.get_device_capability(0))
    (args.out/'preflight.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
