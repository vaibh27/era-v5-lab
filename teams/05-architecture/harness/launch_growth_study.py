"""Freeze, inspect and execute a reproducible native G5 growth-stage DAG.

Engineering studies are bounded. Scientific studies retain their full data,
evaluation, optimizer and Team7 checkpoint gates; no silent smoke fallback.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from week2.growth_study import (StudyError,freeze,load_frozen,read_json,sha_file,
                               stage_record,write_json,seal)

TEAM=Path(__file__).resolve().parents[1]
REPO=TEAM.parents[1]

@contextmanager
def run_lock(root):
    path=root/'launch.lock'
    with path.open('a+b') as stream:
        if path.stat().st_size==0:stream.write(b'0');stream.flush()
        stream.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as error:raise StudyError('Another launcher owns this run directory') from error
        try:yield
        finally:
            stream.seek(0)
            if os.name=='nt':msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(stream.fileno(),fcntl.LOCK_UN)

def completion(root,manifest,stage):
    path=root/stage['key']/'completed.json'
    if not path.exists():return None
    receipt=read_json(path)
    if (receipt.get('study_sha256')!=manifest['sha256'] or receipt.get('stage_key')!=stage['key']
            or receipt.get('seal')!=seal({k:v for k,v in receipt.items() if k!='seal'})):
        raise StudyError('Completed-stage receipt changed: '+stage['key'])
    for pin in receipt['files'].values():
        if sha_file(pin['path'])!=pin['sha256']:raise StudyError('Completed-stage output changed: '+pin['path'])
    if stage['parent']:
        parent=stage_record(manifest,stage['parent'])
        if completion(root,manifest,parent) is None:raise StudyError('Completed stage has no completed parent')
        if sha_file(root/parent['key']/'completed.json')!=receipt['parent_receipt_sha256']:
            raise StudyError('Completed stage no longer matches its parent')
    return receipt

def command_for(manifest_path,manifest,stage,stage_json,out,device,eval_batch_tokens):
    p=manifest['payload'];inputs=p['inputs']
    command=[sys.executable,str(Path(p['repo'])/'teams/05-architecture/harness/train_week2.py'),
        '--config',stage['arm']['path'],'--runtime',p['runtime']['path'],
        '--growth-study',str(manifest_path),'--growth-key',stage['key'],
        '--growth-stage',str(stage_json),'--seed',str(stage['seed']),
        '--device',device,'--out',str(out),'--expert-load-every','25']
    for role,flag in [('train','train-data'),('heldout','heldout-data'),('tokenizer','tokenizer'),
                      ('byte_table','byte-table'),('heldout_sources','heldout-sources'),
                      ('heldout_checksums','heldout-sha256'),('heldout_report','heldout-report')]:
        if role in inputs:command+=['--'+flag,inputs[role]['path']]
    command+=['--eval-batch-tokens',str(eval_batch_tokens),'--tokenizer-release','frozen-p1536']
    if p['mode']=='engineering':command+=['--smoke','--smoke-steps',str(stage['budget']['steps'])]
    return command

def execute(manifest_path,root,*,device='cpu',limit=None,stop_after=None,only=None,eval_batch_tokens=None):
    manifest_path=Path(manifest_path).resolve();manifest=load_frozen(manifest_path);p=manifest['payload']
    if Path(p['repo']).resolve()!=REPO:raise StudyError('Run the launcher from the frozen study checkout')
    if p['mode']=='scientific':
        if p['launch_blockers']:raise StudyError('Scientific launch blocked: '+'; '.join(p['launch_blockers']))
        if device!='cuda':raise StudyError('Scientific runs require CUDA bf16')
        # A controlled interruption preserves the frozen total budget and is
        # resumable; it never makes the partial run quality-eligible.
    if stop_after is not None and (type(stop_after) is not int or stop_after<1):raise StudyError('Positive stop-after required')
    if limit is not None and limit<1:raise StudyError('Stage limit must be positive')
    if only and set(only)-{s['key'] for s in p['stages']}:raise StudyError('Requested stage is not in this study')
    if eval_batch_tokens is None or eval_batch_tokens < 1:
        raise StudyError('--eval-batch-tokens is required and must be at least 1; there is no default')
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    with run_lock(root):
        identity=root/'study.json'
        if identity.exists() and read_json(identity).get('sha256')!=manifest['sha256']:
            raise StudyError('Run directory belongs to another frozen study')
        if not identity.exists():write_json(identity,manifest)
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
        team7=str(REPO/'teams/07-infrastructure')
        env['PYTHONPATH']=team7+os.pathsep+env.get('PYTHONPATH','')
        env['V5_RUNS_DIR']=str(root/'exit-notes')
        executed=skipped=0
        for stage in p['stages']:
            if only and stage['key'] not in only:continue
            done=completion(root,manifest,stage)
            if done is not None:
                skipped+=1
                print(json.dumps(dict(stage=stage['key'],action='verified_skip')),flush=True)
                continue
            if limit is not None and executed>=limit:break
            folder=root/stage['key'];folder.mkdir(exist_ok=True)
            parent_receipt=completion(root,manifest,stage_record(manifest,stage['parent'])) if stage['parent'] else None
            if stage['parent'] and parent_receipt is None:raise StudyError('Parent is not complete: '+stage['parent'])
            declaration=dict(schema_version=1,stage_id=stage['key'],kind=stage['kind'])
            if parent_receipt:
                declaration['parent']={key:parent_receipt['files'][name]['sha256']
                    for key,name in [('checkpoint_sha256','checkpoint'),('manifest_sha256','manifest')]}
                declaration['conversion']=stage['conversion']
            stage_json=folder/'stage.json'
            if stage_json.exists() and read_json(stage_json)!=declaration:raise StudyError('Growth declaration changed')
            if not stage_json.exists():write_json(stage_json,declaration)
            commands_path=folder/'commands.json'
            commands=read_json(commands_path) if commands_path.exists() else []
            def invoke(command,name):
                commands.append(command);write_json(commands_path,commands)
                log=folder/(name+'.log')
                with log.open('w',encoding='utf8') as stream:
                    result=subprocess.run(command,cwd=REPO,env=env,stdout=stream,stderr=subprocess.STDOUT,
                        timeout=int(p['protocol'].get('max_process_seconds',86400)))
                if result.returncode not in [0,75]:raise StudyError(f'{stage["key"]} failed ({result.returncode}); see {log}')
                return result.returncode
            initial=None
            store=folder/'committed'
            run_id=p['study_id']+'-'+stage['key']
            committed=store/run_id/'latest.json'
            if parent_receipt and not committed.exists():
                prepared=folder/'converted';ready=prepared/'conversion-complete.json'
                if ready.exists():
                    proof=read_json(ready)
                    if (sha_file(prepared/'checkpoint.pt')!=proof['checkpoint_sha256']
                            or sha_file(prepared/'conversion.json')!=proof['conversion_sha256']):
                        raise StudyError('Prepared growth checkpoint changed')
                else:
                    template=folder/'template'
                    if not (template/'checkpoint.pt').exists():
                        cmd=command_for(manifest_path,manifest,stage,stage_json,template,device,eval_batch_tokens)+['--prepare-only']
                        invoke(cmd,'template')
                    parent_dir=Path(parent_receipt['files']['checkpoint']['path']).parent
                    invoke([sys.executable,str(TEAM/'harness/prepare_growth_stage.py'),
                        '--parent',str(parent_dir),'--template',str(template),'--out',str(prepared),
                        '--tokenizer',p['inputs']['tokenizer']['path'],'--byte-table',p['inputs']['byte_table']['path']],'conversion')
                initial=prepared/'checkpoint.pt'
            attempts=folder/'attempts';attempts.mkdir(exist_ok=True)
            previous=sorted(x for x in attempts.iterdir() if x.is_dir())
            attempt=attempts/f'{len(previous)+1:04d}'
            command=command_for(manifest_path,manifest,stage,stage_json,attempt,device,eval_batch_tokens)
            if p['mode']=='scientific':
                command+=['--checkpoint-store',str(store),'--run-id',run_id,
                          '--checkpoint-interval-s',str(p['protocol'].get('checkpoint_interval_seconds',300))]
                if committed.exists():command+=['--resume-committed']
                else:
                    command+=['--checkpoint-at-start']
                    if initial is not None:command+=['--growth-initial',str(initial)]
            else:
                candidates=[d/'checkpoint.pt' for d in previous if (d/'checkpoint.pt').exists()]
                if candidates:command+=['--resume',str(candidates[-1])]
                elif initial is not None:command+=['--resume',str(initial)]
            if stop_after is not None:command+=['--stop-after',str(stop_after)]
            returncode=invoke(command,'attempt-'+attempt.name)
            executed+=1
            summary_path=attempt/'summary.json'
            if returncode or not summary_path.exists():
                write_json(folder/'progress.json',dict(status='INTERRUPTED',attempt=str(attempt),returncode=returncode))
                return dict(status='INTERRUPTED',stage=stage['key'],executed=executed,skipped=skipped)
            summary=read_json(summary_path)
            if summary['steps']!=stage['budget']['steps']:
                write_json(folder/'progress.json',dict(status='INCOMPLETE',attempt=str(attempt),steps=summary['steps']))
                return dict(status='INCOMPLETE',stage=stage['key'],executed=executed,skipped=skipped)
            output_manifest=read_json(attempt/'manifest.json')
            if output_manifest.get('growth_study_sha256')!=manifest['sha256'] or output_manifest.get('growth_study_key')!=stage['key']:
                raise StudyError('Output is not bound to this frozen stage')
            rows=[json.loads(line) for line in (attempt/'metrics.jsonl').read_text(encoding='utf8').splitlines()]
            trained=[r for r in rows if r['step']>0]
            actual=sum(r['train/scored_tokens'] for r in trained)
            if actual!=stage['budget']['loss_targets']:raise StudyError('Actual token exposure differs from frozen budget')
            receipt=dict(study_sha256=manifest['sha256'],stage_key=stage['key'],steps=summary['steps'],
                loss_targets=actual,content_targets=sum(r.get('train/content_tokens',r['train/scored_tokens']) for r in trained),
                eos_targets=sum(r.get('train/eos_targets',0) for r in trained),
                cumulative_loss_targets=stage['cumulative_loss_targets'],
                parent_receipt_sha256=sha_file(root/stage['parent']/'completed.json') if stage['parent'] else None,
                quality_result=summary['eligible_for_quality_comparison'],
                files={key:dict(path=str(attempt/name),sha256=sha_file(attempt/name))
                    for key,name in [('checkpoint','checkpoint.pt'),('manifest','manifest.json'),('summary','summary.json'),('metrics','metrics.jsonl')]})
            if p['mode']=='scientific' and not receipt['quality_result']:raise StudyError('Scientific stage was not quality-eligible')
            receipt['seal']=seal(receipt);write_json(folder/'completed.json',receipt)
            print(json.dumps(dict(stage=stage['key'],action='completed',loss_targets=actual)),flush=True)
        all_done=all(completion(root,manifest,s) is not None for s in p['stages'])
        requested_done=all(completion(root,manifest,s) is not None for s in p['stages'] if not only or s['key'] in only)
        result=dict(status='COMPLETED' if all_done else ('COMPLETED_REQUESTED_STAGES' if only and requested_done else 'PARTIAL'),executed=executed,verified_skips=skipped,
                    requested_stages_complete=requested_done,
                    scientific=p['mode']=='scientific',study_sha256=manifest['sha256'])
        write_json(root/'progress.json',result)
        return result

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    freeze_parser=sub.add_parser('freeze');freeze_parser.add_argument('--plan',type=Path,required=True);freeze_parser.add_argument('--out',type=Path,required=True)
    inspect_parser=sub.add_parser('inspect');inspect_parser.add_argument('--manifest',type=Path,required=True)
    run=sub.add_parser('run');run.add_argument('--manifest',type=Path,required=True);run.add_argument('--run-root',type=Path,required=True)
    run.add_argument('--device',choices=['cpu','cuda'],default='cpu');run.add_argument('--limit-stages',type=int);run.add_argument('--stop-after',type=int)
    run.add_argument('--only-stage',nargs='+')
    run.add_argument('--eval-batch-tokens',type=int,required=True,
                     help='token budget for train_week2 held-out scoring (no default)')
    args=parser.parse_args()
    if getattr(args,'eval_batch_tokens',None) is not None and args.eval_batch_tokens < 1:
        parser.error('--eval-batch-tokens must be at least 1; there is no default')
    try:
        if args.action=='freeze':
            manifest=freeze(args.plan,REPO,args.out)
            result=dict(status='FROZEN',sha256=manifest['sha256'],stages=len(manifest['payload']['stages']),launch_blockers=manifest['payload']['launch_blockers'])
        elif args.action=='inspect':
            manifest=load_frozen(args.manifest);result=manifest['payload']
        else:result=execute(args.manifest,args.run_root,device=args.device,limit=args.limit_stages,stop_after=args.stop_after,only=args.only_stage,eval_batch_tokens=args.eval_batch_tokens)
    except (StudyError,subprocess.TimeoutExpired) as error:parser.exit(2,str(error)+'\n')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
