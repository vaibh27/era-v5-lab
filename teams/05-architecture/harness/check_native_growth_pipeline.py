"""Engineering integration: real pilot text, p1536, native trainer and growth.

Tiny model/body and short CPU updates; not architecture or quality evidence.
Run only in the isolated #913+#899 integration checkout, never against a live PR.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

import torch
import yaml


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def sample(source, destination, split):
    selected = {}
    with source.open(encoding='utf-8') as stream:
        for number, line in enumerate(stream):
            row = json.loads(line)
            language = row.get('language')
            text = row['text']
            if language and language not in selected and 0 < len(text) <= 128:
                content_sha = hashlib.sha256(text.encode('utf-8')).hexdigest()
                if content_sha != row['content_sha256']:
                    raise ValueError('Source text hash differs')
                selected[language] = dict(id=f'{split}-{language}', text=text,
                                          original_id=row['id'], language=language, content_sha256=content_sha)
            if len(selected) == 3:
                break
    if len(selected) < 2:
        raise ValueError('Could not find a multilingual short whole-document sample')
    destination.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in selected.values()), encoding='utf-8')
    return dict(source=str(source), sample_sha256=digest(destination), documents=len(selected),
                languages=list(selected), text_unmodified=True,
                note='Short-document engineering sample, not a representative data mix or official holdout')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['repo', 'work', 'out', 'tokenizer', 'byte-table', 'data']:
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--prepared-shards', action='store_true', help='Use prepared EOS-bearing shard windows and validation subset')
    parser.add_argument('--eval-batch-tokens', type=int, required=True,
                        help='Token budget for train_week2 held-out scoring (no default)')
    args = parser.parse_args()
    if args.eval_batch_tokens < 1:
        parser.error('--eval-batch-tokens must be at least 1; there is no default')
    for name in ['repo', 'work', 'out', 'tokenizer', 'byte_table', 'data']:
        setattr(args, name, getattr(args, name).resolve())
    root = args.work / f'native-pipeline-{uuid.uuid4().hex[:8]}'
    root.mkdir(parents=True)
    team = args.repo / 'teams/05-architecture'
    sys.path.insert(0, str(team / 'harness'))
    from week2.growth_native import convert_native_stage
    from week2.artifacts import Artifacts, P1536_SHA256
    from week2.growth_optimizer import tree_sha256
    torch.set_num_threads(1)
    started = time.perf_counter()
    artifacts = Artifacts(args.tokenizer, args.byte_table, expected_tokenizer_sha=P1536_SHA256)
    if args.prepared_shards:
        train_path, validation_path = args.data/'train.shard-windows.json', args.data/'validation.jsonl'
        declaration = json.loads(train_path.read_text(encoding='utf8'))
        sequence_length = declaration['seq_len']
        samples = dict(preparation=json.loads((args.data/'preparation.json').read_text(encoding='utf8')),
                       train_sha256=digest(train_path), validation_sha256=digest(validation_path))
    else:
        samples = {split: sample(args.data / f'{split}.jsonl', root / f'{split}.jsonl', split)
                   for split in ['train', 'validation']}
        train_path, validation_path, sequence_length = root/'train.jsonl', root/'validation.jsonl', 8
    arm_root = team / 'configs/arms' / root.name
    arm_root.mkdir()
    stages = {}
    commands = []
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    env.pop('G5_DOCUMENT_CACHE_DIR', None)

    def invoke(name, command):
        commands.append(command)
        log = root / f'{name}.log'
        with log.open('w', encoding='utf-8') as stream:
            result = subprocess.run(command, cwd=args.repo, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=120)
        if result.returncode:
            raise RuntimeError(f'{name} failed:\n{log.read_text(encoding="utf-8")}')

    def run_stage(name, kind, parent=None, mapping=None, experts=8, layers=2):
        directory = root / name
        directory.mkdir()
        arm = arm_root / f'{name}.yaml'
        dense = experts == 1
        hidden = 32 if dense else 4
        arm.write_text(yaml.safe_dump(dict(inherit='../dryrun2.yaml',
            intended=dict(arm=name, instructor_expert_ffn=hidden, comparison_final=False),
            model=dict(n_embd=16, n_layer=layers, n_head=4, n_kv_head=2, block_size=sequence_length,
                       attn_pattern=['G'] * layers,
                       moe=dict(num_experts=experts, num_shared=0, top_k=1 if dense else 2, ffn_hidden=hidden)),
            optim=dict(warmup_frac=0.5, decay_frac=0.25),
            run=dict(batch_size=1, max_time_min=5)), sort_keys=False), encoding='utf-8')
        stage = dict(schema_version=1, stage_id=name, kind=kind)
        if parent is not None:
            stage['parent'] = dict(checkpoint_sha256=digest(parent/'checkpoint.pt'), manifest_sha256=digest(parent/'manifest.json'))
            stage['conversion'] = dict(layer_map=mapping) if kind == 'depth' else (dict(seed=101234 if kind == 'upcycle' else 201234) if kind != 'continue' else {})
        stage_path = directory / 'stage.json'
        write_json(stage_path, stage)
        common = [sys.executable, str(team/'harness/train_week2.py'), '--config', str(arm),
                  '--tokenizer', str(args.tokenizer), '--byte-table', str(args.byte_table),
                  '--train-data', str(train_path), '--heldout-data', str(validation_path),
                  '--eval-batch-tokens', str(args.eval_batch_tokens),
                  '--tokenizer-release', 'frozen-p1536', '--device', 'cpu', '--smoke', '--smoke-steps', '4',
                  '--growth-stage', str(stage_path), '--seed', '1234']
        checkpoint = None
        conversion = None
        if parent is not None:
            invoke(name+'-template', common + ['--out', str(directory/'template'), '--prepare-only'])
            # Parent code/data hashes and scalar/source optimizer membership are validated by the converter.
            conversion = convert_native_stage(parent, directory/'template', directory/'converted', artifacts)
            checkpoint = directory/'converted/checkpoint.pt'
        baseline_command = common + ['--out', str(directory/'full')]
        if checkpoint is not None:
            baseline_command += ['--resume', str(checkpoint)]
        invoke(name+'-full', baseline_command)
        full = directory/'full'
        # Exercise an ordinary resumed continuation without repeating conversion.
        if parent is not None:
            invoke(name+'-partial', common + ['--out', str(directory/'partial'), '--resume', str(checkpoint), '--stop-after', '1'])
            invoke(name+'-resumed', common + ['--out', str(directory/'resumed'), '--resume', str(directory/'partial/checkpoint.pt')])
            a = torch.load(full/'checkpoint.pt', map_location='cpu', weights_only=False)
            b = torch.load(directory/'resumed/checkpoint.pt', map_location='cpu', weights_only=False)
            for key in ['model','optimizer','stream','torch_rng','cuda_rng','python_rng','trace','ntp_trace']:
                if tree_sha256(a[key]) != tree_sha256(b[key]):
                    raise ValueError(f'{name}: resumed {key} differs')
            numpy = lambda value: (value[0], value[1].tolist(), *value[2:])
            if tree_sha256(numpy(a['numpy_rng'])) != tree_sha256(numpy(b['numpy_rng'])):
                raise ValueError('Resumed NumPy RNG differs')
        rows = [json.loads(line) for line in (full/'metrics.jsonl').read_text().splitlines()]
        trained = [row for row in rows if row['step'] > 0]
        manifest = json.loads((full/'manifest.json').read_text())
        if not trained or any(not 0 <= row['perf/optimizer_fraction'] <= 1 for row in trained):
            raise ValueError('Missing/invalid optimizer-time measurement')
        before, after = rows[0]['val/bpb'], rows[-1]['val/bpb']
        stage_tokens = sum(row['train/scored_tokens'] for row in trained)
        if trained[-1]['train/cumulative_scored_tokens'] != manifest['growth_lineage'].get('source_cumulative_tokens',0)+stage_tokens:
            raise ValueError('Cumulative token lineage differs')
        stages[name] = dict(status='PASS', parameters=manifest['parameters'], native_output=str(full),
                            stage_scored_tokens=stage_tokens, cumulative_scored_tokens=trained[-1]['train/cumulative_scored_tokens'],
                            heldout_original_bytes=rows[-1]['val/utf8_bytes'], before_bpb=before, after_bpb=after,
                            exact_ordinary_resume=parent is not None, converted=conversion is not None,
                            eligible_for_quality_comparison=False)
        print(json.dumps(dict(stage=name, status='PASS', stage_tokens=stage_tokens)), flush=True)
        return full

    dense = run_stage('dense','dense', experts=1)
    run_stage('dense_control','continue', parent=dense, experts=1)
    sparse = run_stage('sparse','upcycle',parent=dense)
    interposed = None
    for name,mapping in [('depth_stack',[0,1,1]),('depth_interposed',[0,0,1]),('depth_interior',[0,1,0])]:
        path = run_stage(name,'depth',parent=sparse,mapping=mapping,layers=3)
        if name == 'depth_interposed':
            interposed = path
    run_stage('experts','experts',parent=sparse,experts=16)
    run_stage('combined','experts',parent=interposed,experts=16,layers=3)
    report = dict(status='PASS', scope='Native trainer engineering smoke; prepared shard IDs with EOS' if args.prepared_shards else 'Real pilot text/native trainer engineering smoke; tiny body and four updates per stage',
                  quality_result=False, samples=samples, stages=stages, commands=commands,
                  integration_repo=str(args.repo), work_directory=str(root),
                  dependencies=dict(grouping_pr=913, scalar_peak_lr_pr=899, exact_zero_guard_pr=919, merged_into_growth_branch=False),
                  tokenizer_sha256=artifacts.identity()['tokenizer_sha256'],
                  limitations=['Not official held-out scoring or data-mixture validation',
                               'Bodies below 49M; short CPU updates do not satisfy architecture experiment protocol',
                               'No GPU throughput/memory or production quality claims',
                               'Pinned integration revisions; #899 is merged, #913/#919 remain separate dependencies'],
                  elapsed_seconds=time.perf_counter()-started)
    args.out.mkdir(parents=True,exist_ok=True)
    write_json(args.out/'growth-native-integration-evidence.json', report)
    print(json.dumps(dict(status='PASS',stages=len(stages),elapsed_seconds=report['elapsed_seconds'])),flush=True)


if __name__ == '__main__':
    main()
