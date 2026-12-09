"""Ordinary trainer remains identical to main when growth is unused."""
import copy,contextlib,io,subprocess,sys,types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest
import torch
from test_week2_model import fixture
import train_week2
from week2.growth_optimizer import tree_sha256


def reference_main():
    repo=Path(__file__).resolve().parents[3]
    try:
        proc=subprocess.run(['git','show','upstream/main:teams/05-architecture/harness/train_week2.py'],cwd=repo,capture_output=True,text=True)
    except FileNotFoundError:
        pytest.skip('Git unavailable; baseline comparison did not execute')
    if proc.returncode:pytest.skip('Main trainer source unavailable; baseline comparison did not execute')
    module=types.ModuleType('main_reference_trainer');module.__file__=train_week2.__file__
    exec(compile(proc.stdout,module.__file__,'exec'),module.__dict__)
    return module


def test_growth_unused_preserves_main_training_checkpoint_and_rng(tmp_path):
    baseline=reference_main();cfg,byte_rows,_=fixture();cfg['model']['ke_max_pos']=byte_rows.shape[1]
    artifacts=SimpleNamespace(bytes=byte_rows,lengths=np.ones(len(byte_rows),dtype=np.int16),pos_dim=byte_rows.shape[1],bos_id=0,pad_id=1,normalize_input=False,encode=lambda text:[ord(c)-ord('a')+2 for c in text],identity=lambda:{})
    train,heldout=tmp_path/'train.jsonl',tmp_path/'heldout.jsonl'
    train.write_text('{"text":"aaaa"}\n',encoding='utf8');heldout.write_text('{"text":"bbbb"}\n',encoding='utf8')
    states=[];manifests=[]
    import json
    # Both trainers get the same held-out batch budget: it has no default (#1535) and it is part of the run identity.
    for label,module in [('main',baseline),('growth_off',train_week2)]:
        folder=tmp_path/label
        args=['train_week2.py','--config','fixture.yaml','--tokenizer','fixture.json','--byte-table','fixture.npz','--train-data',str(train),'--heldout-data',str(heldout),'--out',str(folder),'--smoke','--smoke-steps','4','--smoke-batch-size','1','--device','cpu','--watchdog-s','0']
        args.extend(['--eval-batch-tokens','64'])
        with patch.object(sys,'argv',args),patch.object(module,'load_runtime',return_value=copy.deepcopy(cfg)),patch.object(module,'Artifacts',return_value=artifacts),contextlib.redirect_stdout(io.StringIO()):module.main()
        states.append(torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=False));manifests.append(json.loads((folder/'manifest.json').read_text(encoding='utf8')))
    a,b=states
    assert set(a)==set(b)
    for key in ['model','optimizer','stream','torch_rng','cuda_rng','python_rng','trace','ntp_trace','step','identity_sha256']:
        assert tree_sha256(a[key])==tree_sha256(b[key]),key
    normalize=lambda q:(q[0],q[1].tolist(),*q[2:])
    assert tree_sha256(normalize(a['numpy_rng']))==tree_sha256(normalize(b['numpy_rng']))
    assert manifests[0]['identity_sha256']==manifests[1]['identity_sha256']
    assert manifests[1]['eval_batch_tokens']==64
    assert 'family_distinct'not in manifests[1]and'route_window'not in manifests[1]


def test_family_protection_cannot_start_without_a_sealed_arm(capsys):
    args=['train_week2.py','--config','fixture.yaml','--tokenizer','fixture.json','--byte-table','fixture.npz','--train-data','train.jsonl','--heldout-data','heldout.jsonl','--eval-batch-tokens','64','--out','never-created','--smoke','--family-distinct']
    with patch.object(sys,'argv',args),pytest.raises(SystemExit,match='2'):train_week2.main()
    # Exit 2 alone is any argparse error (a missing required option exits 2 as well).
    assert 'Family protection requires a sealed puzzle arm' in capsys.readouterr().err


def test_growth_runtime_preserves_shared_forward_parameters_and_export():
    from week2.model import MoE
    from week2.growth_runtime import GrowthMoE, enable_growth_runtime
    config=dict(n_embd=8,moe=dict(ffn_hidden=4,num_experts=8,num_shared=1,top_k=2,bias=False,bias_gamma=.001))
    torch.manual_seed(12);model=MoE(config);before=tree_sha256(model.state_dict())
    ids=[id(p)for p in model.parameters()];forward=MoE.forward
    assert enable_growth_runtime(model) is model and type(model)is GrowthMoE
    assert MoE.forward is forward and ids==[id(p)for p in model.parameters()]
    assert before==tree_sha256(model.state_dict())
    plain=MoE(config);plain.load_state_dict(model.state_dict(),strict=True)
    x=torch.randn(2,4,8);valid=torch.ones(2,4,dtype=torch.bool)
    assert torch.equal(model(x,valid),plain(x,valid))


def test_growth_runtime_refuses_unreviewed_shared_forward():
    from week2.model import MoE
    from week2.growth_runtime import enable_growth_runtime
    config=dict(n_embd=8,moe=dict(ffn_hidden=4,num_experts=8,num_shared=0,top_k=2,bias=False,bias_gamma=.001))
    model=MoE(config)
    def changed_forward(self,x,valid):return x
    with patch.object(MoE,'forward',changed_forward),pytest.raises(ValueError,match='Main MoE.forward changed'):
        enable_growth_runtime(model)
    assert type(model)is MoE


def test_growth_runtime_refuses_an_existing_route_override():
    from week2.model import MoE
    from week2.growth_runtime import enable_growth_runtime
    config=dict(n_embd=8,moe=dict(ffn_hidden=4,num_experts=8,num_shared=0,top_k=2,bias=False,bias_gamma=.001))
    model=MoE(config);model.forward=lambda x,valid:x
    with pytest.raises(ValueError,match='route-replay overrides'):enable_growth_runtime(model)


@pytest.mark.parametrize("training,enabled", [(True, True), (True, False), (False, True)])
def test_growth_runtime_preserves_main_router_drift_capture(training, enabled):
    from week2.model import MoE
    from week2.growth_runtime import enable_growth_runtime
    config=dict(n_embd=8,moe=dict(ffn_hidden=4,num_experts=8,num_shared=1,top_k=2,bias=False,bias_gamma=.001))
    torch.manual_seed(12)
    plain=MoE(config); growth=MoE(config)
    growth.load_state_dict(plain.state_dict(),strict=True)
    enable_growth_runtime(growth)
    x=torch.randn(2,4,8,requires_grad=True)
    valid=torch.tensor([[True,False,True,True],[False,True,True,True]])
    for model in (plain,growth):
        model.train(training);model.keep_drift_inputs=enabled;model.DRIFT_SAMPLE=3
    assert torch.equal(growth(x,valid),plain(x,valid))
    if training and enabled:
        expected=x.detach().reshape(-1,8)[valid.reshape(-1)][:3].float().clone()
        assert torch.equal(growth.drift_inputs,plain.drift_inputs)
        assert torch.equal(growth.drift_inputs,expected)
        assert not growth.drift_inputs.requires_grad
        with torch.no_grad():x.add_(1)
        assert torch.equal(growth.drift_inputs,expected)
    else:
        assert growth.drift_inputs is None and plain.drift_inputs is None
