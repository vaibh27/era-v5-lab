"""Closure preflight uses real lab conversion/migration, no mocked optimizer."""
import copy
import importlib.util
from pathlib import Path
import pytest

TEAM=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("expert_closure",TEAM/"lab5/readiness_r2/expert_closure.py")
proof=importlib.util.module_from_spec(spec);spec.loader.exec_module(proof)


def test_real_96_to_384_mapping_and_current_state_gap():
    result=proof.cpu_preflight()
    assert result["mapping"]["source_experts"]==96
    assert result["mapping"]["target_experts"]==384
    assert result["mapping"]["children_per_parent"]==4
    assert result["mapping"]["mapped_expert_matrices"]==384*3
    assert result["unchanged_state_copies"]>0
    assert result["expanded_expert_state_resets"]==384*3
    assert result["router_state_resets"]==1
    assert result["source_optimizer_unchanged"]
    assert not result["production_carry_verified"]
    print("96 -> 384: 1152 expert matrices mapped; unchanged buffers copied exactly; 1152 expert + 1 router states reset. Production carry NOT verified.")


@pytest.mark.parametrize("kind",["wrong_parent","missing_role","duplicate_role"])
def test_mapping_audit_rejects_bad_receipt(kind):
    entries=[dict(target_key=f"blocks.0.moe.experts.{child}.{role}.weight",
                  source_key=f"blocks.0.moe.experts.{child%96}.{role}.weight")
             for child in range(384) for role in ("gate","up","down")]
    receipt=dict(parent_map=list(range(96))*4,entries=entries)
    if kind=="wrong_parent":receipt["entries"][0]["source_key"]="blocks.0.moe.experts.1.gate.weight"
    elif kind=="missing_role":receipt["entries"].pop()
    else:receipt["entries"].append(copy.deepcopy(receipt["entries"][0]))
    with pytest.raises(ValueError):proof.audit_mapping(receipt)



def test_declared_router_and_batched_expert_state_mapping():
    import torch
    for shape in [(96,2),(96,2,3)]:
        source={"buf":torch.arange(torch.tensor(shape).prod()).reshape(shape).float()}
        rows=list(range(96))*4
        target={"buf":source["buf"][rows].clone()}
        assert proof.verify_copied_state(source,target,row_map=rows)["row_mapping_supplied"]
        target["buf"][-1].add_(1)
        with pytest.raises(ValueError):proof.verify_copied_state(source,target,row_map=rows)


def test_declared_adam_moments_keep_counter_and_explicit_scales():
    import torch
    source={"step":torch.tensor(7.),"exp_avg":torch.arange(6.).reshape(3,2),"exp_avg_sq":torch.ones(3,2)}
    rows=list(range(3))*4
    target={"step":source["step"].clone(),"exp_avg":source["exp_avg"][rows]*0.5,"exp_avg_sq":source["exp_avg_sq"][rows]*0.25}
    # Test-only policy, not a production scaling recommendation.
    proof.verify_copied_state(source,target,row_map=rows,scales={"exp_avg":0.5,"exp_avg_sq":0.25})
    target["step"].zero_()
    with pytest.raises(ValueError):proof.verify_copied_state(source,target,row_map=rows,scales={"exp_avg":0.5,"exp_avg_sq":0.25})


def test_carry_rejects_empty_state_alias_and_wrong_dtype():
    import torch
    with pytest.raises(ValueError):proof.verify_copied_state({},{})
    source={"buf":torch.arange(6.).reshape(3,2)}
    with pytest.raises(ValueError):proof.verify_copied_state(source,source)
    with pytest.raises(ValueError):proof.verify_copied_state(source,{"buf":source["buf"].double()})
    with pytest.raises(ValueError):proof.verify_copied_state(source,{"buf":source["buf"].clone()},row_map=[-1])
    negative={"step":torch.tensor(-1.)}
    with pytest.raises(ValueError):proof.verify_copied_state(negative,{"step":negative["step"].clone()})
    adam={"step":torch.tensor(1.),"exp_avg":torch.zeros(2),"exp_avg_sq":torch.zeros(2)}
    crossed={key:value.clone() for key,value in adam.items()};crossed["exp_avg"]=adam["exp_avg_sq"]
    with pytest.raises(ValueError):proof.verify_copied_state(adam,crossed)


def test_pending_gate_never_becomes_implicit_acceptance():
    trace=[(0,2.1)]+[(step,1.99 if step==1 else 2.2) for step in range(1,201)]
    pending=proof.evaluate_recovery_trace(2.,trace)
    assert pending["first_return_step"]==1
    assert not pending["end_within_threshold"]
    assert pending["gate_pass"] is None and not pending["tolerance_supplied"]
    first=proof.evaluate_recovery_trace(2.,trace,atol=0.,rtol=0.,criterion="first_return")
    end=proof.evaluate_recovery_trace(2.,trace,atol=0.,rtol=0.,criterion="at_200")
    assert first["gate_pass"] and not end["gate_pass"]


def test_missing_endpoint_and_bad_config_do_not_pass():
    assert proof.evaluate_recovery_trace(2.,[(0,2.1),(199,1.9)],atol=0.,rtol=0.,criterion="first_return")["gate_pass"] is None
    sparse=proof.evaluate_recovery_trace(2.,[(0,2.1),(1,1.99),(200,2.2)],atol=0.,rtol=0.,criterion="first_return")
    assert sparse["endpoint_present"] and not sparse["full_200_trace"] and sparse["gate_pass"] is None
    with pytest.raises(ValueError):proof.evaluate_recovery_trace(2.,[(0,2.)],atol=0.)
    with pytest.raises(ValueError):proof.evaluate_recovery_trace(2.,[(0,2.)],criterion="best")
    with pytest.raises(ValueError):proof.evaluate_recovery_trace(2.,[(0,2.),(200,float("nan"))])



@pytest.fixture
def contract_models(tmp_path):
    """Test-only expected carry; KE2 C16 remains the production implementation."""
    import torch
    source,target,source_opt,target_opt,receipt,batches=proof.cpu_fixture(tmp_path)
    proof.migrate_optimizer_state(source,target,source_opt,target_opt,receipt)
    src,_=proof.optimizer_members(source,source_opt);dst,_=proof.optimizer_members(target,target_opt)
    for entry in receipt["entries"]:
        name=entry["target_key"]
        if not proof.EXPERT.fullmatch(name) and not name.endswith("moe.router.weight"):
            continue
        _,old_opt,old_parameter=src[entry["source_key"]]
        _,new_opt,new_parameter=dst[name]
        copied=copy.deepcopy(old_opt.state[old_parameter])
        if name.endswith("moe.router.weight"):
            for key,value in copied.items():
                if isinstance(value,torch.Tensor) and value.ndim:
                    copied[key]=value[receipt["parent_map"]].clone()
        new_opt.state[new_parameter]=copied
    return source,target,source_opt,target_opt,receipt,batches


def test_copy_parent_contract_and_all_expert_momentum(contract_models):
    source,target,source_opt,target_opt,receipt,_=contract_models
    result=proof.verify_lab_carry(source,target,source_opt,target_opt,receipt["parent_map"])
    assert result["nonempty_experts"]==384 and result["copied_expert_muon_states"]==1152
    assert result["copied_router_rows"]==384 and result["independent_per_expert_momentum"]
    print("Reference-fixture contract PASS: 384 experts, 1152 independent Muon states, 384 copied router rows. C16 production function not exercised.")


@pytest.mark.parametrize("failure",["empty_momentum","wrong_momentum","wrong_weight","router_momentum","sibling_alias"])
def test_contract_rejects_reset_or_wrong_parent_and_alias(contract_models,failure):
    source,target,source_opt,target_opt,receipt,_=contract_models
    experts,routers=proof.lab_carry_records(target,target_opt)
    if failure=="empty_momentum":experts[0,383,"gate"]["state"].clear()
    elif failure=="wrong_momentum":experts[0,383,"gate"]["state"]["buf"].add_(1)
    elif failure=="wrong_weight":
        import torch
        with torch.no_grad():experts[0,383,"gate"]["weight"].add_(1)
    elif failure=="router_momentum":routers[0]["state"]["buf"][-1].add_(1)
    else:
        # Children 0 and 96 inherit the same values but must NOT share momentum.
        experts[0,96,"gate"]["state"]["buf"]=experts[0,0,"gate"]["state"]["buf"]
    with pytest.raises(ValueError):proof.verify_lab_carry(source,target,source_opt,target_opt,receipt["parent_map"])


def test_batched_views_allow_disjoint_experts_but_reject_broadcast():
    import torch
    shape=(384,2,3)
    weights=torch.arange(384*2*3.).reshape(shape)
    momentum=weights.clone()
    records={}
    # Keep genuine batched views in shared allocations, with disjoint slices.
    for i,role in enumerate(("gate","up","down")):
        w=weights+1000*i;m=momentum+1000*i
        for e in range(384):records[0,e,role]=dict(weight=w[e],state={"buf":m[e]})
    assert proof.inspect_expert_state(records)["nonempty_experts"]==384
    # Expert axis in the middle is also valid: disjoint but noncontiguous views.
    packed=torch.arange(2*384*3.).reshape(2,384,3)
    for e in range(384):records[0,e,"gate"]["state"]["buf"]=packed[:,e,:]
    assert proof.inspect_expert_state(records)["nonempty_experts"]==384
    repeated=momentum[:1].expand(384,-1,-1)
    for e in range(384):records[0,e,"gate"]["state"]["buf"]=repeated[e]
    with pytest.raises(ValueError):proof.inspect_expert_state(records)


def test_full_200_cpu_contract_loop_never_rebuilds_optimizer(contract_models):
    import torch
    source,target,source_opt,target_opt,receipt,batches=contract_models
    seen=[];events=[]
    def score(model,batch):
        return proof.proof.scored_ntp_loss(model,batch["x"],batch["y"],batch.get("segments"))
    def step(model,optimizer,batch,number):
        assert optimizer is target_opt
        seen.append(number)
        assert events==["copy_gate","recovery_start"]
        model.train();model.clear_router_bias_load();optimizer.zero_grad(set_to_none=True)
        (score(model,batch)/int((batch["y"]!=-100).sum())).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        optimizer.step();model.update_router_bias()
    def audit():
        events.append("copy_gate")
        return proof.verify_lab_carry(source,target,source_opt,target_opt,receipt["parent_map"])
    def start(model,optimizer):
        assert optimizer is target_opt and events==["copy_gate"]
        events.append("recovery_start")
        with torch.no_grad():model.blocks[0].moe.router.weight[96:].add_(1e-6)
        return {"scope":"unit-test-only child router modification"}
    result=proof.run_proxy_gate(source,target,target_opt,batches,batches,score,step,audit,start_recovery=start)
    assert seen==list(range(1,201)) and not result["optimizer_rebuilt"]
    assert result["recovery"]["full_200_trace"] and result["recovery"]["gate_pass"] is None
    assert result["expert_state_after_training"]["nonempty_experts"]==384
    assert result["perturbation"]["within_supplied_tolerance"] is None
    print("CPU reference fixture: 200 real updates, same carried optimizer, 384 experts retain state; NOT trained-proxy/production recovery evidence.")



def test_gate_stops_legacy_reset_backend_before_any_training(tmp_path):
    source,target,source_opt,target_opt,receipt,batches=proof.cpu_fixture(tmp_path)
    proof.migrate_optimizer_state(source,target,source_opt,target_opt,receipt)
    def forbidden(*args):
        raise AssertionError("Loss/training must not run with invalid carry")
    with pytest.raises(ValueError):
        proof.run_proxy_gate(source,target,target_opt,batches,batches,forbidden,forbidden,
            lambda:proof.verify_lab_carry(source,target,source_opt,target_opt,receipt["parent_map"]))



@pytest.mark.parametrize("eps",[0.0,0.01])
def test_merged_c16_production_layout_and_optimizer_bind_our_gate(eps):
    import sys
    ke2_path=TEAM.parent/"04-ke2"/"expert_growth"
    sys.path.insert(0,str(ke2_path))
    import expert_growth_check as c16
    config=c16.CheckConfig(old=96,new=384,d_model=8,hidden=4,n_blocks=1,
                           prime_steps=2,steps=3,train_batches=8,eval_batches=1,
                           perturb_eps=eps,closure=str(TEAM/"lab5/readiness_r2/expert_closure.py"))
    result=c16.run(config)
    assert result["source"]["matches_pin"]
    assert result["team5_gate"]["pass"]
    assert result["team5_gate"]["nonempty_experts"]==384
    assert result["team5_gate"]["copied_expert_muon_states"]==1152
    assert result["team5_gate"]["copied_router_rows"]==384
    assert result["parent_unchanged"]["model_unchanged"] and result["parent_unchanged"]["optimizer_unchanged"]
    assert result["continuation"]["completed_updates"]==3
    assert result["continuation"]["router_adamw_step_counter"]==[5]
    assert result["continuation"]["muon_buf_addresses_stable"]
    if eps:
        assert result["perturbation"]["rows_perturbed"]==288
        assert result["perturbation"]["pass"] is None  # no production tolerance supplied
    assert result["overall"]["pass"]


@pytest.mark.parametrize("eps,limit",[(0.0,0.001),(0.01,0.01)])
def test_small_trained_proxy_records_tsai_gates_without_hiding_failure(eps,limit):
    result=proof.c16_device_rehearsal("cpu",eps)
    assert result["source"]["matches_pin"]
    assert result["completed_updates"]==200
    assert result["tsai_gate"]["step0_increase_limit"]==limit
    assert result["tsai_gate"]["step0_pass"]==((result["recovery_start_loss"]-result["parent_loss"])<=limit)
    assert result["exact_copy_routing_diagnostic"]["absolute_difference"]<=1e-6
    assert result["recovery"]["tolerance_supplied"]
    assert result["recovery"]["criterion"]=="first_return"
    assert result["data_pin"]["train_seed"]==1235
    assert result["data_pin"]["eval_seed"]==1236
    assert result["parent_model_optimizer_unchanged"]
    assert "fraction_topk_within_one_parent" in result["routing"]["after_200"]
