"""96-to-384 closure preflight: audit existing behavior, not approved carry.

TSAI confirmed parent weight/router/momentum copies with per-expert Muon state.
Merged KE2 C16 supplies growth and carry. TSAI supplies explicit proxy thresholds.
"""
import argparse
import itertools
import copy
import json
import math
import re
import sys
import tempfile
from pathlib import Path

TEAM=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(TEAM/"harness"))
import torch
import check_step0 as proof
from week2.growth_loss_parity import check_recovery,compare_losses
from week2.growth_experts import build_expert_growth,load_expert_growth
from week2.growth_optimizer import optimizer_members,migrate_optimizer_state,tree_sha256,audit_optimizer

EXPERT=re.compile(r"blocks\.(\d+)\.moe\.experts\.(\d+)\.(gate|up|down)\.weight")


def audit_mapping(receipt,source_experts=96,target_experts=384):
    """Audit the existing interleaved family mapping; not a production ruling."""
    if source_experts<2 or target_experts<=source_experts or target_experts%source_experts:
        raise ValueError("Expert counts must form a larger uniform integer multiple")
    factor=target_experts//source_experts
    expected=list(range(source_experts))*factor
    if receipt["parent_map"]!=expected:
        raise ValueError("Parent map differs from existing interleaved conversion")
    seen=set()
    for entry in receipt["entries"]:
        match=EXPERT.fullmatch(entry["target_key"])
        if match:
            layer,child,role=int(match[1]),int(match[2]),match[3]
            key=(layer,child,role)
            if key in seen or not 0<=child<target_experts:
                raise ValueError("Duplicate or invalid expert target")
            parent=child%source_experts
            source=f"blocks.{layer}.moe.experts.{parent}.{role}.weight"
            if entry["source_key"]!=source:
                raise ValueError("Expert inherited from a different parent")
            seen.add(key)
    layers=sorted({x[0] for x in seen})
    if not layers or any((layer,child,role) not in seen for layer in layers
                        for child in range(target_experts) for role in ("gate","up","down")):
        raise ValueError("Incomplete expert-role coverage")
    return dict(source_experts=source_experts,target_experts=target_experts,
                children_per_parent=factor,layers=layers,mapped_expert_matrices=len(seen),
                mapping="child % source_experts; existing lab behavior, production confirmation pending")



def verify_copied_state(source_state,target_state,*,row_map=None,scales=None,allow_source_alias=False):
    """Verify a caller-declared transform; never write state or choose policy.

    row_map can describe router rows OR batched expert buffers. Scalar counters
    remain unchanged. Scales are explicit per buffer, not inferred or approved.
    Empty states cannot count as carry. Views sharing source storage are refused.
    """
    if not source_state or set(source_state)!=set(target_state):
        raise ValueError("Carry requires populated matching state keys")
    scales={} if scales is None else dict(scales)
    if set(scales)-set(source_state):
        raise ValueError("Unknown state key in scaling policy")
    if row_map is not None:
        if not row_map or any(type(i) is not int or i<0 for i in row_map):
            raise ValueError("row_map must be a nonempty list of nonnegative integers")
    source_storage={(v.device,v.untyped_storage().data_ptr()) for v in source_state.values()
                    if isinstance(v,torch.Tensor) and v.numel()}
    for key,value in source_state.items():
        actual=target_state[key];scale=scales.get(key,1.0)
        if isinstance(scale,bool) or not isinstance(scale,(int,float)) or not math.isfinite(scale):
            raise ValueError("Invalid buffer scale")
        if key=="step":
            if scale!=1:raise ValueError("Optimizer step counters must not be scaled")
            scalar=float(value) if not isinstance(value,torch.Tensor) or value.ndim==0 else float("nan")
            if isinstance(value,bool) or not math.isfinite(scalar) or scalar<0 or scalar!=int(scalar):
                raise ValueError("Invalid optimizer step counter")
        if not isinstance(value,torch.Tensor):
            if key!="step" or type(actual) is not type(value) or actual!=value:
                raise ValueError("Scalar optimizer counter differs")
            continue
        if not isinstance(actual,torch.Tensor) or not bool(torch.isfinite(value).all()) or not bool(torch.isfinite(actual).all()):
            raise ValueError("Nonfinite or invalid optimizer tensor")
        expected=value.detach()
        if row_map is not None and value.ndim>0:
            if max(row_map)>=value.shape[0]:raise ValueError("State row mapping out of range")
            expected=expected.index_select(0,torch.tensor(row_map,device=value.device))
        if scale!=1:expected=expected*scale
        if actual.shape!=expected.shape or actual.dtype!=value.dtype or actual.dtype!=expected.dtype or not torch.equal(actual.detach().cpu(),expected.cpu()):
            raise ValueError("Optimizer state does not match declared carry")
        if not allow_source_alias and actual.numel() and (actual.device,actual.untyped_storage().data_ptr()) in source_storage:
            raise ValueError("Carried state aliases source storage")
    return dict(verified_keys=sorted(source_state),row_mapping_supplied=row_map is not None,
                policy="caller supplied; verification does not approve a production policy")



def _independent_storage(tensors):
    """Check occupied byte intervals, allowing disjoint batched/strided slices."""
    spans={}
    for label,value in tensors:
        if not isinstance(value,torch.Tensor) or not value.numel():
            raise ValueError("Empty state/weight tensor")
        start=value.untyped_storage().data_ptr()+value.storage_offset()*value.element_size()
        dimensions=sorted((stride*value.element_size(),size) for size,stride in zip(value.shape,value.stride()) if size>1)
        block=value.element_size();outer=[]
        for stride,size in dimensions:
            if stride<=0:raise ValueError("Broadcast/negative-stride state is not independent")
            if not outer and stride==block:block*=size
            else:outer.append((stride,size))
        for coordinates in itertools.product(*(range(size) for _,size in outer)):
            offset=sum(i*stride for i,(stride,_) in zip(coordinates,outer))
            spans.setdefault(str(value.device),[]).append((start+offset,start+offset+block,label))
    for rows in spans.values():
        previous_end=-1
        for start,end,label in sorted(rows):
            if start<previous_end:
                raise ValueError("Grown expert/router weights or momentum overlap: "+label)
            previous_end=end


def verify_expert_carry(source_experts,grown_experts,source_routers,grown_routers,parent_maps,
                        *,source_count=96,target_count=384):
    """Read-only gate for TSAI's confirmed copy-parent interface.

    experts[(layer,id,role)] = {weight: tensor, state: normalized Muon dict}
    routers[layer] = {weight: [E,d] tensor, state: optimizer dict}
    role is gate/up/down. Normalize the real per-expert Muon momentum as 'buf'.
    Adapters expose actual tensor views, not clones, so overlap checks are real.
    The producer supplies each layer's parent map; no production map is invented.
    """
    layers=set(source_routers)
    if not layers or set(grown_routers)!=layers or set(parent_maps)!=layers:
        raise ValueError("Missing router/layer mapping")
    roles=("gate","up","down")
    if set(source_experts)!={(l,e,r) for l in layers for e in range(source_count) for r in roles}:
        raise ValueError("Incomplete source expert roles")
    if set(grown_experts)!={(l,e,r) for l in layers for e in range(target_count) for r in roles}:
        raise ValueError("Incomplete grown expert roles")
    tensors=[]
    for layer in sorted(layers):
        mapping=parent_maps[layer]
        if len(mapping)!=target_count or any(type(i) is not int or not 0<=i<source_count for i in mapping):
            raise ValueError("Invalid supplied parent map")
        source_router,target_router=source_routers[layer],grown_routers[layer]
        sw,tw=source_router["weight"],target_router["weight"]
        if sw.ndim!=2 or tw.shape!=(target_count,sw.shape[1]) or sw.shape[0]!=source_count:
            raise ValueError("Router dimensions do not match expert counts")
        index=torch.tensor(mapping,device=sw.device)
        if tw.dtype!=sw.dtype or not torch.equal(tw.detach().cpu(),sw.detach().index_select(0,index).cpu()):
            raise ValueError("Router weights are not parent row copies")
        verify_copied_state(source_router["state"],target_router["state"],row_map=mapping,allow_source_alias=True)
        for child,parent in enumerate(mapping):
            tensors.append((f"router-weight/{layer}/{child}",tw[child]))
            for key,buffer in target_router["state"].items():
                if isinstance(buffer,torch.Tensor) and buffer.ndim:
                    tensors.append((f"router-state/{layer}/{child}/{key}",buffer[child]))
            for role in roles:
                before=source_experts[layer,parent,role];after=grown_experts[layer,child,role]
                x,y=before["weight"],after["weight"]
                if x.shape!=y.shape or x.dtype!=y.dtype or not torch.equal(x.detach().cpu(),y.detach().cpu()):
                    raise ValueError("Expert weights are not parent copies")
                if "buf" not in before["state"] or "buf" not in after["state"]:
                    raise ValueError("Every expert matrix must have per-expert Muon momentum")
                if before["state"]["buf"].shape!=x.shape or after["state"]["buf"].shape!=y.shape:
                    raise ValueError("Muon momentum must have the expert matrix shape")
                verify_copied_state(before["state"],after["state"],allow_source_alias=True)
                tensors.extend([(f"expert-weight/{layer}/{child}/{role}",y),
                                (f"expert-momentum/{layer}/{child}/{role}",after["state"]["buf"])])
    _independent_storage(tensors)
    return dict(interface_contract_verified=True,nonempty_experts=target_count*len(layers),
                copied_expert_muon_states=target_count*3*len(layers),copied_router_rows=target_count*len(layers),
                independent_per_expert_momentum=True,
                scope="copy-parent interface gate only; production function and proxy recovery are separate")



def inspect_expert_state(experts,*,target_count=384):
    """Post-training presence/independence check; state values may have evolved."""
    layers={key[0] for key in experts};roles=("gate","up","down")
    if not layers or set(experts)!={(l,e,r) for l in layers for e in range(target_count) for r in roles}:
        raise ValueError("Missing expert roles after continuation")
    tensors=[]
    for key,entry in experts.items():
        buffer=entry["state"].get("buf")
        if not isinstance(buffer,torch.Tensor) or buffer.shape!=entry["weight"].shape or not buffer.numel() or not bool(torch.isfinite(buffer).all()):
            raise ValueError("Missing/invalid per-expert Muon momentum after continuation")
        tensors.extend([(f"weight/{key}",entry["weight"]),(f"momentum/{key}",buffer)])
    _independent_storage(tensors)
    return dict(all_expert_states_present=True,nonempty_experts=target_count*len(layers),
                nonempty_muon_states=len(experts),independent_per_expert_momentum=True)


def lab_carry_records(model,optimizer):
    """Lab adapter; KE2 can adapt batched buffers to the same read-only records."""
    members,_=optimizer_members(model,optimizer)
    experts={};routers={}
    for name,(_,inner,parameter) in members.items():
        entry=dict(weight=parameter,state=inner.state.get(parameter,{}))
        match=EXPERT.fullmatch(name)
        if match:
            experts[int(match[1]),int(match[2]),match[3]]=entry
        else:
            match=re.fullmatch(r"blocks\.(\d+)\.moe\.router\.weight",name)
            if match:routers[int(match[1])]=entry
    return experts,routers


def verify_lab_carry(source,target,source_optimizer,target_optimizer,parent_map):
    before,source_routers=lab_carry_records(source,source_optimizer)
    after,target_routers=lab_carry_records(target,target_optimizer)
    return verify_expert_carry(before,after,source_routers,target_routers,
                              {layer:parent_map for layer in source_routers})


def run_proxy_gate(parent,grown,grown_optimizer,train_batches,eval_batches,loss_sum,train_step,carry_check,
                   *,atol=None,rtol=None,criterion=None,state_presence_check=None,
                   start_recovery=None,perturbation_atol=None,perturbation_rtol=None):
    """Consume an already expanded model/optimizer; NEVER rebuild or reset it.

    train_step(model, optimizer, batch, step) uses the carried optimizer.
    carry_check() audits real parent/grown state before the first update.
    Always keep all 200 updates, including after early recovery.
    """
    carry=carry_check()
    if not carry.get("interface_contract_verified"):
        raise ValueError("Copy-parent carry gate did not pass")
    train_batches=tuple(train_batches);eval_batches=tuple(eval_batches)
    if not train_batches:raise ValueError("Training batches required")
    parent_hash=proof.state_sha256(parent.state_dict())
    step0=proof.measure_step0_parity(parent,grown,eval_batches,loss_sum,atol=0.,rtol=0.)
    perturbation=None
    recovery_start=step0["grown_loss"]
    if start_recovery is not None:
        if (perturbation_atol is None)!=(perturbation_rtol is None):
            raise ValueError("Supply both perturbation tolerances or neither")
        record=start_recovery(grown,grown_optimizer)
        after=proof.measure_step0_parity(parent,grown,eval_batches,loss_sum,atol=0.,rtol=0.)
        recovery_start=after["grown_loss"]
        delta=compare_losses(step0["grown_loss"],recovery_start,
                 atol=perturbation_atol if perturbation_atol is not None else 0.,
                 rtol=perturbation_rtol if perturbation_rtol is not None else 0.)
        perturbation=dict(record=record,loss_exact_copy=step0["grown_loss"],loss_after=recovery_start,
                          change_vs_exact=recovery_start-step0["grown_loss"],
                          within_supplied_tolerance=delta["within_tolerance"] if perturbation_atol is not None else None)
        if perturbation_atol is not None and not delta["within_tolerance"]:
            raise ValueError("Post-copy perturbation exceeded supplied loss bound")
    observations=[(0,recovery_start)]
    for step in range(1,201):
        train_step(grown,grown_optimizer,train_batches[(step-1)%len(train_batches)],step)
        measured=proof.measure_step0_parity(parent,grown,eval_batches,loss_sum,atol=0.,rtol=0.)
        observations.append((step,measured["grown_loss"]))
    if proof.state_sha256(parent.state_dict())!=parent_hash:
        raise ValueError("Proxy continuation mutated the parent model")
    # Inspect CURRENT optimizer state, not a snapshot taken before continuation.
    presence=state_presence_check() if state_presence_check is not None else inspect_expert_state(lab_carry_records(grown,grown_optimizer)[0])
    if not presence.get("all_expert_states_present") or presence.get("nonempty_experts")!=carry.get("nonempty_experts"):
        raise ValueError("An expert lost its Muon state during continuation")
    return dict(carry=carry,parent_loss=step0["parent_loss"],grown_step0_loss=step0["grown_loss"],
                step0_change=step0["grown_loss"]-step0["parent_loss"],
                absolute_step0_change=step0["absolute_difference"],relative_step0_change=step0["relative_difference"],
                recovery=evaluate_recovery_trace(step0["parent_loss"],observations,atol=atol,rtol=rtol,criterion=criterion),
                completed_updates=200,optimizer_rebuilt=False,expert_state_after_training=presence,
                recovery_start_loss=recovery_start,perturbation=perturbation,
                scope="caller-provided proxy loop; production identity and approved tolerance must be supplied")


def evaluate_recovery_trace(parent_loss,observations,*,atol=None,rtol=None,criterion=None):
    """Reuse #1299; retain BOTH first-return and update-200 outcomes.

    Pending tolerance or criterion yields gate_pass=None, never implicit PASS.
    Even an explicit first-return calculation retains a full-200-trace requirement
    for this closure record. This evaluates loss only, not optimizer carry.
    """
    if (atol is None)!=(rtol is None):
        raise ValueError("Supply both tolerances or leave both pending")
    if criterion not in (None,"first_return","at_200"):
        raise ValueError("Unknown recovery criterion")
    supplied=atol is not None
    rows=[(x["step"],x["loss"]) if isinstance(x,dict) else tuple(x) for x in observations]
    result=check_recovery(parent_loss,rows,max_steps=200,atol=atol if supplied else 0.0,rtol=rtol if supplied else 0.0)
    endpoint=next((loss for step,loss in rows if step==200),None)
    end_pass=None if endpoint is None else endpoint<=result["recovery_threshold"]
    full_trace=[step for step,_ in rows if step<=200]==list(range(201))
    gate=None
    if supplied and criterion is not None and full_trace:
        gate=result["recovery_pass"] if criterion=="first_return" else end_pass
    return dict(loss_trace=result,first_return_step=result["recovered_at_step"],
                loss_at_200=endpoint,endpoint_change=None if endpoint is None else endpoint-parent_loss,
                end_within_threshold=end_pass,full_200_trace=full_trace,endpoint_present=endpoint is not None,
                sampling="every update 0..200" if full_trace else "sparse/incomplete; return step is first observed only",
                tolerance_supplied=supplied,criterion=criterion,gate_pass=gate,
                scope="trace-only calculation; production carry/proxy acceptance is separate",
                threshold_status="caller supplied" if supplied else "provisional zero slack; KE2 tolerance pending")


def audit_current_state(source,target,source_optimizer,target_optimizer,receipt):
    """Inspect real migration without interpreting resets as optimizer carry."""
    mapping=audit_mapping(receipt)
    source_hash=tree_sha256(source_optimizer.state_dict())
    migration=migrate_optimizer_state(source,target,source_optimizer,target_optimizer,receipt)
    if source_hash!=tree_sha256(source_optimizer.state_dict()):
        raise ValueError("Migration mutated source optimizer")
    src,_=optimizer_members(source,source_optimizer);dst,_=optimizer_members(target,target_optimizer)
    copied=reset_experts=reset_routers=0
    for entry in migration["entries"]:
        _,target_opt,target_parameter=dst[entry["target_key"]]
        target_state=target_opt.state.get(target_parameter,{})
        if entry["action"]=="copy":
            _,source_opt,source_parameter=src[entry["source_key"]]
            source_state=source_opt.state.get(source_parameter,{})
            verify_copied_state(source_state,target_state)
            copied+=1
        else:
            if target_state:
                raise ValueError("Reset role unexpectedly retains optimizer state")
            if EXPERT.fullmatch(entry["target_key"]):reset_experts+=1
            elif entry["target_key"].endswith("moe.router.weight"):reset_routers+=1
    return dict(mapping=mapping,unchanged_state_copies=copied,
                expanded_expert_state_resets=reset_experts,router_state_resets=reset_routers,
                source_optimizer_unchanged=True,production_carry_verified=False,
                status="IN PROGRESS: legacy backend resets expert/router state; confirmed parent-copy carry requires C16",
                source_optimizer_sha256=source_hash,target_optimizer_sha256=tree_sha256(target_optimizer.state_dict()))



def c16_device_rehearsal(device,eps,*,perturb_atol=None,perturb_rtol=None):
    """Small trained layout proxy on CPU/CUDA, with TSAI proxy gates.

    Reuses KE2 grow/carry_records/perturb and its pinned production optimizer.
    An explicit eps is required; production epsilon remains TSAI's decision.
    """
    ke2=TEAM.parent/"04-ke2"/"expert_growth"
    sys.path.insert(0,str(ke2))
    import expert_growth_check as check
    import expand_experts as eg
    import perturb
    import source
    from toy_moe import ToyConfig,ToyMoE,make_batches,loss_sum,optimizer_config,train_step
    perturb._check_eps(eps)
    if (perturb_atol is None)!=(perturb_rtol is None):raise ValueError("Supply both perturbation tolerances or neither")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device=="cuda":
        if not torch.cuda.is_available():raise ValueError("CUDA unavailable")
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    root,kind=source.resolve_source(None);info=source.source_info(root,kind)
    if not info["matches_pin"]:raise ValueError("Production optimizer bytes do not match PIN.json; use an exact Git-blob/LF checkout")
    groups,optim=source.load_optim(root)
    cfg=ToyConfig(vocab=31,d_model=8,hidden=4,n_blocks=1,seq=4,batch=2);seed=1234;torch.manual_seed(seed)
    parent=ToyMoE(cfg).to(device);settings=optimizer_config()
    old_opt=optim.build_optimizers(groups.build_groups(parent),settings)
    def move(batch):return {key:value.to(device) for key,value in batch.items()}
    train=[move(b) for b in make_batches(cfg,256,seed+1)]
    evaluation=[move(b) for b in make_batches(cfg,2,seed+2)]
    data_pin=dict(generator="teams/04-ke2/expert_growth/toy_moe.py:make_batches",
        process="80% next token (7*x+3)%vocab, otherwise seeded uniform",
        train_seed=seed+1,eval_seed=seed+2,train_batches=256,eval_batches=2,
        train_sha256=tree_sha256(train),eval_sha256=tree_sha256(evaluation),
        parent_slice="train batches 0..29",continuation_slice="train batches 0..199",
        scope="synthetic learnable token process; not sample-1pct or language-quality evidence")
    for batch in train[:30]:train_step(parent,old_opt,batch)
    parent_model_hash=check.state_sha256(parent);parent_optimizer_hash=check.optimizer_sha256(old_opt)
    from dataclasses import replace
    grown=eg.grow(parent,old_opt,lambda new:ToyMoE(replace(cfg,n_experts=new)).to(device),settings,
                   new=384,groups_mod=groups,optim_mod=optim)
    def records():return eg.carry_records(grown.model,grown.optimizers,grown.plan.layers)
    def carry():
        a,b=eg.carry_records(parent,old_opt,grown.plan.layers);c,d=records()
        return verify_expert_carry(a,c,b,d,{layer.prefix:list(grown.plan.parent) for layer in grown.plan.layers})
    def symmetry(model,optimizer):
        before=check.optimizer_sha256(optimizer)
        params=dict(model.named_parameters())
        originals={layer.router:params[layer.router][:96].detach().clone() for layer in grown.plan.layers}
        experts={key:value.detach().clone() for key,value in params.items() if ".experts." in key}
        result=perturb.perturb_children(model,grown.plan,eps=eps,seed=seed+3)
        if check.optimizer_sha256(optimizer)!=before:raise ValueError("Perturbation changed carried optimizer state")
        if any(not torch.equal(params[key][:96],value) for key,value in originals.items()):raise ValueError("Perturbation changed original router rows")
        if any(not torch.equal(params[key],value) for key,value in experts.items()):raise ValueError("Perturbation changed expert weights")
        return dict(**result,optimizer_untouched=True,original_rows_untouched=True,expert_weights_untouched=True)
    parent_top1=copy.deepcopy(parent)
    for block in parent_top1.blocks:block.moe.top_k=1
    top1_comparison=proof.measure_step0_parity(parent_top1,grown.model,evaluation,loss_sum,atol=1e-6,rtol=0.)
    routing_before=check.routing_stats(grown.model,grown.plan.layers,evaluation,old=96,top_k=cfg.top_k)
    result=run_proxy_gate(parent,grown.model,grown.optimizers,train,evaluation,loss_sum,
                lambda model,opt,batch,step:train_step(model,opt,batch),carry,
                state_presence_check=lambda:inspect_expert_state(records()[0]),start_recovery=symmetry,
                perturbation_atol=perturb_atol,perturbation_rtol=perturb_rtol,
                atol=0.005,rtol=0.0,criterion="first_return")
    routing_after=check.routing_stats(grown.model,grown.plan.layers,evaluation,old=96,top_k=cfg.top_k)
    step0_limit={0.0:0.001,0.01:0.01}.get(eps)
    arm_change=result["recovery_start_loss"]-result["parent_loss"]
    step0_pass=None if step0_limit is None else arm_change<=step0_limit
    result["tsai_gate"]=dict(step0_increase_limit=step0_limit,step0_signed_change=arm_change,
        step0_absolute_change=abs(arm_change),step0_pass=step0_pass,
        recovery_atol=0.005,recovery_rtol=0.0,criterion="first_return",
        recovery_pass=result["recovery"]["gate_pass"],
        pass_all=step0_pass is True and result["recovery"]["gate_pass"] is True,
        interpretation="TSAI signed increase: grown minus parent; a decrease passes")
    result["routing"]=dict(before=routing_before,after_200=routing_after)
    result["exact_copy_routing_diagnostic"]=dict(parent_top1_loss=top1_comparison["parent_loss"],
        grown_exact_copy_loss=top1_comparison["grown_loss"],
        absolute_difference=top1_comparison["absolute_difference"],
        explanation="top-k selected-logit softmax, no capacity/drop; four tied copies occupy both top-2 slots, matching parent forced to top-1 on this slice")
    if check.optimizer_sha256(old_opt)!=parent_optimizer_hash:raise ValueError("Parent optimizer changed")
    if check.state_sha256(parent)!=parent_model_hash:raise ValueError("Parent model changed")
    result.update(scope="small trained production-layout proxy using existing lab gate dimensions; not production-scale acceptance",
                  data_pin=data_pin,config_source="EXPERT_96_384.md existing gate dimensions; C16 layout adapter",
                  device=device,torch=str(torch.__version__),cuda_build=torch.version.cuda,
                  dtype="float32",seed=seed,model_config=vars(cfg),target_experts=384,
                  parent_updates=30,optimizer_config=settings,source=info,
                  parent_model_optimizer_unchanged=True,
                  perturbation_settings=dict(eps=eps,atol=perturb_atol,rtol=perturb_rtol,production_approved=False,first_growth_eps=0.01,first_growth_eps_status="TSAI provisional; revisit at production-scale proxy"),
                  proxy_acceptance=result["tsai_gate"]["pass_all"])
    return result


def cpu_fixture(directory):
    """Synthetic-gradient state fixture, not trained proxy evidence."""
    torch.set_num_threads(1)
    spec,art,batches=proof.fixture_inputs(Path(directory),"dense",width=8,layers=1,length=4)
    spec["moe"].update(num_experts=96,top_k=2,num_shared=1,ffn_hidden=4)
    source=proof.model_for(spec,art,1234,"cpu")
    grown_spec=copy.deepcopy(spec);grown_spec["moe"]["num_experts"]=384
    target=proof.model_for(grown_spec,art,1235,"cpu")
    source_optimizer=proof.build_optimizer(source,proof.optimizer_config())
    # Populate every buffer through a real optimizer step; NOT data training.
    for index,parameter in enumerate(source.parameters()):
        parameter.grad=torch.full_like(parameter,0.001*(index+1))
    source_optimizer.step();source_optimizer.zero_grad(set_to_none=True)
    for _,inner,parameter in optimizer_members(source,source_optimizer)[0].values():
        if not inner.state.get(parameter):raise ValueError("Source state was not primed")
    state,receipt=build_expert_growth(source,target,seed=1234,perturbation_rms=0.0)
    load_expert_growth(source,target,state,receipt,seed=1234,perturbation_rms=0.0)
    target_optimizer=proof.build_optimizer(target,proof.optimizer_config())
    return source,target,source_optimizer,target_optimizer,receipt,batches


def cpu_preflight():
    """Real 96/384 expert counts at tiny dimensions; synthetic gradient priming."""
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as directory:
        source,target,source_optimizer,target_optimizer,receipt,batches=cpu_fixture(directory)
        result=audit_current_state(source,target,source_optimizer,target_optimizer,receipt)
        options=argparse.Namespace(device="cpu",autocast="none",atol=1e-6,rtol=1e-6)
        measured=proof.measure("96_to_384_cpu_preflight",source,target,batches,options,False,
                              "growth_experts.build_expert_growth/load_expert_growth")
        result.update(torch=str(torch.__version__),seed=1234,dtype="float32",device="cpu",
                      source_spec=proof.public_spec(source.spec),grown_spec=proof.public_spec(target.spec),
                      parent_loss=measured["parent_loss"],grown_loss=measured["grown_loss"],
                      step0_change=measured["grown_loss"]-measured["parent_loss"],
                      absolute_step0_change=measured["absolute_difference"],
                      relative_step0_change=measured["relative_difference"],
                      scored_tokens=measured["scored_tokens"],
                      scope="synthetic-gradient CPU state/mapping preflight; not a trained proxy or recovery run",
                      perturbation_rms=0.0,expansion_rule="TSAI confirms parent expert/router/momentum copies; C16 production function pending")
        return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--trace",type=Path,help="JSON with parent_loss and observations; no model training")
    parser.add_argument("--recovery-atol",type=float)
    parser.add_argument("--recovery-rtol",type=float)
    parser.add_argument("--criterion",choices=["first_return","at_200"])
    parser.add_argument("--c16-device",choices=["cpu","cuda"],help="Small trained C16-layout proxy, not production dimensions")
    parser.add_argument("--c16-eps",type=float,help="Explicit child-router perturbation eps; no production default")
    parser.add_argument("--perturb-atol",type=float)
    parser.add_argument("--perturb-rtol",type=float)
    args=parser.parse_args()
    if args.c16_device:
        if args.recovery_atol is not None or args.recovery_rtol is not None or args.criterion is not None:
            parser.error("C16 mode uses TSAI recovery atol 0.005, rtol 0, first_return")
        if args.trace or args.c16_eps is None:parser.error("C16 toy mode requires explicit --c16-eps and no --trace")
        result=c16_device_rehearsal(args.c16_device,args.c16_eps,perturb_atol=args.perturb_atol,perturb_rtol=args.perturb_rtol)
    elif args.trace:
        packet=json.loads(args.trace.read_text())
        result=evaluate_recovery_trace(packet["parent_loss"],packet["observations"],
                    atol=args.recovery_atol,rtol=args.recovery_rtol,criterion=args.criterion)
    else:
        if args.recovery_atol is not None or args.recovery_rtol is not None or args.criterion is not None:
            parser.error("Recovery options require --trace")
        result=cpu_preflight()
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_bytes((json.dumps(result,indent=2)+"\n").encode())
    print(json.dumps(result,sort_keys=True))
    if args.c16_device and not result["proxy_acceptance"]:
        raise SystemExit("FAIL: proxy gate; full evidence retained")
