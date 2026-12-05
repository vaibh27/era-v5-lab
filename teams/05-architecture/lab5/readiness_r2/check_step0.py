"""CPU-first R2 proof using the merged G5 conversion and loss implementations.

No data is downloaded, no model scale is selected, and no production acceptance
is inferred. Use --sample-zip for the separately supplied public sample.
"""
import argparse
import copy
import hashlib
import json
import random
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import numpy as np
import torch

TEAM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEAM / "harness"))
from train_week2 import scored_ntp_loss
from week2.growth_loss_parity import measure_step0_parity, check_recovery
from week2.growth_reference import build_copy_reference, load_copy_reference, state_sha256
from week2.growth_sparse import build_sparse_upcycle, load_sparse_upcycle
from week2.growth_depth import build_depth_growth, load_depth_growth
from week2.growth_experts import build_expert_growth, load_expert_growth
from week2.growth_dense_shared import build_dense_shared_upcycle, load_dense_shared_upcycle
from week2.growth_dense_channels import build_dense_channel_upcycle, load_dense_channel_upcycle
from week2.growth_native import convert_native_stage, file_sha256, _pair, _restore_model
from week2.growth_optimizer import audit_optimizer
from week2.model import LanguageModel
from week2.optim import build_optimizer, lr_scale, set_lr_scale
from week2.team7_checkpoints import write_native_checkpoint

SAMPLE_SHA = "59fa869f4faade1ada4f6e119d62fb08cf53bc6a871e8f6127ec69385666b928"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def fixture_inputs(directory, head="kas_v2", width=16, layers=2, length=8):
    """Real lab model/public KAS codec; explicitly synthetic IDs and tiny counts."""
    vocab = 31
    rows = np.random.default_rng(7).integers(0, 256, (vocab, 4), dtype=np.uint8)
    lengths = np.full(vocab, 4, dtype=np.int16)
    counts = list(range(1, vocab + 1))
    counts[-1] = 0
    payload = dict(tokenizer_sha256=sha(b"R2 synthetic vocabulary"), vocab_size=vocab,
                   total=counts, special_ids=[0, 1, 30], eos_id=30,
                   summary=dict(tokens=sum(counts), ids_seen=30, ids_zero=1, special_ids_seen=2, docs=2),
                   sources={"synthetic": dict(sha256=sha(b"R2 synthetic source"), bytes=0,
                                              docs=2, tokens=sum(counts))})
    path = Path(directory) / "fixture_counts.json"
    path.write_bytes(json.dumps(payload).encode())
    spec = dict(n_embd=width, n_layer=layers, n_head=4, n_kv_head=2,
                norm_eps=1e-5, rope_theta=10000.0, block_size=length,
                attn_pattern=["G"] * layers, attn_impl="eager", mtp=False,
                head_mode=head, vocab_size=vocab, kas_tok_dropout=0.05,
                kas_prior=dict(path=str(path), sha256=file_sha256(path),
                               tokenizer_sha256=payload["tokenizer_sha256"]),
                moe=dict(num_experts=1, top_k=1, num_shared=0, ffn_hidden=32,
                         bias=False, bias_gamma=0.001))
    art = SimpleNamespace(bytes=rows, lengths=lengths)
    art.identity = lambda: dict(scope="synthetic-unit-fixture", rows_sha256=sha(rows.tobytes()),
                                prior_sha256=file_sha256(path))
    gen = torch.Generator().manual_seed(31415)
    batches = []
    for i in range(2):
        y = torch.randint(0, vocab, (2, length), generator=gen)
        x = torch.cat([torch.ones(2, 1, dtype=torch.long), y[:, :-1]], dim=1)
        if i == 0:
            y[0, -2:] = -100
        docs = torch.ones_like(y, dtype=torch.int32)
        docs[:, length // 2:] = 2
        pos = torch.arange(length, dtype=torch.int32).repeat(2, 1) % (length // 2)
        docs[y == -100] = 0
        batches.append(dict(x=x, y=y, segments=(docs, pos)))
    return spec, art, batches


def optimizer_config():
    return dict(name="muon", muon_lr=0.006, lr=0.001, betas=[0.9, 0.999], eps=1e-8,
                weight_decay=0.0, schedule="wsd", warmup_frac=0.0, decay_frac=0.0,
                final_lr_frac=0.0, head_sgd=False, router_on_muon=True, skip_zero_grad=True)


def train_parent(model, batches):
    """Two mechanics updates, using the actual loss and hybrid optimizer, not a quality run."""
    opt = build_optimizer(model, optimizer_config())
    audit_optimizer(model, opt)
    model.train()
    for batch in batches:
        opt.zero_grad(set_to_none=True)
        model.clear_router_bias_load()
        (scored_ntp_loss(model, batch["x"], batch["y"], batch.get("segments")) /
         int((batch["y"] != -100).sum())).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.update_router_bias()
    opt.zero_grad(set_to_none=True)
    return opt


def model_for(spec, art, seed, device):
    torch.manual_seed(seed)
    return LanguageModel(copy.deepcopy(spec), art.bytes, art.lengths).to(device)


def public_spec(spec):
    result = copy.deepcopy(spec)
    if "kas_prior" in result:
        result["kas_prior"]["path"] = "<counts-input>"
    return result


def measure(name, source, target, batches, options, preserving, entrypoint):
    a, b = state_sha256(source.state_dict()), state_sha256(target.state_dict())
    def score(model, batch):
        with torch.autocast(device_type=options.device, dtype=torch.bfloat16,
                            enabled=options.autocast == "bf16"):
            return scored_ntp_loss(model, batch["x"], batch["y"], batch.get("segments"))
    result = measure_step0_parity(source, target, batches, score, atol=options.atol, rtol=options.rtol)
    assert a == state_sha256(source.state_dict()) and b == state_sha256(target.state_dict())
    result.update(case=name, function_preservation_expected=preserving, conversion_entrypoint=entrypoint,
                  source_parameters=source.parameter_count(), grown_parameters=target.parameter_count(),
                  preservation_scope=("Measured batches only. Exact top-1 clones require the same winning parent; "
                                      "cross-parent ties or numerical ranking changes invalidate a general guarantee."
                                      if "expert" in name else "Measured batches; see conversion classification in README.md"),
                  source_spec=public_spec(source.spec), grown_spec=public_spec(target.spec),
                  parent_state_sha256=a, grown_state_sha256=b)
    return result


def conversion_cases(spec, art, batches, seed, options):
    dense = model_for(spec, art, seed, options.device)
    train_parent(dense, batches)
    result = []
    # Reference uses the real partition/scaling implementation, with every expert active.
    target_spec = copy.deepcopy(spec)
    target_spec["moe"].update(num_experts=4, top_k=4, ffn_hidden=8)
    target = model_for(target_spec, art, seed + 1, options.device)
    state, receipt = build_copy_reference(dense, target)
    load_copy_reference(dense, target, state, receipt)
    result.append(measure("dense_all_expert_reference", dense, target, batches, options, True,
                          "growth_reference.build_copy_reference/load_copy_reference"))
    operations = [
        ("partitioned_sparse", build_sparse_upcycle, load_sparse_upcycle,
         dict(seed=seed + 101, perturbation_rms=0.0), dict(num_experts=4, top_k=2, ffn_hidden=8)),
        ("full_shared_additive", build_dense_shared_upcycle, load_dense_shared_upcycle,
         dict(seed=seed + 101, perturbation_rms=0.0),
         dict(num_experts=4, top_k=2, ffn_hidden=8, num_shared=1, shared_ffn_hidden=32)),
        ("selected_shared_additive", build_dense_channel_upcycle, load_dense_channel_upcycle,
         dict(seed=seed + 101, perturbation_rms=0.0),
         dict(num_experts=4, top_k=2, ffn_hidden=4, num_shared=1, shared_ffn_hidden=8)),
    ]
    for name, build, load, kw, moe in operations:
        target_spec = copy.deepcopy(spec)
        target_spec["moe"].update(moe)
        target = model_for(target_spec, art, seed + 1, options.device)
        state, receipt = build(dense, target, **kw)
        load(dense, target, state, receipt, **kw)
        result.append(measure(name, dense, target, batches, options, False, build.__module__ + "/" + load.__name__))
    source_spec = copy.deepcopy(spec)
    source_spec["moe"].update(num_experts=4, top_k=1, ffn_hidden=8, num_shared=1)
    source = model_for(source_spec, art, seed, options.device)
    train_parent(source, batches)
    for topk, perturb in [(1, 0.0), (1, 0.001), (1, 0.05), (2, 0.0)]:
        local_spec = copy.deepcopy(source_spec)
        local_spec["moe"]["top_k"] = topk
        parent = model_for(local_spec, art, seed, options.device)
        parent.load_state_dict(source.state_dict(), strict=True)
        grown_spec = copy.deepcopy(local_spec)
        grown_spec["moe"]["num_experts"] = 8
        target = model_for(grown_spec, art, seed + 1, options.device)
        kw = dict(seed=seed + 102, perturbation_rms=perturb)
        state, receipt = build_expert_growth(parent, target, **kw)
        load_expert_growth(parent, target, state, receipt, **kw)
        result.append(measure(f"expert_clones_top{topk}_noise{perturb}", parent, target, batches,
                              options, topk == 1 and perturb == 0,
                              "growth_experts.build_expert_growth/load_expert_growth"))
    for name, mapping in [("terminal", [0, 1, 1]), ("interior", [0, 1, 0])]:
        grown_spec = copy.deepcopy(source_spec)
        grown_spec.update(n_layer=3, attn_pattern=["G"] * 3)
        target = model_for(grown_spec, art, seed + 1, options.device)
        state, receipt = build_depth_growth(source, target, layer_map=mapping)
        load_depth_growth(source, target, state, receipt, layer_map=mapping)
        result.append(measure("depth_" + name, source, target, batches, options, False,
                              "growth_depth.build_depth_growth/load_depth_growth"))
    return result


def snapshot(directory, model, opt, stage, art, seed, batches, step):
    directory.mkdir()
    identity = dict(config=dict(model=copy.deepcopy(model.spec), optim=optimizer_config(), run=dict(seed=seed)),
                    artifacts=art.identity(), train_sha256="fixed-mechanics-batches", heldout_sha256="fixed-parity-batches",
                    sources={"scope": "R2 mechanics"}, device=str(next(model.parameters()).device),
                    torch=str(torch.__version__), smoke=True, growth_stage=stage)
    digest = sha(json.dumps(identity, sort_keys=True).encode())
    checkpoint = dict(identity_sha256=digest, run_id=stage["stage_id"], model=model.state_dict(),
                      optimizer=opt.state_dict(), stream={"fixture_cursor": step}, torch_rng=torch.get_rng_state(),
                      cuda_rng=None, python_rng=random.getstate(), numpy_rng=np.random.get_state(), step=step,
                      rows=[{"train/scored_tokens": sum(int((b["y"] != -100).sum()) for b in batches)}] if step else [],
                      trace=[0.0] * step, ntp_trace=[0.0] * step, wall_seconds=0.0,
                      growth_native=dict(schema_version=1, identity=identity,
                                         optimizer_layout=audit_optimizer(model, opt)["layout"], lineage={}))
    write_native_checkpoint(checkpoint, directory / "checkpoint.pt")
    (directory / "manifest.json").write_text(json.dumps({**identity, "identity_sha256": digest,
                                                        "run_id": stage["stage_id"]}), encoding="utf8")


def native_case(spec, art, train_batches, parity_batches, seed, options, root):
    """Dense -> sparse source -> larger top-1 model, through convert_native_stage."""
    source = model_for(spec, art, seed, options.device)
    opt = train_parent(source, train_batches)
    parent = root / "dense"
    snapshot(parent, source, opt, dict(schema_version=1, kind="dense", stage_id="dense"),
             art, seed, train_batches, 2)
    rows = []
    for kind, experts, name in [("upcycle", 2, "sparse"), ("experts", 4, "grown")]:
        target_spec = copy.deepcopy(spec)
        target_spec["moe"].update(num_experts=experts, top_k=1, ffn_hidden=16)
        target = model_for(target_spec, art, seed + 1, options.device)
        stage = dict(schema_version=1, kind=kind, stage_id=name,
                     parent=dict(checkpoint_sha256=file_sha256(parent / "checkpoint.pt"),
                                 manifest_sha256=file_sha256(parent / "manifest.json")),
                     conversion=dict(seed=seed + 103, perturbation_rms=0.0))
        template, converted = root / (name + "-template"), root / name
        snapshot(template, target, build_optimizer(target, optimizer_config()), stage, art, seed, train_batches, 0)
        convert_native_stage(parent, template, converted, art)
        old, _, old_id = _pair(parent)
        new, _, new_id = _pair(converted)
        before, _ = _restore_model(old, old_id, art)
        after, optimizer = _restore_model(new, new_id, art)
        assert new["step"] == 0 and not new["trace"] and not new["rows"]
        before.to(options.device)
        after.to(options.device)
        record = measure("native_" + kind, before, after, parity_batches, options, kind == "experts",
                         "growth_native.convert_native_stage")
        record.update(parent_completed_updates=old["step"], grown_completed_updates=new["step"])
        rows.append(record)
        if kind == "upcycle":
            optimizer = train_parent(after, train_batches)
            trained = root / "trained-sparse"
            snapshot(trained, after, optimizer, stage, art, seed, train_batches, 2)
            parent = trained
    return rows


def verify_sample(path, destination):
    """Verify the public ZIP plus all checksums; preserve attribution in local extraction."""
    if file_sha256(path) != SAMPLE_SHA:
        raise ValueError("Public sample ZIP hash mismatch")
    destination = Path(destination).resolve()
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts or "\\" in name:
                raise ValueError("Unsafe ZIP path")
        checks = archive.read("SHA256SUMS").decode().splitlines()
        if len(checks) != 240:
            raise ValueError("Expected the published 240 shard-file checksums")
        for line in checks:
            digest, name = line.split(maxsplit=1)
            if sha(archive.read(name.strip())) != digest:
                raise ValueError("Sample checksum failed: " + name)
        archive.extractall(destination)
    assert (destination / "ATTRIBUTION_code.md").is_file()
    return dict(zip_sha256=SAMPLE_SHA, verified_shard_files=240)


def real_inputs(sample_zip, directory, tokenizer, table, device, train_batch_count=2):
    """Use the normal G6 mixture loader/G5 adapter; do not redistribute the sample."""
    from week2.artifacts import Artifacts, P1536_SHA256
    from week2.mixture_source import load_loader, MixtureStream
    import yaml
    directory = Path(directory)
    sample = directory / "sample"
    provenance = verify_sample(sample_zip, sample)
    art = Artifacts(tokenizer, table, expected_tokenizer_sha=P1536_SHA256)
    provenance.update(artifacts=art.identity(), manifest_sha256=file_sha256(sample / "shards_manifest.json"),
                      attribution_sha256=file_sha256(sample / "ATTRIBUTION_code.md"))
    spec, _, _ = fixture_inputs(directory)
    spec.update(vocab_size=131072, ke_max_pos=32)
    spec.pop("kas_prior")  # The unmodified KAS initializer reads the released raw counts.
    inputs = {}
    for split in ("train", "validation"):
        batch_count = train_batch_count if split == "train" else 2
        cfg = dict(seed=2026,
                   shards=dict(roots=[str(sample / "shards")], split=split,
                               tokenizer_sha256=P1536_SHA256, eos_id=art.eos_id,
                               bos_id=art.bos_id, pad_id=art.pad_id, verify="full", missing="error"),
                   stages=[dict(from_batch=0, seq_len=8, rows=1)], total_batches=batch_count,
                   weights=dict(lanes={"english": 1.0}, always_on=[]), byte_table=str(table),
                   packing=dict(pool=16, always_on=dict(min_windows=64, max_windows=256,
                                                       span_batches=[2, 8], max_wait_batches=2)),
                   runtime=dict(snapshot_every=64, max_open_shards=256, resume_check_batches=2,
                                index_cache_dir=None))
        path = directory / (split + "-loader.yaml")
        path.write_text(yaml.safe_dump(cfg), encoding="utf8")
        loader = load_loader(path)
        stream = MixtureStream(loader, 1, 8)
        frozen = []
        for _ in range(batch_count):
            x, y, lengths, docs, pos = stream.next(device)
            frozen.append(dict(x=x.clone(), y=y.clone(), segments=(docs.clone(), pos.clone())))
        inputs[split] = frozen
        provenance[split] = dict(loader_manifest=stream.shard_manifest(),
                                 loader_config_sha256=stream.identity(),
                                 batch_sha256=[sha(b"".join(t.detach().cpu().numpy().tobytes()
                                                        for t in (b["x"], b["y"], *b["segments"]))) for b in frozen],
                                 scored_tokens=sum(int((b["y"] != -100).sum()) for b in frozen))
    provenance["scope"] = "English-only frozen training batches and two validation batches; mechanics, not a production mixture or quality evaluation"
    return spec, art, inputs, provenance



def production_upcycle(source, art, seed, epsilon, device):
    """Adapt existing audited full-shared converter to TSAI's R2 recipe.

    Existing converter scales partitioned W_down by expert count; undo that
    reference scaling before applying epsilon to the inherited/perturbed W_down.
    No other shared, head, attention or expert tensor is changed here.
    """
    import math
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    spec = copy.deepcopy(source.spec)
    width = spec["moe"]["ffn_hidden"]
    if width % 2:
        raise ValueError("Half-width routed experts require even dense FFN width")
    spec["moe"].update(num_experts=2, top_k=1, num_shared=1,
                        ffn_hidden=width // 2, shared_ffn_hidden=width)
    target = model_for(spec, art, seed + 1, device)
    policy = dict(seed=seed, perturbation_rms=0.01, router_std=0.01)
    state, base = build_dense_shared_upcycle(source, target, **policy)
    # Validate the inherited recipe through its normal strict loader first.
    load_dense_shared_upcycle(source, target, state, base, **policy)
    scaled = {key: value.detach().clone() for key, value in state.items()}
    for key in scaled:
        if ".moe.experts." in key and key.endswith(".down.weight"):
            scaled[key].mul_(epsilon / 2)
    target.load_state_dict(scaled, strict=True)
    return target, dict(epsilon=epsilon, perturbation_rms=0.01, router_std=0.01,
                        routed_experts=2, routed_width=width // 2, shared_width=width,
                        down_scaling="undo existing expert-count scaling, then multiply by epsilon",
                        base_conversion="growth_dense_shared.build_dense_shared_upcycle/load_dense_shared_upcycle",
                        parent_state_sha256=state_sha256(source.state_dict()),
                        grown_state_sha256=state_sha256(target.state_dict()))


def recover_transition(parent, grown, train_batches, eval_batches, options):
    """Evaluate after every update on the SAME fixed held-out bytes, up to 200."""
    step0 = measure("recovery_step0", parent, grown, eval_batches, options, False,
                    "production_upcycle or growth_depth")
    baseline = step0["parent_loss"]
    observations = [(0, step0["grown_loss"])]
    optimizer = build_optimizer(grown, optimizer_config())
    audit_optimizer(grown, optimizer)
    for step in range(1, options.recovery_steps + 1):
        if check_recovery(baseline, observations, max_steps=options.recovery_steps)["recovery_pass"]:
            break
        batch = train_batches[(step - 1) % len(train_batches)]
        grown.train()
        grown.clear_router_bias_load()
        optimizer.zero_grad(set_to_none=True)
        loss = scored_ntp_loss(grown, batch["x"], batch["y"], batch.get("segments"))
        (loss / int((batch["y"] != -100).sum())).backward()
        torch.nn.utils.clip_grad_norm_(grown.parameters(), 1.0)
        optimizer.step()
        grown.update_router_bias()
        result = measure_step0_parity(parent, grown, eval_batches,
                 lambda model, b: scored_ntp_loss(model, b["x"], b["y"], b.get("segments")),
                 atol=options.atol, rtol=options.rtol)
        observations.append((step, result["grown_loss"]))
    gate = check_recovery(baseline, observations, max_steps=options.recovery_steps)
    return dict(step0=step0, recovery=gate, optimizer=optimizer_config(),
                training_scope="cycles two fixed training batches; separate frozen evaluation batches; mechanics only")


def recovery_run(options):
    if not 1 <= options.recovery_steps <= 200:
        raise ValueError("recovery-steps must be in [1, 200]")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if options.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    rows = []
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        if options.sample_zip:
            spec, art, inputs, provenance = real_inputs(options.sample_zip, root,
                options.tokenizer.resolve(), options.byte_table.resolve(), options.device)
            train_batches, eval_batches = inputs["train"], inputs["validation"]
        else:
            spec, art, batches = fixture_inputs(root)
            train_batches = [{k: tuple(x.to(options.device) for x in v) if k == "segments" else v.to(options.device)
                              for k, v in b.items()} for b in batches]
            eval_batches = copy.deepcopy(train_batches)
            # Separate synthetic evaluation IDs; same masks/position layout.
            for b in eval_batches:
                b["x"] = (b["x"] + 3) % spec["vocab_size"]
                mask = b["y"] != -100
                b["y"][mask] = (b["y"][mask] + 3) % spec["vocab_size"]
            provenance = dict(scope="synthetic mechanics; separate shifted evaluation IDs")
        for seed in options.seeds:
            parent = model_for(spec, art, seed, options.device)
            train_parent(parent, train_batches)
            for epsilon in options.epsilon:
                grown, receipt = production_upcycle(parent, art, seed, epsilon, options.device)
                result = recover_transition(parent, grown, train_batches, eval_batches, options)
                result.update(seed=seed, epsilon=epsilon, transition="production_partitioned_upcycle", receipt=receipt)
                if epsilon == 0:
                    result["epsilon_zero_parity_pass"] = result["step0"]["absolute_difference"] <= 1e-6 and all(
                        b["absolute_difference"] <= 1e-6 for b in result["step0"]["batches"])
                rows.append(result)
                print(json.dumps(dict(seed=seed, epsilon=epsilon, transition=result["transition"],
                    step0_change=result["recovery"]["step0_change"],
                    recovered_at=result["recovery"]["recovered_at_step"],
                    recovery_pass=result["recovery"]["recovery_pass"])), flush=True)
                if not result["recovery"]["recovery_pass"]:
                    print(json.dumps(dict(seed=seed, epsilon=epsilon, transition="copied_depth_2_to_3",
                                          status="BLOCKED: preceding upcycle did not recover")), flush=True)
                    continue
                # Depth is a separate transition with its own immediate parent.
                depth_spec = copy.deepcopy(grown.spec)
                depth_spec.update(n_layer=3, attn_pattern=["G"] * 3)
                deeper = model_for(depth_spec, art, seed + 2, options.device)
                state, depth_receipt = build_depth_growth(grown, deeper, layer_map=[0, 1, 1])
                load_depth_growth(grown, deeper, state, depth_receipt, layer_map=[0, 1, 1])
                depth = recover_transition(grown, deeper, train_batches, eval_batches, options)
                depth.update(seed=seed, epsilon=epsilon, transition="copied_depth_2_to_3", layer_map=[0, 1, 1])
                rows.append(depth)
                print(json.dumps(dict(seed=seed, epsilon=epsilon, transition=depth["transition"],
                    step0_change=depth["recovery"]["step0_change"], recovered_at=depth["recovery"]["recovered_at_step"],
                    recovery_pass=depth["recovery"]["recovery_pass"])), flush=True)
    report = dict(schema="t05-r2-recovery/1", device=options.device, torch=str(torch.__version__),
                  parameter_dtype="float32", autocast="none", seeds=options.seeds,
                  provenance=provenance, records=rows,
                  scope="tiny mechanics proof, not production-shape or quality acceptance",
                  recovery_rule="grown held-out mean NLL <= immediate pre-transition mean NLL within 200 updates; zero slack")
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.write_bytes((json.dumps(report, indent=2, allow_nan=False)+"\n").encode())
    if any(not r["recovery"]["recovery_pass"] or not r.get("epsilon_zero_parity_pass", True) for r in rows):
        raise SystemExit("FAIL: recovery or epsilon-zero parity gate; evidence retained")
    print("Recovery proof PASS for measured configurations")



def run_matched_followup(options):
    """One predeclared setup, no LR/seed search. Dense control vs epsilon 0.1."""
    import yaml
    if not options.sample_zip or options.device != "cuda" or options.autocast != "none":
        raise ValueError("Matched follow-up requires published sample, CUDA, no autocast")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    recipe_file = TEAM / "configs/arms/dryrun2.yaml"
    recipe = yaml.safe_load(recipe_file.read_text())["optim"]
    optcfg = optimizer_config()
    optcfg.update({key: recipe[key] for key in ("muon_lr", "schedule", "warmup_frac", "decay_frac", "final_lr_frac")})
    plan = dict(parent_updates=256, continuation_updates=200, train_batches=128, epsilon=0.1,
                seeds=options.seeds, optimizer=optcfg, optimizer_source="configs/arms/dryrun2.yaml WSD fields; unchanged mechanics peak LRs",
                recipe_sha256=file_sha256(recipe_file),
                reset_policy="fresh optimizer in BOTH dense control and upcycle; WSD restarts per stage",
                hypothesis="Does recovery improve with varied training batches, a longer-trained parent and main WSD? Combined setup check, not a causal ablation.")
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.with_suffix(".plan.json").write_bytes((json.dumps(plan,indent=2)+"\n").encode())
    results = []
    with tempfile.TemporaryDirectory() as temporary:
        spec, art, inputs, provenance = real_inputs(options.sample_zip, Path(temporary),
              options.tokenizer.resolve(), options.byte_table.resolve(), options.device, train_batch_count=128)
        old = json.loads((TEAM / "lab5/readiness_r2/cpu_report.json").read_text())["recovery_gpu"]["provenance"]
        if provenance["validation"]["batch_sha256"] != old["validation"]["batch_sha256"]:
            raise ValueError("Fixed validation batches changed; follow-up refused")
        def evaluate(model):
            return measure_step0_parity(model, model, inputs["validation"],
                lambda m,b: scored_ntp_loss(m,b["x"],b["y"],b.get("segments")),
                atol=0.0,rtol=0.0)["parent_loss"]
        def update(model, optimizer, batch, step, total):
            model.train()
            model.clear_router_bias_load()
            optimizer.zero_grad(set_to_none=True)
            scale = lr_scale(step,total,optcfg)
            set_lr_scale(optimizer,scale)
            loss = scored_ntp_loss(model,batch["x"],batch["y"],batch.get("segments")) / int((batch["y"] != -100).sum())
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            optimizer.step()
            model.update_router_bias()
            return dict(step=step, train_loss=float(loss.detach()), preclip_grad_norm=float(norm),
                        lr_scale=scale, muon_lr=optcfg["muon_lr"]*scale, adamw_lr=optcfg["lr"]*scale)
        for seed in options.seeds:
            parent = model_for(spec,art,seed,options.device)
            opt = build_optimizer(parent,optcfg)
            audit_optimizer(parent,opt)
            source_trace = [dict(step=0,val_loss=evaluate(parent))]
            for step in range(1,257):
                row = update(parent,opt,inputs["train"][(step-1)%128],step,256)
                if step % 16 == 0:
                    row["val_loss"] = evaluate(parent)
                source_trace.append(row)
            baseline = evaluate(parent)
            print(json.dumps(dict(seed=seed,stage="parent",updates=256,baseline=baseline)),flush=True)
            for arm in ("dense_control","epsilon_0.1"):
                # Reset stochastic training RNG identically for paired continuations.
                if arm == "dense_control":
                    grown = copy.deepcopy(parent)
                    receipt = dict(kind="unchanged_dense_control")
                else:
                    grown,receipt = production_upcycle(parent,art,seed,0.1,options.device)
                torch.manual_seed(seed+700)
                optimizer = build_optimizer(grown,optcfg)
                audit_optimizer(grown,optimizer)
                observations = [(0,evaluate(grown))]
                trace = []
                for step in range(1,201):
                    row = update(grown,optimizer,inputs["train"][(step-1)%128],step,200)
                    row["val_loss"] = evaluate(grown)
                    observations.append((step,row["val_loss"]))
                    trace.append(row)
                    if step % 50 == 0:
                        print(json.dumps(dict(seed=seed,arm=arm,step=step,val_loss=row["val_loss"])),flush=True)
                result = dict(seed=seed,arm=arm,source_trace=source_trace,training_trace=trace,
                              parent_spec=public_spec(parent.spec),grown_spec=public_spec(grown.spec),receipt=receipt,
                              recovery=check_recovery(baseline,observations,max_steps=200))
                results.append(result)
                report = dict(plan=plan,device=options.device,torch=str(torch.__version__),parameter_dtype="float32",
                              autocast="none",provenance=provenance,records=results,
                              scope="matched setup rehearsal, not production-scale or isolated-factor evidence")
                options.out.write_bytes((json.dumps(report,indent=2,allow_nan=False)+"\n").encode())
                print(json.dumps(dict(seed=seed,arm=arm,recovered_at=result["recovery"]["recovered_at_step"],
                       final_loss=observations[-1][1],recovery_pass=result["recovery"]["recovery_pass"])),flush=True)
    if any(not r["recovery"]["recovery_pass"] for r in results):
        raise SystemExit("FAIL: matched follow-up contains unrecovered arms; evidence retained")
    print("Matched follow-up PASS for measured configurations")




def controlled_plan(seeds):
    """Factors are explicit; every nonbaseline arm changes exactly one."""
    baseline = dict(parent_updates=2, train_batches=2, schedule="constant")
    arms = dict(baseline=baseline,
                parent_only={**baseline,"parent_updates":256},
                data_only={**baseline,"train_batches":128},
                schedule_only={**baseline,"schedule":"wsd"})
    for name, factors in arms.items():
        differences = [key for key in baseline if factors[key] != baseline[key]]
        if len(differences) != (0 if name == "baseline" else 1):
            raise ValueError("Controlled arm changes more than one factor")
    return dict(seeds=seeds, arms=arms, epsilon=0.1, continuation_updates=200,
                parent_training_batches=2, parent_schedule="constant",
                peak_muon_lr=0.006,peak_adamw_lr=0.001,
                stochastic_seed_rule="capture RNG after baseline conversion; restore that same CPU/CUDA state for all arms",
                state_policy="fresh continuation optimizer in all arms; parent_only continues the common two-update parent with its optimizer and RNG",
                tolerance="zero slack diagnostic only; KE2 proxy tolerance and recovery interpretation pending",
                endpoint="report both first crossing by 200 and loss at 200; no official acceptance claim")


def run_controlled(options):
    import yaml
    if not options.sample_zip or options.device != "cuda" or options.autocast != "none":
        raise ValueError("Controlled rehearsal requires published sample, CUDA, no autocast")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    plan = controlled_plan(options.seeds)
    recipe_file = TEAM / "configs/arms/dryrun2.yaml"
    recipe = yaml.safe_load(recipe_file.read_text())["optim"]
    plan["wsd"] = {key:recipe[key] for key in ("schedule","warmup_frac","decay_frac","final_lr_frac")}
    plan["recipe_sha256"] = file_sha256(recipe_file)
    options.out.parent.mkdir(parents=True,exist_ok=True)
    options.out.with_suffix(".plan.json").write_bytes((json.dumps(plan,indent=2)+"\n").encode())
    records=[]
    with tempfile.TemporaryDirectory() as temporary:
        spec,art,inputs,provenance=real_inputs(options.sample_zip,Path(temporary),
            options.tokenizer.resolve(),options.byte_table.resolve(),options.device,train_batch_count=128)
        legacy=json.loads((TEAM / "lab5/readiness_r2/cpu_report.json").read_text())["recovery_gpu"]
        old=legacy["provenance"]
        if provenance["validation"]["batch_sha256"] != old["validation"]["batch_sha256"]:
            raise ValueError("Validation changed; controlled test refused")
        if provenance["train"]["batch_sha256"][:2] != old["train"]["batch_sha256"]:
            raise ValueError("Baseline training prefix changed; controlled test refused")
        def evaluate(model):
            return measure_step0_parity(model,model,inputs["validation"],
                lambda m,b:scored_ntp_loss(m,b["x"],b["y"],b.get("segments")),atol=0.0,rtol=0.0)["parent_loss"]
        def update(model,optimizer,batch,step,total,cfg):
            model.train(); model.clear_router_bias_load(); optimizer.zero_grad(set_to_none=True)
            scale=lr_scale(step,total,cfg); set_lr_scale(optimizer,scale)
            loss=scored_ntp_loss(model,batch["x"],batch["y"],batch.get("segments"))/int((batch["y"]!=-100).sum())
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            optimizer.step(); model.update_router_bias()
            return dict(step=step,train_loss=float(loss.detach()),preclip_grad_norm=float(norm),
                        lr_scale=scale,muon_lr=cfg["muon_lr"]*scale,adamw_lr=cfg["lr"]*scale)
        for seed in options.seeds:
            common=model_for(spec,art,seed,options.device)
            common_opt=train_parent(common,inputs["train"][:2])
            common_state=state_sha256(common.state_dict())
            common_rng=torch.get_rng_state(); common_cuda=torch.cuda.get_rng_state()
            common_opt_state=copy.deepcopy(common_opt.state_dict())
            common_loss=evaluate(common)
            reference=next(x for x in legacy["records"] if x["seed"]==seed and x["epsilon"]==0.1)
            if common_state != reference["step0"]["parent_state_sha256"]:
                raise ValueError("Historical two-update parent changed; baseline replay refused")
            continuation_rng=continuation_cuda=None
            for arm,factors in plan["arms"].items():
                parent=copy.deepcopy(common)
                parent_trace=[dict(step=2,val_loss=common_loss)]
                if factors["parent_updates"]>2:
                    optimizer=build_optimizer(parent,optimizer_config())
                    optimizer.load_state_dict(copy.deepcopy(common_opt_state))
                    torch.set_rng_state(common_rng); torch.cuda.set_rng_state(common_cuda)
                    for step in range(3,factors["parent_updates"]+1):
                        row=update(parent,optimizer,inputs["train"][(step-1)%2],step,factors["parent_updates"],optimizer_config())
                        if step%16==0 or step==factors["parent_updates"]:
                            row["val_loss"]=evaluate(parent)
                        parent_trace.append(row)
                parent_sha=state_sha256(parent.state_dict())
                if arm != "parent_only" and parent_sha != common_state:
                    raise ValueError("Controlled arms did not share the same source weights")
                baseline=evaluate(parent)
                grown,receipt=production_upcycle(parent,art,seed,0.1,options.device)
                grown_start=state_sha256(grown.state_dict())
                if arm == "baseline":
                    continuation_rng=torch.get_rng_state()
                    continuation_cuda=torch.cuda.get_rng_state()
                torch.set_rng_state(continuation_rng)
                torch.cuda.set_rng_state(continuation_cuda)
                cfg=optimizer_config()
                if factors["schedule"]=="wsd":
                    cfg.update(plan["wsd"])
                optimizer=build_optimizer(grown,cfg); audit_optimizer(grown,optimizer)
                observations=[(0,evaluate(grown))]; trace=[]
                for step in range(1,201):
                    row=update(grown,optimizer,inputs["train"][(step-1)%factors["train_batches"]],step,200,cfg)
                    row["val_loss"]=evaluate(grown)
                    observations.append((step,row["val_loss"]));trace.append(row)
                    if step%50==0:
                        print(json.dumps(dict(seed=seed,arm=arm,step=step,parent_loss=baseline,val_loss=row["val_loss"])),flush=True)
                recovery=check_recovery(baseline,observations,max_steps=200)
                result=dict(seed=seed,arm=arm,factors=factors,optimizer=cfg,parent_trace=parent_trace,
                            parent_state_sha256=parent_sha,grown_step0_state_sha256=grown_start,
                            parent_spec=public_spec(parent.spec),grown_spec=public_spec(grown.spec),receipt=receipt,
                            recovery=recovery,training_trace=trace,
                            endpoint_delta=observations[-1][1]-baseline,
                            end_within_zero_slack=observations[-1][1]<=baseline,
                            continuation_rng_sha256=sha(continuation_rng.numpy().tobytes()),
                            continuation_cuda_rng_sha256=sha(continuation_cuda.cpu().numpy().tobytes()),
                            continuation_batch_sha256=[provenance["train"]["batch_sha256"][k%factors["train_batches"]] for k in range(200)],
                            gate_status="PROVISIONAL DIAGNOSTIC, KE2 tolerance pending")
                if arm == "baseline":
                    old_points=reference["recovery"]["observations"]
                    result["historical_replay_max_abs"]=max(abs(q["loss"]-observations[q["step"]][1]) for q in old_points)
                records.append(result)
                report=dict(plan=plan,device=options.device,torch=str(torch.__version__),parameter_dtype="float32",
                            provenance=provenance,records=records,
                            scope="controlled tiny-model rehearsal; raw losses retained for KE2 threshold; not production acceptance")
                options.out.write_bytes((json.dumps(report,indent=2,allow_nan=False)+"\n").encode())
                print(json.dumps(dict(seed=seed,arm=arm,parent_loss=baseline,step0_change=recovery["step0_change"],
                    first_crossing=recovery["recovered_at_step"],endpoint_delta=result["endpoint_delta"],
                    end_within_zero_slack=result["end_within_zero_slack"])),flush=True)
    print("Controlled rehearsal COMPLETE; thresholds are provisional, see all positive and negative outcomes")


def plot_diagnostics(evidence, destination):
    """Optional static figure; training/parity paths do not depend on matplotlib."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = json.loads(Path(evidence).read_text())
    controlled = data.get("controlled_ofat")
    fig, axes = plt.subplots(3 if controlled else 2,2,figsize=(12,12 if controlled else 8),constrained_layout=True)
    a,b,c,d = list(axes.flat)[:4]
    for row in data["recovery_gpu"]["records"]:
        if row["epsilon"] == 0.1:
            baseline = row["recovery"]["parent_loss"]
            points = row["recovery"]["observations"]
            a.plot([x["step"] for x in points],[x["loss"]-baseline for x in points],label=str(row["seed"]))
    a.set(title="Original sample recovery: validation loss change",xlabel="Updates",ylabel="NLL minus parent baseline")
    seen = set()
    for row in data["matched_followup"]["records"]:
        seed,arm = row["seed"],row["arm"]
        color = "tab:blue" if seed == 1234 else "tab:orange"
        style = "--" if arm == "dense_control" else "-"
        label = f"{seed} {arm}"
        q = row["recovery"]
        b.plot([x["step"] for x in q["observations"]],
               [x["loss"]-q["parent_loss"] for x in q["observations"]],style,color=color,label=label)
        c.plot([x["step"] for x in row["training_trace"]],
               [x["train_loss"] for x in row["training_trace"]],style,color=color,label=label)
        if seed not in seen:
            points = [x for x in row["source_trace"] if "val_loss" in x]
            d.plot([x["step"] for x in points],[x["val_loss"] for x in points],color=color,label=str(seed))
            seen.add(seed)
    b.set(title="Matched follow-up: validation loss change",xlabel="Updates",ylabel="NLL minus parent baseline")
    c.set(title="Matched follow-up: training loss",xlabel="Updates",ylabel="Train mean NLL (varied batches)")
    d.set(title="Longer parent training: fixed validation loss",xlabel="Parent updates",ylabel="Validation mean NLL")
    for axis in (a,b):
        axis.axhline(0,color="black",linewidth=0.8)
    if controlled:
        colors={"baseline":"black","parent_only":"tab:blue","data_only":"tab:orange","schedule_only":"tab:green"}
        for axis,seed in zip(list(axes.flat)[4:],[1234,1235]):
            for row in controlled["records"]:
                if row["seed"] != seed:
                    continue
                q=row["recovery"]
                axis.plot([x["step"] for x in q["observations"]],
                          [x["loss"]-q["parent_loss"] for x in q["observations"]],
                          color=colors[row["arm"]],label=row["arm"])
            axis.axhline(0,color="gray",linewidth=0.8)
            axis.set(title=f"Controlled {seed}: per-arm parent baseline",xlabel="Updates",ylabel="NLL change; zero slack is provisional")
    for axis in axes.flat:
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    fig.suptitle("R2 tiny FP32 rehearsal: diagnostic curves, not production acceptance",fontsize=13)
    fig.savefig(destination,metadata={"Date":None})
    plt.close(fig)
    if Path(destination).suffix.lower() == ".svg":
        image = Path(destination)
        image.write_bytes(("\n".join(line.rstrip() for line in image.read_text().splitlines())+"\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recovery", action="store_true")
    parser.add_argument("--followup", action="store_true")
    parser.add_argument("--controlled", action="store_true")
    parser.add_argument("--plot-evidence", type=Path)
    parser.add_argument("--epsilon", type=float, nargs="+", default=[0.0, 0.1])
    parser.add_argument("--recovery-steps", type=int, default=200)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=1e-6)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--autocast", choices=["none", "bf16"], default="none")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1234, 1235])
    parser.add_argument("--heads", choices=["dense", "kas_v2"], nargs="+", default=["dense", "kas_v2"])
    parser.add_argument("--sample-zip", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--byte-table", type=Path)
    args = parser.parse_args()
    if args.sample_zip and not (args.tokenizer and args.byte_table):
        parser.error("--sample-zip requires --tokenizer and --byte-table")
    if args.plot_evidence:
        plot_diagnostics(args.plot_evidence,args.out)
        return
    if args.controlled:
        run_controlled(args)
        return
    if args.followup:
        run_matched_followup(args)
        return
    if args.recovery:
        if args.autocast != "none":
            parser.error("Recovery rehearsal currently requires FP32 without autocast")
        recovery_run(args)
        return
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    records = []
    for head in args.heads:
        for seed in args.seeds:
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                spec, art, batches = fixture_inputs(root, head)
                batches = [{k: tuple(x.to(args.device) for x in v) if k == "segments" else v.to(args.device)
                            for k, v in b.items()} for b in batches]
                group = conversion_cases(spec, art, batches, seed, args)
                group += native_case(spec, art, batches, batches, seed, args, root)
                for row in group:
                    row.update(seed=seed, head=head, parameter_dtype="float32", autocast=args.autocast)
                    records.append(row)
                    print(f"{seed} {head} {row['case']}: parent={row['parent_loss']:.10f} "
                          f"grown={row['grown_loss']:.10f} abs={row['absolute_difference']:.3g} "
                          f"rel={row['relative_difference']:.3g} within={row['within_tolerance']}", flush=True)
    sample_records = []
    sample_provenance = None
    if args.sample_zip:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            spec, art, inputs, sample_provenance = real_inputs(
                args.sample_zip, root, args.tokenizer.resolve(), args.byte_table.resolve(), args.device)
            for seed in args.seeds:
                case_root = root / str(seed)
                case_root.mkdir()
                group = native_case(spec, art, inputs["train"], inputs["validation"], seed, args, case_root)
                for row in group:
                    row.update(seed=seed, head="kas_v2", parameter_dtype="float32", autocast=args.autocast,
                               data="published sample-1pct; train and validation separate")
                    sample_records.append(row)
                    print(f"sample {seed} {row['case']}: parent={row['parent_loss']:.10f} "
                          f"grown={row['grown_loss']:.10f} abs={row['absolute_difference']:.3g} "
                          f"rel={row['relative_difference']:.3g} within={row['within_tolerance']}", flush=True)
    report = dict(source_sha256={str(p.relative_to(TEAM)): sha(p.read_bytes().replace(b"\r\n", b"\n"))
                                        for p in [Path(__file__), TEAM / "harness/week2/growth_loss_parity.py",
                                                  TEAM / "harness/week2/growth_native.py",
                                                  TEAM / "harness/week2/growth_experts.py",
                                                  TEAM / "harness/week2/model.py"]},
                  scope="CPU/config-input proof, not production-shape acceptance or quality evidence",
                  acceptance_tolerance="unspecified by TSAI; confirmation required", torch=str(torch.__version__),
                  device=args.device, needs_gpu_run=args.device != "cuda", records=records,
                  sample_provenance=sample_provenance, sample_records=sample_records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    if any(not r["within_tolerance"] for r in records + sample_records if r["function_preservation_expected"]):
        raise SystemExit("FAIL: a function-preserving case exceeded the supplied tolerance")
    print("CPU mechanics proof PASS. Non-preserving conversions remain diagnostic failures; TSAI tolerance pending.")


if __name__ == "__main__":
    main()
