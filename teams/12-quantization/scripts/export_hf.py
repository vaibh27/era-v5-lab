#!/usr/bin/env python3
"""G12 week 3: G5 checkpoint -> Hugging Face `GraniteMoeSharedForCausalLM` folder (docs/unsupported_parts.md, sections 8 and 9).

    python teams/12-quantization/scripts/export_hf.py --checkpoint <run dir | checkpoint.pt | model.safetensors> \\
        --out <hf dir> [--spec <manifest.json | spec.json | spec.yaml>] [--tokenizer tokenizer.json] [--verify 64]

The input is a checkpoint of G5's `LanguageModel` (teams/05-architecture/harness/week2/model.py):
  - a train_week2.py run folder (checkpoint.pt + manifest.json): nothing else is needed;
  - a checkpoint.pt ({"model": state_dict, ...}) or a bare state_dict in .pt / .safetensors (Team 07's
    export_safetensors), with --spec: a file that holds the model settings, either the `model` mapping itself or
    a mapping with it under `model` or `config.model` (manifest.json has it there).

The export is exact, not an approximation. Four rewrites:
  9.1  KE2 + projection -> one `V x d_model` table, built by running the harness module itself over every id
  9.3  `mtp_head` is dropped (next-token generation does not use it)
  9.4  q/k rows reordered per head from adjacent pairs to split halves (the RoPE layout of HF and vLLM; llama.cpp's
       converter permutes them back)
  9.6  the shared experts are merged into one SwiGLU of width S*h
and `attention_multiplier = head_dim ** -0.5` (9.5). Sizes are read from the tensor shapes and must agree with the
spec. Anything this export cannot represent stops it with a message: an attention gate (attn-4), partial RoPE
(attn-3), a local window or sink (attn-2), expert biases, or a tensor name it does not know.

router_bias (G5 #748, the selection bias of balance_gamma): a checkpoint from before it has none, which is fine. A
checkpoint that has it exports only if it is all zeros or `moe.bias_gamma` is 0 (then it is never used for routing);
the key is dropped and export_report.json says so. A non-zero bias with a non-zero bias_gamma stops the export:
GraniteMoeShared has no selection bias, so the exported model would pick other experts. --drop-router-bias exports
anyway and records the largest bias and a warning in export_report.json; A1 (and A3) then show how far routing differs
and A1 does not stop the export.

A kas_v2 checkpoint (G5 #717, `head.W_out`) exports too: the input codec x projection becomes embed_tokens [V, d], and
the head becomes lm_head.weight = beta[L_v] * (positions_v @ W_out.T) + tok_u @ tok_c [V, d], both in token-id order.
The head also has an output bias (head.unigram, one value per token) that GraniteMoeShared cannot carry: the export
stops unless --drop-head-bias is given, which exports without it and records its statistics and measured effect.

--target ernie4_5_moe writes `Ernie4_5_MoeForCausalLM` instead (Baidu's ERNIE 4.5 MoE; transformers, llama.cpp
`ernie4_5-moe`, vLLM). Its router routes the way G5's does: softmax scores, a selection-only bias added to them to pick
the top-k (`mlp.moe_statics.e_score_correction_bias`), and the unbiased scores of the picked experts, renormalized, as
the gates. So an active router_bias is kept, not refused (it is written as zeros when bias_gamma is 0, since G5 then
never reads it), and --drop-router-bias does not apply. RoPE rotates adjacent pairs, as G5 does, so 9.4 is not done.
The rest is as above: 9.1, 9.3, 9.6 (one shared MLP of width S*h), and `head_dim ** -0.5` is ERNIE's own scaling.
A kas_v2 head bias goes to lm_head.bias: the model is written with use_bias=True, which gives every other linear layer
a bias too, written as zeros. That folder is exact in transformers (4.57.x loads it strictly; 5.x loads it exactly but
lists the zero per-expert biases as unexpected keys, since its fused experts have no bias). llama.cpp's converter cannot
read it (the expert biases break its expert merge), and llama.cpp, Ollama and vLLM have no output bias for this
architecture, so for them export with --drop-head-bias (use_bias=False, no biases; the router bias stays exact).
The weights are in the original per-expert layout that transformers 4.57.x builds, llama.cpp's converter and vLLM read,
and transformers 5.x converts on load. The router weight and bias, and lm_head.bias, stay float32 at any --dtype: as
transformers keeps the router (`_keep_in_fp32_modules_strict`), since a bf16 bias could change which experts are
picked, and the unigram prior would move by up to 0.03 in bf16. llama.cpp's converter reads an ERNIE tokenizer as
SentencePiece; tokenizer/gguf_roundtrip.convert() (used by convert_frozen.py) switches it to the BPE vocabulary step
that the Granite converter already uses, besides forcing the pre-tokenizer.

--verify N runs test A1 of section 12: N random prompts through G5's model and through `transformers`'
GraniteMoeSharedForCausalLM (or Ernie4_5_MoeForCausalLM) loaded from the export, both fp32 on CPU. It exits 1 unless
the largest logit difference is below --verify-tol and the top-1 token is the same at every position.

Writes config.json, generation_config.json, model.safetensors (--dtype, default bf16) and export_report.json. With
--tokenizer it also copies tokenizer.json and writes tokenizer_config.json (--bos / --eos), so the folder loads with
AutoTokenizer and vLLM. Needs torch, transformers and safetensors (the converter venv of quantize_eval.py has them).
"""
from __future__ import annotations

import argparse, hashlib, json, math, shutil, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
HARNESS = REPO_ROOT / 'teams/05-architecture/harness'
SPEC_KEYS = ('n_head', 'rope_theta', 'norm_eps')          # not readable from tensor shapes
UNSUPPORTED = 'see teams/12-quantization/docs/unsupported_parts.md, section 10'
GRANITE, ERNIE = 'granite_moe_shared', 'ernie4_5_moe'
TARGETS = (GRANITE, ERNIE)
ERNIE_FP32 = ('.mlp.gate.weight', '.mlp.moe_statics.e_score_correction_bias', 'lm_head.bias')   # kept float32 at any --dtype


def load_reference(ref, state: dict) -> None:
    """Load a G5 state_dict into the harness model. A router_bias missing from the state (a checkpoint from before G5
    #748) starts at zero, as in the harness; a router_bias the model does not have is left out. Any other difference
    still fails."""
    import torch
    want = ref.state_dict()
    fill = {k: torch.zeros_like(v) for k, v in want.items() if k.endswith('.router_bias') and k not in state}
    ref.load_state_dict({k: v for k, v in {**state, **fill}.items() if k in want or not k.endswith('.router_bias')}, strict=True)


def router_bias_report(state: dict, spec: dict) -> dict:
    """What the checkpoint's router_bias does to routing: {present, max_abs, layer (of the largest), bias_gamma, active}."""
    keys = sorted(k for k in state if k.endswith('.router_bias'))
    worst = {k: float(state[k].abs().max()) for k in keys}
    layer = max(worst, key=worst.get) if worst else None
    gamma = spec['moe'].get('bias_gamma')
    return dict(present=bool(keys), max_abs=worst[layer] if layer else 0.0, layer=layer, bias_gamma=gamma,
                active=bool(layer and worst[layer] > 0 and gamma))  # G5 reads a missing bias_gamma as 0


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(16 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def find_checkpoint(path: Path) -> tuple[Path, Path | None]:
    """Return (weights file, spec file or None) for a run folder or a single file."""
    if path.is_dir():
        for name in ('checkpoint.pt', 'model.safetensors'):
            if (path / name).exists():
                manifest = path / 'manifest.json'
                return path / name, manifest if manifest.exists() else None
        sys.exit(f'{path}: no checkpoint.pt or model.safetensors in this folder')
    if not path.exists():
        sys.exit(f'{path}: no such checkpoint')
    manifest = path.with_name('manifest.json')
    return path, manifest if manifest.exists() else None


def load_state(weights: Path) -> dict:
    import torch
    if weights.suffix == '.safetensors':
        from safetensors.torch import load_file
        return load_file(str(weights))
    # weights_only=False: the harness checkpoint also holds Python and numpy RNG state. Load only your own files.
    obj = torch.load(weights, map_location='cpu', weights_only=False)
    state = obj.get('model', obj) if isinstance(obj, dict) else obj
    if not isinstance(state, dict) or not all(hasattr(v, 'shape') for v in state.values()):
        sys.exit(f'{weights}: expected a state_dict, or a dict with the state_dict under "model"')
    return state


def load_spec(path: Path | None) -> dict:
    """The harness `model` mapping, from manifest.json (config.model), a config (model) or the mapping itself."""
    if path is None:
        return {}
    text = Path(path).read_text(encoding='utf-8')
    if Path(path).suffix in ('.yaml', '.yml'):
        import yaml
        obj = yaml.safe_load(text)
    else:
        obj = json.loads(text)
    for keys in (('config', 'model'), ('model',)):
        node = obj
        for k in keys:
            node = node.get(k) if isinstance(node, dict) else None
        if isinstance(node, dict):
            return node
    return obj


def resolve_spec(state: dict, given: dict) -> dict:
    """The full harness spec: sizes from the tensor shapes, the rest from `given`. Stops on anything not exportable."""
    kas = is_kas(state)
    known = ('embedding.', 'blocks.', 'norm.weight', 'mtp_head.weight') + (('head.', 'codec.') if kas else ('head.weight',))
    strange = sorted(k for k in state if not k.startswith(known))
    if strange:
        sys.exit(f'not a G5 LanguageModel checkpoint: unknown tensors {strange[:5]}')
    for part, why in (('.attn.gate.', 'an attention output gate (attn-4)'), ('.attn.sink', 'attention sinks (attn-2)'),
                      ('.bias', 'bias tensors')):
        hit = [k for k in state if part in k or k.endswith(part)]
        if hit:
            sys.exit(f'cannot export {why}: {hit[0]}; {UNSUPPORTED}')
    vocab, width = (state['head.unigram'].shape[0], state['head.W_out'].shape[0]) if kas else state['head.weight'].shape
    n_layer = 1 + max(int(k.split('.')[1]) for k in state if k.startswith('blocks.'))
    moe = 'blocks.0.moe.'
    n_exp = state[moe + 'router.weight'].shape[0]
    n_shared = len({k.split('.')[4] for k in state if k.startswith(moe + 'shared.')})
    hidden = state[moe + 'experts.0.gate.weight'].shape[0]
    missing = [k for k in SPEC_KEYS if given.get(k) is None] + ([] if given.get('moe', {}).get('top_k') else ['moe.top_k'])
    if missing:
        sys.exit(f'the spec does not give {missing}: pass --spec (a run\'s manifest.json has them)')
    n_head = int(given['n_head'])
    head_dim = width // n_head
    n_kv = state['blocks.0.attn.k.weight'].shape[0] // head_dim
    if width % n_head or head_dim % 2 or state['blocks.0.attn.k.weight'].shape[0] % head_dim or n_head % n_kv:
        sys.exit(f'n_head {n_head} does not fit d_model {width} and the k projection {tuple(state["blocks.0.attn.k.weight"].shape)}')
    if given.get('rotary_fraction', 1.0) != 1.0:
        sys.exit(f'cannot export partial RoPE (attn-3, rotary_fraction {given["rotary_fraction"]}); {UNSUPPORTED}')
    if 'L' in (given.get('attn_pattern') or []):
        sys.exit(f'cannot export local-window layers (attn-2) yet; {UNSUPPORTED}')
    spec = dict(vocab_size=vocab, n_embd=width, n_layer=n_layer, n_head=n_head, n_kv_head=n_kv,
                rope_theta=float(given['rope_theta']), norm_eps=float(given['norm_eps']),
                block_size=int(given.get('block_size') or 0), mtp='mtp_head.weight' in state,
                moe=dict(num_experts=n_exp, num_shared=n_shared, top_k=int(given['moe']['top_k']), ffn_hidden=hidden, bias=False,
                         bias_gamma=given['moe'].get('bias_gamma')),
                **(dict(head_mode='kas_v2', ke_max_pos=int(state['embedding.rows'].shape[1]),
                        **({'kas_prior': given['kas_prior']} if given.get('kas_prior') else {})) if kas else {}))
    # the spec must not contradict the tensors: a wrong spec file would export a different model silently
    for key, got in (('vocab_size', vocab), ('n_embd', width), ('n_layer', n_layer), ('n_kv_head', n_kv)):
        if given.get(key) not in (None, got):
            sys.exit(f'spec says {key} = {given[key]}, the checkpoint has {got}')
    for key, got in (('num_experts', n_exp), ('num_shared', n_shared), ('ffn_hidden', hidden)):
        if given.get('moe', {}).get(key) not in (None, got):
            sys.exit(f'spec says moe.{key} = {given["moe"][key]}, the checkpoint has {got}')
    if not 1 <= spec['moe']['top_k'] <= n_exp:
        sys.exit(f'moe.top_k {spec["moe"]["top_k"]} is outside 1..{n_exp}')
    return spec


def is_kas(state: dict) -> bool:
    """A kas_v2 checkpoint (G5 #717): the codec, a 2,048-wide input projection and the KAS head instead of head.weight."""
    return 'head.W_out' in state


def kas_codec(state: dict):
    """The harness' fixed codec, checked against the constants stored in the checkpoint."""
    import torch
    sys.path.insert(0, str(HARNESS))
    from week2.kas_v2 import KASCodec
    codec = KASCodec()
    for k in ('G', 'Phi'):
        if 'codec.' + k in state and not torch.equal(state['codec.' + k].double(), getattr(codec, k)):
            sys.exit(f'codec.{k} of the checkpoint differs from the public #765 fixture: not the KAS V2 codec')
    return codec


def fold_kas_input(state: dict, width: int, chunk: int = 8192, dtype=None):
    """KAS input: byte codes (2,048) times the projection, for every id, by running the harness' KASInput in float64."""
    import torch
    sys.path.insert(0, str(HARNESS))
    from week2.kas_v2 import KASInput
    codec = kas_codec(state)
    rows, lengths = state['embedding.rows'], state['embedding.lengths']
    inp = KASInput(rows, lengths, width, codec).double()
    inp.projection.weight.data.copy_(state['embedding.projection.weight'].double())
    with torch.no_grad():
        return torch.cat([inp(torch.arange(i, min(i + chunk, len(rows)))).to(dtype or torch.float32) for i in range(0, len(rows), chunk)])


def fold_kas_head(state: dict, chunk: int = 8192, dtype=None):
    """KAS head -> (weight [V, d] in the original id order, bias [V]): logits = h @ weight.T + bias, exactly (float64):
    weight = beta[L_v] * (positions_v @ W_out.T) + tok_u @ tok_c, bias = unigram (G5's own identity in test_week2_kas_consumers)."""
    import torch
    codec = kas_codec(state)
    rows, lengths = state['embedding.rows'], state['embedding.lengths'].long()
    W, beta, U, C = (state[k].double() for k in ('head.W_out', 'head.beta', 'head.tok_u', 'head.tok_c'))
    with torch.no_grad():
        parts = []
        for i in range(0, len(rows), chunk):
            j = min(i + chunk, len(rows))
            pos = codec.positions(rows[i:j], lengths[i:j]).reshape(j - i, -1)
            parts.append((beta[lengths[i:j], None] * (pos @ W.t()) + U[i:j] @ C).to(dtype or torch.float32))
        return torch.cat(parts), state['head.unigram'].to(dtype or torch.float32)


def fold_ke2(state: dict, width: int, chunk: int = 8192, dtype=None):
    """9.1: the embedding of every id, from the harness module itself (so it includes its eps and std convention)."""
    import torch
    if is_kas(state):
        return fold_kas_input(state, width, chunk, dtype)
    sys.path.insert(0, str(HARNESS))
    from week2.model import KE2
    rows, lengths = state['embedding.rows'], state['embedding.lengths']
    ke2 = KE2(rows.numpy(), lengths.numpy(), width)
    ke2.projection.weight.data.copy_(state['embedding.projection.weight'].float())
    with torch.no_grad():
        return torch.cat([ke2(torch.arange(i, min(i + chunk, len(rows)))) for i in range(0, len(rows), chunk)])


def to_halves(w, n_heads: int):
    """9.4: per head, output rows (0, 1, 2, ...) -> (0, 2, 4, ..., 1, 3, 5, ...)."""
    import torch
    d = w.shape[0] // n_heads
    order = torch.cat((torch.arange(0, d, 2), torch.arange(1, d, 2)))
    return w.reshape(n_heads, d, -1)[:, order, :].reshape(w.shape).contiguous()


def convert_state(state: dict, spec: dict) -> dict:
    """G5 state_dict -> GraniteMoeShared state_dict (fp32)."""
    import torch
    f = lambda k: state[k].float()
    out = {'model.embed_tokens.weight': fold_ke2(state, spec['n_embd']),
           'model.norm.weight': f('norm.weight'), 'lm_head.weight': fold_kas_head(state)[0] if is_kas(state) else f('head.weight')}
    E, S = spec['moe']['num_experts'], spec['moe']['num_shared']
    for i in range(spec['n_layer']):
        g, h = f'blocks.{i}.', f'model.layers.{i}.'
        out[h + 'input_layernorm.weight'] = f(g + 'n1.weight')
        out[h + 'post_attention_layernorm.weight'] = f(g + 'n2.weight')
        out[h + 'self_attn.q_proj.weight'] = to_halves(f(g + 'attn.q.weight'), spec['n_head'])
        out[h + 'self_attn.k_proj.weight'] = to_halves(f(g + 'attn.k.weight'), spec['n_kv_head'])
        out[h + 'self_attn.v_proj.weight'] = f(g + 'attn.v.weight')
        out[h + 'self_attn.o_proj.weight'] = f(g + 'attn.o.weight')
        out[h + 'block_sparse_moe.router.layer.weight'] = f(g + 'moe.router.weight')
        ex = lambda part: torch.stack([f(f'{g}moe.experts.{e}.{part}.weight') for e in range(E)])
        out[h + 'block_sparse_moe.input_linear.weight'] = torch.cat((ex('gate'), ex('up')), dim=1)   # [E, 2h, d], gate first
        out[h + 'block_sparse_moe.output_linear.weight'] = ex('down')                                # [E, d, h]
        if S:  # 9.6: stack gate rows, stack up rows, concatenate down columns
            sh = lambda part, dim: torch.cat([f(f'{g}moe.shared.{s}.{part}.weight') for s in range(S)], dim=dim)
            out[h + 'shared_mlp.input_linear.weight'] = torch.cat((sh('gate', 0), sh('up', 0)), dim=0)
            out[h + 'shared_mlp.output_linear.weight'] = sh('down', 1)
    return out


def hf_config(spec: dict, bos_id, eos_id, pad_id, dtype: str):
    from transformers import GraniteMoeSharedConfig
    head_dim = spec['n_embd'] // spec['n_head']
    return GraniteMoeSharedConfig(
        vocab_size=spec['vocab_size'], hidden_size=spec['n_embd'], num_hidden_layers=spec['n_layer'],
        num_attention_heads=spec['n_head'], num_key_value_heads=spec['n_kv_head'],
        intermediate_size=spec['moe']['ffn_hidden'],
        shared_intermediate_size=spec['moe']['num_shared'] * spec['moe']['ffn_hidden'],
        num_local_experts=spec['moe']['num_experts'], num_experts_per_tok=spec['moe']['top_k'],
        hidden_act='silu', rms_norm_eps=spec['norm_eps'], rope_theta=spec['rope_theta'],
        position_embedding_type='rope', max_position_embeddings=spec['block_size'] or 2048,
        attention_multiplier=head_dim ** -0.5, embedding_multiplier=1.0, residual_multiplier=1.0, logits_scaling=1.0,
        attention_dropout=0.0, tie_word_embeddings=False, use_cache=True, output_router_logits=False,
        bos_token_id=bos_id, eos_token_id=eos_id, pad_token_id=pad_id, torch_dtype=dtype,
        architectures=['GraniteMoeSharedForCausalLM'])


def convert_state_ernie(state: dict, spec: dict, router_bias: bool, head_bias: bool) -> dict:
    """G5 state_dict -> Ernie4_5_MoeForCausalLM state_dict (fp32) in the original ERNIE 4.5 layout: one module per expert,
    the selection bias in mlp.moe_statics.e_score_correction_bias [1, E]. No q/k reordering (ERNIE's RoPE rotates
    adjacent pairs, as G5's does). router_bias: write G5's bias (it routes); otherwise zeros. head_bias: use_bias=True,
    so lm_head.bias = head.unigram and every other linear layer gets a zero bias."""
    import torch
    f = lambda k: state[k].float()
    W, b = fold_kas_head(state) if is_kas(state) else (f('head.weight'), None)
    out = {'model.embed_tokens.weight': fold_ke2(state, spec['n_embd']), 'model.norm.weight': f('norm.weight'), 'lm_head.weight': W}
    E, S = spec['moe']['num_experts'], spec['moe']['num_shared']
    for i in range(spec['n_layer']):
        g, h = f'blocks.{i}.', f'model.layers.{i}.'
        out[h + 'input_layernorm.weight'] = f(g + 'n1.weight')
        out[h + 'post_attention_layernorm.weight'] = f(g + 'n2.weight')
        for a, p in (('q', 'q_proj'), ('k', 'k_proj'), ('v', 'v_proj'), ('o', 'o_proj')):
            out[f'{h}self_attn.{p}.weight'] = f(f'{g}attn.{a}.weight')
        out[h + 'mlp.gate.weight'] = f(g + 'moe.router.weight')
        rb = state.get(g + 'moe.router_bias')
        out[h + 'mlp.moe_statics.e_score_correction_bias'] = (rb.float().clone() if router_bias and rb is not None
                                                              else torch.zeros(E))[None]
        for e in range(E):
            for part in ('gate', 'up', 'down'):
                out[f'{h}mlp.experts.{e}.{part}_proj.weight'] = f(f'{g}moe.experts.{e}.{part}.weight')
        if S:  # 9.6: stack gate rows, stack up rows, concatenate down columns
            for part, dim in (('gate', 0), ('up', 0), ('down', 1)):
                out[f'{h}mlp.shared_experts.{part}_proj.weight'] = torch.cat([f(f'{g}moe.shared.{s}.{part}.weight') for s in range(S)], dim=dim)
    if head_bias:
        out['lm_head.bias'] = b
        for k in [k for k in out if k.endswith('_proj.weight')]:
            out[k[:-len('weight')] + 'bias'] = torch.zeros(out[k].shape[0])
    return out


def hf_config_ernie(spec: dict, bos_id, eos_id, pad_id, dtype: str, use_bias: bool):
    from transformers import Ernie4_5_MoeConfig
    E, S, h = spec['moe']['num_experts'], spec['moe']['num_shared'], spec['moe']['ffn_hidden']
    # Every layer is MoE, so intermediate_size sizes no dense MLP. transformers and vLLM size the shared MLP as
    # moe_intermediate_size * moe_num_shared_experts; llama.cpp's converter (b11669, conversion/ernie.py) writes it as
    # intermediate_size // num_key_value_heads (Baidu's config convention). This value gives S*h to all three.
    return Ernie4_5_MoeConfig(
        vocab_size=spec['vocab_size'], hidden_size=spec['n_embd'], num_hidden_layers=spec['n_layer'],
        num_attention_heads=spec['n_head'], num_key_value_heads=spec['n_kv_head'], head_dim=spec['n_embd'] // spec['n_head'],
        intermediate_size=max(S, 1) * h * spec['n_kv_head'], hidden_act='silu', rms_norm_eps=spec['norm_eps'], rope_theta=spec['rope_theta'],
        max_position_embeddings=spec['block_size'] or 2048, use_bias=use_bias, tie_word_embeddings=False,
        moe_num_experts=E, moe_k=spec['moe']['top_k'], moe_intermediate_size=h, moe_num_shared_experts=S,
        moe_layer_start_index=0, moe_layer_end_index=spec['n_layer'] - 1, moe_layer_interval=1, moe_norm_min=1e-12,
        use_cache=True, bos_token_id=bos_id, eos_token_id=eos_id, pad_token_id=pad_id, torch_dtype=dtype,
        architectures=['Ernie4_5_MoeForCausalLM'])


def target_model(target: str, config):
    """An empty transformers model of the target architecture (its state_dict gives the key list and shapes)."""
    if target == ERNIE:
        from transformers import Ernie4_5_MoeForCausalLM as cls
    else:
        from transformers import GraniteMoeSharedForCausalLM as cls
    return cls(config)


def verify(state: dict, spec: dict, config, new_state: dict, n_prompts: int, tol: float, seed: int = 0,
           target: str = GRANITE) -> dict:  # state may hold router_bias
    """Test A1: G5's LanguageModel against transformers' GraniteMoeSharedForCausalLM (or Ernie4_5_MoeForCausalLM), fp32,
    random prompts. With the KAS head bias left out, A1 compares against G5 minus head.unigram and measures the bias apart."""
    import torch
    sys.path.insert(0, str(HARNESS))
    from week2.model import LanguageModel
    ref = LanguageModel(dict(spec, mtp='mtp_head.weight' in state), state['embedding.rows'].numpy(),
                        state['embedding.lengths'].numpy()).eval()
    load_reference(ref, state)
    hf = target_model(target, config).float().eval()
    hf.load_state_dict(new_state, strict=True)
    T = min(spec['block_size'] or 64, 64)
    gen = torch.Generator().manual_seed(seed)
    worst, same, total = 0.0, 0, 0
    kas = is_kas(state) and 'lm_head.bias' not in new_state
    eff = dict(same_top1=0, max_abs_logit_diff=0.0, kl_nats_sum=0.0)
    with torch.no_grad():
        for _ in range(n_prompts):
            ids = torch.randint(0, spec['vocab_size'], (1, T), generator=gen)
            a = ref(ids, torch.ones_like(ids, dtype=torch.bool))
            b = hf(input_ids=ids).logits
            if kas:   # the HF head has no output bias: A1 tests the fold without it, and the bias effect is measured apart
                full = a
                a = a - state['head.unigram'].float()
                eff['same_top1'] += (full.argmax(-1) == b.argmax(-1)).sum().item()
                eff['max_abs_logit_diff'] = max(eff['max_abs_logit_diff'], (full - b).abs().max().item())
                eff['kl_nats_sum'] += torch.nn.functional.kl_div(b.log_softmax(-1), full.log_softmax(-1), log_target=True,
                                                                 reduction='sum').item()
            worst = max(worst, (a - b).abs().max().item())
            # a position whose two best logits are within 2 x tol may flip within the tolerance, so it does not count against top-1
            top2 = a.topk(2, dim=-1).values
            same += ((a.argmax(-1) == b.argmax(-1)) | (top2[..., 0] - top2[..., 1] <= 2 * tol)).sum().item()
            total += T
    out = dict(test='A1', prompts=n_prompts, tokens_per_prompt=T, max_abs_logit_diff=worst, tolerance=tol,
               same_top1=same, positions=total, passed=bool(worst <= tol and same == total))
    if kas:
        out['head_bias_effect'] = dict(
            note='G5 model with its unigram bias against the export without it, same random prompts and random ids: not a trained model',
            same_top1=eff['same_top1'], positions=total, max_abs_logit_diff=eff['max_abs_logit_diff'],
            mean_kl_nats=eff['kl_nats_sum'] / total)
    return out


def split_fold_texts(texts_dir: Path, tokenizer_json: Path, tokens: int = 20000, calib_frac: float = 0.3, with_bytes: bool = False):
    """<lang>.txt files (one document per line) -> (calibration ids, held-out ids), one id list per language: documents are
    read up to `tokens` ids; the first `calib_frac` of them fit the head fold, the rest only scores it. Text is only read.
    with_bytes: also return the UTF-8 bytes of the held-out documents per language (for bits per byte)."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_json))
    calib, held, nbytes = [], [], []
    for path in sorted(Path(texts_dir).glob('*.txt')):
        c, h, n, nb = [], [], 0, 0
        for d in path.read_text(encoding='utf-8').split('\n'):
            if not d.strip():
                continue
            ids = tok.encode(d, add_special_tokens=False).ids
            if n + len(ids) > tokens:
                break
            if n < calib_frac * tokens:
                c.extend(ids)
            else:
                h.extend(ids); nb += len(d.encode('utf-8'))
            n += len(ids)
        if c and h:
            calib.append(c); held.append(h); nbytes.append(nb)
    if not calib:
        sys.exit(f'--fold-texts {texts_dir}: no <lang>.txt file with text for both fitting and scoring the fold')
    return (calib, held, nbytes) if with_bytes else (calib, held)


def fit_constant_direction(rows, ridge: float = 1e-4):
    """v minimising ||H v - 1||^2 + ridge * mean(diag(H^T H)) * ||v||^2 (float64); returns v and how constant H v is."""
    import torch
    H = torch.cat(rows).double()
    G = H.T @ H
    v = torch.linalg.solve(G + ridge * G.diagonal().mean() * torch.eye(G.shape[0], dtype=G.dtype), H.T @ torch.ones(len(H), dtype=H.dtype))
    hv = H @ v
    return v.float(), dict(rows=len(H), mean=round(hv.mean().item(), 5), std=round(hv.std().item(), 5),
                           p01=round(hv.quantile(0.01).item(), 4), p99=round(hv.quantile(0.99).item(), 4))


def fit_head_fold(state: dict, spec: dict, calib: list, held: list, window: int = 512, ridge: float = 1e-4, device: str = 'cpu') -> tuple:
    """Keep the KAS head's output bias in a head that has none. logits = W h + b; fit v with h . v ~ 1 over the final normalized
    hidden states h of G5's model on the calibration ids, then lm_head' = W + b v^T gives W' h = W h + b (h . v). Exact if h has a
    constant direction. Returns (v [d], report): the fit, and on the held-out ids the cost of the head bias dropped and of the fold,
    both against G5 with its bias (nats per token, top-1 agreement, KL), computed on G5's own fp32 forward pass."""
    import torch
    import torch.nn.functional as F
    if device == 'cuda' and not torch.cuda.is_available():   # quantize_eval.py's conversion venv has a CPU-only torch
        print('WARNING: --fold-device cuda but this torch has no CUDA: the fold is fitted on the CPU', flush=True)
        device = 'cpu'
    sys.path.insert(0, str(HARNESS))
    from week2.model import LanguageModel
    ref = LanguageModel(dict(spec, mtp='mtp_head.weight' in state), state['embedding.rows'].numpy(),
                        state['embedding.lengths'].numpy()).float().eval()
    load_reference(ref, state)
    ref = ref.to(device)
    b = state['head.unigram'].float().to(device)
    grabbed = []
    hook = ref.norm.register_forward_hook(lambda mod, inp, out: grabbed.append(out.detach().reshape(-1, out.shape[-1])))

    def chunks(ids):
        for i in range(0, len(ids) - 1, window):
            c = ids[i:i + window + 1]
            if len(c) > 1:
                yield torch.tensor(c[:-1], device=device)[None], torch.tensor(c[1:], device=device)

    with torch.no_grad():
        for ids in calib:
            for x, _ in chunks(ids):
                ref(x, torch.ones_like(x, dtype=torch.bool))
        v, fit = fit_constant_direction(grabbed)
        grabbed.clear()
        acc = {k: dict(nll=0.0, same=0, kl=0.0) for k in ('dropped', 'folded')}
        nll_full, n = 0.0, 0
        for ids in held:
            for x, y in chunks(ids):
                full = ref(x, torch.ones_like(x, dtype=torch.bool))[0].float()
                h = grabbed.pop()
                lp = {'full': F.log_softmax(full, -1), 'dropped': F.log_softmax(full - b, -1),
                      'folded': F.log_softmax(full - b + (h @ v)[:, None] * b, -1)}
                nll_full += -lp['full'].gather(1, y[:, None]).sum().item()
                for k in acc:
                    acc[k]['nll'] += -lp[k].gather(1, y[:, None]).sum().item()
                    acc[k]['same'] += (lp[k].argmax(-1) == lp['full'].argmax(-1)).sum().item()
                    acc[k]['kl'] += (lp['full'].exp() * (lp['full'] - lp[k])).sum().item()
                n += len(y)
    hook.remove()
    v = v.cpu()
    rep = dict(method='lm_head weight W + b v^T, v fitted so that h . v is about 1 on the calibration ids (approximate)',
               calibration_tokens=sum(len(i) for i in calib), held_out_tokens=n, window=window, ridge=ridge, fit=fit, device=device,
               nats_per_token_full=round(nll_full / n, 5))
    for k in acc:
        rep[k] = dict(extra_nats_per_token=round((acc[k]['nll'] - nll_full) / n, 5), top1_agreement=round(acc[k]['same'] / n, 4),
                      mean_kl_nats=round(acc[k]['kl'] / n, 5))
    return v, rep


def token_id(tokenizer_json: Path, token: str):
    """The id of an added (special) token, or None."""
    tok = json.loads(Path(tokenizer_json).read_text(encoding='utf-8'))
    return next((a['id'] for a in tok.get('added_tokens', []) if a['content'] == token), None)


def export(checkpoint: Path, out: Path, spec_path: Path | None = None, tokenizer: Path | None = None,
           bos: str = '<|begin_of_text|>', eos: str = '<|endoftext|>', pad: str = '<|pad|>', dtype: str = 'bf16',
           n_verify: int = 0, tol: float = 1e-3, drop_router_bias: bool = False, drop_head_bias: bool = False,
           target: str = GRANITE, fold_head_bias: bool = False, fold_texts: Path | None = None, fold_ids: tuple | None = None,
           fold_tokens: int = 20000, fold_window: int = 512, fold_calib_frac: float = 0.3, fold_device: str = 'cpu') -> dict:
    import torch
    from safetensors.torch import save_file
    if target not in TARGETS:
        sys.exit(f'unknown --target {target!r}: one of {", ".join(TARGETS)}')
    ernie = target == ERNIE
    if fold_head_bias:   # the bias is not written; it is folded into lm_head.weight after A1 (which tests the unfolded wiring)
        if not (fold_texts or fold_ids):
            sys.exit('--fold-head-bias needs --fold-texts <dir of <lang>.txt files> to fit the fold')
        if fold_texts and not tokenizer:
            sys.exit('--fold-texts needs --tokenizer to turn the text into ids')
        drop_head_bias = True
    if ernie and drop_router_bias:
        sys.exit('--drop-router-bias is for --target granite_moe_shared: Ernie4_5_MoeForCausalLM has a selection bias, so the '
                 'router_bias is exported as it is')
    weights, found_spec = find_checkpoint(Path(checkpoint))
    state = load_state(weights)
    spec = resolve_spec(state, load_spec(spec_path or found_spec))
    rb = router_bias_report(state, spec)
    if rb['active'] and not drop_router_bias and not ernie:
        sys.exit(f'refusing: {rb["layer"]} is not zero (largest absolute value {rb["max_abs"]:.3g}, bias_gamma {rb["bias_gamma"]}). '
                 f'The router_bias picks the experts in G5, and GraniteMoeShared (Hugging Face and llama.cpp) has no selection bias, '
                 f'so the exported model would route differently from the checkpoint. --drop-router-bias exports anyway; '
                 f'A1 and A3 then show the difference.')
    kas_bias = None
    if is_kas(state):
        u = state['head.unigram'].float()
        kas_bias = dict(max_abs=float(u.abs().max()), std=float(u.std()), mean=float(u.mean()), min=float(u.min()), max=float(u.max()))
        if fold_head_bias and kas_bias['max_abs'] == 0:
            sys.exit('--fold-head-bias: the head bias is all zero, there is nothing to fold')
        if kas_bias['max_abs'] > 0 and not drop_head_bias and not ernie:
            sys.exit(f'refusing: the KAS V2 head has an output bias (head.unigram, one value per token, largest absolute value '
                     f'{kas_bias["max_abs"]:.3g}, std {kas_bias["std"]:.3g}), and GraniteMoeShared (Hugging Face and llama.cpp) has no lm_head bias. '
                     f'The exported model would score every token without its log prior. --drop-head-bias exports anyway and records '
                     f'the bias statistics and its measured effect in export_report.json.')
    ids = {name: token_id(tokenizer, tok) if tokenizer else None for name, tok in (('bos', bos), ('eos', eos), ('pad', pad))}
    if tokenizer:
        n_tok = 1 + max(max(json.loads(Path(tokenizer).read_text(encoding='utf-8'))['model']['vocab'].values()),
                        max(i for i in ids.values() if i is not None) if any(i is not None for i in ids.values()) else 0)
        if n_tok > spec['vocab_size']:
            sys.exit(f'the tokenizer has {n_tok:,} ids, the checkpoint\'s head {spec["vocab_size"]:,}')
        for name in ('bos', 'eos'):
            if ids[name] is None:
                sys.exit(f'{tokenizer}: no special token {dict(bos=bos, eos=eos)[name]!r} (set --{name})')
    torch_dtype = dict(bf16=torch.bfloat16, fp32=torch.float32)[dtype]
    keep_head_bias = ernie and kas_bias is not None and kas_bias['max_abs'] > 0 and not drop_head_bias
    if ernie:
        config = hf_config_ernie(spec, ids['bos'], ids['eos'], ids['pad'], dict(bf16='bfloat16', fp32='float32')[dtype], keep_head_bias)
        new_state = convert_state_ernie(state, spec, router_bias=rb['active'], head_bias=keep_head_bias)
    else:
        config = hf_config(spec, ids['bos'], ids['eos'], ids['pad'], dict(bf16='bfloat16', fp32='float32')[dtype])
        new_state = convert_state(state, spec)
    # the target key list and shapes come from transformers itself; both must match before anything is written
    want = {k: tuple(v.shape) for k, v in target_model(target, config).state_dict().items()}
    have = {k: tuple(v.shape) for k, v in new_state.items()}
    if want != have:
        diff = sorted(set(want) ^ set(have)) or [f'{k}: {have[k]} != {want[k]}' for k in want if have[k] != want[k]]
        arch = config.architectures[0]
        hint = (' (this export writes the per-expert layout of transformers 4.57.x; 5.x builds fused experts but loads the '
                'written folder)' if ernie else '')
        sys.exit(f'export does not match transformers\' {arch}: {diff[:5]}{hint}')
    report = dict(target=target, checkpoint=str(weights), checkpoint_sha256=file_sha256(weights), spec=spec, dtype=dtype,
                  parameters=sum(v.numel() for v in new_state.values()),
                  dropped=sorted(k for k in state if k == 'mtp_head.weight' or k.startswith(('embedding.', 'codec.'))
                                 or (k.endswith('.router_bias') and not (ernie and rb['active']))
                                 or (kas_bias is not None and k.startswith('head.') and not (keep_head_bias and k == 'head.unigram'))),
                  token_ids=ids)
    if ernie:
        rb_action = ('kept: mlp.moe_statics.e_score_correction_bias, selection only, as in G5' if rb['active']
                     else 'absent from the checkpoint: e_score_correction_bias written as zeros' if not rb['present']
                     else 'all zero: e_score_correction_bias written as zeros' if rb['max_abs'] == 0
                     else 'bias_gamma is 0 or not set, so it never picked an expert: e_score_correction_bias written as zeros')
    else:
        rb_action = ('absent from the checkpoint' if not rb['present'] else 'dropped with --drop-router-bias' if rb['active']
                     else 'dropped: all zero' if rb['max_abs'] == 0 else 'dropped: bias_gamma is 0 or not set, so it never picked an expert')
    report['router_bias'] = dict(
        rb, action=rb_action,
        **({'warning': f'routing differs from the checkpoint: {rb["layer"]} has max |router_bias| {rb["max_abs"]:.3g} (bias_gamma '
                       f'{rb["bias_gamma"]}), which GraniteMoeShared cannot represent. Read A1 and A3 with that in mind.'}
           if rb['active'] and not ernie else {}))
    if rb['active'] and not ernie: print('WARNING:', report['router_bias']['warning'], flush=True)
    if kas_bias is not None:
        if keep_head_bias:
            head_bias = dict(kas_bias, action='kept as lm_head.bias (use_bias=True; the other linear layers get zero biases)',
                             note='exact in transformers; llama.cpp\'s converter cannot read this folder, and llama.cpp, Ollama '
                                  'and vLLM have no output bias for ernie4_5_moe: for them export with --drop-head-bias')
        else:
            head_bias = dict(kas_bias, action='dropped with --drop-head-bias' if kas_bias['max_abs'] > 0 else 'all zero, dropped',
                             **({'warning': 'the export has no unigram output bias: logits differ from the checkpoint by head.unigram '
                                            '(see verify.head_bias_effect)'} if kas_bias['max_abs'] > 0 else {}))
        report['kas_v2'] = dict(folded='input codec x projection -> embed_tokens [V, d]; head -> lm_head.weight [V, d] in id order',
                                head_bias=head_bias)
        if 'warning' in head_bias and not fold_head_bias: print('WARNING:', head_bias['warning'], flush=True)
    if n_verify:
        report['verify'] = verify(state, spec, config, new_state, n_verify, tol, target=target)
        if kas_bias is not None and 'head_bias_effect' in report['verify']:
            report['kas_v2']['head_bias']['effect'] = report['verify']['head_bias_effect']
        v = report['verify']
        print(f'A1: max logit difference {v["max_abs_logit_diff"]:.3g} (limit {tol:g}), same top-1 on '
              f'{v["same_top1"]}/{v["positions"]} positions: {"PASS" if v["passed"] else "FAIL"}', flush=True)
        if not v['passed'] and not (rb['active'] and not ernie):   # with --drop-router-bias a difference is expected and is in the report
            sys.exit(1)
        if rb['active'] and not ernie:
            # A1 on G5 with its router_bias set to zero, as the export routes: this tests the wiring alone, so it must pass
            zeroed = {k: torch.zeros_like(t) if k.endswith('.router_bias') else t for k, t in state.items()}
            w = report['verify_zero_router_bias'] = verify(zeroed, spec, config, new_state, n_verify, tol, target=target)
            w.pop('head_bias_effect', None)
            print(f'A1 with router_bias zeroed: max logit difference {w["max_abs_logit_diff"]:.3g} (limit {tol:g}), same top-1 on '
                  f'{w["same_top1"]}/{w["positions"]} positions: {"PASS" if w["passed"] else "FAIL"}', flush=True)
            if not w['passed']:
                sys.exit(1)
    fold_v = None
    if fold_head_bias:
        if not is_kas(state):
            sys.exit('--fold-head-bias is for a KAS V2 checkpoint (head.unigram)')
        calib, held = fold_ids if fold_ids else split_fold_texts(fold_texts, tokenizer, fold_tokens, fold_calib_frac)
        fold_v, fr = fit_head_fold(state, spec, calib, held, fold_window, device=fold_device)
        new_state['lm_head.weight'] = new_state['lm_head.weight'].float() + state['head.unigram'].float()[:, None] * fold_v[None, :]
        report['kas_v2']['head_bias'] = dict(kas_bias, action='folded into lm_head.weight: W + b v^T (approximate; no bias tensor is written)',
                                             fold=fr, note='A1 compares the unfolded export with G5 minus the bias; the fold is scored on held-out ids')
        report['fold_head_bias'] = dict(v_file='head_fold_v.safetensors', v_sha256=None)
        print(f'head bias folded: h.v mean {fr["fit"]["mean"]} std {fr["fit"]["std"]}; on {fr["held_out_tokens"]:,} held-out ids the extra '
              f'nats per token against G5 with its bias are {fr["folded"]["extra_nats_per_token"]} (bias dropped: '
              f'{fr["dropped"]["extra_nats_per_token"]}), top-1 {fr["folded"]["top1_agreement"]} (dropped {fr["dropped"]["top1_agreement"]})', flush=True)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    config.save_pretrained(out)
    if fold_v is not None:
        save_file({'v': fold_v.contiguous()}, str(out / 'head_fold_v.safetensors'), metadata={'format': 'pt'})
        report['fold_head_bias']['v_sha256'] = file_sha256(out / 'head_fold_v.safetensors')
    (out / 'generation_config.json').write_text(json.dumps(
        {k: v for k, v in dict(bos_token_id=ids['bos'], eos_token_id=ids['eos'], pad_token_id=ids['pad']).items()
         if v is not None}, indent=2) + '\n', encoding='utf-8')
    keep32 = ERNIE_FP32 if ernie else ()
    save_file({k: v.to(torch.float32 if k.endswith(keep32) else torch_dtype).contiguous() for k, v in new_state.items()},
              str(out / 'model.safetensors'), metadata={'format': 'pt'})
    if tokenizer:
        shutil.copyfile(tokenizer, out / 'tokenizer.json')
        # nothing is added when encoding (as in teams/03-tokenizer/release/tokenizer_config.json)
        roles = dict(tokenizer_class='PreTrainedTokenizerFast', bos_token=bos, eos_token=eos,
                     pad_token=pad if ids['pad'] is not None else None)
        (out / 'tokenizer_config.json').write_text(json.dumps(
            dict({k: v for k, v in roles.items() if v}, add_bos_token=False, add_eos_token=False,
                 clean_up_tokenization_spaces=False), indent=2) + '\n', encoding='utf-8')
        report['tokenizer_sha256'] = file_sha256(tokenizer)
    (out / 'export_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'exported {report["parameters"]:,} parameters ({dtype}) to {out}', flush=True)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', type=Path, required=True, help='run folder, checkpoint.pt or model.safetensors')
    ap.add_argument('--out', type=Path, required=True, help='folder for the Hugging Face model')
    ap.add_argument('--spec', type=Path, help='model settings (manifest.json, or a json/yaml with the model mapping)')
    ap.add_argument('--tokenizer', type=Path, help='tokenizer.json to put in the folder')
    ap.add_argument('--bos', default='<|begin_of_text|>')
    ap.add_argument('--eos', default='<|endoftext|>', help='end of document in the frozen tokenizer')
    ap.add_argument('--pad', default='<|pad|>')
    ap.add_argument('--dtype', choices=['bf16', 'fp32'], default='bf16')
    ap.add_argument('--verify', type=int, default=0, metavar='N', help='run test A1 on N random prompts first')
    ap.add_argument('--verify-tol', type=float, default=1e-3, help='largest fp32 logit difference allowed in A1')
    ap.add_argument('--drop-router-bias', action='store_true', help='export a checkpoint whose router_bias is not zero, '
                    'although the exported model routes differently (recorded in export_report.json)')
    ap.add_argument('--drop-head-bias', action='store_true', help='export a KAS V2 checkpoint without its output bias (head.unigram), '
                    'which GraniteMoeShared cannot carry; the bias statistics and effect go to export_report.json. With '
                    '--target ernie4_5_moe: the folder for llama.cpp, Ollama and vLLM (no biases)')
    ap.add_argument('--target', choices=TARGETS, default=GRANITE, help='architecture to write (default granite_moe_shared); '
                    'ernie4_5_moe keeps the router bias, and the KAS head bias unless --drop-head-bias')
    ap.add_argument('--fold-head-bias', action='store_true', help='keep the KAS head bias: fold it into lm_head.weight as W + b v^T, '
                    'v fitted on --fold-texts (approximate; implies no bias tensor, as --drop-head-bias)')
    ap.add_argument('--fold-texts', type=Path, help='folder of <lang>.txt files (one document per line) to fit and score the fold')
    ap.add_argument('--fold-tokens', type=int, default=20000, help='ids read per language')
    ap.add_argument('--fold-window', type=int, default=512)
    ap.add_argument('--fold-calib-frac', type=float, default=0.3, help='share of the ids that fits the fold; the rest scores it')
    ap.add_argument('--fold-device', choices=('cpu', 'cuda'), default='cpu', help='device of the forward passes that fit and score the fold')
    a = ap.parse_args()
    export(a.checkpoint, a.out, a.spec, a.tokenizer, a.bos, a.eos, a.pad, a.dtype, a.verify, a.verify_tol, a.drop_router_bias,
           a.drop_head_bias, a.target, a.fold_head_bias, a.fold_texts, None, a.fold_tokens, a.fold_window, a.fold_calib_frac, a.fold_device)


if __name__ == '__main__':
    main()
