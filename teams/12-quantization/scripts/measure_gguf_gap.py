#!/usr/bin/env python3
"""Native model against GGUF files, on the same held-out token ids: bits per byte, top-1 agreement and KL (G12, T12 R1).

    python measure_gguf_gap.py --checkpoint <model.safetensors | run dir> --tokenizer tokenizer.json --texts <dir of <lang>.txt> \\
        --gguf bf16=<bf16.gguf> --gguf Q8_0=<q8.gguf> ... --out gap.json [--tokens 20000] [--calib-frac 0.3] [--window 512] [--ngl 0]

The native model is G5's own LanguageModel in fp32 with its head bias, so a GGUF without the bias shows the cost of the dropped bias
(+0.7 bits per byte on dry run 2) and a GGUF made with export_hf.py --fold-head-bias shows what the fold leaves. Every GGUF is scored on
the ids the export left out of its fit (the same split as export_hf.split_fold_texts, so the held-out ids are never fitted). Both sides
see the same ids and the same windows, so the bits per byte differ only by the model. The first GGUF named is the baseline (bf16): the
report gives each other format against it as well as against the native model. Text is only read; nothing of it is written.
Needs llama-cpp-python (0.3.36) for the GGUF side.
"""
from __future__ import annotations

import argparse, hashlib, json, math, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def score_window(native, other, y) -> dict:
    """nats of the next tokens `y` under both models, top-1 agreement and KL(native || other); logits [T, V]."""
    import torch
    import torch.nn.functional as F
    a, b = F.log_softmax(native.float(), -1), F.log_softmax(other.float(), -1)
    return dict(nll_native=-a.gather(1, y[:, None]).sum().item(), nll_other=-b.gather(1, y[:, None]).sum().item(),
                same_top1=(a.argmax(-1) == b.argmax(-1)).sum().item(), kl=(a.exp() * (a - b)).sum().item(), n=len(y))


def cap_logits(z, cap):
    """The logit softcap of training and of the team's eval: cap * tanh(z / cap). None leaves the logits as they are."""
    import torch
    return z if cap is None else cap * torch.tanh(z.float() / cap)


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def bits_per_byte(nll_nats: float, n_bytes: int) -> float:
    return nll_nats / (math.log(2) * n_bytes)


def gguf_logits(llm, ids):
    """Logits [T, V] of a llama-cpp-python model (logits_all=True) for the context `ids`, no BOS added."""
    import numpy as np
    import torch
    llm.reset()
    llm.eval(ids)
    return torch.from_numpy(np.array(llm.scores[:len(ids)], dtype=np.float32))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--spec', type=Path)
    ap.add_argument('--tokenizer', type=Path, required=True)
    ap.add_argument('--texts', type=Path, required=True)
    ap.add_argument('--gguf', action='append', required=True, metavar='NAME=PATH', help='the first one is the baseline (bf16)')
    ap.add_argument('--tokens', type=int, default=20000)
    ap.add_argument('--calib-frac', type=float, default=0.3)
    ap.add_argument('--window', type=int, default=512)
    ap.add_argument('--ngl', type=int, default=0, help='layers of the GGUF on the GPU (needs a CUDA build of llama-cpp-python)')
    ap.add_argument('--device', choices=('cpu', 'cuda'), default='cpu', help='device of the native model')
    ap.add_argument('--softcap', type=float, help='also score with this logit softcap (15 in training and eval): both sides capped by the harness, and the native model capped against the GGUF runtime without it')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()

    import torch
    import export_hf
    from llama_cpp import Llama
    sys.path.insert(0, str(export_hf.HARNESS))
    from week2.model import LanguageModel
    ggufs = [tuple(g.split('=', 1)) for g in a.gguf]
    weights, manifest = export_hf.find_checkpoint(a.checkpoint)
    state = export_hf.load_state(weights)
    spec = export_hf.resolve_spec(state, export_hf.load_spec(a.spec or manifest))
    ref = LanguageModel(dict(spec, mtp='mtp_head.weight' in state), state['embedding.rows'].numpy(),
                        state['embedding.lengths'].numpy()).float().eval()
    export_hf.load_reference(ref, state)
    ref = ref.to(a.device)
    _, held, nbytes = export_hf.split_fold_texts(a.texts, a.tokenizer, a.tokens, a.calib_frac, with_bytes=True)
    langs = sorted(p.stem for p in Path(a.texts).glob('*.txt'))
    llms = {n: Llama(model_path=p, n_ctx=a.window, n_batch=a.window, n_gpu_layers=a.ngl, logits_all=True, verbose=False) for n, p in ggufs}
    # modes: (cap on the native logits, cap on the GGUF logits). raw = no cap anywhere; harness = the harness caps both;
    # runtime_without_cap = the native model capped (as trained and evaluated) against a GGUF runtime that has no cap
    modes = {'raw': (None, None)}
    if a.softcap:
        modes.update(harness=(a.softcap, a.softcap), runtime_without_cap=(a.softcap, None))
    zero = lambda: {m: {n: dict(nll=0.0, same=0, kl=0.0) for n in llms} for m in modes}
    tot, tot_native = zero(), {m: dict(nll=0.0, bytes=0, n=0) for m in modes}
    per_lang = {m: {} for m in modes}
    for lang, ids, nb in zip(langs, held, nbytes):
        acc = zero()
        nat, n_tok = {m: 0.0 for m in modes}, 0
        for i in range(0, len(ids) - 1, a.window):
            chunk = ids[i:i + a.window + 1]
            if len(chunk) < 2:
                continue
            x, y = torch.tensor(chunk[:-1])[None], torch.tensor(chunk[1:])
            with torch.no_grad():
                xd = x.to(a.device)
                native = ref(xd, torch.ones_like(xd, dtype=torch.bool))[0].float().cpu()
            for n, llm in llms.items():
                g = gguf_logits(llm, chunk[:-1])
                for m, (cn, cg) in modes.items():
                    s = score_window(cap_logits(native, cn), cap_logits(g, cg), y)
                    acc[m][n]['nll'] += s['nll_other']; acc[m][n]['same'] += s['same_top1']; acc[m][n]['kl'] += s['kl']
                    last = s
            for m, (cn, cg) in modes.items():
                nat[m] += score_window(cap_logits(native, cn), cap_logits(native, cn), y)['nll_native']
            n_tok += last['n']
        for m in modes:
            per_lang[m][lang] = dict(tokens=n_tok, bytes=nb, native_bpb=round(bits_per_byte(nat[m], nb), 4),
                                     **{n: dict(bpb=round(bits_per_byte(acc[m][n]['nll'], nb), 4), gap_to_native=round(bits_per_byte(acc[m][n]['nll'] - nat[m], nb), 4),
                                                top1_vs_native=round(acc[m][n]['same'] / n_tok, 4), mean_kl_nats=round(acc[m][n]['kl'] / n_tok, 5)) for n in llms})
            for n in llms:
                for k in ('nll', 'same', 'kl'):
                    tot[m][n][k] += acc[m][n][k]
            tot_native[m]['nll'] += nat[m]; tot_native[m]['bytes'] += nb; tot_native[m]['n'] += n_tok
        print(lang, per_lang['raw'][lang], flush=True)
    base = ggufs[0][0]

    def pool(m):
        tn = tot_native[m]
        out = dict(tokens=tn['n'], bytes=tn['bytes'], native_bpb=round(bits_per_byte(tn['nll'], tn['bytes']), 4))
        for n in llms:
            out[n] = dict(bpb=round(bits_per_byte(tot[m][n]['nll'], tn['bytes']), 4),
                          gap_to_native=round(bits_per_byte(tot[m][n]['nll'] - tn['nll'], tn['bytes']), 4),
                          gap_to_baseline=round(bits_per_byte(tot[m][n]['nll'] - tot[m][base]['nll'], tn['bytes']), 4),
                          top1_vs_native=round(tot[m][n]['same'] / tn['n'], 4), mean_kl_nats=round(tot[m][n]['kl'] / tn['n'], 5))
        return out

    pooled = pool('raw')
    result = dict(baseline=base, window=a.window, tokens_per_language=a.tokens, calib_frac=a.calib_frac, ggufs={n: dict(file=Path(p).name, sha256=file_sha256(p)) for n, p in ggufs},
                  pooled=pooled, languages=per_lang['raw'])
    if a.softcap:
        result['softcap'] = dict(cap=a.softcap, note='raw = no cap on either side (the main fields above); harness = cap applied to the logits of both sides; '
                                 'runtime_without_cap = native capped, GGUF as the runtime returns it', **{m: dict(pooled=pool(m), languages=per_lang[m]) for m in modes if m != 'raw'})
    a.out.write_text(json.dumps(result, indent=1) + '\n', encoding='utf-8')
    print('pooled', json.dumps(pooled), flush=True)


if __name__ == '__main__':
    main()
