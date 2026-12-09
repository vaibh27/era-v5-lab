"""Benchmark the actual proposed bag fast path against the unchanged reference."""
import hashlib
import json
import statistics
import time
import torch
import reference
import embedding_head as candidate

assert torch.cuda.is_available(), 'Select a GPU runtime'
torch.manual_seed(42)
rows = torch.randint(0, 256, (1024, 32), dtype=torch.uint8)
lengths = torch.randint(1, 33, (1024,))
results = []
for dtype in (torch.float32, torch.bfloat16):
    for width, positions in ((128, 64), (512, 512)):
        for identity in (True, False):
            old_codec = reference.KASCodec.onehot8192().to('cuda')
            new_codec = candidate.KASCodec.onehot8192().to('cuda')
            if not identity:
                with torch.no_grad():
                    old_codec.G[3, 3] = .5
                    new_codec.G[3, 3] = .5
            old = reference.KASInput(rows, lengths, width, old_codec).to(device='cuda', dtype=dtype)
            new = candidate.KASInput(rows, lengths, width, new_codec).to(device='cuda', dtype=dtype)
            new.projection.load_state_dict(old.projection.state_dict())
            assert new._bag_identity_codec() == identity
            bags = torch.randint(0, 1024, (1, positions, 16), device='cuda')
            bag_len = torch.randint(0, 17, (1, positions), device='cuda')
            bag_len[0, 0], bag_len[0, 1] = 0, 16
            upstream = torch.randn(1, positions, width, device='cuda', dtype=dtype)
            def run(model):
                out = model.forward_bags(bags, bag_len)
                grad, = torch.autograd.grad(out, model.projection.weight, upstream)
                return out, grad
            a, ga = run(old)
            b, gb = run(new)
            torch.cuda.synchronize()
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            torch.testing.assert_close(ga, gb, rtol=0, atol=0)
            out_diff = (a.float()-b.float()).abs().max().item()
            grad_diff = (ga.float()-gb.float()).abs().max().item()
            del a, ga, b, gb
            samples = {'reference': [], 'proposal': []}
            for i in range(13):
                order = (('reference', old), ('proposal', new)) if i % 2 == 0 else (('proposal', new), ('reference', old))
                for name, model in order:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    baseline = torch.cuda.memory_allocated()
                    start = time.perf_counter()
                    out, grad = run(model)
                    torch.cuda.synchronize()
                    elapsed = (time.perf_counter()-start)*1000
                    peak = torch.cuda.max_memory_allocated()
                    if i >= 3:
                        samples[name].append({'ms':elapsed, 'peak_allocated_bytes':peak, 'baseline_allocated_bytes':baseline})
                    del out, grad
            item = {'dtype':str(dtype), 'width':width, 'bags':positions, 'bag_size':16, 'identity_codec':identity,
                    'output_max_diff':out_diff, 'gradient_max_diff':grad_diff,
                    'median_ms':{k:statistics.median(x['ms'] for x in v) for k,v in samples.items()}, 'samples':samples}
            results.append(item)
            print('PASS', dtype, width, positions, 'identity', identity, item['median_ms'], flush=True)
            del old, new, old_codec, new_codec, bags, bag_len, upstream
def sha(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()
report = {'torch':torch.__version__.split("+")[0], 'cuda':'a GPU', 'device':'a GPU',
          'reference_sha256':sha(reference.__file__), 'proposal_sha256':sha(candidate.__file__), 'script_sha256':sha(__file__),
          'scope':'synthetic forward_bags forward and projection backward; warmed identity cache; excludes model step',
          'warmups':3, 'repeats':10, 'results':results}
with open('/content/bag-finished/bag-finished-results.json','w') as f:
    json.dump(report, f, indent=2)
print('RESULTS /content/bag-finished/bag-finished-results.json')
