"""List gradient coverage for every KASInput parameter with each bag path."""
import importlib.util
from pathlib import Path
import torch

spec = importlib.util.spec_from_file_location('embedding_head', Path(__file__).parents[1] / 'embedding_head.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
torch.manual_seed(42)
rows = torch.randint(0, 256, (20, 32), dtype=torch.uint8)
lengths = torch.randint(1, 33, (20,))
ids = torch.randint(0, 20, (1, 4, 4))
bag_len = torch.tensor([[0, 1, 3, 4]])
for residual in (False, True):
    for fast in (False, True):
        model = module.KASInput(rows, lengths, 16, module.KASCodec.onehot8192(), input_residual=residual)
        if not fast:
            model._bag_identity_codec = lambda: False
        model.forward_bags(ids, bag_len).square().sum().backward()
        print(f'residual={residual} fast_path={fast}')
        for name, parameter in model.named_parameters():
            grad = parameter.grad
            state = 'None' if grad is None else 'zero' if torch.count_nonzero(grad).item() == 0 else 'nonzero'
            print(f'  {name}: {state}')
