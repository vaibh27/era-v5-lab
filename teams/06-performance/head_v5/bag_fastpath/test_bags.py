"""Check identity bag lookup against the original contraction fallback."""
import importlib.util
from pathlib import Path
import pytest
import torch

spec = importlib.util.spec_from_file_location('embedding_head', Path(__file__).parents[1] / 'embedding_head.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('mutate', [False, True])
def test_bag_parity(dtype, mutate):
    torch.manual_seed(42)
    rows = torch.randint(0, 256, (20, 32), dtype=torch.uint8)
    lengths = torch.randint(1, 33, (20,))
    codec = module.KASCodec.onehot8192()
    model = module.KASInput(rows, lengths, 16, codec).to(dtype=dtype)
    assert model._bag_identity_codec()
    if mutate:
        with torch.no_grad(): codec.G[3, 3] = .5
        assert not model._bag_identity_codec()
    bags = torch.randint(0, 20, (1, 4, 4))
    bag_lengths = torch.tensor([[0, 1, 3, 4]])
    upstream = torch.randn(1, 4, 16).to(dtype)
    out = model.forward_bags(bags, bag_lengths)
    grad, = torch.autograd.grad(out, model.projection.weight, upstream)
    # Force the original contractions for the same model and inputs.
    model._bag_identity_codec = lambda: False
    expected = model.forward_bags(bags, bag_lengths)
    expected_grad, = torch.autograd.grad(expected, model.projection.weight, upstream)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(grad, expected_grad, rtol=0, atol=0)


def test_buffer_replacement_invalidates_cache():
    rows = torch.zeros((2, 32), dtype=torch.uint8)
    model = module.KASInput(rows, torch.ones(2, dtype=torch.long), 8, module.KASCodec.onehot8192())
    assert model._bag_identity_codec()
    model.codec.G = torch.zeros_like(model.codec.G)
    assert not model._bag_identity_codec()


def test_one_token_bag_matches_forward():
    torch.manual_seed(1)
    rows = torch.randint(0, 256, (20, 32), dtype=torch.uint8)
    lengths = torch.randint(1, 33, (20,))
    model = module.KASInput(rows, lengths, 16, module.KASCodec.onehot8192())
    ids = torch.tensor([[1, 7, 19]])
    torch.testing.assert_close(model.forward_bags(ids.unsqueeze(-1), torch.ones_like(ids)), model(ids), rtol=0, atol=0)
