import math

import pytest
import torch
import torch.nn.functional as F
from timing.chunked_lattn import chunked_lattn_mix

pytestmark = pytest.mark.no_kronecker


def _rn(value):
    return F.rms_norm(value.float(), (value.shape[-1],)).to(value.dtype)


def _rn_slices(value, n_heads):
    shape = (*value.shape[:-1], n_heads, value.shape[-1] // n_heads)
    return _rn(value.reshape(shape)).reshape(value.shape)


def _reference_mix(x, deltas, n_heads=1, per_slice_norm=False):
    """Small test oracle matching the public layer-attention mix contract."""
    keys = torch.stack(tuple(deltas), dim=2)
    width = x.shape[-1]
    if n_heads == 1:
        query_norm, keys_norm = _rn(x), _rn(keys)
        weights = torch.softmax(
            torch.einsum("btd,btkd->btk", query_norm.float(), keys_norm.float()) / math.sqrt(width),
            dim=-1,
        )
        return torch.einsum("btk,btkd->btd", weights.to(keys.dtype), keys)

    if width % n_heads:
        raise ValueError("width must be divisible by n_heads")
    head_width = width // n_heads
    norm = (lambda value: _rn_slices(value, n_heads)) if per_slice_norm else _rn
    query = norm(x).float().reshape(*x.shape[:2], n_heads, head_width)
    keys_by_head = norm(keys).float().reshape(*keys.shape[:3], n_heads, head_width)
    weights = torch.softmax(
        torch.einsum("bthd,btkhd->bthk", query, keys_by_head) / math.sqrt(head_width),
        dim=-1,
    )
    values = keys.reshape(*keys.shape[:3], n_heads, head_width)
    mixed = torch.einsum("bthk,btkhd->bthd", weights.to(keys.dtype), values)
    return mixed.reshape_as(x)


def _run_mix(chunked, chunk_size, recompute, base, upstream, n_heads, per_slice_norm):
    inputs = [value.detach().clone().requires_grad_() for value in base]
    if chunked:
        output = chunked_lattn_mix(
            inputs[0],
            inputs[1:],
            _reference_mix,
            chunk_size,
            n_heads=n_heads,
            per_slice_norm=per_slice_norm,
            recompute=recompute,
        )
    else:
        output = _reference_mix(inputs[0], inputs[1:], n_heads, per_slice_norm)
    grads = torch.autograd.grad(output, inputs, upstream)
    return output.detach(), tuple(grad.detach() for grad in grads)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
@pytest.mark.parametrize("n_heads,per_slice_norm", [(1, False), (4, False), (4, True)])
@pytest.mark.parametrize("chunk_size", [1, 7, 64, 80])
@pytest.mark.parametrize("recompute", [False, True])
def test_chunked_mix_preserves_outputs_and_gradients(dtype, n_heads, per_slice_norm, chunk_size, recompute):
    torch.manual_seed(1234)
    # Sequence length 65 exercises a final short chunk for sizes 1, 7, and 64.
    base = [torch.randn(2, 65, 32).to(dtype) for _ in range(4)]
    upstream = torch.randn_like(base[0])

    expected, expected_grads = _run_mix(False, chunk_size, False, base, upstream, n_heads, per_slice_norm)
    actual, actual_grads = _run_mix(True, chunk_size, recompute, base, upstream, n_heads, per_slice_norm)

    tolerance = 2e-2 if dtype == torch.bfloat16 else 1e-6
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=tolerance, atol=tolerance)


SETTINGS = {"n_heads": 1, "per_slice_norm": False, "recompute": False}  # test values; the function has no defaults


def test_chunked_mix_rejects_invalid_inputs():
    x = torch.randn(1, 4, 8)
    delta = torch.randn_like(x)
    with pytest.raises(ValueError, match="positive"):
        chunked_lattn_mix(x, [delta], _reference_mix, 0, **SETTINGS)
    with pytest.raises(ValueError, match="at least one"):
        chunked_lattn_mix(x, [], _reference_mix, 2, **SETTINGS)
    with pytest.raises(ValueError, match="same shape"):
        chunked_lattn_mix(x, [delta[:, :-1]], _reference_mix, 2, **SETTINGS)


@pytest.mark.parametrize("missing", sorted(SETTINGS))
def test_heads_norm_and_recompute_have_no_default(missing):
    """TSAI's rule (6 Dec): n_heads is a stage value, given by the caller; recompute is the switch R1 measures."""
    x = torch.randn(1, 4, 8)
    given = {k: v for k, v in SETTINGS.items() if k != missing}
    with pytest.raises(TypeError, match=missing):
        chunked_lattn_mix(x, [x], _reference_mix, 2, **given)


def _backward_nodes(output):
    names, seen, todo = [], set(), [output.grad_fn]
    while todo:
        node = todo.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        names.append(type(node).__name__)
        todo.extend(fn for fn, _ in node.next_functions)
    return names


@pytest.mark.parametrize("recompute", [False, True])
def test_each_tensor_is_split_once_not_sliced_per_chunk(recompute):
    """A slice per chunk costs a full-size zero gradient per chunk and delta in the backward; one split per tensor
    concatenates the chunk gradients once."""
    base = [torch.randn(1, 13, 8, requires_grad=True) for _ in range(4)]
    output = chunked_lattn_mix(base[0], base[1:], _reference_mix, 4, n_heads=1, per_slice_norm=False,
                               recompute=recompute)
    names = _backward_nodes(output)
    assert "SliceBackward0" not in names
    assert names.count("SplitBackward0") == len(base)


def test_chunked_mix_handles_empty_sequence():
    x = torch.empty(2, 0, 8, requires_grad=True)
    result = chunked_lattn_mix(x, [x], _reference_mix, 4, **SETTINGS)
    assert result.shape == x.shape
    assert result.numel() == 0
