"""Small, config-driven CPU checks for the Team 4 architecture interfaces.

The checks deliberately accept instantiated modules and a normalized config.
This lets the production dimensions and dtype be supplied by the Saturday
briefing without changing test code. KE-gram's memory is expected to be fp32;
the gated residual and layer-attention output follow the activation dtype.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


@dataclass(frozen=True)
class ReadinessConfig:
    """Runtime dimensions and selected architecture settings used by the checks.

    Args:
        batch_size: Number of synthetic packed sequences.
        sequence_length: Number of token positions in each sequence.
        vocab_size: Number of rows in the synthetic byte table.
        model_width: Hidden width expected from KE-gram and layer attention.
        n_layers: Number of model layers.
        max_token_bytes: Width of the synthetic raw-byte rows.
        activation_dtype: ``"float32"`` or ``"bfloat16"`` for hidden states.
        kegram_n: Selected KE-gram order in the production config.
        kegram_layers: Zero-based layers where the caller joins KE-gram output.
        kegram_join: Named integration point, currently ``"pre_spread"``.
        hash_slots: Optional hash table size; zero disables hash terms.
        layer_attention_heads: Number of independent attention heads over depth.
        layer_attention_per_slice_norm: Whether to RMS-normalize each width slice separately.
    """

    batch_size: int
    sequence_length: int
    vocab_size: int
    model_width: int
    n_layers: int
    max_token_bytes: int = 32
    activation_dtype: str = "float32"
    kegram_n: int = 3
    kegram_layers: tuple[int, ...] = (1,)
    kegram_join: str = "pre_spread"
    hash_slots: int = 0
    layer_attention_heads: int = 1
    layer_attention_per_slice_norm: bool = False

    def __post_init__(self) -> None:
        positive = (self.batch_size, self.sequence_length, self.vocab_size,
                    self.model_width, self.n_layers, self.max_token_bytes)
        if any(value <= 0 for value in positive):
            raise ValueError("batch, sequence, vocab, width, layers, and byte capacity must be positive")
        if self.activation_dtype not in _DTYPES:
            raise ValueError(f"unsupported CPU activation dtype: {self.activation_dtype}")
        if self.kegram_n not in (2, 3):
            raise ValueError("readiness work covers KE-gram orders 2 and 3")
        if self.hash_slots < 0:
            raise ValueError("hash_slots must be nonnegative")
        if self.kegram_join != "pre_spread":
            raise ValueError("the production KE-gram join must be pre_spread")
        if not self.kegram_layers or any(layer < 0 or layer >= self.n_layers for layer in self.kegram_layers):
            raise ValueError("kegram_layers must name valid zero-based model layers")
        if self.layer_attention_heads <= 0 or self.model_width % self.layer_attention_heads:
            raise ValueError("layer_attention_heads must be positive and divide model_width")

    @property
    def torch_dtype(self) -> torch.dtype:
        """Return the torch dtype associated with ``activation_dtype``."""
        return _DTYPES[self.activation_dtype]


def _check_gradients(module: nn.Module, name: str) -> None:
    grads = []
    for parameter_name, parameter in module.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.grad is None:
            raise AssertionError(f"{name}.{parameter_name} did not receive a gradient")
        if not torch.isfinite(parameter.grad).all():
            raise AssertionError(f"{name}.{parameter_name} has a non-finite gradient")
        grads.append(parameter.grad)
    if not grads or not any(torch.count_nonzero(grad).item() for grad in grads):
        raise AssertionError(f"{name} produced no trainable gradient")


def _check_input_gradient(tensor: torch.Tensor, name: str) -> None:
    if tensor.grad is None or not torch.isfinite(tensor.grad).all():
        raise AssertionError(f"{name} did not receive a finite input gradient")
    if not torch.count_nonzero(tensor.grad).item():
        raise AssertionError(f"{name} input gradient is zero")


def check_kegram(config: ReadinessConfig, gram: nn.Module, tables: nn.Module,
                 ids: torch.Tensor, doc_ids: torch.Tensor, hidden: torch.Tensor) -> dict:
    """Run shape, dtype, document-boundary, and backward checks for a KE-gram module.

    The supplied module must implement the review interface ``memory(ids,
    tables, doc_ids)`` and ``gate(hidden, memory)``. Input tensors are created
    by the caller so this function can be reused with production tables.
    """
    expected_tokens = (config.batch_size, config.sequence_length)
    if tuple(ids.shape) != expected_tokens or tuple(doc_ids.shape) != expected_tokens:
        raise AssertionError(f"ids and doc_ids must have shape {expected_tokens}")
    expected_hidden = (*expected_tokens, config.model_width)
    if tuple(hidden.shape) != expected_hidden or hidden.dtype != config.torch_dtype:
        raise AssertionError(f"hidden must have shape {expected_hidden} and dtype {config.torch_dtype}")
    if getattr(gram, "n", None) != config.kegram_n:
        raise AssertionError("KE-gram order does not match the readiness config")
    memory = gram.memory(ids, tables, doc_ids)
    if tuple(memory.shape) != expected_hidden or memory.dtype != torch.float32:
        raise AssertionError("KE-gram memory must be [batch, sequence, width] float32")
    if not torch.isfinite(memory).all():
        raise AssertionError("KE-gram memory contains non-finite values")
    increment = gram.gate(hidden, memory)
    if tuple(increment.shape) != expected_hidden or increment.dtype != config.torch_dtype:
        raise AssertionError("KE-gram gate must return hidden-shaped values in the activation dtype")
    if not torch.isfinite(increment).all():
        raise AssertionError("KE-gram gate contains non-finite values")
    (memory.square().mean() + increment.float().square().mean()).backward()
    _check_gradients(gram, "kegram")
    _check_input_gradient(hidden, "kegram hidden")
    return {"memory_shape": list(memory.shape), "memory_dtype": str(memory.dtype),
            "gate_dtype": str(increment.dtype), "parameters_with_grad": sum(
                parameter.grad is not None for parameter in gram.parameters() if parameter.requires_grad)}


def check_layer_attention(config: ReadinessConfig, attention: nn.Module, y: torch.Tensor,
                          x: torch.Tensor, deltas: list[torch.Tensor]) -> dict:
    """Run production ``LayerAttention`` shape, dtype, residual, and gradient checks.

    ``x``, ``y``, and every delta use the public review interface's ``[B,T,d]``
    shape. The module is supplied by ``v5.model.lattn`` in the review checkout.
    """
    expected = (config.batch_size, config.sequence_length, config.model_width)
    tensors = [y, x, *deltas]
    if len(deltas) < 1 or len(deltas) >= config.n_layers:
        raise AssertionError("deltas must contain prior-layer outputs only")
    if any(tuple(state.shape) != expected or state.dtype != config.torch_dtype for state in tensors):
        raise AssertionError(f"y, x, and deltas must have shape {expected} and dtype {config.torch_dtype}")
    if attention.n_heads != config.layer_attention_heads:
        raise AssertionError("layer-attention head count does not match the readiness config")
    if attention.per_slice_norm != config.layer_attention_per_slice_norm:
        raise AssertionError("layer-attention normalization mode does not match the readiness config")
    output = attention(y, x, deltas)
    if tuple(output.shape) != expected or output.dtype != config.torch_dtype:
        raise AssertionError("layer-attention output has the wrong shape or dtype")
    if not torch.isfinite(output).all():
        raise AssertionError("layer-attention output contains non-finite values")
    output.float().square().mean().backward()
    for index, state in enumerate(tensors):
        _check_input_gradient(state, f"layer_attention input {index}")
    if list(attention.parameters()):
        raise AssertionError("production LayerAttention is expected to be parameter-free")
    return {"output_shape": list(output.shape), "activation_dtype": str(output.dtype),
            "parameters": sum(parameter.numel() for parameter in attention.parameters())}
