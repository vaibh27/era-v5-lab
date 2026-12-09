"""Apply a two-sided projection to the stored AdamW update, grouped by matrix shape."""

from collections import defaultdict
from dataclasses import dataclass
import math

import torch


def protection_rank(shape, fraction):
    return math.floor(fraction * min(shape))


def haar(dimension, batch, generator, device):
    gaussian = torch.randn(batch, dimension, dimension, generator=generator,
                           device=device, dtype=torch.float64)
    q, r = torch.linalg.qr(gaussian)
    signs = torch.where(r.diagonal(dim1=-2, dim2=-1) < 0, -1.0, 1.0)
    return q * signs.unsqueeze(-2)


def orthonormalize_tail(basis):
    # Reverse the columns so the trailing spectral subspaces remain nested.
    q, _ = torch.linalg.qr(basis.flip(-1), mode="reduced")
    return q.flip(-1).contiguous()


def complements(weights, fraction, generator=None):
    rows, columns = weights.shape[-2:]
    k = protection_rank((rows, columns), fraction)
    if not 0 < k < min(rows, columns):
        raise ValueError("the protected rank must leave a nonempty complement")
    if generator is None:
        u, _, vh = torch.linalg.svd(weights.double(), full_matrices=True,
                                    driver="gesvd" if weights.is_cuda else None)
        return orthonormalize_tail(u[..., k:]), orthonormalize_tail(vh.mT[..., k:])
    else:
        u = haar(rows, len(weights), generator, weights.device)
        v = haar(columns, len(weights), generator, weights.device)
    return u[..., k:].contiguous(), v[..., k:].contiguous()


def free_coordinates(delta, u_perp, v_perp):
    if u_perp.shape[-1] < v_perp.shape[-1]:
        return (u_perp.mT @ delta) @ v_perp
    return u_perp.mT @ (delta @ v_perp)


def expand_coordinates(core, u_perp, v_perp):
    if u_perp.shape[-1] < v_perp.shape[-1]:
        return u_perp @ (core @ v_perp.mT)
    return (u_perp @ core) @ v_perp.mT


def project_two_sided(delta, u_perp, v_perp):
    return expand_coordinates(free_coordinates(delta, u_perp, v_perp), u_perp, v_perp)


@dataclass
class Group:
    names: tuple
    anchor_f64: torch.Tensor
    spectral: tuple
    basis: tuple | None
    coordinates: torch.Tensor | None

    def materialize(self):
        return expand_coordinates(self.coordinates, *self.basis).add_(self.anchor_f64).float()


class Projector:
    """Keep a spectral r90 comparator for every arm and the enforced basis for projected arms."""

    @torch.no_grad()
    def __init__(self, named_weights, fraction, random_seed, spectral_fraction):
        groups = defaultdict(list)
        for name, weight in named_weights:
            if weight.dtype != torch.float32 or weight.ndim != 2:
                raise ValueError("SST requires 2D FP32 master weights")
            groups[tuple(weight.shape)].append((name, weight))
        if not groups:
            raise ValueError("no MLP weights selected")
        device = named_weights[0][1].device
        generator = None if random_seed is None else torch.Generator(device=device).manual_seed(random_seed)
        self.groups = []
        for _, entries in sorted(groups.items()):
            names, params = zip(*entries, strict=True)
            anchor_f64 = torch.stack(params).double()
            # Work in bounded batches for the decomposition workspace.
            left, right = zip(*(complements(chunk, spectral_fraction)
                                for chunk in anchor_f64.split(16)), strict=True)
            spectral = (torch.cat(left), torch.cat(right))
            if generator is not None:
                left, right = zip(*(complements(chunk, fraction, generator)
                                    for chunk in anchor_f64.split(16)), strict=True)
                basis = (torch.cat(left), torch.cat(right))
            elif fraction is not None:
                offset = protection_rank(anchor_f64.shape[-2:], fraction) - protection_rank(
                    anchor_f64.shape[-2:], spectral_fraction)
                basis = spectral if offset == 0 else tuple(x[..., offset:].contiguous() for x in spectral)
            else:
                basis = None
            coordinates = None
            if basis is not None:
                coordinates = torch.zeros(len(names), basis[0].shape[-1], basis[1].shape[-1],
                                          device=device, dtype=torch.float64)
            self.groups.append(Group(names, anchor_f64, spectral, basis, coordinates))
        self.enabled = fraction is not None

    @torch.no_grad()
    def orthogonality_error(self):
        errors = []
        for group in self.groups:
            bases = group.spectral
            if group.basis is not None and group.basis is not group.spectral:
                bases += group.basis
            for basis in bases:
                eye = torch.eye(basis.shape[-1], dtype=basis.dtype, device=basis.device)
                errors.append((basis.mT @ basis - eye).abs().amax())
        return torch.stack(errors).amax().item()

    @torch.no_grad()
    def snapshot(self, weights):
        return [torch.stack([weights[name] for name in group.names]) for group in self.groups]

    @torch.no_grad()
    def writeback(self, weights, snapshots):
        for group, before in zip(self.groups, snapshots, strict=True):
            params = tuple(weights[name] for name in group.names)
            delta_f64 = torch.stack(params).double().sub_(before.double())
            group.coordinates.add_(free_coordinates(delta_f64, *group.basis))
            torch._foreach_copy_(params, group.materialize().unbind())

    def checkpoint(self):
        return [group.coordinates for group in self.groups] if self.enabled else []

    @torch.no_grad()
    def restore(self, weights, checkpoint):
        groups = self.groups if self.enabled else []
        for group, coordinates in zip(groups, checkpoint, strict=True):
            if coordinates.shape != group.coordinates.shape or coordinates.dtype != torch.float64:
                raise ValueError("invalid projection coordinates in checkpoint")
            group.coordinates.copy_(coordinates)
            if not torch.equal(group.materialize(), torch.stack([weights[name] for name in group.names])):
                raise ValueError("restored projection does not reproduce the stored weights")

    @torch.no_grad()
    def metrics(self, weights):
        totals = []
        for group, after in zip(self.groups, self.snapshot(weights), strict=True):
            delta = after.double().sub_(group.anchor_f64)
            spectral = delta - project_two_sided(delta, *group.spectral)
            applied = spectral if group.basis is None or group.basis is group.spectral else (
                delta - project_two_sided(delta, *group.basis))
            totals.append(torch.stack((delta.square().sum(), spectral.square().sum(), applied.square().sum())))
        norm, spectral, applied = torch.stack(totals).sum(dim=0).sqrt().tolist()
        if not all(math.isfinite(x) for x in (norm, spectral, applied)):
            raise ValueError("nonfinite MLP displacement")
        return {"weight_fro": norm, "spectral_r90_leak": spectral / norm if norm else 0.0,
                "leak": applied / norm if norm else 0.0}
