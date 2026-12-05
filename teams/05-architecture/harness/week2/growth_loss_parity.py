"""R2 loss-only gate, independent of a particular model or conversion implementation.

The caller supplies the normal summed-NLL scorer and frozen batches. No growth,
optimizer update, checkpoint repair, or tolerance selection happens here.
"""
import math
import torch


def compare_losses(parent, grown, *, atol, rtol):
    """Compare mean NLL using |grown-parent| <= atol + rtol*|parent|.

    Tolerances must be supplied explicitly. A passing result is numerical
    evidence for these inputs, not confirmation of TSAI's acceptance value.
    """
    for name, value in (("atol", atol), ("rtol", rtol)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(name + " must be finite and nonnegative")
    if any(not math.isfinite(value) for value in (parent, grown)):
        raise ValueError("Nonfinite loss cannot pass a parity check")
    absolute = abs(grown - parent)
    return dict(parent_loss=parent, grown_loss=grown, absolute_difference=absolute,
                relative_difference=absolute / abs(parent) if parent else (0.0 if not absolute else None),
                allowed_difference=atol + rtol * abs(parent),
                within_tolerance=absolute <= atol + rtol * abs(parent))


def measure_step0_parity(parent, grown, batches, loss_sum, *, atol, rtol):
    """Measure both models on the SAME materialized batches, with no updates.

    Each batch has a target tensor ``y`` with -100 for ignored positions.
    ``loss_sum(model, batch)`` must return the ordinary summed next-token NLL.
    Every batch AND the token-weighted aggregate must pass; cancellation of
    discrepancies across batches cannot turn a failure into a pass. Evaluation
    disables dropout and training-only sampling. All module modes and Torch RNG
    states are restored, including on an error. This is not a train-mode proof.
    """
    compare_losses(0.0, 0.0, atol=atol, rtol=rtol)
    batches = tuple(batches)
    if not batches:
        raise ValueError("At least one frozen batch is required")
    devices = set()
    modes = [(module, module.training) for model in (parent, grown) for module in model.modules()]
    for model in (parent, grown):
        for parameter in model.parameters():
            if parameter.device.type == "cuda":
                devices.add(parameter.device.index)
    measurements = []
    parent_total = grown_total = 0.0
    tokens = 0
    try:
        with torch.random.fork_rng(devices=sorted(devices)), torch.no_grad():
            parent.eval()
            grown.eval()
            for number, batch in enumerate(batches):
                count = int((batch["y"] != -100).sum())
                if count <= 0:
                    raise ValueError("An empty scored batch cannot establish parity")
                before = float(loss_sum(parent, batch))
                after = float(loss_sum(grown, batch))
                row = compare_losses(before / count, after / count, atol=atol, rtol=rtol)
                measurements.append(dict(batch=number, scored_tokens=count, **row))
                parent_total += before
                grown_total += after
                tokens += count
        aggregate = compare_losses(parent_total / tokens, grown_total / tokens, atol=atol, rtol=rtol)
        aggregate["within_tolerance"] &= all(x["within_tolerance"] for x in measurements)
        return dict(schema="t05-r2-step0-loss-parity/1", **aggregate,
                    batches=measurements, scored_tokens=tokens,
                    tolerance=dict(atol=atol, rtol=rtol, acceptance="not specified by TSAI; confirmation required"),
                    mode="eval; ordinary next-token loss; zero post-conversion updates")
    finally:
        for module, mode in modes:
            module.training = mode


def check_recovery(parent_loss, observations, *, max_steps=200, atol=0.0, rtol=0.0):
    """Check eval loss recovery by the deadline, keeping step zero separate.

    observations is an ordered sequence of (completed_update, mean_NLL).
    A missing observation through max_steps is incomplete, not a passing gate.
    Default recovery threshold is the actual pre-transition loss, without slack.
    """
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or not 1 <= max_steps <= 200:
        raise ValueError("Recovery deadline must be an integer in [1, 200]")
    compare_losses(parent_loss, parent_loss, atol=atol, rtol=rtol)
    rows = list(observations)
    if not rows or rows[0][0] != 0:
        raise ValueError("Recovery trace must include step zero")
    previous = -1
    threshold = parent_loss + atol + rtol * abs(parent_loss)
    recovered = None
    for step, loss in rows:
        if isinstance(step, bool) or not isinstance(step, int) or step <= previous or step < 0:
            raise ValueError("Recovery steps must be strictly increasing nonnegative integers")
        compare_losses(parent_loss, loss, atol=atol, rtol=rtol)
        if step <= max_steps and loss <= threshold and recovered is None:
            recovered = step
        previous = step
    return dict(parent_loss=parent_loss, step0_loss=rows[0][1],
                step0_change=rows[0][1]-parent_loss,
                recovery_threshold=threshold, max_steps=max_steps,
                recovered_at_step=recovered, recovery_pass=recovered is not None,
                complete=recovered is not None or rows[-1][0] >= max_steps,
                observations=[dict(step=k, loss=v) for k, v in rows])
