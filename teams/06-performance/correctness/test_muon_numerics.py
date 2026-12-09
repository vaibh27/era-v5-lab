"""Direct lab Muon numerical checks and shape-based throughput accounting.

Explicit tiny fixtures are validation shapes, not production defaults. Polar
uses the actual full update because its polynomial is not separately exposed.
"""
import importlib.util
from pathlib import Path

import pytest
import torch

import models.optim as production
from perfkit import muon_numerics as audit


@pytest.fixture(params=("cpu", "cuda"))
def audit_device(request):
    if request.param == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            pytest.skip("CUDA with BF16 support required")
    return torch.device(request.param)


def sample(shape, device):
    generator = torch.Generator().manual_seed(211)
    return torch.randn(shape, generator=generator).bfloat16().float().to(device)


@pytest.mark.parametrize("shape", [(6, 18), (18, 6), (8, 8), (2, 6, 18)])
@pytest.mark.parametrize("kind", ["classic", "polar"])
@pytest.mark.parametrize("impl", ["loop", "batched"])
def test_actual_transform_against_fp64(audit_device, shape, kind, impl):
    g = sample(shape, audit_device)
    row = audit.audit_case(g, kind=kind, impl=impl, steps=5, warmup=0, repeats=1)
    # Finite-precision polynomial tolerance, not the FP32 output/gradient pair
    # tolerance. It is relative to an independent recurrence on identical values.
    tol = 1e-5 if row["compute_dtype"] == "torch.float32" else 0.12
    assert row["output_relative_frobenius"] < tol, row
    assert row["gram_difference_rms"] < tol, row
    assert row["input_shape"] == row["output_shape"] == list(shape)
    assert row["gemm_flops_per_call"] == audit.ns_gemm_flops(g.shape, 5)
    assert row["m"] == min(shape[-2:]) and row["n"] == max(shape[-2:])
    assert row["matrix_count"] == (shape[0] if len(shape) == 3 else 1)
    assert row["gemm_flops_per_matrix"] * row["matrix_count"] == row["gemm_flops_per_call"]
    assert row["median_ms"] > 0
    if audit_device.type == "cuda":
        assert row["effective_ns_gemm_tflops_per_s"] == pytest.approx(
            row["gemm_flops_per_call"] / (row["median_ms"] * 1e9))
    else:
        assert row["effective_ns_gemm_tflops_per_s"] is None
    if kind == "polar":
        assert row["timing_scope"] == "polar_full_update_with_resets_and_output_stack"


@pytest.mark.parametrize("kind", ["classic", "polar"])
@pytest.mark.parametrize("impl", ["loop", "batched"])
def test_repeated_calls_do_not_advance_polar_state(audit_device, kind, impl):
    call = audit.make_transform(sample((2, 5, 9), audit_device), kind, impl, 5)
    with audit.reference_precision():
        first, second = call(), call()
    assert torch.equal(first, second)


@pytest.mark.parametrize("kind", ["classic", "polar"])
def test_zero_input_stays_finite_and_zero(audit_device, kind):
    g = torch.zeros(2, 5, 9, device=audit_device)
    actual = audit.make_transform(g, kind, "batched", 5)()
    ref = audit.fp64_reference(g, kind, 5)
    assert torch.equal(actual.double(), ref)
    assert torch.count_nonzero(actual) == 0


@pytest.mark.parametrize("kind", ["classic", "polar"])
def test_reference_rejects_zeroed_production_coefficients(monkeypatch, kind):
    # Mutation is applied to the real optimizer module, not to a copy of the
    # fast equations. The independent reference must continue to detect it.
    name = "NS_COEFFS" if kind == "classic" else "POLAR_EXPRESS_COEFFS"
    wrong = (0.0, 0.0, 0.0) if kind == "classic" else ((0.0, 0.0, 0.0),) * 5
    monkeypatch.setattr(production, name, wrong)
    g = sample((6, 18), torch.device("cpu"))
    expected = audit.fp64_reference(g, kind, 5)
    actual = audit.make_transform(g, kind, "loop", 5)()
    assert audit.compare_output(actual, expected)["output_relative_frobenius"] > 0.9


@pytest.mark.parametrize("steps", [1, 3, 5])
def test_nondefault_iteration_counts_and_transpose(steps):
    g = sample((3, 11), torch.device("cpu"))
    for kind in ("classic", "polar"):
        actual = audit.make_transform(g, kind, "loop", steps)()
        expected = audit.fp64_reference(g, kind, steps)
        assert audit.compare_output(actual, expected)["output_relative_frobenius"] < 0.12
    assert torch.equal(audit.fp64_reference(g, "classic", steps).T,
                       audit.fp64_reference(g.T, "classic", steps))


def test_flops_count_actual_shape_batch_and_iteration_count():
    assert audit.ns_gemm_flops((2, 3), 5) == 320
    assert audit.ns_gemm_flops((3, 2), 5) == 320
    assert audit.ns_gemm_flops((7, 2, 3), 5) == 2240
    assert audit.ns_gemm_flops((2, 3), 3) == 192
    assert audit.ns_gemm_flops((12, 4096, 768), 5) == 12 * 5 * (
        4 * 768 * 768 * 4096 + 2 * 768**3)


@pytest.mark.parametrize("shape,steps", [
    ((0, 3), 5), ((2, 3, 4, 5), 5), ((2.5, 3), 5),
    ((2, 3), 0), ((2, 3), True),
])
def test_invalid_flop_inputs_fail(shape, steps):
    with pytest.raises(ValueError):
        audit.ns_gemm_flops(shape, steps)


def test_gram_statistics_small_side_and_single_axis():
    x = torch.cat([torch.eye(3), torch.zeros(3, 4)], dim=1)
    assert audit.gram_statistics(x) == audit.gram_statistics(x.T) == {
        "off_diagonal_gram_rms": 0.0, "diagonal_identity_rms": 0.0}
    repeated = torch.ones(2, 1)
    assert audit.gram_statistics(repeated)["off_diagonal_gram_rms"] == 0.0
    assert audit.gram_statistics(torch.ones(2, 2))["off_diagonal_gram_rms"] == 2.0
    # RMS of all entries of Gram(a)-Gram(reference) for a=0, reference=I.
    assert audit.compare_output(torch.zeros(3, 3), torch.eye(3))["gram_difference_rms"] == pytest.approx(3**-0.5)


def test_comparison_does_not_accept_a_permutation_just_because_gram_matches():
    x = torch.eye(4)
    wrong = x.roll(1, dims=1)
    assert audit.gram_statistics(x) == audit.gram_statistics(wrong)
    assert audit.compare_output(wrong, x)["output_relative_frobenius"] > 1


def test_nonfinite_output_is_rejected():
    with pytest.raises(ValueError, match="non-finite"):
        audit.compare_output(torch.full((2, 3), float("nan")), torch.ones(2, 3))


def test_invalid_transform_settings_fail():
    g = torch.ones(3, 5)
    for kind, impl, steps in [("bad", "loop", 5), ("classic", "bad", 5), ("polar", "loop", 6)]:
        with pytest.raises(ValueError):
            audit.make_transform(g, kind, impl, steps)


def test_job_requires_run_values_and_records_actual_shapes(tmp_path):
    path = Path(__file__).resolve().parents[1] / "jobs/run_muon_numerics.py"
    spec = importlib.util.spec_from_file_location("muon_numerics_job", path)
    job = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(job)
    with pytest.raises(SystemExit) as error:
        job.main([])
    assert error.value.code == 2
    out = tmp_path / "audit.json"
    assert job.main(["--shape", "2x3x5", "--kind", "classic", "polar", "--impl", "loop",
                     "--device", "cpu", "--steps", "3", "--warmup", "0", "--repeats", "1",
                     "--seed", "17", "--out", str(out)]) == 0
    import json
    report = json.loads(out.read_text())
    assert len(report["cases"]) == 2
    for row in report["cases"]:
        assert row["input_shape"] == [2, 3, 5]
        assert row["steps"] == 3
        assert row["gemm_flops_per_call"] == audit.ns_gemm_flops((2, 3, 5), 3)
    assert len(report["source_sha256"]) == 4
