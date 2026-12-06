"""CPU checks for r6_production/: the adapter's parts are the hash-checked production files and the stand-ins marked
TEMPORARY, the block is the stated layout, and the runner refuses a changed test file.

#1327's 41 tests themselves run through r6_production/run_r6_production.py (results/r6_production/).
"""

from __future__ import annotations

import importlib
import inspect
import sys
from pathlib import Path

import pytest
import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "r6_production"))

import run_r6_production  # noqa: E402

pytestmark = pytest.mark.no_kronecker


@pytest.fixture(scope="module")
def ps():
    """production_stack, with the modules it registers removed afterwards (it registers v5.model.* leaves, as #1291 does)."""
    before = set(sys.modules)
    mod = importlib.import_module("production_stack")
    yield mod
    for name in set(sys.modules) - before:
        del sys.modules[name]


def test_the_stand_ins_are_marked_temporary_and_the_production_files_are_named(ps):
    s = ps.SOURCES
    assert s["midpoint machinery"].startswith("TEMPORARY: Team 5's r6_reference_stack.py (#1327)")
    leaves = s["block.py SwiGLUMLP, rope.py RotaryEmbedding, gsa.py use_sdpa"]
    if ps.STANDINS_USED:  # until the release
        assert leaves.startswith("TEMPORARY stand-ins: teams/05-architecture/tests/r3_pin/standins.py (#1291)")
        assert ps.STANDINS_USED == ["block", "rope", "gsa"]
    assert s["attention"].startswith("production SlidingWindowGQA") and "dff59bba" in s["attention"]
    assert s["norms"].startswith("production RMSNorm") and "b4a0ee3d" in s["norms"]
    assert not any(":\\" in v or v.startswith("/") for v in s.values()), "a source label carries a local path"


def test_make_stack_has_the_reference_signature(ps):
    ours, ref = inspect.signature(ps.make_stack).parameters, inspect.signature(ps.REFERENCE.make_stack).parameters
    assert [(p.name, p.default) for p in ours.values()] == [(p.name, p.default) for p in ref.values()]
    assert ps.StackConfig is ps.REFERENCE.StackConfig and ps.current_stack is ps.REFERENCE.current_stack


def test_the_force_is_attention_then_swiglu(ps):
    torch.manual_seed(0)
    b = ps.Block(64, 128)
    x = torch.randn(2, 16, 64)
    with torch.no_grad():
        a = b.attn(b.attn_norm(x))
        m = b.ffn(b.ffn_norm(x + a))
        assert torch.equal(b.force(x), a + m)
    assert (b.attn.H, b.attn.Hk, b.attn.hd, b.attn.window) == (4, 2, 16, ps.WINDOW)
    assert (ps.attention_shape(8), ps.attention_shape(64)) == ((2, 1, 4), (4, 2, 16))


def test_the_force_is_causal_inside_the_window(ps):
    """A change at token 0 reaches tokens 0 .. WINDOW - 1 only (the tests' 16 tokens cross the 3-token window)."""
    torch.manual_seed(0)
    b = ps.Block(64, 128)
    x = torch.randn(1, 16, 64)
    y = x.clone()
    y[:, 0] += 1.0
    with torch.no_grad():
        changed = (b.force(x) != b.force(y)).any(-1)[0]
    assert changed.tolist() == [t < ps.WINDOW for t in range(16)]


def test_a_float64_block_computes_in_float64(ps):
    """The float64 build passes gradcheck; the same block with the files' fp32 casts left in does not (control)."""
    torch.manual_seed(0)
    x = torch.randn(1, 4, 8, dtype=torch.float64, requires_grad=True)
    b64 = ps.Block(8, 16, dtype=torch.float64).double()
    assert torch.autograd.gradcheck(b64.force, (x,), eps=1e-6, atol=1e-8, rtol=1e-6)
    b32_casts = ps.Block(8, 16).double()
    b32_casts.load_state_dict(b64.state_dict())
    assert not torch.autograd.gradcheck(b32_casts.force, (x,), eps=1e-6, atol=1e-8, rtol=1e-6, raise_exception=False)


def test_the_two_attention_paths_agree(ps):
    if not ps.STANDINS_USED:
        pytest.skip("the real gsa.use_sdpa decides the path")
    torch.manual_seed(0)
    b = ps.Block(64, 128)
    x = torch.randn(2, 16, 64)
    flag = ps.LEAVES["gsa"].USE_SDPA
    old = flag[0]
    try:
        with torch.no_grad():
            flag[0] = False
            einsum = b.force(x)
            flag[0] = True
            sdpa = b.force(x)
    finally:
        flag[0] = old
    assert torch.allclose(einsum, sdpa, rtol=1e-5, atol=1e-6)


def test_the_runner_refuses_a_changed_test_file(tmp_path, monkeypatch):
    assert run_r6_production.sha_of_test_file() == run_r6_production.TEST_SHA256
    copy = tmp_path / "test_r6_lattn_reversible.py"
    copy.write_bytes(run_r6_production.TEST.read_bytes() + b"\n# edited\n")
    monkeypatch.setattr(run_r6_production, "TEST", copy)
    with pytest.raises(SystemExit, match="sha256"):
        run_r6_production.main(["--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_the_runner_keeps_local_paths_out_of_its_logs():
    other, posix = chr(92).join(["C:", "Users", "someone", "site", "x.py"]), "/".join(["", "home", "someone", "b.py"])
    text = run_r6_production.scrub(f'File "{run_r6_production.LAB / "teams" / "t.py"}"\nFile "{Path(sys.prefix) / "lib" / "a.py"}"\n'
                                   f'File "{other}"\nFile "{posix}"\n')
    assert "someone" not in text and str(run_r6_production.LAB).lower() not in text.lower()
    first, second = text.splitlines()[:2]
    assert first.startswith('File "<lab>') and first.endswith('t.py"') and second.startswith('File "<python>')
