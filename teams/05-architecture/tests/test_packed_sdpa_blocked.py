"""V2-LD-008: the packed SDPA path masks one query block against its own key prefix, not a T x T tensor; it equals the dense mask and refuses unqualified lengths."""
import sys
import pathlib

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "harness"))
from week2 import model as m  # noqa: E402


def dense(q, k, v, doc_ids, gqa):
    t = q.shape[2]
    allowed = torch.ones(t, t, dtype=torch.bool).tril() & (doc_ids[:, None, :, None] == doc_ids[:, None, None, :])
    return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, enable_gqa=gqa)


@pytest.mark.parametrize("block", [1, 3, 5, 64])
@pytest.mark.parametrize("nkv", [4, 2])
def test_blocked_equals_dense_and_documents_are_isolated(block, nkv):
    torch.manual_seed(0)
    b, nh, t, d = 2, 4, 23, 8
    q, k, v = torch.randn(b, nh, t, d), torch.randn(b, nkv, t, d), torch.randn(b, nkv, t, d)
    docs = torch.tensor([[1] * 7 + [2] * 9 + [3] * 5 + [0] * 2, [1] * 23], dtype=torch.int32)
    got = m.packed_sdpa(q, k, v, docs, enable_gqa=nh != nkv, block=block)
    assert torch.allclose(got, dense(q, k, v, docs, nh != nkv), atol=1e-6)
    k2, v2 = k.clone(), v.clone()
    k2[0, :, :7], v2[0, :, :7] = torch.randn_like(k2[0, :, :7]), torch.randn_like(v2[0, :, :7])   # change document 1 of row 0
    again = m.packed_sdpa(q, k2, v2, docs, enable_gqa=nh != nkv, block=block)
    assert torch.allclose(again[0, :, 7:21], got[0, :, 7:21], atol=1e-6)                          # documents 2 and 3 do not move
    assert not torch.allclose(again[0, :, :7], got[0, :, :7])


def test_an_unqualified_length_is_refused(monkeypatch):
    monkeypatch.setattr(m, "PACKED_MAX_T", 16)
    x = torch.zeros(1, 1, 17, 4)
    with pytest.raises(ValueError, match="not qualified"):
        m.packed_sdpa(x, x, x, torch.ones(1, 17, dtype=torch.int32))
