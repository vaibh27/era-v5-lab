"""Tests for compare_step1221_bpb.py (no model, no data: small made-up rows)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_step1221_bpb import compare, render  # noqa: E402


def make(pooled=2.0, tokens=10, slice_en=1.5):
    proof = {"independent": {
        "bpb": pooled, "scored_tokens": tokens, "raw_utf8_bytes": 40,
        "groups": {"val/three_group_bpb": 2.5, "val/groups/english_bpb": slice_en,
                   "val/groups/code_bpb": 3.0, "val/groups/indic_mean_bpb": 2.0},
        "slice_bpb": {"en": slice_en, "code": 3.0}}}
    trainer = {"step": 1221, "val/bpb": 2.0, "val/scored_tokens": 10, "val/utf8_bytes": 40,
               "val/three_group_bpb": 2.5, "val/groups/english_bpb": 1.5, "val/groups/code_bpb": 3.0,
               "val/groups/indic_mean_bpb": 2.0, "val/slices/en/bpb": 1.5, "val/slices/code/bpb": 3.0}
    return proof, trainer


def test_passes_when_every_row_is_inside_its_limit():
    rows, counts, misses = compare(*make(pooled=2.0009))
    assert misses == 0
    assert "RESULT PASS" in render(rows, counts, misses)


def test_pooled_difference_over_the_limit_is_a_miss():
    _, _, misses = compare(*make(pooled=2.0011))
    assert misses == 1


def test_group_and_slice_over_the_limit_are_both_counted():
    _, _, misses = compare(*make(slice_en=1.5021))
    assert misses == 2


def test_a_different_token_count_is_a_miss_even_when_bpb_matches():
    rows, counts, misses = compare(*make(tokens=11))
    assert misses == 1
    assert "DIFFERENT" in render(rows, counts, misses)


def test_a_slice_the_trainer_logged_but_the_proof_lacks_is_a_miss():
    proof, trainer = make()
    trainer["val/slices/hi/bpb"] = 1.9
    assert compare(proof, trainer)[2] == 1
