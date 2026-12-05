"""The synthetic replay behind indic_share's defaults (alarms/indic_share_false_alarm.py, docs/composition_w5.md §3)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indic_share_false_alarm import Batches, false_pages, time_to_page  # noqa: E402

N = 20_000  # the full run in indic_share_false_alarm.log uses 200,000 per mode


def _clean(mode):
    gen = Batches(mode, seed=925)
    gen.calibrate(0.08)
    shares = [gen.share(0.08) for _ in range(N)]
    return gen, shares


def test_every_way_of_building_batches_averages_8_percent():
    for mode in ("team6", "packed", "sampled"):
        _, shares = _clean(mode)
        assert abs(sum(shares) / N - 0.08) < 0.002, mode


def test_team6_loader_stays_within_its_measured_worst_batch():
    _, shares = _clean("team6")
    assert max(abs(s - 0.08) for s in shares) <= 0.0016  # Team 06's proofs: worst batch 0.156 points


def test_defaults_have_no_false_pages_with_team6s_loader():
    _, shares = _clean("team6")
    assert false_pages(shares, window=50, tolerance=0.01) == 0                # the defaults


def test_loaders_that_do_not_hold_the_share_need_the_wider_fallback():
    for mode in ("packed", "sampled"):
        _, shares = _clean(mode)
        assert false_pages(shares, window=50, tolerance=0.01) > 10, mode      # the defaults would page falsely
        assert false_pages(shares, window=100, tolerance=0.03) == 0, mode     # docs/composition_w5.md fallback


def test_defaults_catch_a_lost_lane_and_a_drift_the_fallback_misses():
    gen, _ = _clean("team6")
    median, paged, trials = time_to_page(gen, 50, 0.01, fault=0.0, trials=5)
    assert paged == trials and median <= 10
    median, paged, trials = time_to_page(gen, 50, 0.01, fault=0.06, trials=5)  # Indic drifts to 6%
    assert paged == trials and median <= 60
    _, paged, trials = time_to_page(gen, 100, 0.03, fault=0.06, trials=5, horizon=1_000)
    assert paged == 0                                                          # inside 5% to 11%: never paged
