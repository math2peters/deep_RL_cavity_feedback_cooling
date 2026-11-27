import numpy as np
import pytest

from scripts.analyze_fig4_energy import analyze
from src.evaluation.fig4 import FULL_STEPS, WARMUP_BINS, compact_record


def records(offsets, slope=0., lost=()):
    """Replicas whose energy at trace index t is episode + offset + slope*(t - warm-up)."""
    episodes = np.arange(40)
    ramp = np.arange(FULL_STEPS, dtype=float) - WARMUP_BINS
    out = []
    for offset in offsets:
        traces = episodes[:, None] + offset + slope * ramp
        out.append(compact_record(episodes, ~np.isin(episodes, lost), traces))
    return out


def test_shared_episodes_cancel_and_seed_spread_enters_the_interval():
    result = analyze({"left": records([-10, 10]), "right": records([5])}, 100, np.random.default_rng(6))
    contrast, = result["paired_differences_546us"]
    assert contrast["difference_uK"] == pytest.approx(-5.)
    assert contrast["episode_se_uK"] < 1e-9             # identical episode noise cancels
    assert contrast["se_uK"] == pytest.approx(10.)      # sd 14.14 over two seeds
    assert contrast["dof"] == pytest.approx(1.)


def test_each_policy_keeps_its_own_cohort():
    result = analyze({"left": records([0], lost=range(20, 40)), "right": records([0], lost=range(0, 20))},
                     100, np.random.default_rng(7))
    survivors, = result["paired_differences_546us"]
    trapped, = result["paired_differences_trapped_546us"]
    assert survivors["difference_uK"] == pytest.approx(-20.)
    assert trapped["difference_uK"] == pytest.approx(0.)   # every atom is still trapped at 546 us


def test_time_mean_covers_the_feedback_trajectory():
    record, = records([0], slope=1., lost=[0])
    kept = record["retained"]
    np.testing.assert_allclose(record["energy_time_mean"][kept], np.arange(40)[kept] + 49.5)
    assert np.isnan(record["energy_time_mean"][0])
    result = analyze({"a": records([0], slope=1.), "b": records([0], slope=2.)}, 100, np.random.default_rng(4))
    contrast, = result["paired_differences_full_trajectory"]
    assert contrast["difference_uK"] == pytest.approx(-49.5)
