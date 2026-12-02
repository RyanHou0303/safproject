import numpy as np
import pandas as pd
import pytest

from saf.evaluation.inference import compare_to_benchmark, daily_gain_test, hac_se, holm, paired_test, _block_index


def _panel(n_days=5, per_day=4000, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    day = np.repeat([f"d{i}" for i in range(n_days)], per_day)
    k = np.tile(np.sort(rng.integers(0, 21600, per_day)), n_days)
    return day, k, rng.normal(shift, 1.0, n_days * per_day)


def test_holm_matches_hand_computation():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    np.testing.assert_allclose(holm([0.01, np.nan, 0.03]), [0.02, np.nan, 0.03])
    assert holm([0.5, 0.9]).max() <= 1.0


def test_hac_lag0_is_block_clustered_se():
    day, k, d = _panel()
    _, _, blk_inv, blk_day = _block_index(day, k // 900)
    r = np.bincount(blk_inv, d - d.mean())
    assert hac_se(d, blk_inv, blk_day, lag=0) == pytest.approx(np.sqrt((r ** 2).sum()) / len(d))


def test_null_is_not_rejected_and_shift_is():
    day, k, d = _panel(shift=0.0, seed=1)
    null = paired_test(d, day, k // 900, seed=1)
    assert null["hac_p"] > 0.01 and null["block_ci_low"] < 0 < null["block_ci_high"]
    day, k, d = _panel(shift=0.1, seed=2)
    alt = paired_test(d, day, k // 900, seed=2)
    assert alt["hac_p"] < 1e-6 and alt["block_ci_low"] > 0 and alt["days_positive"] == "5/5"
    assert alt["sign_p"] == pytest.approx(0.0625)


def test_compare_to_benchmark_and_daily_test():
    day, k, _ = _panel(per_day=2000, seed=3)
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, len(day))
    u = rng.uniform(0.0, 0.2, len(day))
    df = pd.DataFrame({"trading_date": day, "k": k, "y": y, "bench": 0.5,
                       "good": np.where(y == 1, 0.5 + u, 0.5 - u), "bad": np.where(y == 1, 0.5 - u, 0.5 + u)})
    out = compare_to_benchmark(df, ["bench", "good", "bad"], "bench", n_boot=200)
    assert list(out.index) == ["good", "bad"]
    assert out.loc["good", "gain"] > 0 > out.loc["bad", "gain"]
    assert (out.hac_p_holm >= out.hac_p).all()
    t = daily_gain_test([1.0, 2.0, 1.5, 1.2, 0.8])
    assert t["days_positive"] == "5/5" and t["day_p"] < 0.01
