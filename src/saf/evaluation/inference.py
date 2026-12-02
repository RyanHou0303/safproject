"""Statistical inference for paired forecast comparisons on a short sample of days.

All tests take the per-point loss difference d = loss(benchmark) - loss(model) (positive: the model is better)
and test H0: E[d] = 0. Points within a day are serially dependent (overlapping next-move windows, intraday
regimes), and there are only five days per split, so several complementary tests are reported:

- day bootstrap: resample whole days (respects all within-day dependence; coarse with 5 days);
- block bootstrap: resample 15-minute blocks (finer, assumes blocks are roughly independent);
- HAC (Diebold-Mariano type) t-test: Newey-West variance over block sums within each day;
- day-level t-test on the 5 daily mean differences (df = 4);
- exact sign test on the number of days won (with 5 days the smallest two-sided p-value is 0.0625).

``holm`` adjusts a family of p-values for multiple comparisons.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def holm(pvalues) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))                 # NaN p-values are left out of the family
    order = ok[np.argsort(p[ok])]
    m = len(order)
    out[order] = np.minimum(np.maximum.accumulate((m - np.arange(m)) * p[order]), 1.0)
    return out


def _block_index(day: np.ndarray, block: np.ndarray):
    """Integer ids for days and for (day, block) cells, the latter sorted in time within each day."""
    day_ids, day_inv = np.unique(day, return_inverse=True)
    key = day_inv.astype(np.int64) * (int(np.max(block)) + 1) + np.asarray(block, np.int64)
    blk_ids, blk_inv = np.unique(key, return_inverse=True)
    blk_day = np.unique(np.stack([blk_inv, day_inv], 1), axis=0)[:, 1]      # day of each block, in block order
    return day_ids, day_inv, blk_inv, blk_day


def hac_se(diff: np.ndarray, blk_inv: np.ndarray, blk_day: np.ndarray, lag: int = 2) -> float:
    """Newey-West standard error of mean(diff) from block sums of residuals, Bartlett weights.

    Autocovariances are taken only between blocks of the same day (no dependence across the overnight gap).
    lag = 0 gives the block-clustered standard error.
    """
    n = len(diff)
    r = np.bincount(blk_inv, diff - diff.mean())          # residual sum per block, in time order
    var = np.sum(r * r)
    for ell in range(1, lag + 1):
        same_day = blk_day[ell:] == blk_day[:-ell]
        var += 2 * (1 - ell / (lag + 1)) * np.sum(r[ell:][same_day] * r[:-ell][same_day])
    return float(np.sqrt(max(var, 0.0)) / n)


def paired_test(diff, day, block, *, n_boot: int = 2000, seed: int = 0, hac_lag: int = 2) -> dict:
    """All tests for H0: E[diff] = 0. ``block`` is the block index within the day (e.g. k // 900)."""
    diff = np.asarray(diff, float)
    day_ids, day_inv, blk_inv, blk_day = _block_index(np.asarray(day), np.asarray(block))
    mean = diff.mean()

    rng = np.random.default_rng(seed)
    ds, dc = np.bincount(day_inv, diff), np.bincount(day_inv)
    bs, bc = np.bincount(blk_inv, diff), np.bincount(blk_inv)
    d_draw = rng.integers(0, len(ds), (n_boot, len(ds)))
    b_draw = rng.integers(0, len(bs), (n_boot, len(bs)))
    day_bs = ds[d_draw].sum(1) / dc[d_draw].sum(1)
    blk_bs = bs[b_draw].sum(1) / bc[b_draw].sum(1)

    se = hac_se(diff, blk_inv, blk_day, hac_lag)
    t_hac = mean / se if se > 0 else np.nan
    daily = ds / dc
    if len(daily) > 1 and daily.std(ddof=1) > 0:
        day_t = stats.ttest_1samp(daily, 0.0)
        t_day, p_day = float(day_t.statistic), float(day_t.pvalue)
    else:
        t_day, p_day = np.nan, np.nan
    wins = int((daily > 0).sum())
    return dict(
        gain=mean, n_points=len(diff), n_days=len(daily), n_blocks=len(bs),
        day_ci_low=np.quantile(day_bs, 0.025), day_ci_high=np.quantile(day_bs, 0.975),
        block_ci_low=np.quantile(blk_bs, 0.025), block_ci_high=np.quantile(blk_bs, 0.975),
        hac_se=se, hac_t=t_hac, hac_p=2 * stats.norm.sf(abs(t_hac)) if np.isfinite(t_hac) else np.nan,
        day_t=t_day, day_p=p_day,
        days_positive=f"{wins}/{len(daily)}", sign_p=stats.binomtest(wins, len(daily), 0.5).pvalue,
    )


def point_logloss(y, p) -> np.ndarray:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def compare_to_benchmark(df: pd.DataFrame, models, benchmark: str, *, block_s: int = 900, n_boot: int = 2000,
                         seed: int = 0, hac_lag: int = 2) -> pd.DataFrame:
    """Paired log-loss tests of each model against ``benchmark`` on the rows of ``df``.

    ``df`` needs columns y, trading_date, k (grid second) and one probability column per model.
    Holm adjustment is applied to the HAC p-values across the models compared (one family).
    """
    base = point_logloss(df.y, df[benchmark])
    rows = {}
    for m in models:
        if m == benchmark:
            continue
        diff = base - point_logloss(df.y, df[m])
        rows[m] = paired_test(diff, df.trading_date.to_numpy(), (df.k // block_s).to_numpy(),
                              n_boot=n_boot, seed=seed, hac_lag=hac_lag)
        rows[m]["rel_gain_pct"] = 100 * rows[m]["gain"] / base.mean()
    out = pd.DataFrame(rows).T
    out["hac_p_holm"] = holm(out.hac_p.astype(float))
    out.index.name = "model"
    return out


def daily_gain_test(gains_by_day) -> dict:
    """Tests on per-day gains (e.g. held-out log-likelihood per second): t-test and exact sign test."""
    g = np.asarray(gains_by_day, float)
    t = stats.ttest_1samp(g, 0.0) if len(g) > 1 and g.std(ddof=1) > 0 else None
    wins = int((g > 0).sum())
    return dict(mean=g.mean(), min=g.min(), max=g.max(), n_days=len(g), days_positive=f"{wins}/{len(g)}",
                day_t=np.nan if t is None else float(t.statistic), day_p=np.nan if t is None else float(t.pvalue),
                sign_p=stats.binomtest(wins, len(g), 0.5).pvalue)
