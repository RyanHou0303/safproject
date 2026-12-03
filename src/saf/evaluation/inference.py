"""Inference for paired forecast comparisons on a short sample of days.

Everything starts from the per-point loss difference d = loss(benchmark) - loss(model) (positive: the model is
better). Points within a day are serially dependent (overlapping next-move windows, intraday regimes), so the unit
of resampling and of the variance is the 15-minute block, with dependence allowed between nearby blocks of the
same day. The project reports:

- **one primary test** for the research question: the HAC (Diebold-Mariano type) t-test of E[d] = 0 for the
  simulated Hawkes forecast against the imbalance benchmark, one per symbol, Holm-adjusted across the symbols
  (``hac_p`` from ``compare_to_benchmark``, then ``holm``);
- **effect sizes** for everything else: the mean gain with a 15-minute block-bootstrap 95% interval, and the
  number of days on which the model wins, without p-values.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def holm(pvalues) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (same order as the input); NaN values are left out of the family."""
    p = np.asarray(pvalues, float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))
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


def paired_gain(diff, day, block, *, n_boot: int = 2000, seed: int = 0, hac_lag: int = 2) -> dict:
    """Mean paired gain, 15-minute block-bootstrap 95% interval, HAC test of E[diff] = 0, and days won.

    ``block`` is the block index within the day (e.g. k // 900).
    """
    diff = np.asarray(diff, float)
    _, day_inv, blk_inv, blk_day = _block_index(np.asarray(day), np.asarray(block))
    mean = diff.mean()
    bs, bc = np.bincount(blk_inv, diff), np.bincount(blk_inv)
    draws = np.random.default_rng(seed).integers(0, len(bs), (n_boot, len(bs)))
    boot = bs[draws].sum(1) / bc[draws].sum(1)
    se = hac_se(diff, blk_inv, blk_day, hac_lag)
    t = mean / se if se > 0 else np.nan
    daily = np.bincount(day_inv, diff) / np.bincount(day_inv)
    return dict(gain=mean, ci_low=np.quantile(boot, 0.025), ci_high=np.quantile(boot, 0.975),
                hac_t=t, hac_p=2 * stats.norm.sf(abs(t)) if np.isfinite(t) else np.nan,
                days_positive=f"{int((daily > 0).sum())}/{len(daily)}", n_points=len(diff), n_blocks=len(bs))


def point_logloss(y, p) -> np.ndarray:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def compare_to_benchmark(df: pd.DataFrame, models, benchmark: str, *, block_s: int = 900, n_boot: int = 2000,
                         seed: int = 0, hac_lag: int = 2) -> pd.DataFrame:
    """Paired log-loss gain of each model over ``benchmark`` on the rows of ``df`` (see ``paired_gain``).

    ``df`` needs columns y, trading_date, k (grid second) and one probability column per model. ``hac_p`` is
    reported for every model, but only the pre-specified primary comparison is interpreted as a test.
    """
    base = point_logloss(df.y, df[benchmark])
    rows = {}
    for m in models:
        if m == benchmark:
            continue
        diff = base - point_logloss(df.y, df[m])
        rows[m] = paired_gain(diff, df.trading_date.to_numpy(), (df.k // block_s).to_numpy(),
                              n_boot=n_boot, seed=seed, hac_lag=hac_lag)
        rows[m]["rel_gain_pct"] = 100 * rows[m]["gain"] / base.mean()
    out = pd.DataFrame(rows).T
    out.index.name = "model"
    return out
